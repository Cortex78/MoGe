"""Check dense.onnx (onnxruntime CPU) against the PyTorch reference captured by reference.py."""
import argparse
import collections
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "fake_flex_gemm"))
sys.path.insert(0, str(HERE.parent.parent))
os.environ.setdefault("XFORMERS_DISABLED", "1")

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F

from moge.model.v3 import MoGeModel
from moge.utils.geometry_torch import normalized_view_plane_uv


def dense_inputs(model, rgb: np.ndarray, num_tokens: int):
    """Exactly what MoGeModel.forward computes before the backbone, as numpy inputs."""
    image = torch.tensor(rgb, dtype=torch.float32).permute(2, 0, 1)[None] / 255
    img_h, img_w = image.shape[-2:]
    ar = img_w / img_h
    bh, bw = round((num_tokens / ar) ** 0.5), round((num_tokens * ar) ** 0.5)
    image14 = F.interpolate(image, (bh * 14, bw * 14), mode="bilinear", align_corners=False, antialias=True)
    bb = model.encoder.backbone
    with torch.inference_mode():
        tokens = torch.zeros(1, 1 + bh * bw, 1024)
        pos = bb.interpolate_pos_encoding(tokens, bh * 14, bw * 14)
    uvs = [
        normalized_view_plane_uv(width=bw * 2 ** l, height=bh * 2 ** l, aspect_ratio=ar).permute(2, 0, 1)[None]
        for l in range(5)
    ]
    feed = {"image": image14, "pos_embed": pos, **{f"uv{l}": u for l, u in enumerate(uvs)}}
    return {k: v.numpy().astype(np.float32) for k, v in feed.items()}, (bh, bw)


def rel(a, b):
    return float(np.abs(a - b).max()), float(np.abs(a - b).mean() / (np.abs(b).mean() + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="/home/user/build/onnx/dense.onnx")
    ap.add_argument("--ref", default="/home/user/build/ref_office.npz")
    ap.add_argument("--tokens", type=int, default=1200)
    ap.add_argument("--weights", default="/home/user/weights/moge-3-vitl.pt")
    args = ap.parse_args()

    ops = collections.Counter(n.op_type for n in onnx.load(args.onnx, load_external_data=False).graph.node)
    print("ops:", dict(ops))

    model = MoGeModel.from_pretrained(args.weights).eval()
    ref = np.load(args.ref)
    feed, (bh, bw) = dense_inputs(model, ref["image"], args.tokens)
    print("token grid", bh, bw, {k: v.shape for k, v in feed.items()})
    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    coord, normal, mask, scale, feat0 = sess.run(None, feed)
    print("coord vs ref coord_in_0 (max abs, rel mean):", rel(coord[0].transpose(1, 2, 0), ref["coord_in_0"]))
    print("feat0 vs ref enc_feat:", rel(feat0[0], ref["enc_feat"]))
    print("scale", float(np.exp(scale[0, 0])))
    np.savez_compressed(str(Path(args.ref).with_name(Path(args.ref).stem + "_dense.npz")),
                        coord=coord, normal=normal, mask=mask, scale=scale, feat0=feat0, **feed)


if __name__ == "__main__":
    main()
