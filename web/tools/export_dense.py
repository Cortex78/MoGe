"""Export MoGe-3's dense part (DINOv2 + neck + heads) to ONNX for the browser.

The graph takes everything shape-dependent as inputs, computed in JS:
  image      (1, 3, 14*bh, 14*bw)  RGB in [0, 1], already resized (antialiased bilinear)
  pos_embed  (1, 1 + bh*bw, 1024)  DINOv2 positional embedding, bicubic-interpolated
  uv0..uv4   (1, 2, bh*2^l, bw*2^l) normalized view-plane UV per neck level
Outputs (native resolution 16*bh x 16*bw, nothing resized):
  coord      (1, 3, 16bh, 16bw)  (x/z, y/z, log z) before refinement
  normal     (1, 3, 16bh, 16bw)  un-normalized normal
  mask       (1, 1, 16bh, 16bw)  mask logit
  scale      (1, 1)              log metric scale
  feat0      (1, 1026, bh, bw)   encoder feature + uv (the refiner's conditioning)

    python web/tools/export_dense.py --out /home/user/build/onnx/dense.onnx
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "fake_flex_gemm"))
sys.path.insert(0, str(HERE.parent.parent))
os.environ.setdefault("XFORMERS_DISABLED", "1")

import torch
import torch.nn as nn

from moge.model.v3 import MoGeModel


class Dense(nn.Module):
    def __init__(self, model: MoGeModel):
        super().__init__()
        self.m = model

    def forward(self, image, pos_embed, uv0, uv1, uv2, uv3, uv4):
        enc = self.m.encoder
        bb = enc.backbone
        bh, bw = uv0.shape[2], uv0.shape[3]

        x = (image - enc.image_mean) / enc.image_std
        t = bb.patch_embed(x)
        t = torch.cat([bb.cls_token.expand(t.shape[0], -1, -1), t], dim=1) + pos_embed
        layers = list(enc.intermediate_layers)
        outs = []
        for i, blk in enumerate(bb.blocks):
            t = blk(t)
            if i in layers:
                outs.append(bb.norm(t))
        cls_token = outs[-1][:, 0]
        feat = None
        for proj, o in zip(enc.output_projections, outs):
            f = proj(o[:, 1:].permute(0, 2, 1).reshape(o.shape[0], o.shape[2], bh, bw))
            feat = f if feat is None else feat + f

        feat0 = torch.cat([feat, uv0], dim=1)
        neck = self.m.neck([feat0, uv1, uv2, uv3, uv4])
        coord = self.m.points_head(neck)[-1]
        normal = self.m.normal_head(neck)[-1]
        mask = self.m.mask_head(neck)[-1]
        scale = self.m.scale_head(cls_token)
        return coord, normal, mask, scale, feat0


def dummy_inputs(bh: int, bw: int):
    from moge.utils.geometry_torch import normalized_view_plane_uv
    image = torch.rand(1, 3, 14 * bh, 14 * bw)
    pos = torch.randn(1, 1 + bh * bw, 1024) * 0.02
    uvs = [
        normalized_view_plane_uv(width=bw * 2 ** l, height=bh * 2 ** l, aspect_ratio=bw / bh).permute(2, 0, 1)[None]
        for l in range(5)
    ]
    return (image, pos, *uvs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/home/user/weights/moge-3-vitl.pt")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model = MoGeModel.from_pretrained(args.weights).eval()
    dense = Dense(model).eval()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    names_in = ["image", "pos_embed", "uv0", "uv1", "uv2", "uv3", "uv4"]
    names_out = ["coord", "normal", "mask", "scale", "feat0"]
    dyn = {
        "image": {2: "H14", 3: "W14"},
        "pos_embed": {1: "T"},
        **{f"uv{l}": {2: f"h{l}", 3: f"w{l}"} for l in range(5)},
        "coord": {2: "H16", 3: "W16"},
        "normal": {2: "H16", 3: "W16"},
        "mask": {2: "H16", 3: "W16"},
        "feat0": {2: "h0", 3: "w0"},
    }
    with torch.inference_mode():
        torch.onnx.export(
            dense,
            dummy_inputs(20, 30),
            args.out,
            input_names=names_in,
            output_names=names_out,
            dynamic_axes=dyn,
            opset_version=17,
            dynamo=False,
            do_constant_folding=True,
        )
    print("exported", args.out)


if __name__ == "__main__":
    main()
