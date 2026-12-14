"""CPU reference for MoGe-3: official model code, FlexGEMM swapped for pure PyTorch.

Saves the official `infer()` outputs plus the intermediate tensors the browser
pipeline reproduces (raw coords per refinement step at native resolution).

    python web/tools/reference.py --image example_images/02_Office.jpg --tokens 1200 --out /home/user/build/ref_office.npz
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "fake_flex_gemm"))
sys.path.insert(0, str(HERE.parent.parent))
os.environ.setdefault("XFORMERS_DISABLED", "1")

import numpy as np
import torch
from PIL import Image

from moge.model.v3 import MoGeModel


def load_model(path: str) -> MoGeModel:
    model = MoGeModel.from_pretrained(path).eval()
    return model


def load_image(path: str, max_size: int) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if max(w, h) > max_size:
        s = max_size / max(w, h)
        img = img.resize((round(w * s), round(h * s)), Image.BICUBIC)
    return np.asarray(img)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/home/user/weights/moge-3-vitl.pt")
    ap.add_argument("--image", required=True)
    ap.add_argument("--max_size", type=int, default=800)
    ap.add_argument("--tokens", type=int, default=1200)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(os.cpu_count())
    model = load_model(args.weights)
    rgb = load_image(args.image, args.max_size)
    image = torch.tensor(rgb, dtype=torch.float32).permute(2, 0, 1) / 255

    # Capture forward() internals: raw coords per step at native resolution.
    captured = {}
    orig_refine = model._refine_logz

    def refine_hook(point_coord, encoder_feature):
        captured.setdefault("coord_in", []).append(point_coord.clone())
        captured["enc_feat"] = encoder_feature.clone()
        out = orig_refine(point_coord, encoder_feature)
        captured.setdefault("logz_out", []).append(out.clone())
        return out

    model._refine_logz = refine_hook

    out = model.infer(image, num_tokens=args.tokens, refine_steps=args.steps, return_per_step=True)
    save = {"image": rgb}
    for k, v in out.items():
        if isinstance(v, list):
            save[k] = torch.stack(v).numpy()
        else:
            save[k] = v.numpy()
    for i, c in enumerate(captured.get("coord_in", [])):
        save[f"coord_in_{i}"] = c[0].numpy()
    for i, c in enumerate(captured.get("logz_out", [])):
        save[f"logz_out_{i}"] = c[0].numpy()
    if "enc_feat" in captured:
        save["enc_feat"] = captured["enc_feat"][0].numpy()
    np.savez_compressed(args.out, **save)
    for k, v in save.items():
        print(k, v.shape, v.dtype)


if __name__ == "__main__":
    main()
