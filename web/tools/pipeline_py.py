"""Python mirror of the browser pipeline (web/app/moge3.js), stage by stage.

Runs dense.onnx + refiner.onnx with onnxruntime (fp32 weights or the packed
browser weights), at the model's native output resolution (16*bh x 16*bw),
then the official MoGe-3 post-processing (recover_focal_shift, projection,
metric scale, mask). Saves every intermediate so the JS port can be checked.

    python web/tools/pipeline_py.py --image example_images/02_Office.jpg --weights packed --out /home/user/build/py_office_packed.npz
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image

try:
    import utils3d_moge as utils3d
except ImportError:
    import utils3d
from moge.utils.geometry_torch import normalized_view_plane_uv, recover_focal_shift
from pack_weights import decode
from sparse_index import build_tables
from export_refiner import to_feed


def load_sessions(kind: str, dist: str, onnx_dir: str):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = os.cpu_count()
    if kind == "fp32":
        sess = {k: ort.InferenceSession(f"{onnx_dir}/{k}.onnx", opts, providers=["CPUExecutionProvider"]) for k in ("dense", "refiner")}
        import onnx
        from onnx import numpy_helper
        # pos_embed straight from the checkpoint-equivalent fp32 value stored in the manifest
        man = json.loads(Path(dist, "manifest.json").read_text())
        pos = [t for t in man["tensors"] if t["model"] == "pos_embed"][0]
        packed = read_packed(dist, man)
        return sess, decode("f32", packed[pos["packed"]:pos["packed"] + pos["bytes"]], pos["numel"]).reshape(pos["shape"])
    man = json.loads(Path(dist, "manifest.json").read_text())
    packed = read_packed(dist, man)
    tmp = Path(tempfile.mkdtemp(prefix="moge3_"))
    sess = {}
    for key, m in man["models"].items():
        buf = np.zeros(m["bytes"] // 4, np.float32)
        for t in man["tensors"]:
            if t["model"] == key:
                buf[t["offset"] // 4:t["offset"] // 4 + t["numel"]] = decode(t["enc"], packed[t["packed"]:t["packed"] + t["bytes"]], t["numel"], t.get("shape"))
        buf.tofile(tmp / m["data"])
        os.symlink(Path(dist, m["graph"]).resolve(), tmp / m["graph"])
        sess[key] = ort.InferenceSession(str(tmp / m["graph"]), opts, providers=["CPUExecutionProvider"])
    pos = [t for t in man["tensors"] if t["model"] == "pos_embed"][0]
    pos_embed = decode("f32", packed[pos["packed"]:pos["packed"] + pos["bytes"]], pos["numel"]).reshape(pos["shape"])
    return sess, pos_embed


def read_packed(dist, man):
    return b"".join(Path(dist, c["file"]).read_bytes() for c in man["chunks"])


def token_grid(img_h: int, img_w: int, num_tokens: int):
    ar = img_w / img_h
    return round((num_tokens / ar) ** 0.5), round((num_tokens * ar) ** 0.5)


def interp_pos_embed(pos_embed: np.ndarray, bh: int, bw: int) -> np.ndarray:
    """DINOv2 interpolate_pos_encoding (non-ONNX path: scale_factor with +0.1 offset)."""
    pos = torch.from_numpy(pos_embed).float()
    n = pos.shape[1] - 1
    M = int(round(n ** 0.5))
    patch = pos[:, 1:].reshape(1, M, M, -1).permute(0, 3, 1, 2)
    patch = F.interpolate(patch, mode="bicubic", antialias=False, scale_factor=((bh + 0.1) / M, (bw + 0.1) / M))
    assert patch.shape[-2:] == (bh, bw)
    patch = patch.permute(0, 2, 3, 1).flatten(1, 2)
    return torch.cat([pos[:, :1], patch], dim=1).numpy()


def run(sess, pos_embed, rgb: np.ndarray, num_tokens: int, steps: int, fov_x=None):
    out = {}
    img_h, img_w = rgb.shape[:2]
    ar = img_w / img_h
    bh, bw = token_grid(img_h, img_w, num_tokens)
    image = torch.tensor(rgb, dtype=torch.float32).permute(2, 0, 1)[None] / 255
    image14 = F.interpolate(image, (bh * 14, bw * 14), mode="bilinear", align_corners=False, antialias=True)
    uvs = [normalized_view_plane_uv(width=bw * 2 ** l, height=bh * 2 ** l, aspect_ratio=ar).permute(2, 0, 1)[None].numpy() for l in range(5)]
    feed = {"image": image14.numpy(), "pos_embed": interp_pos_embed(pos_embed, bh, bw), **{f"uv{l}": u for l, u in enumerate(uvs)}}
    out.update({f"in_{k}": v for k, v in feed.items()})
    coord, normal, mask, scale, feat0 = sess["dense"].run(None, feed)
    out.update(dense_coord=coord, dense_normal=normal, dense_mask=mask, dense_scale=scale, dense_feat0=feat0)

    H, W = coord.shape[2:]
    cur = coord[0].transpose(1, 2, 0).copy()  # (H, W, 3) at (u, v, logz)
    logz_steps = [cur[..., 2].copy()]
    for s in range(steps):
        tables = build_tables(cur[..., 2])
        d = sess["refiner"].run(None, to_feed(cur.reshape(-1, 3), feat0, tables))[0]
        cur[..., 2] = cur[..., 2] + d.reshape(H, W)
        logz_steps.append(cur[..., 2].copy())
    out["logz_steps"] = np.stack(logz_steps)

    # --- official post-processing (MoGeModel v3 .infer), at native resolution ---
    uv = torch.from_numpy(coord[0, :2].transpose(1, 2, 0).copy())
    mask_prob = torch.from_numpy(mask[0, 0]).sigmoid()
    mask_binary = (mask_prob > 0.5)[None]
    metric_scale = torch.from_numpy(scale[:, 0]).exp()
    nrm = F.normalize(torch.from_numpy(normal).permute(0, 2, 3, 1), dim=-1)
    if fov_x is not None:
        focal_fixed = torch.tensor(ar / (1 + ar ** 2) ** 0.5 / np.tan(np.deg2rad(fov_x) / 2), dtype=torch.float32)[None]
    res = {"points": [], "depth": [], "intrinsics": [], "mask": [], "focal": [], "shift": []}
    for lz in logz_steps:
        z = torch.from_numpy(lz).exp()
        affine = torch.cat([uv * z[..., None], z[..., None]], dim=-1)[None]
        if fov_x is None:
            focal, shift = recover_focal_shift(affine, mask_binary)
        else:
            focal = focal_fixed
            _, shift = recover_focal_shift(affine, mask_binary, focal=focal)
        fx, fy = focal / 2 * (1 + ar ** 2) ** 0.5 / ar, focal / 2 * (1 + ar ** 2) ** 0.5
        K = utils3d.pt.intrinsics_from_focal_center(fx, fy, 0.5, 0.5)
        pts = affine.clone()
        pts[..., 2] += shift[..., None, None]
        depth = pts[..., 2].clone()
        pts = utils3d.pt.depth_map_to_point_map(depth, intrinsics=K)
        pts = pts * metric_scale[:, None, None, None]
        depth = depth * metric_scale[:, None, None]
        m = mask_binary & (depth > 0)
        for k, v in (("points", pts), ("depth", depth), ("intrinsics", K), ("mask", m), ("focal", focal), ("shift", shift)):
            res[k].append(v[0].numpy())
    out.update({f"final_{k}": np.stack(v) for k, v in res.items()})
    out["final_normal"] = nrm[0].numpy()
    out["mask_prob"] = mask_prob.numpy()
    out["metric_scale"] = metric_scale.numpy()
    out["image"] = rgb
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--max_size", type=int, default=800)
    ap.add_argument("--tokens", type=int, default=1200)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--weights", choices=["packed", "fp32"], default="packed")
    ap.add_argument("--dist", default="/home/user/build/dist")
    ap.add_argument("--onnx_dir", default="/home/user/build/onnx")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    img = Image.open(args.image).convert("RGB")
    w, h = img.size
    if max(w, h) > args.max_size:
        s = args.max_size / max(w, h)
        img = img.resize((round(w * s), round(h * s)), Image.BICUBIC)
    rgb = np.asarray(img)
    sess, pos_embed = load_sessions(args.weights, args.dist, args.onnx_dir)
    out = run(sess, pos_embed, rgb, args.tokens, args.steps)
    np.savez_compressed(args.out, **out)
    K = out["final_intrinsics"][-1]
    print(args.weights, "fov_x", float(2 * np.degrees(np.arctan(0.5 / K[0, 0]))), "scale", float(out["metric_scale"][0]))


if __name__ == "__main__":
    main()
