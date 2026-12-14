"""Export MoGe-3's Sparse3DUNet refiner as a gather-based ONNX graph.

Sparse ops become dense ONNX ops driven by index tables built outside the graph
(web/tools/sparse_index.py in Python, web/moge3/sparse.js in the browser):
  submanifold conv: out = b + sum_v gather(x_pad, nbr[v]) @ W_v   (x_pad has a zero row at index M)
  mean pool:        out = sum_k gather(x_pad, pool[k]) * poolw
  nearest upsample: out = gather(x, up)
Inputs: feats (M0, 3), feat0 (1, 1026, h, w), nbr0..4, pool0..3, poolw0..3, up0..3, encidx.
Output: dlogz (M0, 1), the log-depth correction for every pixel.

    python web/tools/export_refiner.py --out /home/user/build/onnx/refiner.onnx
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
import torch.nn as nn
import torch.nn.functional as F

from moge.model.v3 import MoGeModel

LEVELS = 5


def pad_row(x):
    return torch.cat([x, torch.zeros_like(x[:1])], dim=0)


class Refiner(nn.Module):
    def __init__(self, model: MoGeModel, group: dict):
        super().__init__()
        self.r = model.refiner
        # how many conv taps share one Gather+MatMul at each level (memory vs. dispatch count)
        self.group = group

    def conv(self, conv, x, nbr, level):
        w = conv.weight.flatten(1, 3).permute(1, 2, 0)  # (27, Ci, Co)
        xp = pad_row(x)
        g = self.group[level]
        out = None
        for v0 in range(0, 27, g):
            if g == 1:
                y = xp[nbr[v0]] @ w[v0]
            else:
                idx = nbr[v0:v0 + g].reshape(-1)
                y = torch.matmul(xp[idx].reshape(g, -1, x.shape[1]), w[v0:v0 + g]).sum(0)
            out = y if out is None else out + y
        return out + conv.bias

    def block(self, blk, x, nbr, level):
        h = F.silu(blk.norm1(x))
        h = F.silu(self.conv(blk.conv1, h, nbr, level))
        h = self.conv(blk.conv2, h, nbr, level)
        return h + x

    def forward(self, feats, feat0, nbr0, nbr1, nbr2, nbr3, nbr4,
                pool0, pool1, pool2, pool3, poolw0, poolw1, poolw2, poolw3,
                up0, up1, up2, up3, encidx):
        r = self.r
        nbr = [nbr0, nbr1, nbr2, nbr3, nbr4]
        pool = [pool0, pool1, pool2, pool3]
        poolw = [poolw0, poolw1, poolw2, poolw3]
        up = [up0, up1, up2, up3]

        x = r.input_proj(feats)
        skips = []
        for l, stage in enumerate(r.down_stages):
            for blk in stage:
                x = self.block(blk, x, nbr[l], l)
            if l < LEVELS - 1:
                skips.append(x)
                xp = pad_row(x)
                p = pool[l]
                s = xp[p[0]]
                for k in range(1, 8):
                    s = s + xp[p[k]]
                x = r.downsample_blocks[l].linear(s * poolw[l])

        enc = feat0[0].reshape(feat0.shape[1], -1).t()[encidx]
        x = r.fuse_proj(torch.cat([x, r.encoder_fuse(enc)], dim=-1))
        for blk in r.bottleneck_stage:
            x = self.block(blk, x, nbr[LEVELS - 1], LEVELS - 1)

        for i, (ub, stage) in enumerate(zip(r.upsample_blocks, r.up_stages)):
            l = LEVELS - 2 - i
            x = ub.linear(x)[up[l]] + skips[l]
            for blk in stage:
                x = self.block(blk, x, nbr[l], l)
        return r.out_proj(x)


def to_feed(feats, feat0, tables):
    feed = {"feats": feats.astype(np.float32), "feat0": feat0.astype(np.float32)}
    for l in range(LEVELS):
        feed[f"nbr{l}"] = tables[f"nbr{l}"]
    for l in range(LEVELS - 1):
        feed[f"pool{l}"] = tables[f"pool{l}"]
        feed[f"poolw{l}"] = tables[f"poolw{l}"]
        feed[f"up{l}"] = tables[f"up{l}"]
    feed["encidx"] = tables["encidx"]
    return feed


INPUTS = (["feats", "feat0"] + [f"nbr{l}" for l in range(LEVELS)] + [f"pool{l}" for l in range(4)]
          + [f"poolw{l}" for l in range(4)] + [f"up{l}" for l in range(4)] + ["encidx"])


def main():
    from sparse_index import build_tables

    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/home/user/weights/moge-3-vitl.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--group", default="1,1,1,3,9", help="taps per Gather+MatMul at each level")
    args = ap.parse_args()

    model = MoGeModel.from_pretrained(args.weights).eval()
    group = [int(g) for g in args.group.split(",")]
    assert all(27 % g == 0 for g in group)
    ref = Refiner(model, group).eval()

    # small random example to trace with
    h, w = 4, 6
    H, W = 16 * h, 16 * w
    yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
    logz = (1.0 + 0.3 * np.sin(3 * xx) + 0.2 * yy).astype(np.float32)
    coord = np.stack([xx, yy, logz], -1).astype(np.float32)
    tables = build_tables(logz)
    feed = to_feed(coord.reshape(-1, 3), np.random.randn(1, 1026, h, w), tables)
    args_t = tuple(torch.from_numpy(feed[k]) for k in INPUTS)

    dyn = {"feats": {0: "M0"}, "feat0": {2: "h", 3: "w"}, "encidx": {0: "M4"}}
    for l in range(LEVELS):
        dyn[f"nbr{l}"] = {1: f"M{l}"}
    for l in range(LEVELS - 1):
        dyn[f"pool{l}"] = {1: f"M{l + 1}"}
        dyn[f"poolw{l}"] = {0: f"M{l + 1}"}
        dyn[f"up{l}"] = {0: f"M{l}"}
    dyn["dlogz"] = {0: "M0"}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(ref, args_t, args.out, input_names=INPUTS, output_names=["dlogz"],
                          dynamic_axes=dyn, opset_version=17, dynamo=False, do_constant_folding=True)
        # sanity: traced graph equals eager on the trace example
        eager = ref(*args_t).numpy()
    import onnxruntime as ort
    got = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"]).run(None, feed)[0]
    print("exported", args.out, "trace-example max abs diff", float(np.abs(got - eager).max()))


if __name__ == "__main__":
    main()
