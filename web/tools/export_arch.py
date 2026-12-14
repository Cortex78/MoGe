"""Export MoGe-3 graphs for one architecture, without its weights.

The browser builds the weights from the user's own copy of the official checkpoint
(microsoft/moge-3-vitl or microsoft/moge-3-vitg, model.pt), read in web/app/ckpt.js. This script
only needs the checkpoint's metadata (config + tensor shapes, web/tools/meta/*.json, written by
ckpt_meta.mjs from a few hundred KB of the file):

1. build the model from the config and give every tensor distinct placeholder values,
2. export the dense graph (DINOv2 + neck + heads) and the refiner graph,
3. for every graph initializer find where it comes from: a checkpoint key plus a strided view
   (offset, shape, strides) into that tensor in row-major order,
4. write graph-only ONNX files whose initializers live in external files of at most 1 GiB.

Attention is computed --head-group heads at a time, so no buffer holds (heads, T, T) scores:
at 3600 tokens one head's scores are 52 MB instead of 0.8-1.2 GB for all heads.

Writes to --out:
  dense.onnx, refiner.onnx   graphs; external data in dense.<i>.data / refiner.<i>.data (not written)
  manifest.json              format moge3-ckpt-1: models, tensors (with src views), posEmbed, extras
  extras.bin                 initializers the checkpoint does not hold (raw fp32), if any

    python web/tools/export_arch.py --meta web/tools/meta/moge-3-vitg.json --out /home/user/build/arch/vitg
"""
import argparse
import json
import math
import os
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "fake_flex_gemm"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))
os.environ.setdefault("XFORMERS_DISABLED", "1")

import numpy as np
import onnx
import torch
from onnx import TensorProto, numpy_helper

from moge.model.v3 import MoGeModel
from moge.utils.geometry_torch import normalized_view_plane_uv
from export_dense import Dense
from export_refiner import INPUTS, LEVELS, Refiner, to_feed

FILE_LIMIT = 1 << 30


def chunked_attention(group):
    def forward(self, x, attn_bias=None):
        B, N, C = x.shape
        H = self.num_heads
        qkv = self.qkv(x).reshape(B, N, 3, H, C // H).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        outs = []
        for h in range(0, H, group):
            a = torch.softmax(q[:, h:h + group] @ k[:, h:h + group].transpose(-1, -2), dim=-1)
            outs.append(a @ v[:, h:h + group])
        x = torch.cat(outs, 1).permute(0, 2, 1, 3).reshape(B, N, C)
        return self.proj(x)
    return forward


def placeholder_values(model, seed=0):
    """Distinct values everywhere (no two tensors or taps alike), small enough to stay finite."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for t in model.state_dict().values():
            if t.is_floating_point():
                t.add_(torch.randn(t.shape, generator=g) * (t.abs().mean() * 1e-2 + 1e-3))


def export_dense(model, path, dim):
    dense = Dense(model).eval()
    bh, bw = 20, 30
    uvs = [normalized_view_plane_uv(width=bw << l, height=bh << l, aspect_ratio=bw / bh).permute(2, 0, 1)[None] for l in range(5)]
    args = (torch.rand(1, 3, 14 * bh, 14 * bw), torch.randn(1, 1 + bh * bw, dim) * 0.02, *uvs)
    dyn = {"image": {2: "H14", 3: "W14"}, "pos_embed": {1: "T"},
           **{f"uv{l}": {2: f"h{l}", 3: f"w{l}"} for l in range(5)},
           "coord": {2: "H16", 3: "W16"}, "normal": {2: "H16", 3: "W16"}, "mask": {2: "H16", 3: "W16"},
           "feat0": {2: "h0", 3: "w0"}}
    with torch.inference_mode():
        torch.onnx.export(dense, args, str(path), input_names=["image", "pos_embed", "uv0", "uv1", "uv2", "uv3", "uv4"],
                          output_names=["coord", "normal", "mask", "scale", "feat0"], dynamic_axes=dyn,
                          opset_version=17, dynamo=False, do_constant_folding=True)
        eager = [o.numpy() for o in dense(*args)]
    feed = dict(zip(["image", "pos_embed", "uv0", "uv1", "uv2", "uv3", "uv4"], [a.numpy() for a in args]))
    return feed, eager


def export_refiner(model, path, channels, group):
    from sparse_index import build_tables
    ref = Refiner(model, group).eval()
    h, w = 4, 6
    H, W = 16 * h, 16 * w
    yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
    logz = (1.0 + 0.3 * np.sin(3 * xx) + 0.2 * yy).astype(np.float32)
    coord = np.stack([xx, yy, logz], -1).astype(np.float32)
    feed = to_feed(coord.reshape(-1, 3), np.random.randn(1, channels, h, w), build_tables(logz))
    args = tuple(torch.from_numpy(feed[k]) for k in INPUTS)
    dyn = {"feats": {0: "M0"}, "feat0": {2: "h", 3: "w"}, "encidx": {0: "M4"}, "dlogz": {0: "M0"}}
    for l in range(LEVELS):
        dyn[f"nbr{l}"] = {1: f"M{l}"}
    for l in range(LEVELS - 1):
        dyn[f"pool{l}"] = {1: f"M{l + 1}"}
        dyn[f"poolw{l}"] = {0: f"M{l + 1}"}
        dyn[f"up{l}"] = {0: f"M{l}"}
    with torch.inference_mode():
        torch.onnx.export(ref, args, str(path), input_names=INPUTS, output_names=["dlogz"], dynamic_axes=dyn,
                          opset_version=17, dynamo=False, do_constant_folding=True)
        eager = [ref(*args).numpy()]
    return feed, eager


def candidates(sd):
    """Views of checkpoint tensors a graph initializer can be: identity/reshape, 2-D transpose, conv taps."""
    out = {}

    def add(key, off, shape, strides, view):
        out.setdefault(int(np.prod(shape)), []).append(
            dict(key=key, off=int(off), shape=list(shape), strides=list(strides),
                 sum=float(view.sum(dtype=np.float64)), view=view))

    for key, t in sd.items():
        a = t.numpy()
        flat = a.reshape(-1)
        add(key, 0, a.shape, [int(s) for s in np.array(a.strides) // 4], a)
        if a.ndim == 2:
            add(key, 0, (a.shape[1], a.shape[0]), (1, a.shape[1]), a.T)
        if a.ndim == 5 and a.shape[1:4] == (3, 3, 3):  # refiner conv (Co, 3, 3, 3, Ci) -> taps (27, Ci, Co)
            co, ci = a.shape[0], a.shape[4]
            taps = a.reshape(co, 27, ci).transpose(1, 2, 0)
            for g in (1, 3, 9, 27):
                for v0 in range(0, 27, g):
                    if g == 1:
                        add(key, v0 * ci, (ci, co), (1, 27 * ci), taps[v0])
                    else:
                        add(key, v0 * ci, (g, ci, co), (ci, 1, 27 * ci), taps[v0:v0 + g])
    return out


def find_source(name, arr, sd, cands, prefix):
    if name.startswith(prefix[0]):
        key = prefix[1] + name[len(prefix[0]):]
        if key in sd and sd[key].numel() == arr.size and np.array_equal(sd[key].numpy().reshape(arr.shape), arr):
            shape = list(arr.shape)
            strides = [int(np.prod(shape[i + 1:])) for i in range(len(shape))]
            return dict(key=key, off=0, shape=shape, strides=strides)
    s = float(arr.sum(dtype=np.float64))
    tol = 1e-9 * float(np.abs(arr).sum(dtype=np.float64)) + 1e-12
    for c in cands.get(arr.size, []):
        if abs(c["sum"] - s) <= tol and tuple(c["shape"]) == arr.shape and np.array_equal(c["view"], arr):
            return {k: c[k] for k in ("key", "off", "shape", "strides")}
    for c in cands.get(arr.size, []):  # same values, different shape: a reshape of a row-major view
        if abs(c["sum"] - s) <= tol and c["view"].flags.c_contiguous and np.array_equal(c["view"].reshape(arr.shape), arr):
            shape = list(arr.shape)
            return dict(key=c["key"], off=c["off"], shape=shape, strides=[int(np.prod(shape[i + 1:])) for i in range(len(shape))])
    return None


def big_constants_to_initializers(model, min_bytes=1024):
    keep = []
    for node in model.graph.node:
        if node.op_type == "Constant" and len(node.attribute) == 1 and node.attribute[0].name == "value":
            t = node.attribute[0].t
            if t.data_type == TensorProto.FLOAT and len(t.raw_data) >= min_bytes:
                t.name = node.output[0]
                model.graph.initializer.append(t)
                continue
        keep.append(node)
    del model.graph.node[:]
    model.graph.node.extend(keep)


def initializer_array(init, base):
    """An initializer's values; external data is memory-mapped instead of loaded."""
    if init.data_location != TensorProto.EXTERNAL:
        return numpy_helper.to_array(init)
    ext = {e.key: e.value for e in init.external_data}
    shape = tuple(init.dims)
    return np.memmap(base / ext["location"], np.float32, "r", int(ext.get("offset", 0)), shape)


def externalize(path, key, sd, cands, prefix, tensors, extras, out_dir):
    m = onnx.load(str(path), load_external_data=False)
    big_constants_to_initializers(m)
    files, cur, off = [], 0, 0
    for init in m.graph.initializer:
        if init.data_type != TensorProto.FLOAT:
            continue
        arr = np.asarray(initializer_array(init, path.parent))
        nbytes = arr.size * 4
        if off and off + nbytes > FILE_LIMIT:
            files.append(off)
            cur, off = cur + 1, 0
        entry = dict(model=key, name=init.name, file=cur, offset=off, numel=int(arr.size), shape=list(arr.shape))
        src = find_source(init.name, arr, sd, cands, prefix)
        if src is None:
            entry["extra"] = len(extras)
            extras += arr.astype(np.float32).tobytes()
        else:
            entry["src"] = src
        tensors.append(entry)
        init.ClearField("raw_data")
        init.ClearField("float_data")
        init.data_location = TensorProto.EXTERNAL
        del init.external_data[:]
        for k, v in (("location", f"{key}.{cur}.data"), ("offset", str(off)), ("length", str(nbytes))):
            e = init.external_data.add()
            e.key, e.value = k, v
        off += nbytes
        off += (-off) % 64
    files.append(off)
    onnx.save(m, str(out_dir / f"{key}.onnx"))
    return [dict(name=f"{key}.{i}.data", bytes=b) for i, b in enumerate(files)]


def check(onnx_path, feed, eager, label):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    got = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"]).run(None, feed)
    for g, e in zip(got, eager):
        err = float(np.abs(g - e).max() / (np.abs(e).max() + 1e-12))
        print(f"  {label}: output {g.shape} max rel diff vs eager {err:.2e}")
        assert np.isfinite(g).all() and err < 1e-3, "graph does not match eager"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True, help="{config, shapes} from ckpt_meta.mjs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--head-group", type=int, default=1)
    ap.add_argument("--refiner-group", default="1,1,1,3,9")
    ap.add_argument("--work", default=None, help="scratch dir for full exports (default: <out>/_work)")
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count())

    meta = json.loads(Path(args.meta).read_text())
    cfg, shapes = meta["config"], meta["shapes"]
    out = Path(args.out)
    work = Path(args.work) if args.work else out / "_work"
    work.mkdir(parents=True, exist_ok=True)

    model = MoGeModel(**cfg).eval()
    sd = model.state_dict()
    missing = set(shapes) - set(sd)
    extra = set(sd) - set(shapes)
    bad = [k for k in shapes if k in sd and list(sd[k].shape) != shapes[k]]
    assert not missing and not bad, f"architecture differs from the checkpoint: missing {sorted(missing)[:5]} shape {bad[:5]}"
    if extra:
        print("model tensors not in the checkpoint (kept as extras):", sorted(extra))
    placeholder_values(model)
    sd = {k: v.contiguous() for k, v in model.state_dict().items() if v.is_floating_point()}

    for blk in model.encoder.backbone.blocks:
        blk.attn.forward = types.MethodType(chunked_attention(args.head_group), blk.attn)
    dim = sd["encoder.backbone.cls_token"].shape[-1]

    print("exporting dense graph")
    feed, eager = export_dense(model, work / "dense.onnx", dim)
    check(work / "dense.onnx", feed, eager, "dense")
    print("exporting refiner graph")
    group = [int(g) for g in args.refiner_group.split(",")]
    rfeed, reager = export_refiner(model, work / "refiner.onnx", cfg["refiner"]["encoder_channels"], group)
    check(work / "refiner.onnx", rfeed, reager, "refiner")

    print("mapping initializers to checkpoint tensors")
    cands = candidates(sd)
    tensors, extras, models = [], bytearray(), {}
    out.mkdir(parents=True, exist_ok=True)
    for key, prefix in (("dense", ("m.", "")), ("refiner", ("r.", "refiner."))):
        files = externalize(work / f"{key}.onnx", key, sd, cands, prefix, tensors, extras, out)
        models[key] = dict(graph=f"{key}.onnx", files=files)
        n = [t for t in tensors if t["model"] == key]
        print(f"  {key}: {len(n)} tensors, {sum(t['numel'] for t in n) * 4 / 2 ** 20:.1f} MiB in {len(files)} files,"
              f" {sum('extra' in t for t in n)} not in the checkpoint;"
              f" graph {(out / f'{key}.onnx').stat().st_size / 2 ** 10:.0f} KiB")
    manifest = dict(format="moge3-ckpt-1", backbone=cfg["encoder"]["backbone"], config=cfg,
                    models=models, tensors=tensors,
                    posEmbed=dict(key="encoder.backbone.pos_embed", shape=shapes["encoder.backbone.pos_embed"]),
                    headGroup=args.head_group, refinerGroup=group)
    if extras:
        (out / "extras.bin").write_bytes(bytes(extras))
        manifest["extras"] = dict(file="extras.bin", bytes=len(extras))
        print("  extras:", len(extras) / 2 ** 10, "KiB")
    (out / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")))
    print("wrote", out)


if __name__ == "__main__":
    main()
