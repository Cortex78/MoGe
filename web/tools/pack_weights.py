"""Pack MoGe-3 ONNX weights for the browser.

Writes to --out:
  dense.onnx, refiner.onnx   graphs only; float initializers point to external fp32 buffers
                             'dense.data' / 'refiner.data' that the page rebuilds in memory
  w/NN.bin                   packed weights, split into chunks <= 30 MiB
  manifest.json              tensor table: fp32 offset in its model buffer, encoding, packed offset

Encodings (decoded to fp32 by web/app/moge3.js, mirrored by decode() below). Each tensor has
`group` (values per scale) and `tr`: if set, the tensor is quantized with its last two axes
swapped, so MatMul weights stored (..., K, N) are grouped along K, the input axis.
  q8   int8;  [fp16 scale per group][int8 values]
  q4s  int4 symmetric;  [fp16 scale per group][nibbles, low first], value = (nibble - 8) * scale
  q4a  int4 asymmetric; [fp16 scale per group][fp16 min per group][nibbles], value = nibble * scale + min
  f16  IEEE half
  f32  raw

    python web/tools/pack_weights.py --onnx /home/user/build/onnx --out /home/user/build/dist --q4 sym --q4-group 64
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, numpy_helper

CHUNK = 30 * 1024 * 1024
Q8_MIN_NUMEL = 4096
CLIP = np.linspace(0.70, 1.0, 13, dtype=np.float32)  # candidate clip ratios for the int4 scale search


def _groups(flat: np.ndarray, group: int) -> np.ndarray:
    return np.pad(flat, (0, (-flat.size) % group)).reshape(-1, group)


def encode(a: np.ndarray, enc: str, group: int, tr: bool) -> bytes:
    a = a.astype(np.float32)
    if tr:
        a = np.swapaxes(a, -1, -2)
    if enc == "f16":
        return a.astype(np.float16).tobytes()
    if enc == "f32":
        return a.tobytes()
    g = _groups(a.reshape(-1), group)
    if enc == "q8":
        scale = (np.abs(g).max(1) / 127).astype(np.float16)
        s32 = scale.astype(np.float32)
        q = np.where(s32[:, None] > 0, np.round(g / np.where(s32 > 0, s32, 1)[:, None]), 0)
        return scale.tobytes() + np.clip(q, -127, 127).astype(np.int8).tobytes()
    best_err = np.full(g.shape[0], np.inf, np.float32)
    if enc == "q4s":
        amax = np.abs(g).max(1)
        best = np.zeros(g.shape[0], np.float16)
        for r in CLIP:  # pick, per group, the clip ratio with the smallest squared error
            s = (amax * r / 7).astype(np.float16).astype(np.float32)
            sd = np.where(s > 0, s, 1)[:, None]
            err = ((np.clip(np.round(g / sd), -8, 7) * s[:, None] - g) ** 2).sum(1)
            upd = err < best_err
            best_err[upd], best[upd] = err[upd], s[upd].astype(np.float16)
        s = best.astype(np.float32)
        q = (np.clip(np.round(g / np.where(s > 0, s, 1)[:, None]), -8, 7) + 8).astype(np.uint8)
        q[s == 0] = 8
        head = best.tobytes()
    elif enc == "q4a":
        lo, hi = g.min(1), g.max(1)
        best_s = np.zeros(g.shape[0], np.float16)
        best_m = np.zeros(g.shape[0], np.float16)
        for r in CLIP:
            m = (lo * r).astype(np.float16).astype(np.float32)
            s = ((hi * r - m) / 15).astype(np.float16).astype(np.float32)
            sd = np.where(s > 0, s, 1)[:, None]
            err = ((np.clip(np.round((g - m[:, None]) / sd), 0, 15) * s[:, None] + m[:, None] - g) ** 2).sum(1)
            upd = err < best_err
            best_err[upd], best_s[upd], best_m[upd] = err[upd], s[upd].astype(np.float16), m[upd].astype(np.float16)
        s, m = best_s.astype(np.float32), best_m.astype(np.float32)
        q = np.clip(np.round((g - m[:, None]) / np.where(s > 0, s, 1)[:, None]), 0, 15).astype(np.uint8)
        head = best_s.tobytes() + best_m.tobytes()
    else:
        raise ValueError(enc)
    q = q.reshape(-1)
    return head + (q[0::2] | (q[1::2] << 4)).astype(np.uint8).tobytes()


def decode(enc: str, buf: bytes, numel: int, shape=None, group: int = 64, tr: bool = False) -> np.ndarray:
    if enc == "q8t":  # format 1
        enc, tr = "q8", True
    if tr:
        k, n = shape[-2], shape[-1]
        t = decode(enc, buf, numel, group=group).reshape(-1, n, k)
        return np.ascontiguousarray(t.transpose(0, 2, 1)).reshape(-1)
    if enc == "f32":
        return np.frombuffer(buf, np.float32, numel).copy()
    if enc == "f16":
        return np.frombuffer(buf, np.float16, numel).astype(np.float32)
    ng = (numel + group - 1) // group
    scale = np.frombuffer(buf, np.float16, ng).astype(np.float32)
    if enc == "q8":
        q = np.frombuffer(buf, np.int8, ng * group, offset=2 * ng).astype(np.float32).reshape(ng, group)
        return (q * scale[:, None]).reshape(-1)[:numel]
    off = 2 * ng if enc == "q4s" else 4 * ng
    b = np.frombuffer(buf, np.uint8, ng * group // 2, offset=off)
    q = np.empty(ng * group, np.float32)
    q[0::2], q[1::2] = b & 15, b >> 4
    q = q.reshape(ng, group)
    if enc == "q4s":
        return ((q - 8) * scale[:, None]).reshape(-1)[:numel]
    mn = np.frombuffer(buf, np.float16, ng, offset=2 * ng).astype(np.float32)
    return (q * scale[:, None] + mn[:, None]).reshape(-1)[:numel]


def choose(model_key, name, arr, kinds, args):
    """Encoding for one initializer: (enc, group, transposed)."""
    if arr.ndim < 2 or arr.size < Q8_MIN_NUMEL:
        return "f16", 1, False
    tr = name in kinds["matmul"]
    if args.q4 != "none":
        scope = {"matmul": kinds["matmul"] if model_key == "dense" else set(),
                 "dense": kinds["all"] if model_key == "dense" else set(),
                 "all": kinds["all"]}[args.q4_scope]
        if name in scope:
            return ("q4s" if args.q4 == "sym" else "q4a"), args.q4_group, tr
    return "q8", 64, tr


def externalize(model: onnx.ModelProto, location: str, tensors: list, packed: bytearray, model_key: str, args):
    """Move float initializers to an external fp32 buffer; append their packed encoding."""
    kinds = {"matmul": {n.input[1] for n in model.graph.node if n.op_type == "MatMul" and len(n.input) > 1},
             "all": {i.name for i in model.graph.initializer}}
    offset = 0
    for init in model.graph.initializer:
        if init.data_type != TensorProto.FLOAT:
            continue
        arr = numpy_helper.to_array(init).astype(np.float32)
        enc, group, tr = choose(model_key, init.name, arr, kinds, args)
        data = encode(arr, enc, group, tr)
        tensors.append(dict(model=model_key, name=init.name, offset=offset, numel=int(arr.size), enc=enc,
                            group=group, tr=tr, packed=len(packed), bytes=len(data), shape=list(arr.shape)))
        packed += data
        init.ClearField("raw_data")
        init.ClearField("float_data")
        init.data_location = TensorProto.EXTERNAL
        del init.external_data[:]
        for k, v in (("location", location), ("offset", str(offset)), ("length", str(arr.nbytes))):
            e = init.external_data.add()
            e.key, e.value = k, v
        offset += arr.nbytes
        offset += (-offset) % 64  # keep every tensor 64-byte aligned
    return offset


def big_constants_to_initializers(model: onnx.ModelProto, min_bytes: int = 1024):
    """Float Constant nodes above min_bytes become initializers so they get packed too."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="/home/user/build/onnx")
    ap.add_argument("--weights", default="/home/user/weights/moge-3-vitl.pt")
    ap.add_argument("--out", default="/home/user/build/dist")
    ap.add_argument("--q4", choices=["none", "sym", "asym"], default="none",
                    help="int4 for some tensors; measured at 3-6%% depth error, so off by default")
    ap.add_argument("--q4-group", type=int, default=64)
    ap.add_argument("--q4-scope", choices=["matmul", "dense", "all"], default="matmul",
                    help="matmul: DINOv2 linear layers; dense: every large dense-graph tensor; all: refiner too")
    ap.add_argument("--pos", choices=["f32", "f16"], default="f32")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "w").mkdir(parents=True, exist_ok=True)

    tensors, packed, models = [], bytearray(), {}
    for key in ("dense", "refiner"):
        m = onnx.load(str(Path(args.onnx) / f"{key}.onnx"))
        big_constants_to_initializers(m)
        size = externalize(m, f"{key}.data", tensors, packed, key, args)
        onnx.save(m, str(out / f"{key}.onnx"))
        models[key] = dict(graph=f"{key}.onnx", data=f"{key}.data", bytes=size)
        print(key, "fp32 buffer", size / 2 ** 20, "MiB, graph", (out / f"{key}.onnx").stat().st_size / 2 ** 10, "KiB")

    # DINOv2 positional embedding (interpolated per token grid in JS)
    sd = torch.load(args.weights, map_location="cpu", weights_only=True)["model"]
    pos = sd["encoder.backbone.pos_embed"].float().numpy()
    data = encode(pos, args.pos, 1, False)
    tensors.append(dict(model="pos_embed", name="pos_embed", offset=0, numel=int(pos.size), enc=args.pos,
                        group=1, tr=False, packed=len(packed), bytes=len(data), shape=list(pos.shape)))
    packed += data

    chunks = []
    for i in range(0, len(packed), CHUNK):
        name = f"w/{i // CHUNK:02d}.bin"
        (out / name).write_bytes(bytes(packed[i:i + CHUNK]))
        chunks.append(dict(file=name, bytes=min(CHUNK, len(packed) - i)))
    for old in (out / "w").glob("*.bin"):
        if f"w/{old.name}" not in {c["file"] for c in chunks}:
            old.unlink()

    manifest = dict(format="moge3-web-2", models=models, tensors=tensors,
                    chunks=chunks, packedBytes=len(packed))
    (out / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")))
    enc_bytes = {}
    for t in tensors:
        enc_bytes[t["enc"]] = enc_bytes.get(t["enc"], 0) + t["bytes"]
    print("packed", len(packed) / 2 ** 20, "MiB in", len(chunks), "chunks;", {k: round(v / 2 ** 20, 1) for k, v in enc_bytes.items()})


if __name__ == "__main__":
    main()
