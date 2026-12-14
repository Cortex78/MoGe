"""Pack MoGe-3 ONNX weights for the browser.

Writes to --out:
  dense.onnx, refiner.onnx   graphs only; float initializers point to external fp32 buffers
                             'dense.data' / 'refiner.data' that the page rebuilds in memory
  w/NN.bin                   packed weights, split into chunks <= 30 MiB
  manifest.json              tensor table: fp32 offset in its model buffer, encoding, packed offset

Encodings (decoded to fp32 by web/app/moge3.js, mirrored by decode() below):
  q8   int8, one fp16 scale per 64 consecutive values (conv kernels, Gemm weights)
  q8t  like q8 but on the tensor with its last two axes swapped, so MatMul weights
       stored (..., K, N) are grouped along K (the input axis), as in PyTorch's layout
  f16  IEEE half
  f32  raw (DINOv2 positional embedding)

    python web/tools/pack_weights.py --onnx /home/user/build/onnx --out /home/user/build/dist
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, numpy_helper

GROUP = 64
CHUNK = 30 * 1024 * 1024
Q8_MIN_NUMEL = 4096


def encode_q8(a: np.ndarray) -> bytes:
    flat = a.astype(np.float32).reshape(-1)
    n = flat.size
    pad = (-n) % GROUP
    g = np.pad(flat, (0, pad)).reshape(-1, GROUP)
    scale = (np.abs(g).max(1) / 127).astype(np.float16)
    s32 = scale.astype(np.float32)
    q = np.where(s32[:, None] > 0, np.round(g / np.where(s32 > 0, s32, 1)[:, None]), 0)
    q = np.clip(q, -127, 127).astype(np.int8)
    # layout: all scales (fp16) then all int8 values; groups padded to GROUP
    return scale.tobytes() + q.tobytes()


def decode(enc: str, buf: bytes, numel: int, shape=None) -> np.ndarray:
    if enc == "q8t":
        k, n = shape[-2], shape[-1]
        t = decode("q8", buf, numel).reshape(-1, n, k)
        return np.ascontiguousarray(t.transpose(0, 2, 1)).reshape(-1)
    if enc == "f32":
        return np.frombuffer(buf, np.float32, numel).copy()
    if enc == "f16":
        return np.frombuffer(buf, np.float16, numel).astype(np.float32)
    ng = (numel + GROUP - 1) // GROUP
    scale = np.frombuffer(buf, np.float16, ng).astype(np.float32)
    q = np.frombuffer(buf, np.int8, ng * GROUP, offset=2 * ng).astype(np.float32).reshape(ng, GROUP)
    return (q * scale[:, None]).reshape(-1)[:numel]


def externalize(model: onnx.ModelProto, location: str, tensors: list, packed: bytearray, model_key: str):
    """Move float initializers to an external fp32 buffer; append their packed encoding."""
    matmul_b = {n.input[1] for n in model.graph.node if n.op_type == "MatMul" and len(n.input) > 1}
    offset = 0
    for init in model.graph.initializer:
        if init.data_type != TensorProto.FLOAT:
            continue
        arr = numpy_helper.to_array(init).astype(np.float32)
        enc = "q8" if (arr.ndim >= 2 and arr.size >= Q8_MIN_NUMEL) else "f16"
        if enc == "q8" and init.name in matmul_b:
            enc = "q8t"
            data = encode_q8(np.swapaxes(arr, -1, -2))
        else:
            data = encode_q8(arr) if enc == "q8" else arr.astype(np.float16).tobytes()
        tensors.append(dict(model=model_key, name=init.name, offset=offset, numel=int(arr.size),
                            enc=enc, packed=len(packed), bytes=len(data), shape=list(arr.shape)))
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
    args = ap.parse_args()
    out = Path(args.out)
    (out / "w").mkdir(parents=True, exist_ok=True)

    tensors, packed, models = [], bytearray(), {}
    for key in ("dense", "refiner"):
        m = onnx.load(str(Path(args.onnx) / f"{key}.onnx"))
        big_constants_to_initializers(m)
        size = externalize(m, f"{key}.data", tensors, packed, key)
        onnx.save(m, str(out / f"{key}.onnx"))
        models[key] = dict(graph=f"{key}.onnx", data=f"{key}.data", bytes=size)
        print(key, "fp32 buffer", size / 2 ** 20, "MiB, graph", (out / f"{key}.onnx").stat().st_size / 2 ** 10, "KiB")

    # DINOv2 positional embedding (interpolated per token grid in JS)
    sd = torch.load(args.weights, map_location="cpu", weights_only=True)["model"]
    pos = sd["encoder.backbone.pos_embed"].float().numpy()
    tensors.append(dict(model="pos_embed", name="pos_embed", offset=0, numel=int(pos.size), enc="f32",
                        packed=len(packed), bytes=pos.nbytes, shape=list(pos.shape)))
    packed += pos.astype(np.float32).tobytes()

    chunks = []
    for i in range(0, len(packed), CHUNK):
        name = f"w/{i // CHUNK:02d}.bin"
        (out / name).write_bytes(bytes(packed[i:i + CHUNK]))
        chunks.append(dict(file=name, bytes=min(CHUNK, len(packed) - i)))
    for old in (out / "w").glob("*.bin"):
        if f"w/{old.name}" not in {c["file"] for c in chunks}:
            old.unlink()

    manifest = dict(format="moge3-web-1", group=GROUP, models=models, tensors=tensors,
                    chunks=chunks, packedBytes=len(packed))
    (out / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")))
    enc_bytes = {}
    for t in tensors:
        enc_bytes[t["enc"]] = enc_bytes.get(t["enc"], 0) + t["bytes"]
    print("packed", len(packed) / 2 ** 20, "MiB in", len(chunks), "chunks;", {k: round(v / 2 ** 20, 1) for k, v in enc_bytes.items()})


if __name__ == "__main__":
    main()
