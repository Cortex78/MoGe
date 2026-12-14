"""Point an architecture manifest (export_arch.py) at an existing packed-weight blob (pack_weights.py).

Each graph initializer is rebuilt from the checkpoint through its src view, encoded with the same
policy as pack_weights.py, and looked up by content in the packed blob, so hosted weight chunks that
are already uploaded keep serving a re-exported graph. Fails if any tensor has no identical copy.

    python web/tools/attach_packed.py --arch /home/user/build/arch/vitl --dist /home/user/build/dist \
        --weights /home/user/weights/moge-3-vitl.pt
"""
import argparse
import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import onnx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pack_weights import choose, encode


def view(sd, src):
    flat = sd[src["key"]].contiguous().numpy().reshape(-1)
    return np.lib.stride_tricks.as_strided(flat[src["off"]:], src["shape"], [4 * s for s in src["strides"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--dist", required=True)
    ap.add_argument("--weights", required=True)
    args = ap.parse_args()
    arch, dist = Path(args.arch), Path(args.dist)
    man = json.loads((arch / "manifest.json").read_text())
    old = json.loads((dist / "manifest.json").read_text())
    packed = b"".join((dist / c["file"]).read_bytes() for c in old["chunks"])
    by_hash = {}
    for t in old["tensors"]:
        by_hash.setdefault(hashlib.sha256(packed[t["packed"]:t["packed"] + t["bytes"]]).hexdigest(), t)
    sd = torch.load(args.weights, map_location="cpu", weights_only=True, mmap=True)["model"]
    opts = types.SimpleNamespace(q4="none", q4_scope="matmul", q4_group=64)

    for key, m in man["models"].items():
        g = onnx.load(str(arch / m["graph"]), load_external_data=False)
        kinds = {"matmul": {n.input[1] for n in g.graph.node if n.op_type == "MatMul" and len(n.input) > 1},
                 "all": {i.name for i in g.graph.initializer}}
        for t in man["tensors"]:
            if t["model"] != key:
                continue
            arr = np.ascontiguousarray(view(sd, t["src"])).astype(np.float32)
            enc, group, tr = choose(key, t["name"], arr, kinds, opts)
            o = by_hash.get(hashlib.sha256(encode(arr, enc, group, tr)).hexdigest())
            if o is None or o["numel"] != t["numel"]:
                raise SystemExit(f"{t['name']} ({t['src']['key']}): no identical packed tensor")
            t.update(enc=o["enc"], group=o["group"], tr=o["tr"], packed=o["packed"], bytes=o["bytes"])
    pe = next(t for t in old["tensors"] if t["model"] == "pos_embed")
    assert np.array_equal(sd["encoder.backbone.pos_embed"].numpy().reshape(-1)[:8],
                          np.frombuffer(packed, np.float32, 8, pe["packed"])), "pos_embed differs"
    man["posEmbed"].update(enc=pe["enc"], group=pe["group"], tr=pe["tr"], packed=pe["packed"], bytes=pe["bytes"], numel=pe["numel"])
    man["chunks"], man["packedBytes"] = old["chunks"], old["packedBytes"]
    (arch / "manifest.json").write_text(json.dumps(man, separators=(",", ":")))
    print("matched", len(man["tensors"]), "tensors to", dist)


if __name__ == "__main__":
    main()
