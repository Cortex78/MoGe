"""Lay out the model files for a static host that serves text but not raw binaries.

For each architecture directory written by export_arch.py (attach_packed.py adds the hosted 8-bit
packing to ViT-L) this writes <out>/model/<arch>/:
  dense.txt, refiner.txt   ONNX graphs (no weights), base64
  extras.txt               initializers the checkpoint lacks, base64 (only if any)
  w/NN.txt                 hosted packed weights, base64, each <= 30 MiB of text (packed archs only)
  manifest.json            tensor table plus: graphBytes, keys (checkpoint tensor -> shape, checked
                           before loading a user's model.pt) and limits (largest GPU buffer per token)

    python web/tools/site_chunks.py --arch /home/user/build/arch/vitl --arch /home/user/build/arch/vitg \
        --dist /home/user/build/dist --out /home/user/build/site [--assets assets.json]

With --assets (JSON {"w/00.txt": [asset_id, sha256], ...}) each hosted chunk also records the id of an
uploaded copy, which the page then fetches from /_blob/<id>: the claude.ai artifact host caps a
version at 256 MiB but keeps up to 1 GiB of assets beside it.
"""
import argparse
import base64
import hashlib
import json
import shutil
from pathlib import Path

RAW_CHUNK = 30 * 1024 * 1024 // 4 * 3  # 23,592,960 bytes -> exactly 30 MiB of base64, no padding
META = Path(__file__).resolve().parent / "meta"
CHECKPOINT = {"dinov2_vitl14": "moge-3-vitl", "dinov2_vitg14": "moge-3-vitg"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", action="append", required=True, help="export_arch.py output directory")
    ap.add_argument("--dist", help="pack_weights.py output holding the packed blob")
    ap.add_argument("--out", default="/home/user/build/site")
    ap.add_argument("--assets", help="JSON mapping chunk file -> [asset id, sha256] of uploaded copies")
    args = ap.parse_args()
    assets = json.loads(Path(args.assets).read_text()) if args.assets else {}
    shutil.rmtree(Path(args.out) / "model", ignore_errors=True)

    for adir in map(Path, args.arch):
        man = json.loads((adir / "manifest.json").read_text())
        meta = json.loads((META / f"{CHECKPOINT[man['backbone']]}.json").read_text())
        out = Path(args.out) / "model" / adir.name
        out.mkdir(parents=True)
        for key, m in man["models"].items():
            g = (adir / m["graph"]).read_bytes()
            (out / f"{key}.txt").write_bytes(base64.b64encode(g))
            m["graph"], m["graphBytes"] = f"{key}.txt", len(g)
        if "extras" in man:
            (out / "extras.txt").write_bytes(base64.b64encode((adir / man["extras"]["file"]).read_bytes()))
            man["extras"]["file"] = "extras.txt"
        used = {t["src"]["key"] for t in man["tensors"] if "src" in t} | {man["posEmbed"]["key"]}
        man["keys"] = {k: meta["shapes"][k] for k in sorted(used)}
        cfg, shapes = man["config"], meta["shapes"]
        mlp = next(v[0] for k, v in shapes.items()
                   if k.startswith("encoder.backbone.blocks.0.mlp.") and k.endswith("weight") and ("fc1" in k or "w12" in k))
        # biggest maps: the last neck/head level upsamples dim_res_blocks[3] channels to 16x the token grid (+ replicate pad)
        man["limits"] = dict(perToken=int(256 * cfg["neck"]["dim_res_blocks"][3] * 4 * 1.03), headGroup=man["headGroup"], mlp=mlp)
        if "chunks" in man:
            dist = Path(args.dist)
            packed = b"".join((dist / c["file"]).read_bytes() for c in man["chunks"])
            assert len(packed) == man["packedBytes"]
            (out / "w").mkdir()
            chunks = []
            for i in range(0, len(packed), RAW_CHUNK):
                name = f"w/{i // RAW_CHUNK:02d}.txt"
                part = packed[i:i + RAW_CHUNK]
                text = base64.b64encode(part)
                (out / name).write_bytes(text)
                chunk = dict(file=name, bytes=len(part))
                if name in assets:
                    assert hashlib.sha256(text).hexdigest() == assets[name][1], f"{name}: uploaded copy differs"
                    chunk["asset"] = assets[name][0]
                chunks.append(chunk)
            man["chunks"], man["encoding"] = chunks, "base64"
        (out / "manifest.json").write_text(json.dumps(man, separators=(",", ":")))
        size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
        print(adir.name, "->", out, f"{size / 2 ** 20:.1f} MiB", "limits", man["limits"])


if __name__ == "__main__":
    main()
