"""Re-chunk the packed weights for a static host that serves text but not raw binaries.

Reads the output of pack_weights.py and writes to <out>/model:
  dense.txt, refiner.txt   ONNX graphs, base64
  w/NN.txt                 packed weights, base64, each <= 30 MiB of text
  manifest.json            same tensor table; chunks/graphs now name the .txt files and their decoded sizes

    python web/tools/site_chunks.py --dist /home/user/build/dist --out /home/user/build/site

With --assets (JSON {"w/00.txt": [asset_id, sha256], ...}) each chunk also records the id of an
uploaded copy, which the page then fetches from /_blob/<id> instead of model/w/: the claude.ai
artifact host caps a version at 256 MiB but keeps up to 1 GiB of assets beside it.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path

RAW_CHUNK = 30 * 1024 * 1024 // 4 * 3  # 23,592,960 bytes -> exactly 30 MiB of base64, no padding


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dist", default="/home/user/build/dist")
    ap.add_argument("--out", default="/home/user/build/site")
    ap.add_argument("--assets", help="JSON mapping chunk file -> [asset id, sha256] of uploaded copies")
    args = ap.parse_args()
    assets = json.loads(Path(args.assets).read_text()) if args.assets else {}
    dist, out = Path(args.dist), Path(args.out) / "model"
    (out / "w").mkdir(parents=True, exist_ok=True)
    for old in list((out / "w").glob("*")) + list(out.glob("*.onnx")):
        old.unlink()
    man = json.loads((dist / "manifest.json").read_text())
    packed = b"".join((dist / c["file"]).read_bytes() for c in man["chunks"])
    assert len(packed) == man["packedBytes"]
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
    for key, m in man["models"].items():
        g = (dist / m["graph"]).read_bytes()
        (out / f"{key}.txt").write_bytes(base64.b64encode(g))
        m["graph"], m["graphBytes"] = f"{key}.txt", len(g)
    man["chunks"], man["encoding"] = chunks, "base64"
    (out / "manifest.json").write_text(json.dumps(man, separators=(",", ":")))
    print(len(chunks), "chunks;", sum((out / c["file"]).stat().st_size for c in chunks) / 2 ** 20, "MiB of text")


if __name__ == "__main__":
    main()
