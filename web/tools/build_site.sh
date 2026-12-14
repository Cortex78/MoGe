#!/usr/bin/env bash
# Assemble the static site (page + worker + onnxruntime-web + packed weights + sample).
#   web/tools/build_site.sh <dist from pack_weights.py> <onnxruntime-web dist folder> <out>
# The sample result comes from web/tools/run_node.mjs (written to <out>/sample/office.bin).
set -euo pipefail
DIST=${1:-/home/user/build/dist}
ORT=${2:?onnxruntime-web dist folder (npm i onnxruntime-web@1.31.1)}
OUT=${3:-/home/user/build/site}
HERE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$OUT/ort" "$OUT/model/w" "$OUT/sample"
cp "$HERE/app/index.html" "$HERE/app/worker.js" "$HERE/app/moge3.js" "$OUT/"
# .js rather than .mjs so any static host serves it with a JavaScript MIME type
cp "$ORT/ort.webgpu.bundle.min.mjs" "$OUT/ort/ort.webgpu.bundle.min.js"
cp "$ORT/ort-wasm-simd-threaded.asyncify.wasm" "$OUT/ort/"
cp "$DIST/manifest.json" "$DIST/dense.onnx" "$DIST/refiner.onnx" "$OUT/model/"
cp "$DIST"/w/*.bin "$OUT/model/w/"
cp "$HERE/../example_images/02_Office.jpg" "$OUT/sample/office.jpg"
du -sh "$OUT"; find "$OUT" -type f | wc -l
