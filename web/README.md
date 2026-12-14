# MoGe-3 in the browser

A port of `microsoft/moge-3-vitl` that runs entirely client-side with
[onnxruntime-web](https://onnxruntime.ai) (WebGPU, with a WebAssembly fallback).

## How it is split

| Part | Where it runs | File |
| --- | --- | --- |
| Antialiased resize, DINOv2 positional-embedding interpolation, view-plane UV | JavaScript | `app/moge3.js` |
| DINOv2 ViT-L encoder, ConvStack neck, points / normal / mask heads, scale MLP | ONNX (`dense.onnx`) | `tools/export_dense.py` |
| Voxelization of log-depth, pooling / upsampling / 3x3x3 neighbour tables | JavaScript | `buildTables()` in `app/moge3.js`, spec in `tools/sparse_index.py` |
| Sparse 3D U-Net refiner (3 passes) | ONNX (`refiner.onnx`) | `tools/export_refiner.py` |
| Focal / shift recovery (MINPACK Levenberg-Marquardt), projection, metric scale, mask | JavaScript | `app/moge3.js` |

The official refiner uses FlexGEMM sparse convolutions (Triton / CUDA). Here every
submanifold 3x3x3 convolution is written as `gather(features, neighbour_table) @ W`,
summed over taps; sparse mean pooling and nearest upsampling are gathers over
child / parent tables. The tables are built in JS from the current log-depth map
before each pass, so the ONNX graph has no data-dependent control flow.

Weights are shipped as int8 with one fp16 scale per 64 values (`q8`; MatMul
weights are grouped along K, the input axis), small tensors as fp16: 370 MB instead
of 1.48 GB. The page expands them to fp32 and hands them to onnxruntime as external
data, one graph at a time. `pack_weights.py --q4 sym|asym` can store the ViT-L
linear layers in 4 bits (222-231 MB), but that costs 3-6% in depth and 2 degrees in
normals (the metric scale drifts most), so the page uses 8 bits.

Before downloading, the worker runs a two-element probe model through onnxruntime,
so a browser that blocks WebAssembly or WebGPU fails in seconds, not after 540 MB.

## Hosting

`build_site.sh` writes a static folder; serve it over HTTPS or from localhost.
Weights, graphs and the sample result are base64 text (`site_chunks.py`) because
some hosts, the claude.ai artifact host among them, refuse raw binary files; the
worker decodes the base64 as it streams in. That host also caps one version at
256 MiB, so the 17 weight chunks are uploaded as artifact assets (up to 1 GiB) and
`site_chunks.py --assets` records their ids; the worker then fetches `/_blob/<id>`.

## Accuracy (office example, 1,200 tokens, 672 x 448 output)

| Compared | Depth, mean rel. diff. | Normals | FOV |
| --- | --- | --- | --- |
| fp32 ONNX + gather refiner vs official PyTorch (FlexGEMM semantics) | 0.023% | - | 66.774 vs 66.764 deg |
| int8-g64 weights vs fp32 weights | 0.088% (p99 0.60%) | 0.19 deg | 66.751 vs 66.774 deg |
| JS pipeline (onnxruntime-web WASM) vs Python mirror, same weights | 0.0004% | 0.00004 deg | identical |

Refined log-depth differences between implementations come almost entirely from
voxels whose `round(256 * log z)` lands in the neighbouring bin after ~1e-6
float differences.

## Rebuilding

```bash
# CPU reference (official model code; flex_gemm replaced by tools/fake_flex_gemm)
python web/tools/reference.py --image example_images/02_Office.jpg --tokens 1200 --out /home/user/build/ref_office.npz
# ONNX export and checks
python web/tools/export_dense.py --out /home/user/build/onnx/dense.onnx
python web/tools/check_dense.py
python web/tools/export_refiner.py --out /home/user/build/onnx/refiner.onnx --group 1,1,1,3,9
python web/tools/check_refiner.py /home/user/build/ref_office.npz
# pack weights, mirror the browser pipeline in Python
python web/tools/pack_weights.py --onnx /home/user/build/onnx --out /home/user/build/dist
python web/tools/pipeline_py.py --image example_images/02_Office.jpg --weights packed --out /home/user/build/py_office_packed.npz
# sample result shown before the model loads (runs moge3.js under Node), then the static site
node web/tools/run_node.mjs --ort <onnxruntime-web>/dist/ort.node.min.mjs --dist /home/user/build/dist \
     --rgb office.rgb --width 800 --height 532 --tokens 1200 --out /home/user/build/site/sample/office.txt
web/tools/build_site.sh /home/user/build/dist <onnxruntime-web>/dist /home/user/build/site
```

Serve `site/` from any static host (or `python -m http.server`) on HTTPS or localhost:
WebGPU needs a secure context.

## License

Code in `web/` follows the repository's MIT license. The MoGe model weights are
CC BY-NC-SA 4.0 (non-commercial); the packed weights produced here are a derivative
under the same terms.
