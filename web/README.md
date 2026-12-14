# MoGe-3 in the browser

A port of MoGe-3 that runs entirely client-side with
[onnxruntime-web](https://onnxruntime.ai) (WebGPU, with a WebAssembly fallback).

Two ways to get weights:

- **Hosted ViT-L, 8-bit** (`microsoft/moge-3-vitl`, 370 MB download, served with the page).
- **Official `model.pt`, full precision**: the person downloads Microsoft's checkpoint
  (`microsoft/moge-3-vitg`, 5.0 GB, or `microsoft/moge-3-vitl`, 1.5 GB) and picks the file.
  `app/ckpt.js` reads it in place on their device (zip64 + a pickle reader that calls
  nothing from the file) and copies each tensor straight into onnxruntime's external
  data. ViT-G is never hosted or uploaded anywhere; only its graph (3.7 MB, no weights)
  ships with the page. ViT-G needs WebGPU: about 5 GB of GPU memory, plus about 5 GB of
  RAM while loading. After a successful load the page can keep a copy of the file in
  the browser's origin private file system (on by default, "Keep a copy in this
  browser"), so later visits load it without picking it again; the copy never leaves
  the device and can be removed from the Model window.

The page cannot fetch `model.pt` from Hugging Face itself when it runs as a claude.ai
artifact: that host's content security policy only lets the page reach its own server.
Nor can the artifact host it: an artifact's uploaded files share a 1 GiB allowance, and
the hosted 8-bit ViT-L already uses about 515 MB of it. The official ViT-L `model.pt`
(1.5 GB) and ViT-G `model.pt` (5.0 GB) only fit with lower-precision weights, so they
are never hosted.

## Interface

`app/index.html` is a full-screen workspace in the ENSIO OS style (Bleu ENSIO desk with
its survey grid, square corners, 1 px rules, mono capital labels, one signal action at
a time). The 3D view and the 2D maps fill the window; every control floats above it:
the top bar (views, windows), the readouts, the Model, Photo and Run windows, the
Analysis, Export and About windows and the view bar with the depth scale. The 3D camera and the 2D maps are centred
in whatever part of the workspace no panel covers. H hides every panel; the button at
the end of the top bar (or F) puts the page in full screen where the browser allows it;
on narrow screens the windows open one at a time as bottom sheets.

## Refinement passes

The Run window offers 0 to 5 passes of the sparse 3D refiner (the official default is
3; `refine_steps` accepts any count). Each pass only updates the previous pass's
depth, so one run with 5 passes also gives the depth after 0, 1, 2, 3 and 4 passes;
the Refinement view and the step buttons show each of them.

## Analysis

The Analysis window runs a whole study and writes a comparison review:

- **Photos**: the current photo (single) or a batch. Each photo can have a measured
  depth map (EXR, float TIFF, NPY, PFM in metres; 16-bit PNG, TIFF or NPY in mm,
  1/256 m or 0.1 mm), at any size, paired by name in a batch (`room.jpg` with
  `room.exr`, `room_depth.png` or `room-gt.tiff`). `app/depthio.js` reads them
  (EXR: none, RLE, ZIPS, ZIP; TIFF: none, LZW, Deflate, PackBits, predictors 2 and 3,
  strips or tiles).
- **Models**: ViT-G and ViT-L from `model.pt` (picked here, chosen in the Model window
  or kept in the browser) and the hosted 8-bit ViT-L, loaded one after another, most
  capable first, each in a fresh worker. The Model window's engine is stopped meanwhile.
- **Resolutions**: any of the six presets. Each photo x resolution is one 5-pass run,
  measured at passes 0 to 5. A resolution that needs a larger GPU buffer than the GPU
  allows is skipped and listed. An optional warm-up run before each timed run keeps GPU
  program building out of the times.

`app/metrics.js` measures every run in the worker, at full resolution: median depth,
field of view, depth-edge share, normal consistency (the angle between the normal head
and the surface the depth map itself describes; needs no reference), the change each
pass makes, and, against ground truth, AbsRel, RMSE, RMSE log, δ < 1.25 and the same
after median scale alignment. Runs of one photo share a sample grid, on which the page
compares them three ways: against the overall reference (the most capable model's
highest setting), against each model's own highest setting, and relatively (pass to
pass, resolution to the next higher one, 8-bit to full-precision ViT-L, ViT-L to ViT-G).

The review shows findings in words (the fastest setting within 1% and 0.5% of the
highest one, where refinement settles, the setting closest to ground truth), a
resolution x pass heat map for any measure with maps of the chosen cell, charts
(change per pass, accuracy against time with its Pareto front, model against model,
ground-truth error by resolution), every number in a table, and a batch's mean. It
saves as a self-contained HTML report, a CSV table or the full JSON data.
`tools/metrics_check.mjs` and `tools/metrics_check.py` check the measures against an
independent NumPy implementation.

## Export

The Export window saves the result shown, at the refinement pass shown:

- **Save view · PNG**: the 3D view or the 2D map on screen, at screen resolution.
- **Save depth · TIFF**: depth in metres, 32-bit float, one strip, infinite where
  there is no geometry.
- **All results · ZIP**: the files `moge/scripts/infer.py` writes, at the output
  size and full precision: `image.jpg`, `depth_vis.png`, `depth.exr` (channel `Y`),
  `mask.png`, `points.exr` (R G B = x right, y down, z forward, metres), `normal.png`,
  `fov.json`, `mesh.glb` and `pointcloud.ply`, plus `normal.exr`. The mesh is cut at
  depth edges as the official script does (`depth_map_edge`, rtol 0.04), in OpenGL
  axes, with the photo as texture.

`app/export.js` holds the writers (uncompressed EXR, float TIFF, glTF binary, binary
PLY, stored ZIP); they need no library. In a claude.ai artifact the page saves
through the host's `downloads` capability, which usually asks the person to confirm
each save; elsewhere it falls back to an ordinary download link.
`tools/export_check.mjs` writes every export from the sample result and
`tools/export_check.py` checks them against OpenCV, tifffile, trimesh and the
pinned `utils3d_moge`: the EXR and TIFF maps read back bit-exact, and the mesh has
the same vertices, faces, normals and texture coordinates as the official exporter.

## How it is split

| Part | Where it runs | File |
| --- | --- | --- |
| Antialiased resize, DINOv2 positional-embedding interpolation, view-plane UV | JavaScript | `app/moge3.js` |
| DINOv2 encoder (ViT-L or ViT-G), ConvStack neck, points / normal / mask heads, scale MLP | ONNX (`dense.onnx`) | `tools/export_arch.py` (modules from `tools/export_dense.py`) |
| Voxelization of log-depth, pooling / upsampling / 3x3x3 neighbour tables | JavaScript | `buildTables()` in `app/moge3.js`, spec in `tools/sparse_index.py` |
| Sparse 3D U-Net refiner (3 passes) | ONNX (`refiner.onnx`) | `tools/export_arch.py` (modules from `tools/export_refiner.py`) |
| Bilinear resize of the raw maps to the photo's size (as the official `forward()`), focal / shift recovery (MINPACK Levenberg-Marquardt), projection, metric scale, mask | JavaScript | `app/moge3.js` |
| Reading the official `model.pt` (zip64, pickle, strided tensor views) | JavaScript | `app/ckpt.js` |

The official refiner uses FlexGEMM sparse convolutions (Triton / CUDA). Here every
submanifold 3x3x3 convolution is written as `gather(features, neighbour_table) @ W`,
summed over taps; sparse mean pooling and nearest upsampling are gathers over
child / parent tables. The tables are built in JS from the current log-depth map
before each pass, so the ONNX graph has no data-dependent control flow.

Attention is exported one head at a time (`--head-group 1`), so no buffer holds all
heads' (T, T) scores; this keeps every GPU buffer under the usual storage-binding
limits past the trained 3,600 tokens. The page computes each resolution's largest
buffer from `manifest.limits` and disables the settings the GPU cannot bind.

`export_arch.py` builds each architecture from the checkpoint's config and tensor
shapes alone (`tools/meta/*.json`, read by `ckpt_meta.mjs` from a few hundred KB of the
file), exports with distinct placeholder values, then maps every graph initializer
back to a checkpoint key and a strided view (offset, shape, strides) by name, value
fingerprint and reshape. The browser follows that map to fill each initializer from
the user's `model.pt`. External data files are capped at 1 GiB because onnxruntime-web
passes offsets as 32-bit values.

Hosted weights are shipped as int8 with one fp16 scale per 64 values (`q8`; MatMul
weights are grouped along K, the input axis), small tensors as fp16: 370 MB instead
of 1.48 GB. The page expands them to fp32 and hands them to onnxruntime as external
data, one graph at a time. `pack_weights.py --q4 sym|asym` can store the ViT-L
linear layers in 4 bits (222-231 MB), but that costs 3-6% in depth and 2 degrees in
normals (the metric scale drifts most), so the page uses 8 bits.

Before downloading, the worker runs a two-element probe model through onnxruntime,
so a browser that blocks WebAssembly or WebGPU fails in seconds, not after 540 MB.

## Resolution

The token count sets the model's map size (`16 * bh` x `16 * bw`); MoGe-3 was trained on
1,200 to 3,600 tokens ("Ultra" is the maximum of `resolution_level`). The page also
offers 6,400 and 10,000 tokens as experimental: on ViT-L at 1600 px, detail keeps
improving to 6,400, while the estimated field of view drifts by 0.3 to 1.5 degrees
(6,400) and up to 5 degrees (10,000) from the 3,600-token value. With "Output at the
photo's size" (default) the raw maps are resized to the photo, kept up to 4,096 px,
exactly as the official `infer()` does.

## Hosting

`build_site.sh` writes a static folder; serve it over HTTPS or from localhost.
Weights, graphs and the sample result are base64 text (`site_chunks.py`) because
some hosts, the claude.ai artifact host among them, refuse raw binary files; the
worker decodes the base64 as it streams in. That host also caps one version at
256 MiB, so the 17 weight chunks are uploaded as artifact assets (up to 1 GiB) and
`site_chunks.py --assets` records their ids; the worker then fetches `/_blob/<id>`.

## Accuracy (office example, 1,200 tokens, 672 x 448 model map)

| Compared | Depth, mean rel. diff. | Normals | FOV |
| --- | --- | --- | --- |
| fp32 ONNX + gather refiner vs official PyTorch (FlexGEMM semantics) | 0.023% | - | 66.774 vs 66.764 deg |
| int8-g64 weights vs fp32 weights | 0.088% (p99 0.60%) | 0.19 deg | 66.751 vs 66.774 deg |
| JS pipeline (onnxruntime-web WASM) vs Python mirror, same weights | 0.0004% | 0.00004 deg | identical |
| Official ViT-L `model.pt` read in JS, output at 800 x 532, vs official PyTorch at the same size | 0.0009% (p99 0.0098%) | 0.004 deg | identical |

Refined log-depth differences between implementations come almost entirely from
voxels whose `round(256 * log z)` lands in the neighbouring bin after ~1e-6
float differences.

## Rebuilding

```bash
# CPU reference (official model code; flex_gemm replaced by tools/fake_flex_gemm)
python web/tools/reference.py --image example_images/02_Office.jpg --tokens 1200 --out /home/user/build/ref_office.npz
# ONNX export and checks of the fixed ViT-L graphs, then the hosted 8-bit packing
python web/tools/export_dense.py --out /home/user/build/onnx/dense.onnx
python web/tools/check_dense.py
python web/tools/export_refiner.py --out /home/user/build/onnx/refiner.onnx --group 1,1,1,3,9
python web/tools/check_refiner.py /home/user/build/ref_office.npz
python web/tools/pack_weights.py --onnx /home/user/build/onnx --out /home/user/build/dist
python web/tools/pipeline_py.py --image example_images/02_Office.jpg --weights packed --out /home/user/build/py_office_packed.npz
# graphs the page ships, one per architecture (weights mapped to model.pt keys)
node web/tools/ckpt_meta.mjs https://huggingface.co/microsoft/moge-3-vitg/resolve/main/model.pt web/tools/meta/moge-3-vitg.json
python web/tools/export_arch.py --meta web/tools/meta/moge-3-vitl.json --out /home/user/build/arch/vitl
python web/tools/export_arch.py --meta web/tools/meta/moge-3-vitg.json --out /home/user/build/arch/vitg
# link the hosted 8-bit chunks to the ViT-L graph (needs the real ViT-L model.pt)
python web/tools/attach_packed.py --arch /home/user/build/arch/vitl --dist /home/user/build/dist --weights model.pt
# static site (ASSETS=uploaded-chunk ids, optional), then the sample result it shows before loading
web/tools/build_site.sh /home/user/build/dist <onnxruntime-web>/dist /home/user/build/site /home/user/build/arch/vitl /home/user/build/arch/vitg
node web/tools/run_node.mjs --ort <onnxruntime-web>/dist/ort.node.min.mjs --site /home/user/build/site \
     --rgb office.rgb --width 800 --height 532 --tokens 1200 --sample /home/user/build/site/sample/office.txt
# the same pipeline on the official checkpoint, at the photo's size, for comparison with PyTorch
node web/tools/run_node.mjs --ort <onnxruntime-web>/dist/ort.node.min.mjs --site /home/user/build/site \
     --ckpt model.pt --rgb office.rgb --width 800 --height 532 --tokens 1200 --full 1 --dump /home/user/build/js_full
# exports: write them from the sample result (colours: the photo at the sample's size, RGBA; texture: the same as PNG),
# then check them against the official code path
node web/tools/export_check.mjs /home/user/build/site/sample/office.txt colors.rgba texture.png /home/user/build/export
python -I web/tools/export_check.py /home/user/build/site/sample/office.txt colors.rgba /home/user/build/export
# analysis measures against an independent NumPy version, and the depth-file readers against OpenCV / tifffile files
node web/tools/metrics_check.mjs /home/user/build/site/sample/office.txt /home/user/build/metrics
python -I web/tools/metrics_check.py /home/user/build/site/sample/office.txt /home/user/build/metrics
python -I web/tools/depthio_files.py /home/user/build/depthio && node web/tools/depthio_check.mjs /home/user/build/depthio
```

Serve `site/` from any static host (or `python -m http.server`) on HTTPS or localhost:
WebGPU needs a secure context.

## License

Code in `web/` follows the repository's MIT license. The MoGe model weights are
CC BY-NC-SA 4.0 (non-commercial); the packed weights produced here are a derivative
under the same terms. The ViT-G weights are never redistributed: the page only reads
the copy the person downloaded from Microsoft.
