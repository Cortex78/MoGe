"""Check refiner.onnx + sparse_index.py against the PyTorch reference (official sparse_unet with FlexGEMM semantics)."""
import sys, time
import numpy as np
import onnxruntime as ort
from sparse_index import build_tables
from export_refiner import to_feed

ref = np.load(sys.argv[1] if len(sys.argv) > 1 else "/home/user/build/ref_office.npz")
sess = ort.InferenceSession("/home/user/build/onnx/refiner.onnx", providers=["CPUExecutionProvider"])
for i in range(3):
    coord = ref[f"coord_in_{i}"]
    t0 = time.time(); tables = build_tables(coord[..., 2]); t1 = time.time()
    print(f"step {i}: voxels per level", [tables[f"nbr{l}"].shape[1] for l in range(5)],
          "active taps/voxel", [round(float((tables[f'nbr{l}'] < tables[f'nbr{l}'].shape[1]).sum(0).mean()), 2) for l in range(5)],
          f"index build {t1 - t0:.2f}s")
    feed = to_feed(coord.reshape(-1, 3), ref["enc_feat"][None], tables)
    t0 = time.time(); d = sess.run(None, feed)[0]; t1 = time.time()
    got = coord[..., 2] + d.reshape(coord.shape[:2])
    want = ref[f"logz_out_{i}"]
    delta_ref = want - coord[..., 2]
    print(f"  refined logz max abs err {np.abs(got - want).max():.3e}, delta rel err {np.abs(got - want).mean() / np.abs(delta_ref).mean():.3e}, onnx {t1 - t0:.2f}s")
