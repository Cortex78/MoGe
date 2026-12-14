"""Accuracy cost of storing weights as fp16 / int8 (per output channel), compute in fp32."""
import os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "fake_flex_gemm")); sys.path.insert(0, str(HERE.parent.parent))
import numpy as np, torch
from moge.model.v3 import MoGeModel

def q_int8(w):
    flat = w.reshape(w.shape[0], -1)
    s = flat.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
    return (torch.round(flat / s).clamp(-127, 127) * s).reshape(w.shape)

def q_group(w, g):
    """int8 with one fp16 scale per `g` consecutive input weights of each output channel."""
    flat = w.reshape(w.shape[0], -1)
    n = flat.shape[1]
    pad = (-n) % g
    f = torch.nn.functional.pad(flat, (0, pad)).reshape(flat.shape[0], -1, g)
    s = (f.abs().amax(-1, keepdim=True) / 127).half().float().clamp_min(1e-12)
    q = (torch.round(f / s).clamp(-127, 127) * s).reshape(flat.shape[0], -1)[:, :n]
    return q.reshape(w.shape)

def apply(model, mode, min_numel=4096):
    sd = model.state_dict()
    for k, v in sd.items():
        if not v.is_floating_point(): continue
        if mode == "fp16": v.copy_(v.half().float())
        elif mode.startswith("g"):
            g = int(mode[1:])
            if v.ndim >= 2 and v.numel() >= min_numel: v.copy_(q_group(v, g))
            else: v.copy_(v.half().float())
        elif mode.startswith("int8"):
            if v.ndim >= 2 and v.numel() >= min_numel and (mode == "int8" or not k.startswith("refiner")):
                v.copy_(q_int8(v))
            else: v.copy_(v.half().float())

def metrics(o, r):
    m = r["mask"] & o["mask"]
    d = np.abs(o["depth"][m] - r["depth"][m]) / r["depth"][m]
    n = np.degrees(np.arccos(np.clip((o["normal"][m] * r["normal"][m]).sum(-1), -1, 1)))
    rz = np.abs(o["points"][m] - r["points"][m]).max()
    return dict(depth_rel_mean=float(d.mean()), depth_rel_p99=float(np.percentile(d, 99)), normal_deg_mean=float(n.mean()),
                fov=float(2*np.degrees(np.arctan(0.5/o["intrinsics"][0,0]))), mask_agree=float((o["mask"] == r["mask"]).mean()))

torch.set_num_threads(os.cpu_count())
ref = np.load("/home/user/build/ref_office.npz")
img = torch.tensor(ref["image"], dtype=torch.float32).permute(2, 0, 1) / 255
r = {k: ref[k] for k in ["depth", "mask", "normal", "points", "intrinsics"]}
print("ref fov", 2*np.degrees(np.arctan(0.5/r["intrinsics"][0,0])))
for mode in sys.argv[1:]:
    model = MoGeModel.from_pretrained("/home/user/weights/moge-3-vitl.pt").eval()
    with torch.inference_mode():
        apply(model, mode)
        o = {k: v.numpy() for k, v in model.infer(img, num_tokens=1200, refine_steps=3).items()}
    print(mode, metrics(o, r), flush=True)
