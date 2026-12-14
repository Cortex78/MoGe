"""Independent numpy versions of the analysis metrics, against the values metrics.js printed."""
import base64, gzip, json, struct, sys
import numpy as np
sample, d = sys.argv[1], sys.argv[2]
js = json.load(open(d + '/js.json'))
raw = gzip.decompress(base64.b64decode(open(sample).read().strip()))
hl = struct.unpack_from('<I', raw, 4)[0]; h = json.loads(raw[8:8 + hl])
W, H, S = h['W'], h['H'], h['steps']; n = W * H; o = 8 + hl
dep = np.frombuffer(raw, np.float16, n * (S + 1), o).reshape(S + 1, H, W).astype(np.float32); o += 2 * n * (S + 1)
mask = np.frombuffer(raw, np.uint8, n, o).reshape(H, W) > 0; o += n
nrm = (np.frombuffer(raw, np.int8, 3 * n, o).reshape(H, W, 3) / np.float32(127)).astype(np.float32)
g = json.load(open(d + '/gt.json')); gt = np.fromfile(d + '/gt.f32', np.float32).reshape(g['gH'], g['gW'])
bad = 0
def chk(name, a, b, tol):
    global bad
    ok = abs(a - b) <= tol * max(1, abs(b)); bad += not ok
    print(('PASS ' if ok else 'FAIL ') + f'{name}: js {a:.7g} numpy {b:.7g}')
def edges(z, v):
    zz = np.where(v, z, np.inf); P = np.pad(zz, 1, constant_values=np.nan)
    st = np.stack([P[1 + dy:H + 1 + dy, 1 + dx:W + 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    mx = np.nanmax(st, 0); mn = np.nanmin(st, 0)
    with np.errstate(invalid='ignore'): e = (mx - mn) / z > 0.04
    return e & v
for p in range(S + 1):
    z = dep[p]; v = mask & (z > 0) & np.isfinite(z); jp = js['passes'][p]
    chk(f'pass {p} median depth', jp['median'], float(np.sort(z[v])[round(0.5 * (v.sum() - 1))]), 1e-6)
    e = edges(z, v); chk(f'pass {p} depth-edge share', jp['edges'], float(e.sum() / v.sum()), 1e-6)
    K = h['intrinsics'][p]; fx, fy, cx, cy = K[0], K[4], K[2], K[5]
    xs = (np.arange(W) + 0.5) / W; ys = (np.arange(H) + 0.5) / H
    X = (xs[None, :] - cx) / fx * z; Y = (ys[:, None] - cy) / fy * z
    Pm = np.stack([X, Y, z], -1).astype(np.float64)
    dx = Pm[1:-1, 2:] - Pm[1:-1, :-2]; dy = Pm[2:, 1:-1] - Pm[:-2, 1:-1]
    c = np.cross(dx, dy); hn = nrm[1:-1, 1:-1].astype(np.float64)
    keep = v[1:-1, 1:-1] & ~e[1:-1, 1:-1] & v[1:-1, 2:] & v[1:-1, :-2] & v[2:, 1:-1] & v[:-2, 1:-1]
    cos = np.abs((c * hn).sum(-1)) / (np.linalg.norm(c, axis=-1) * np.linalg.norm(hn, axis=-1))
    ang = np.degrees(np.arccos(np.clip(cos[keep], 0, 1)))
    chk(f'pass {p} normal consistency mean (deg)', jp['consist']['mean'], float(ang.mean()), 1e-5)
    chk(f'pass {p} normal consistency median (deg)', jp['consist']['median'], float(np.median(ang)), 0.006)
    if p:
        zp = dep[p - 1]; vp = mask & (zp > 0)
        both = v & vp; ch = np.abs(np.log(z[both] / zp[both]))
        chk(f'pass {p} change mean', jp['change']['mean'], float(ch.mean()), 1e-5)
    # ground truth: prediction sampled at GT pixel centres
    gH, gW = gt.shape
    sy = np.minimum(H - 1, np.floor((np.arange(gH) + 0.5) * H / gH).astype(int)); sx = np.minimum(W - 1, np.floor((np.arange(gW) + 0.5) * W / gW).astype(int))
    pr = np.where(v, z, np.nan)[sy][:, sx]
    m = np.isfinite(pr) & (pr > 0) & np.isfinite(gt) & (gt > 0)
    a, b = pr[m].astype(np.float64), gt[m].astype(np.float64)
    r = np.maximum(a / b, b / a)
    jg = jp['gt']
    chk(f'pass {p} GT absRel', jg['absRel'], float(np.mean(np.abs(a - b) / b)), 1e-5)
    chk(f'pass {p} GT rmse', jg['rmse'], float(np.sqrt(np.mean((a - b) ** 2))), 1e-5)
    chk(f'pass {p} GT rmseLog', jg['rmseLog'], float(np.sqrt(np.mean(np.log(a / b) ** 2))), 1e-5)
    chk(f'pass {p} GT d1.25', jg['d125'], float(np.mean(r < 1.25)), 1e-6)
    s = float(np.sort((b / a).astype(np.float32))[round(0.5 * (m.sum() - 1))])
    chk(f'pass {p} GT median scale', jg['scale'], s, 1e-6)
    chk(f'pass {p} GT aligned absRel', jg['absRelAligned'], float(np.mean(np.abs(a * s - b) / b)), 1e-5)
# grid comparison, pass 1 vs pass 3 on the 200 x 133 grid
gy = np.minimum(H - 1, np.floor((np.arange(133) + 0.5) * H / 133).astype(int)); gx = np.minimum(W - 1, np.floor((np.arange(200) + 0.5) * W / 200).astype(int))
A = dep[1][gy][:, gx].astype(np.float64); B = dep[3][gy][:, gx].astype(np.float64)
r = np.maximum(A / B, B / A); g13 = js['gridCompare13']['depth']
chk('grid pass1 vs pass3 absRel', g13['absRel'], float(np.mean(np.abs(A - B) / B)), 1e-5)
chk('grid pass1 vs pass3 within 1%', g13['d101'], float(np.mean(r < 1.01)), 1e-6)
print('ALL PASS' if not bad else f'{bad} FAILED')
