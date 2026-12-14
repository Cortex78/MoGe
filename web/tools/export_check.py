"""Check the files export_check.mjs wrote against the official code path (utils3d, OpenCV, trimesh).

python -I web/tools/export_check.py <sample/office.txt> <colors.rgba> <out dir>
Needs numpy, opencv-python-headless, trimesh, tifffile and the utils3d_moge pinned in pyproject.toml.
"""
import base64, gzip, json, os, struct, sys, zipfile
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
import cv2, numpy as np, tifffile, trimesh
import utils3d_moge as utils3d

sample, rgba_path, out = sys.argv[1:4]
raw = gzip.decompress(base64.b64decode(open(sample).read().strip()))
hl = struct.unpack_from('<I', raw, 4)[0]; h = json.loads(raw[8:8 + hl])
W, H, s = h['W'], h['H'], h['steps']; n = W * H; o = 8 + hl
depth = np.frombuffer(raw, np.float16, n * (s + 1), o).reshape(s + 1, H, W)[s].astype(np.float32); o += 2 * n * (s + 1)
mask = np.frombuffer(raw, np.uint8, n, o).reshape(H, W).astype(bool); o += n
normal = (np.frombuffer(raw, np.int8, 3 * n, o).reshape(H, W, 3) / np.float32(127)).astype(np.float32)
image = np.frombuffer(open(rgba_path, 'rb').read(), np.uint8).reshape(H, W, 4)[..., :3]
mask &= depth > 0
K = np.array(h['intrinsics'][s], np.float64).reshape(3, 3)

# official layout: inf outside the mask, points = depth * K^-1 [u v 1] at pixel centres
depth_ref = np.where(mask, depth, np.inf).astype(np.float32)
u = (np.arange(W) + 0.5) / W; v = (np.arange(H) + 0.5) / H
uu, vv = np.meshgrid(u, v)
pts = np.stack([(uu - K[0, 2]) / K[0, 0] * depth, (vv - K[1, 2]) / K[1, 1] * depth, depth], -1).astype(np.float32)
pts_ref = np.where(mask[..., None], pts, np.inf).astype(np.float32)
ok = True
def check(name, cond, detail=''):
    global ok
    ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (' ' + detail if detail else ''))

d = cv2.imread(os.path.join(out, 'depth.exr'), cv2.IMREAD_UNCHANGED)
check('depth.exr reads in OpenCV, float32, exact', d is not None and d.dtype == np.float32 and d.shape == (H, W) and np.array_equal(d, depth_ref))
p = cv2.cvtColor(cv2.imread(os.path.join(out, 'points.exr'), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
err = np.abs(p[mask] - pts_ref[mask]).max()
check('points.exr RGB = x y z (as infer.py writes it)', p.shape == (H, W, 3) and np.isinf(p[~mask]).all() and err <= 1e-6 * np.abs(pts_ref[mask]).max(), f'max abs diff {err:.2e} m')
nn = cv2.cvtColor(cv2.imread(os.path.join(out, 'normal.exr'), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
check('normal.exr exact', np.array_equal(nn[mask], normal[mask]))
t = tifffile.imread(os.path.join(out, 'depth.tiff'))
check('depth.tiff reads in tifffile, float32, exact', t.dtype == np.float32 and t.shape == (H, W) and np.array_equal(t, depth_ref))

# mesh exactly as infer.py builds it
mask_cleaned = mask & ~utils3d.np.depth_map_edge(depth_ref, rtol=0.04)
faces, vertices, vcol, vuv, vnrm = utils3d.np.build_mesh_from_map(pts_ref, image.astype(np.float32) / 255, utils3d.np.uv_map(H, W), normal, mask=mask_cleaned, tri=True)
vertices, vuv, vnrm = vertices * [1, -1, -1], vuv * [1, -1] + [0, 1], vnrm * [1, -1, -1]
g = trimesh.load(os.path.join(out, 'mesh.glb'), force='mesh', process=False)
check('mesh.glb loads in trimesh with its texture', g.visual.kind == 'texture' and g.visual.material.baseColorTexture is not None and g.visual.material.baseColorTexture.size == (W, H))
check('mesh.glb vertex and face counts match utils3d', len(g.vertices) == len(vertices) and len(g.faces) == len(faces), f'{len(g.vertices)}/{len(vertices)} vertices, {len(g.faces)}/{len(faces)} faces')
key = lambda a: np.lexsort(np.round(a, 5).T[::-1])
gv = np.asarray(g.vertices)[key(np.asarray(g.vertices))]; rv = vertices[key(vertices)]
check('mesh.glb vertex positions match utils3d', gv.shape == rv.shape and np.abs(gv - rv).max() < 1e-5, f'max diff {np.abs(gv - rv).max():.2e}' if gv.shape == rv.shape else '')
tri = lambda V, F: np.sort(np.round(V[F].reshape(len(F), -1), 5), axis=0)
check('mesh.glb triangles cover the same quads', np.allclose(np.sort(np.round(g.vertices[g.faces], 5).reshape(len(g.faces), 3, 3), axis=1).reshape(len(g.faces), -1).sum(0), np.sort(np.round(vertices[faces], 5).reshape(len(faces), 3, 3), axis=1).reshape(len(faces), -1).sum(0), rtol=1e-6))
fn = g.face_normals; cam = -np.asarray(g.vertices)[g.faces].mean(1)
check('mesh.glb faces turn toward the camera', (np.einsum('ij,ij->i', fn, cam) > 0).mean() > 0.95, f'{100 * (np.einsum("ij,ij->i", fn, cam) > 0).mean():.1f}% front-facing')
gu = np.asarray(g.visual.uv)[key(np.asarray(g.vertices))]; ru = vuv[key(vertices)]
check('mesh.glb uv match utils3d (OpenGL, origin bottom left)', np.abs(gu - ru).max() < 1e-6)
pc = trimesh.load(os.path.join(out, 'pointcloud.ply'), process=False)
pv = np.asarray(pc.vertices)
check('pointcloud.ply loads, same points as the mesh', len(pv) == len(vertices) and np.abs(pv[key(pv)] - rv).max() < 1e-5)
pcol = np.asarray(pc.colors)[key(pv)][:, :3]; rcol = (vcol[key(vertices)] * 255).round().astype(np.uint8)
check('pointcloud.ply colours match the photo', np.abs(pcol.astype(int) - rcol.astype(int)).max() <= 1)
with zipfile.ZipFile(os.path.join(out, 'all.zip')) as z:
    bad = z.testzip(); names = z.namelist()
    same = all(z.read(nm) == open(os.path.join(out, nm), 'rb').read() for nm in names)
check('all.zip passes zipfile CRC checks and holds the same bytes', bad is None and same, ', '.join(names))
fov = json.load(open(os.path.join(out, 'fov.json')))
fx, fy = utils3d.np.intrinsics_to_fov(K)
check('fov.json matches the intrinsics', abs(fov['fov_x'] - np.rad2deg(fx)) < 1e-3 and abs(fov['fov_y'] - np.rad2deg(fy)) < 1e-3, f"{fov['fov_x']:.3f} x {fov['fov_y']:.3f}")
print('ALL PASS' if ok else 'SOME CHECKS FAILED'); sys.exit(0 if ok else 1)
