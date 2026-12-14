// Write every export of app/export.js from the page's sample result, for export_check.py to verify.
// node web/tools/export_check.mjs <sample/office.txt> <colors.rgba> <texture.png> <out dir>
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { exr, tiffF32, depthMapEdge, pointMap, meshFromMap, plyPoints, glb, zipStore } from '../app/export.js';

const [samplePath, rgbaPath, pngPath, out] = process.argv.slice(2);
const raw = zlib.gunzipSync(Buffer.from(fs.readFileSync(samplePath, 'utf8').trim(), 'base64'));
const ab = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
const hl = new DataView(ab).getUint32(4, true), h = JSON.parse(new TextDecoder().decode(new Uint8Array(ab, 8, hl)));
const { W, H, steps } = h, n = W * H, s = steps;
let o = 8 + hl;
const f16 = new Uint16Array(ab, o, n * (steps + 1)); o += 2 * n * (steps + 1);
const half = (x) => { const sg = x & 0x8000 ? -1 : 1, e = (x >> 10) & 31, m = x & 1023; return e === 0 ? sg * m * 2 ** -24 : e === 31 ? (m ? NaN : sg * Infinity) : sg * (1 + m / 1024) * 2 ** (e - 15); };
const depth = new Float32Array(n); for (let i = 0; i < n; i++) depth[i] = half(f16[s * n + i]);
const mask = new Uint8Array(ab, o, n).slice(); o += n;
const ni = new Int8Array(ab, o, 3 * n), normal = new Float32Array(3 * n); for (let i = 0; i < 3 * n; i++) normal[i] = ni[i] / 127;
const colors = new Uint8Array(fs.readFileSync(rgbaPath)), png = new Uint8Array(fs.readFileSync(pngPath));
const valid = new Uint8Array(n); for (let i = 0; i < n; i++) valid[i] = mask[i] && depth[i] > 0 ? 1 : 0;

const t0 = performance.now();
const { pts, dep } = pointMap({ W, H, depth, K: h.intrinsics[s], valid });
const edge = depthMapEdge(dep, valid, H, W, 0.04), keep = new Uint8Array(n);
for (let i = 0; i < n; i++) keep[i] = valid[i] && !edge[i] ? 1 : 0;
const mesh = meshFromMap({ W, H, pts, keep, normal, colors });
const split = (k) => { const a = new Float32Array(n); for (let i = 0; i < n; i++) a[i] = valid[i] ? pts[3 * i + k] : Infinity; return a; };
const nsplit = (k) => { const a = new Float32Array(n); for (let i = 0; i < n; i++) a[i] = valid[i] ? normal[3 * i + k] : 0; return a; };
const files = {
  'depth.exr': exr(W, H, [['Y', dep]]),
  'points.exr': exr(W, H, [['R', split(0)], ['G', split(1)], ['B', split(2)]]),
  'normal.exr': exr(W, H, [['R', nsplit(0)], ['G', nsplit(1)], ['B', nsplit(2)]]),
  'depth.tiff': tiffF32(W, H, dep),
  'mesh.glb': glb(mesh, png),
  'pointcloud.ply': plyPoints(mesh),
  'fov.json': new TextEncoder().encode(JSON.stringify({ fov_x: h.fov[s].x, fov_y: h.fov[s].y, intrinsics: h.intrinsics[s] })),
};
fs.mkdirSync(out, { recursive: true });
const asBytes = async (d) => (d instanceof Blob ? new Uint8Array(await d.arrayBuffer()) : d);
for (const [name, d] of Object.entries(files)) fs.writeFileSync(path.join(out, name), await asBytes(d));
const zip = await zipStore(Object.entries(files).map(([name, d]) => ({ name, parts: [d] })));
fs.writeFileSync(path.join(out, 'all.zip'), new Uint8Array(await zip.arrayBuffer()));
fs.writeFileSync(path.join(out, 'info.json'), JSON.stringify({ W, H, step: s, intrinsics: h.intrinsics[s], fov: h.fov[s], vertices: mesh.nv, faces: mesh.nf }));
console.log(`${W} x ${H}, ${mesh.nv} vertices, ${mesh.nf} faces, ${((performance.now() - t0) / 1000).toFixed(1)} s`);
