// Run analyzeRun / compareGrid on the sample result and write their numbers for metrics_check.py.
//   node web/tools/metrics_check.mjs <site>/sample/office.txt <out dir>
import fs from 'node:fs';
import zlib from 'node:zlib';
import * as M from '../app/metrics.js';
const [samplePath, out] = process.argv.slice(2);
const raw = zlib.gunzipSync(Buffer.from(fs.readFileSync(samplePath, 'utf8').trim(), 'base64'));
const ab = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
const hl = new DataView(ab).getUint32(4, true), h = JSON.parse(new TextDecoder().decode(new Uint8Array(ab, 8, hl)));
const { W, H, steps } = h, n = W * H;
let o = 8 + hl;
const f16 = new Uint16Array(ab, o, n * (steps + 1)); o += 2 * n * (steps + 1);
const half = (x) => { const sg = x & 0x8000 ? -1 : 1, e = (x >> 10) & 31, m = x & 1023; return e === 0 ? sg * m * 2 ** -24 : e === 31 ? (m ? NaN : sg * Infinity) : sg * (1 + m / 1024) * 2 ** (e - 15); };
const depth = Array.from({ length: steps + 1 }, (_, s) => { const a = new Float32Array(n); for (let i = 0; i < n; i++) a[i] = half(f16[s * n + i]); return a; });
const maskBin = new Uint8Array(ab, o, n).slice(); o += n;
const ni = new Int8Array(ab, o, 3 * n), normal = new Float32Array(3 * n); for (let i = 0; i < 3 * n; i++) normal[i] = ni[i] / 127;
// a made-up ground truth at a different size: pass-3 depth, 0.8 x 0.8 nearest-sampled, scaled 1.07 with a ripple, holes
const gW = Math.round(W * 0.8), gH = Math.round(H * 0.8), gt = new Float32Array(gW * gH);
for (let y = 0; y < gH; y++) for (let x = 0; x < gW; x++) {
  const sy = Math.min(H - 1, Math.floor(((y + 0.5) * H) / gH)), sx = Math.min(W - 1, Math.floor(((x + 0.5) * W) / gW));
  const d = depth[steps][sy * W + sx];
  gt[y * gW + x] = (x % 37 === 0) ? 0 : d * 1.07 * (1 + 0.03 * Math.sin(x / 9) * Math.cos(y / 13));
}
const time = { prepare: 10, dense: 1000, index0: 5, refine0: 200, index1: 6, refine1: 210, index2: 7, refine2: 220, post: 80 };
const t0 = performance.now();
const r = M.analyzeRun({ W, H, depth, maskBin, normal, intrinsics: h.intrinsics, fov: h.fov, shift: h.fov.map(() => 0), time, steps, gt: { W: gW, H: gH, data: gt }, grid: { gw: 200, gh: 133 } });
const ms = performance.now() - t0;
fs.writeFileSync(out + '/gt.f32', Buffer.from(gt.buffer)); fs.writeFileSync(out + '/gt.json', JSON.stringify({ gW, gH }));
const G = { gw: r.grid.gw, gh: r.grid.gh, depth: r.grid.depth, normal: r.grid.normal };
const cg = M.compareGrid(G, G, 1, 3);
fs.writeFileSync(out + '/grid.f32', Buffer.from(r.grid.depth.buffer)); fs.writeFileSync(out + '/gridn.i16', Buffer.from(r.grid.normal.buffer));
fs.writeFileSync(out + '/js.json', JSON.stringify({ ms: Math.round(ms), passes: r.passes, gridCompare13: cg, mask: r.mask }, (k, v) => (typeof v === 'number' ? +v.toPrecision(7) : v)));
console.log(`analyzeRun: ${Math.round(ms)} ms; wrote ${out}/js.json`);
