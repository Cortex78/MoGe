// Run the browser pipeline (web/app/moge3.js + onnxruntime-web, WASM backend) under Node.
// Writes the sample result the page shows before the model is loaded (gzip, then base64).
//
//   python -c "from PIL import Image; im=Image.open('example_images/02_Office.jpg').convert('RGB'); im.thumbnail((800,800), Image.BICUBIC); open('/tmp/office.rgb','wb').write(im.tobytes()); print(im.size)"
//   node web/tools/run_node.mjs --ort <onnxruntime-web>/dist/ort.node.min.mjs --dist /home/user/build/dist \
//        --rgb /tmp/office.rgb --width 800 --height 532 --tokens 1200 --out /home/user/build/site/sample/office.txt
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

const args = Object.fromEntries(process.argv.slice(2).reduce((a, x, i, all) => (x.startsWith('--') ? [...a, [x.slice(2), all[i + 1]]] : a), []));
const here = path.dirname(fileURLToPath(import.meta.url));
const M = await import(path.join(here, '../app/moge3.js'));
const ort = await import(args.ort);
ort.env.wasm.numThreads = Math.min(os.cpus().length, 8);

const D = args.dist;
const man = JSON.parse(fs.readFileSync(path.join(D, 'manifest.json')));
const packed = new Uint8Array(Buffer.concat(man.chunks.map((c) => fs.readFileSync(path.join(D, c.file)))));
const graphs = { dense: fs.readFileSync(path.join(D, 'dense.onnx')), refiner: fs.readFileSync(path.join(D, 'refiner.onnx')) };
const model = await M.MoGe3.create(ort, man, graphs, packed, 'wasm');

const W0 = +args.width, H0 = +args.height, rgb = fs.readFileSync(args.rgb);
const rgba = new Uint8Array(W0 * H0 * 4);
for (let i = 0; i < W0 * H0; i++) { rgba[4 * i] = rgb[3 * i]; rgba[4 * i + 1] = rgb[3 * i + 1]; rgba[4 * i + 2] = rgb[3 * i + 2]; rgba[4 * i + 3] = 255; }
const steps = +(args.steps ?? 3), tokens = +(args.tokens ?? 1200);
const raw = await model.infer(rgba, W0, H0, { numTokens: tokens, steps, onStage: (s) => console.log(s) });
const n = raw.W * raw.H;
const rs = [];
for (let s = 0; s <= steps; s++) rs.push(M.finalize(raw, raw.logzSteps[s]));
console.log('time ms', raw.time, 'fov', rs.map((r) => r.fov.x.toFixed(3)));

// layout: 'MG3S' | u32 header bytes | JSON header (padded to 4) | f16 depth x (steps+1) | u8 mask | i8 normal x 3
const header = {
  W: raw.W, H: raw.H, bh: raw.bh, bw: raw.bw, tokens, steps, ep: 'wasm', metricScale: raw.metricScale,
  intrinsics: rs.map((r) => r.intrinsics), fov: rs.map((r) => r.fov), shift: rs.map((r) => r.shift),
  time: Object.fromEntries(Object.entries(raw.time).map(([k, v]) => [k, Math.round(v)])),
};
let hj = Buffer.from(JSON.stringify(header));
hj = Buffer.concat([hj, Buffer.alloc((4 - (hj.length % 4)) % 4, 32)]);
const f16 = new Uint16Array(n * (steps + 1));
const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
const toHalf = (x) => {
  f32[0] = x; const b = u32[0], s = (b >>> 16) & 0x8000, e = ((b >>> 23) & 0xff) - 112, m = b & 0x7fffff;
  if (e <= 0) return s;  // depths are far from fp16 subnormals
  if (e >= 31) return s | 0x7c00;
  let h = s | (e << 10) | (m >> 13);
  const rest = m & 0x1fff;
  if (rest > 0x1000 || (rest === 0x1000 && (h & 1))) h++;
  return h;
};
rs.forEach((r, s) => { for (let i = 0; i < n; i++) f16[s * n + i] = toHalf(r.depth[i]); });
const mask = new Uint8Array(n);
for (let i = 0; i < n; i++) mask[i] = raw.maskProb[i] > 0.5 ? 1 : 0;
const nrm = new Int8Array(3 * n);
for (let i = 0; i < 3 * n; i++) nrm[i] = Math.round(raw.normal[i] * 127);
const pre = Buffer.alloc(8);
pre.write('MG3S', 0); pre.writeUInt32LE(hj.length, 4);
const blob = Buffer.concat([pre, hj, Buffer.from(f16.buffer), Buffer.from(mask.buffer), Buffer.from(nrm.buffer)]);
fs.mkdirSync(path.dirname(args.out), { recursive: true });
// base64 text of the gzip stream: the artifact host serves text, not raw binaries
fs.writeFileSync(args.out, zlib.gzipSync(blob, { level: 9 }).toString('base64'));
console.log('wrote', args.out, (fs.statSync(args.out).size / 1024).toFixed(0), 'KiB (raw', (blob.length / 1024).toFixed(0), 'KiB)');
