// Run the browser pipeline (web/app/moge3.js + onnxruntime-web, WASM backend) under Node.
// Weights: the hosted 8-bit packing from a built site (default), or --ckpt <official model.pt>
// read through web/app/ckpt.js exactly as the page reads a picked file.
// --sample writes the result the page shows before the model is loaded (gzip, then base64);
// --dump writes depth per step, mask, normal and intrinsics for comparison with Python.
//
//   python -c "from PIL import Image; im=Image.open('example_images/02_Office.jpg').convert('RGB'); im.thumbnail((800,800), Image.BICUBIC); open('/tmp/office.rgb','wb').write(im.tobytes()); print(im.size)"
//   node web/tools/run_node.mjs --ort <onnxruntime-web>/dist/ort.node.min.mjs --site /home/user/build/site \
//        --rgb /tmp/office.rgb --width 800 --height 532 --tokens 1200 [--ckpt model.pt] [--full 1] \
//        [--sample /home/user/build/site/sample/office.txt] [--dump /tmp/out]
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

const args = Object.fromEntries(process.argv.slice(2).reduce((a, x, i, all) => (x.startsWith('--') ? [...a, [x.slice(2), all[i + 1]]] : a), []));
const here = path.dirname(fileURLToPath(import.meta.url));
const M = await import(path.join(here, '../app/moge3.js'));
const C = await import(path.join(here, '../app/ckpt.js'));
const ort = await import(args.ort);
ort.env.wasm.numThreads = Math.min(os.cpus().length, 8);
const b64 = (f) => new Uint8Array(Buffer.from(fs.readFileSync(f, 'latin1'), 'base64'));

let arch = 'vitl', man, fill, posEmbed;
if (args.ckpt) {
  const fd = fs.openSync(args.ckpt, 'r');
  const src = { size: fs.fstatSync(fd).size, read: async (o, n) => { const b = new Uint8Array(n); fs.readSync(fd, b, 0, n, o); return b; } };
  const ck = await C.openCheckpoint(src);
  arch = { dinov2_vitl14: 'vitl', dinov2_vitg14: 'vitg' }[ck.config.encoder.backbone];
  man = JSON.parse(fs.readFileSync(path.join(args.site, 'model', arch, 'manifest.json')));
  for (const [k, shape] of Object.entries(man.keys)) if (ck.tensors.get(k)?.shape.join() !== shape.join()) throw new Error('shape mismatch ' + k);
  fill = M.checkpointFiller(ck, man.extras ? b64(path.join(args.site, 'model', arch, man.extras.file)) : null);
  posEmbed = { data: await ck.read(man.posEmbed.key), shape: man.posEmbed.shape };
} else {
  man = JSON.parse(fs.readFileSync(path.join(args.site, 'model/vitl/manifest.json')));
  const packed = new Uint8Array(man.packedBytes);
  let at = 0;
  for (const c of man.chunks) { const b = b64(path.join(args.site, 'model/vitl', c.file)); packed.set(b, at); at += b.length; }
  fill = M.packedFiller(man, packed);
  posEmbed = { data: M.decodePosEmbed(man, packed), shape: man.posEmbed.shape };
}
const dir = path.join(args.site, 'model', arch);
const graphs = { dense: b64(path.join(dir, man.models.dense.graph)), refiner: b64(path.join(dir, man.models.refiner.graph)) };
let t = performance.now();
const model = await M.MoGe3.create(ort, man, graphs, fill, posEmbed, 'wasm');
console.log(arch, args.ckpt ? 'checkpoint' : 'hosted 8-bit', 'sessions ready in', ((performance.now() - t) / 1000).toFixed(1), 's');

const W0 = +args.width, H0 = +args.height, rgb = fs.readFileSync(args.rgb);
const rgba = new Uint8Array(W0 * H0 * 4);
for (let i = 0; i < W0 * H0; i++) { rgba[4 * i] = rgb[3 * i]; rgba[4 * i + 1] = rgb[3 * i + 1]; rgba[4 * i + 2] = rgb[3 * i + 2]; rgba[4 * i + 3] = 255; }
const steps = +(args.steps ?? 3), tokens = +(args.tokens ?? 1200);
const raw = await model.infer(rgba, W0, H0, { numTokens: tokens, steps, onStage: (s) => console.log(s) });
t = performance.now();
const geo = args.full ? M.upsampleRaw(raw, H0, W0) : raw;
const rs = [];
for (let s = 0; s <= steps; s++) rs.push(M.finalize(geo, geo.logzSteps[s]));
console.log('time ms', raw.time, 'post', Math.round(performance.now() - t), 'size', geo.W, 'x', geo.H, 'fov', rs.map((r) => r.fov.x.toFixed(3)));
const n = geo.W * geo.H;
const mask = new Uint8Array(n);
for (let i = 0; i < n; i++) mask[i] = geo.maskProb[i] > 0.5 ? 1 : 0;

if (args.dump) {
  fs.mkdirSync(args.dump, { recursive: true });
  const depth = new Float32Array(n * (steps + 1));
  rs.forEach((r, s) => depth.set(r.depth, s * n));
  fs.writeFileSync(path.join(args.dump, 'depth.bin'), Buffer.from(depth.buffer));
  fs.writeFileSync(path.join(args.dump, 'mask.bin'), Buffer.from(mask.buffer));
  fs.writeFileSync(path.join(args.dump, 'normal.bin'), Buffer.from(geo.normal.buffer));
  fs.writeFileSync(path.join(args.dump, 'info.json'), JSON.stringify({ W: geo.W, H: geo.H, steps, metricScale: raw.metricScale, intrinsics: rs.map((r) => r.intrinsics), fov: rs.map((r) => r.fov) }));
  console.log('dumped to', args.dump);
}

if (args.sample) {
  // layout: 'MG3S' | u32 header bytes | JSON header (padded to 4) | f16 depth x (steps+1) | u8 mask | i8 normal x 3
  const header = {
    W: geo.W, H: geo.H, bh: raw.bh, bw: raw.bw, tokens, steps, ep: 'wasm', metricScale: raw.metricScale,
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
  const nrm = new Int8Array(3 * n);
  for (let i = 0; i < 3 * n; i++) nrm[i] = Math.round(geo.normal[i] * 127);
  const pre = Buffer.alloc(8);
  pre.write('MG3S', 0); pre.writeUInt32LE(hj.length, 4);
  const blob = Buffer.concat([pre, hj, Buffer.from(f16.buffer), Buffer.from(mask.buffer), Buffer.from(nrm.buffer)]);
  fs.mkdirSync(path.dirname(args.sample), { recursive: true });
  // base64 text of the gzip stream: the artifact host serves text, not raw binaries
  fs.writeFileSync(args.sample, zlib.gzipSync(blob, { level: 9 }).toString('base64'));
  console.log('wrote', args.sample, (fs.statSync(args.sample).size / 1024).toFixed(0), 'KiB (raw', (blob.length / 1024).toFixed(0), 'KiB)');
}
