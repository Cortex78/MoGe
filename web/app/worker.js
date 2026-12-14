// Module worker: gets the weights, builds the onnxruntime-web sessions and runs MoGe-3.
// Weights come from the hosted 8-bit ViT-L packing, or from a model.pt the user picked (the official
// microsoft/moge-3-vitl or moge-3-vitg checkpoint), read in place and never sent anywhere.
// Messages in:  {type:'load', ep, file?}  {type:'run', rgba, width, height, tokens, steps, fovX, full}
//                {type:'analyze', ...run fields, gt?, grid, warm?}  (the analysis window: metrics and a sample grid, not the maps)
// Messages out: {type:'progress', ...}  {type:'ready', ...}  {type:'stage', ...}  {type:'result', ...}  {type:'analysis', ...}
//                {type:'error', message}
import * as ort from './ort/ort.webgpu.bundle.min.js';
import * as M from './moge3.js';
import { openCheckpoint, fileSource } from './ckpt.js';
import { analyzeRun } from './metrics.js';

const ARCH = { dinov2_vitl14: 'vitl', dinov2_vitg14: 'vitg' };
const NAMES = { vitl: 'ViT-Large', vitg: 'ViT-Giant' };

const base = new URL('./', import.meta.url);
ort.env.wasm.wasmPaths = { wasm: new URL('ort/ort-wasm-simd-threaded.asyncify.wasm', base).href };
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
ort.env.logLevel = 'error';

let model = null, ep = null, busy = false;
const post = (m, transfer = []) => postMessage(m, transfer);

async function openCache(name) {
  try { return await caches.open(name); } catch { return null; }
}

// The weights are served as base64 text (the host serves text, not raw binaries); decode while streaming.
const B64 = new Uint8Array(256).fill(255);
[...'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'].forEach((c, i) => { B64[c.charCodeAt(0)] = i; });
function base64Into(target, offset) {
  let at = offset, q = 0, n = 0;
  return {
    push(bytes) {
      for (let i = 0; i < bytes.length; i++) {
        const v = B64[bytes[i]];
        if (v === 255) continue;  // padding, line breaks
        q = (q << 6) | v;
        if (++n === 4) { target[at] = q >> 16; target[at + 1] = (q >> 8) & 255; target[at + 2] = q & 255; at += 3; q = 0; n = 0; }
      }
      return at;
    },
    end() {
      if (n === 2) target[at++] = (q >> 4) & 255;
      else if (n === 3) { target[at++] = (q >> 10) & 255; target[at++] = (q >> 2) & 255; }
      return at;
    },
  };
}

/**
 * Stream a base64 text file into target[offset..]; report decoded bytes as they arrive.
 * Decoded bytes are kept with the Cache API (under url?raw) when the frame allows it.
 */
async function fetchInto(url, target, offset, onBytes, cache) {
  const key = url + '?raw';
  let res = null;
  if (cache) try { res = await cache.match(key); } catch { res = null; }
  if (res) {
    const buf = new Uint8Array(await res.arrayBuffer());
    target.set(buf, offset);
    onBytes(buf.length, true);
    return buf.length;
  }
  res = await fetch(url);
  if (!res.ok) throw new Error(`Could not download ${url.split('/').pop()} (HTTP ${res.status})`);
  const reader = res.body.getReader(), dec = base64Into(target, offset);
  let at = offset;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    const next = dec.push(value);
    onBytes(next - at, false);
    at = next;
  }
  const end = dec.end();
  onBytes(end - at, false);
  if (cache) try { await cache.put(key, new Response(target.slice(offset, end))); } catch { /* storage full or blocked */ }
  return end - offset;
}

async function adapterInfo() {
  if (!('gpu' in navigator)) return null;
  const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!a) return null;
  const i = a.info || {};
  return {
    name: [i.vendor, i.architecture, i.description].filter(Boolean).join(' ').trim() || 'WebGPU adapter',
    maxBinding: a.limits.maxStorageBufferBindingSize,
    maxBuffer: a.limits.maxBufferSize,
    f16: a.features.has('shader-f16'),
  };
}

// y = x + x: started before the download so a blocked WebAssembly or WebGPU setup fails in seconds
const PROBE = Uint8Array.from(atob('CAgSBXByb2JlOjkKDgoBeAoBeBIBeSIDQWRkEgVwcm9iZVoPCgF4EgoKCAgBEgQKAggCYg8KAXkSCgoICAESBAoCCAJCBAoAEBE='), (c) => c.charCodeAt(0));
async function probe(ep) {
  const s = await ort.InferenceSession.create(PROBE, { executionProviders: [ep], logSeverityLevel: 3 });
  const { y } = await s.run({ x: new ort.Tensor('float32', new Float32Array([1, 2]), [2]) });
  if (y.data[1] !== 4) throw new Error('the inference engine returned a wrong result');
  await s.release();
}

async function getJSON(path) {
  const r = await fetch(new URL(path, base));
  if (!r.ok) throw new Error(`Could not fetch ${path} (HTTP ${r.status})`);
  return r.json();
}

async function getGraphs(arch, man) {
  const graphs = {};
  for (const key of ['dense', 'refiner']) {
    graphs[key] = new Uint8Array(man.models[key].graphBytes);
    await fetchInto(new URL(`model/${arch}/${man.models[key].graph}`, base).href, graphs[key], 0, () => {}, null);
  }
  return graphs;
}

/** Hosted ViT-L: download the 8-bit chunks (3 at a time, cached by the browser when allowed). */
async function hostedWeights(man) {
  const cache = await openCache(`moge3-${man.format}-${man.packedBytes}`);
  const packed = new Uint8Array(man.packedBytes), total = man.packedBytes;
  let got = 0, fromCache = 0, lastPost = 0;
  const tick = (n, cached) => {
    got += n;
    if (cached) fromCache += n;
    const now = performance.now();
    if (now - lastPost > 100 || got === total) { lastPost = now; post({ type: 'progress', phase: 'download', loaded: got, total, cached: fromCache }); }
  };
  const offs = [];
  man.chunks.reduce((o, c) => (offs.push(o), o + c.bytes), 0);
  let next = 0;
  const lane = async () => {
    while (next < man.chunks.length) {
      const i = next++;
      const c = man.chunks[i], url = new URL(c.asset ? '/_blob/' + c.asset : 'model/vitl/' + c.file, base).href;
      const n = await fetchInto(url, packed, offs[i], tick, cache);
      if (n !== c.bytes) throw new Error(`Weight file ${c.file} arrived incomplete (${n} of ${c.bytes} bytes); reload to retry`);
    }
  };
  await Promise.all([lane(), lane(), lane()]);
  return { packed, fromCache };
}

async function load({ ep: want, file }) {
  const t0 = performance.now();
  let gpu = null;
  if (want !== 'wasm') {
    gpu = await adapterInfo().catch(() => null);
    if (!gpu && want === 'webgpu') throw new Error('This browser exposes no WebGPU adapter. Use the CPU (WebAssembly) backend instead.');
  }
  ep = gpu ? 'webgpu' : 'wasm';
  if (ep === 'webgpu') ort.env.webgpu.powerPreference = 'high-performance';
  post({ type: 'progress', phase: 'probe', label: 'Starting the inference engine' });
  try { await probe(ep); } catch (e) {
    throw new Error(`The inference engine could not start on ${ep === 'webgpu' ? 'WebGPU' : 'WebAssembly'} (${(e && e.message) || e})`);
  }

  let arch, man, fill, posEmbed, fromCache = 0, precision;
  if (file) {
    post({ type: 'progress', phase: 'index', label: `Reading the index of ${file.name}` });
    const ck = await openCheckpoint(fileSource(file));
    const backbone = ck.config?.encoder?.backbone;
    arch = ARCH[backbone];
    if (!arch) throw new Error(`${file.name} holds ${backbone || 'no MoGe model config'}, not MoGe-3 ViT-L or ViT-G. Use model.pt from microsoft/moge-3-vitl or microsoft/moge-3-vitg.`);
    if (arch === 'vitg' && ep !== 'webgpu') throw new Error('ViT-Giant needs WebGPU: its 5 GB of weights do not fit the 4 GB WebAssembly memory of the CPU backend.');
    man = await getJSON(`model/${arch}/manifest.json`);
    for (const [k, shape] of Object.entries(man.keys)) {
      const t = ck.tensors.get(k);
      if (!t || t.shape.join() !== shape.join()) throw new Error(`${file.name} does not match the ${NAMES[arch]} graph (tensor ${k}); it may be a different MoGe release.`);
    }
    let extras = null;
    if (man.extras) { extras = new Uint8Array(man.extras.bytes); await fetchInto(new URL(`model/${arch}/${man.extras.file}`, base).href, extras, 0, () => {}, null); }
    fill = M.checkpointFiller(ck, extras);
    posEmbed = { data: await ck.read(man.posEmbed.key), shape: man.posEmbed.shape };
    precision = 'fp32';
  } else {
    arch = 'vitl';
    man = await getJSON('model/vitl/manifest.json');
    const h = await hostedWeights(man);
    fromCache = h.fromCache;
    fill = M.packedFiller(man, h.packed);
    posEmbed = { data: M.decodePosEmbed(man, h.packed), shape: man.posEmbed.shape };
    precision = 'int8';
  }
  const graphs = await getGraphs(arch, man);
  const tDownload = performance.now() - t0;

  const total = man.tensors.reduce((a, t) => a + 4 * t.numel, 0);
  let built = 0, lastPost = 0;
  const onBytes = (n) => {
    built += n;
    const now = performance.now();
    if (now - lastPost > 150) { lastPost = now; post({ type: 'progress', phase: 'build', loaded: built, total, source: file ? 'file' : 'hosted' }); }
  };
  const names = { dense: 'DINOv2 encoder + heads', refiner: 'sparse 3D refiner' };
  model = await M.MoGe3.create(ort, man, graphs, fill, posEmbed, ep, {
    onStage: (what, key) => { if (what === 'session') post({ type: 'progress', phase: what, model: key, label: (ep === 'webgpu' ? 'Building GPU program for ' : 'Building CPU program for ') + names[key] }); },
    onBytes,
    options: { logSeverityLevel: 3 },
  });
  post({ type: 'ready', ep, gpu, arch, name: NAMES[arch], precision, limits: man.limits, threads: ort.env.wasm.numThreads, seconds: (performance.now() - t0) / 1000, downloadSeconds: tDownload / 1000, cachedBytes: fromCache });
}

async function infer({ rgba, width, height, tokens, steps, fovX, full }) {
  const raw = await model.infer(new Uint8Array(rgba), width, height, {
    numTokens: tokens,
    steps,
    onStage: (text, i) => post({ type: 'stage', text, i }),
  });
  post({ type: 'stage', text: full ? `Resizing to ${width} × ${height}, focal length and depth shift` : 'Recovering focal length and depth shift', i: 2 + steps });
  const t = performance.now();
  const geo = full && (width !== raw.W || height !== raw.H) ? M.upsampleRaw(raw, height, width) : raw;
  const depth = [], intrinsics = [], fov = [], shift = [];
  for (let s = 0; s <= steps; s++) {
    const r = M.finalize(geo, geo.logzSteps[s], { fovX });
    depth.push(r.depth); intrinsics.push(r.intrinsics); fov.push(r.fov); shift.push(r.shift);
  }
  const maskBin = new Uint8Array(geo.W * geo.H);
  for (let i = 0; i < maskBin.length; i++) maskBin[i] = geo.maskProb[i] > 0.5 ? 1 : 0;
  raw.time.post = performance.now() - t;
  return {
    type: 'result', W: geo.W, H: geo.H, nativeW: raw.W, nativeH: raw.H, bh: raw.bh, bw: raw.bw, tokens, steps, ep,
    depth, maskBin, normal: geo.normal, intrinsics, fov, shift, metricScale: raw.metricScale, time: raw.time,
  };
}

async function run(msg) {
  const res = await infer(msg);
  post(res, [...res.depth.map((d) => d.buffer), res.maskBin.buffer, res.normal.buffer]);
}

/** One run of the analysis: optionally a short warm-up at the same size (GPU programs get built), then the timed run. */
async function analyze(msg) {
  if (msg.warm) {
    post({ type: 'stage', text: 'Warm-up run', i: -1 });
    await model.infer(new Uint8Array(msg.rgba), msg.width, msg.height, { numTokens: msg.tokens, steps: 1 });
  }
  const res = await infer(msg);
  post({ type: 'stage', text: 'Measuring', i: 3 + msg.steps });
  const t = performance.now();
  const a = analyzeRun({ ...res, steps: msg.steps, gt: msg.gt || null, grid: msg.grid });
  const g = a.grid;
  post({
    type: 'analysis', W: res.W, H: res.H, nativeW: res.nativeW, nativeH: res.nativeH, bh: res.bh, bw: res.bw, tokens: msg.tokens,
    steps: msg.steps, ep, time: res.time, metricScale: res.metricScale, mask: a.mask, passes: a.passes, grid: g,
    measureMs: performance.now() - t,
  }, [g.depth.buffer, g.normal.buffer, g.mask.buffer]);
}

onmessage = async (e) => {
  const msg = e.data;
  if (busy) return post({ type: 'error', message: 'Still busy with the previous request.' });
  busy = true;
  try {
    if (msg.type === 'load') await load(msg);
    else if (msg.type === 'run') await run(msg);
    else if (msg.type === 'analyze') await analyze(msg);
  } catch (err) {
    post({ type: 'error', message: String((err && err.message) || err), during: msg.type });
  } finally {
    busy = false;
  }
};
