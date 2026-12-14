// Module worker: downloads the packed weights, builds the onnxruntime-web sessions and runs MoGe-3.
// Messages in:  {type:'load', ep}  {type:'run', rgba, width, height, tokens, steps, fovX}
// Messages out: {type:'progress', ...}  {type:'ready', ...}  {type:'stage', ...}  {type:'result', ...}  {type:'error', message}
import * as ort from './ort/ort.webgpu.bundle.min.js';
import * as M from './moge3.js';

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

async function load(want) {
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

  const man = await (await fetch(new URL('model/manifest.json', base))).json();
  const cache = await openCache(`moge3-${man.format}-${man.packedBytes}`);
  const graphs = {};
  const packed = new Uint8Array(man.packedBytes);
  const total = man.packedBytes;
  let got = 0, fromCache = 0, lastPost = 0;
  const tick = (n, cached) => {
    got += n;
    if (cached) fromCache += n;
    const now = performance.now();
    if (now - lastPost > 100 || got === total) { lastPost = now; post({ type: 'progress', phase: 'download', loaded: got, total, cached: fromCache }); }
  };
  for (const key of ['dense', 'refiner']) {
    graphs[key] = new Uint8Array(man.models[key].graphBytes);
    await fetchInto(new URL('model/' + man.models[key].graph, base).href, graphs[key], 0, () => {}, null);
  }
  // chunk offsets in the packed blob
  const offs = [];
  man.chunks.reduce((o, c) => (offs.push(o), o + c.bytes), 0);
  let next = 0;
  const lane = async () => {
    while (next < man.chunks.length) {
      const i = next++;
      const c = man.chunks[i], url = new URL(c.asset ? '/_blob/' + c.asset : 'model/' + c.file, base).href;
      const n = await fetchInto(url, packed, offs[i], tick, cache);
      if (n !== man.chunks[i].bytes) throw new Error(`Weight file ${man.chunks[i].file} arrived incomplete (${n} of ${man.chunks[i].bytes} bytes); reload to retry`);
    }
  };
  await Promise.all([lane(), lane(), lane()]);
  const tDownload = performance.now() - t0;

  const names = { dense: 'DINOv2 encoder + heads', refiner: 'sparse 3D refiner' };
  model = await M.MoGe3.create(ort, man, graphs, packed, ep, {
    onStage: (what, key) => post({ type: 'progress', phase: what, model: key, label: (what === 'decode' ? 'Unpacking ' : ep === 'webgpu' ? 'Building GPU program for ' : 'Building CPU program for ') + names[key] }),
    options: { logSeverityLevel: 3 },
  });
  post({ type: 'ready', ep, gpu, threads: ort.env.wasm.numThreads, seconds: (performance.now() - t0) / 1000, downloadSeconds: tDownload / 1000, cachedBytes: fromCache });
}

async function run({ rgba, width, height, tokens, steps, fovX }) {
  const raw = await model.infer(new Uint8Array(rgba), width, height, {
    numTokens: tokens,
    steps,
    onStage: (text, i) => post({ type: 'stage', text, i }),
  });
  post({ type: 'stage', text: 'Recovering focal length and depth shift', i: 2 + steps });
  const t = performance.now();
  const depth = [], intrinsics = [], fov = [], shift = [];
  let maskBin = null;
  for (let s = 0; s <= steps; s++) {
    const r = M.finalize(raw, raw.logzSteps[s], { fovX });
    depth.push(r.depth); intrinsics.push(r.intrinsics); fov.push(r.fov); shift.push(r.shift);
    if (!maskBin) { maskBin = new Uint8Array(r.mask.length); for (let i = 0; i < maskBin.length; i++) maskBin[i] = raw.maskProb[i] > 0.5 ? 1 : 0; }
  }
  raw.time.post = performance.now() - t;
  const res = {
    type: 'result', W: raw.W, H: raw.H, bh: raw.bh, bw: raw.bw, tokens, steps, ep,
    depth, maskBin, normal: raw.normal, intrinsics, fov, shift, metricScale: raw.metricScale, time: raw.time,
  };
  post(res, [...depth.map((d) => d.buffer), maskBin.buffer, raw.normal.buffer]);
}

onmessage = async (e) => {
  const msg = e.data;
  if (busy) return post({ type: 'error', message: 'Still busy with the previous request.' });
  busy = true;
  try {
    if (msg.type === 'load') await load(msg.ep);
    else if (msg.type === 'run') await run(msg);
  } catch (err) {
    post({ type: 'error', message: String((err && err.message) || err), during: msg.type });
  } finally {
    busy = false;
  }
};
