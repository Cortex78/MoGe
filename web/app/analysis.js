// The Analysis window: runs one photo or a batch through every model, resolution and refinement pass the
// person picks, measures each result, and writes a comparison review that can be saved as HTML, CSV or JSON.
// Each model is loaded once (in its own worker, highest first); each photo x resolution is one 5-pass run,
// which gives passes 0 to 5. The worker measures the full-resolution maps and sends back a sample grid that
// all runs of a photo share; the page compares runs on that grid.
import { MAX_PASSES, gridSize, gridIndex, compareGrid, meanOf, pareto } from './metrics.js';
import { readDepth, U16_UNITS } from './depthio.js';
import { openCheckpoint, fileSource } from './ckpt.js';
import { bufferNeed } from './moge3.js';

const P = MAX_PASSES;
const MODELS = [
  { k: 'vitg', name: 'ViT-G · full', long: 'ViT-Giant, official weights (32-bit)', arch: 'vitg' },
  { k: 'vitl', name: 'ViT-L · full', long: 'ViT-Large, official weights (32-bit)', arch: 'vitl' },
  { k: 'int8', name: 'ViT-L · 8-bit', long: 'ViT-Large, hosted 8-bit weights' },
];
const MNAME = Object.fromEntries(MODELS.map((m) => [m.k, m.name]));
const PARTNER = { int8: 'vitl', vitl: 'vitg' };  // pairs compared setting by setting
const STEM_SUFFIX = /([._-](depth|dpt|gt|groundtruth|ground_truth|d))+$/i;

let api, $, esc, nf, RES, RESNAME;
const A = {
  mode: 'single', batch: [], gt1: null, files: { vitg: null, vitl: null }, models: new Set(['vitg', 'vitl', 'int8']), warmTouched: false, res: new Set(),
  job: null, plan: null, runs: [], skips: [], pairs: [], photos: [], modelInfo: {},
  v: { model: null, photo: 'mean', metric: 'topAbsRel', cell: null, acc: 'top', pass: P }, view: 'setup', dirty: false,
};

// ---------------------------------------------------------------- formatting
const pctf = (x) => { if (!Number.isFinite(x)) return '–'; const v = x * 100; return (v === 0 ? '0' : v < 0.01 ? '<0.01' : v < 1 ? v.toFixed(3) : v < 10 ? v.toFixed(2) : v.toFixed(1)) + '%'; };
const degf = (x) => (Number.isFinite(x) ? (x < 0.1 ? x.toFixed(3) : x < 10 ? x.toFixed(2) : x.toFixed(1)) + '°' : '–');
const secf = (ms) => { if (!Number.isFinite(ms)) return '–'; const s = ms / 1000; return s < 10 ? s.toFixed(1) + ' s' : s < 120 ? s.toFixed(0) + ' s' : `${Math.floor(s / 60)} min ${String(Math.round(s % 60)).padStart(2, '0')} s`; };
const mf = (x, d = 3) => (Number.isFinite(x) ? x.toFixed(d) : '–');
const shareF = (x) => (Number.isFinite(x) ? (x * 100).toFixed(x > 0.999 && x < 1 ? 2 : 1) + '%' : '–');
const pctTick = (v, step) => `${(v * 100).toFixed(Math.min(4, Math.max(0, Math.ceil(-Math.log10(step * 100) - 1e-9))))}%`;
const tokName = (t) => `${RESNAME[t] || nf.format(t)} · ${nf.format(t)}`;
const stemOf = (n) => String(n || '').replace(/\.[^.]+$/, '').toLowerCase();

/** Every number the review can show: key, label, formatter, scale for the heat map, and which way is better. */
const METRICS = [
  { k: 'topAbsRel', g: 'Against the overall reference', label: 'Depth difference from the overall reference (AbsRel)', f: pctf, log: true, low: true },
  { k: 'topNormals', g: 'Against the overall reference', label: 'Normal angle to the overall reference (mean)', f: degf, log: true, low: true },
  { k: 'refAbsRel', g: "Against the model's own highest setting", label: "Depth difference from this model's highest setting (AbsRel)", f: pctf, log: true, low: true },
  { k: 'refD101', g: "Against the model's own highest setting", label: 'Pixels within 1% of the highest setting', f: shareF, low: false },
  { k: 'refNormals', g: "Against the model's own highest setting", label: 'Normal angle to the highest setting (mean)', f: degf, log: true, low: true },
  { k: 'refFov', g: "Against the model's own highest setting", label: 'Field-of-view difference from the highest setting', f: degf, log: true, low: true },
  { k: 'gtAbsRel', g: 'Against ground truth', label: 'Error against ground truth (AbsRel)', f: pctf, low: true },
  { k: 'gtD125', g: 'Against ground truth', label: 'Pixels within 25% of ground truth (δ < 1.25)', f: shareF, low: false },
  { k: 'gtRmse', g: 'Against ground truth', label: 'RMSE against ground truth (m)', f: (x) => mf(x, 3), low: true },
  { k: 'gtAbsRelAligned', g: 'Against ground truth', label: 'Error after median scale alignment (AbsRel)', f: pctf, low: true },
  { k: 'gtD105Aligned', g: 'Against ground truth', label: 'Pixels within 5% after alignment', f: shareF, low: false },
  { k: 'change', g: 'Relative', label: 'Change from the previous pass (mean |Δ log depth|)', f: pctf, log: true, low: true },
  { k: 'prevAbsRel', g: 'Relative', label: 'Difference from the next-higher resolution (AbsRel)', f: pctf, log: true, low: true },
  { k: 'consist', g: 'Relative', label: 'Normal consistency: depth surface vs normal head (median)', f: degf, low: true },
  { k: 'edges', g: 'Relative', label: 'Depth-edge pixels (mesh tears at rtol 0.04)', f: shareF, low: null },
  { k: 'ms', g: 'Run', label: 'Time for this many passes', f: secf, log: true, low: true },
  { k: 'fovX', g: 'Run', label: 'Horizontal field of view', f: degf, low: null },
  { k: 'median', g: 'Run', label: 'Median depth (m)', f: (x) => mf(x, 3), low: null },
];
const MET = Object.fromEntries(METRICS.map((m) => [m.k, m]));

// ---------------------------------------------------------------- setup
export function initAnalysis(a) {
  api = a; ({ $, esc, nf, RES } = a);
  RESNAME = Object.fromEntries(RES.map(([l, t]) => [t, l]));
  for (const [, t] of RES) A.res.add(t);
  const body = $('w-analysis').querySelector('.body');
  body.innerHTML = `
  <div class="a-head"><span class="seg" id="a-tabs"><button data-v="setup" aria-pressed="true">Setup</button><button data-v="review" aria-pressed="false">Review</button></span>
    <span class="status" id="a-runline"></span></div>
  <div id="a-setup">
    <div class="slab" style="margin-top:6px">Photos</div>
    <span class="seg" id="a-mode"><button data-m="single" aria-pressed="true">Single photo</button><button data-m="batch" aria-pressed="false">Batch</button></span>
    <div id="a-single">
      <div class="thumb"><img id="a-thumb" alt=""><span id="a-photo"></span></div>
      <div class="row"><label class="btn" id="a-gt1-pick">Ground truth (optional)<input type="file" id="a-gt1" hidden></label><span class="a-gtl" id="a-gt1-l"></span></div>
    </div>
    <div id="a-batch" hidden>
      <div class="row"><label class="btn">Add photos<input type="file" id="a-photos" accept="image/*" multiple hidden></label><label class="btn">Add ground truth<input type="file" id="a-gts" multiple hidden></label><button class="btn ghost" id="a-cur">Add the current photo</button><button class="btn ghost" id="a-clear">Clear</button></div>
      <p class="note">Depth files pair with photos by name: <code>room.jpg</code> takes <code>room.exr</code>, <code>room_depth.png</code> or <code>room-gt.tiff</code>.</p>
      <div class="a-list" id="a-list"></div>
    </div>
    <p class="note">Ground truth: a measured depth map of the same view, in metres (EXR, float TIFF, NPY, PFM) or 16-bit integers (PNG, TIFF, NPY) in the unit chosen here. Any size; zero means no measurement.</p>
    <div class="row"><span class="lab">16-bit unit</span><select id="a-u16"><option value="mm">millimetres</option><option value="kitti">1/256 m (KITTI)</option><option value="dmm">0.1 mm</option><option value="m">metres</option></select></div>
    <div class="slab">Models</div>
    <div class="a-models" id="a-models"></div>
    <input type="file" id="a-ckpt" accept=".pt,.pth" multiple hidden>
    <div class="slab">Resolutions</div>
    <div class="a-res" id="a-res"></div>
    <p class="note">Every run makes 5 refinement passes, so passes 0 to 5 are all measured. A resolution a model's GPU cannot hold is skipped and listed.</p>
    <div class="slab">Options</div>
    <label class="chk"><input type="checkbox" id="a-full"> Output at the photo's size (as the official code)</label>
    <label class="chk"><input type="checkbox" id="a-warm" checked> Warm-up run before each timed run (fair times; takes longer)</label>
    <p class="note" id="a-plan"></p>
    <div class="row"><button class="btn pri" id="a-start">Start analysis</button><button class="btn" id="a-stop" hidden>Stop</button></div>
    <div class="prog" id="a-prog" hidden><i></i></div>
    <div class="status" id="a-status"></div>
    <ol class="a-log" id="a-log"></ol>
  </div>
  <div id="a-review" hidden></div>`;
  $('a-full').checked = api.full();
  $('a-res').innerHTML = RES.map(([l, t]) => `<label class="chk"><input type="checkbox" data-t="${t}" checked> ${l} <em>${nf.format(t)}</em></label>`).join('');
  $('a-tabs').onclick = (e) => { const b = e.target.closest('button'); if (b) setView(b.dataset.v); };
  $('a-mode').onclick = (e) => { const b = e.target.closest('button'); if (!b || A.job) return; A.mode = b.dataset.m; syncSetup(); };
  $('a-res').onchange = (e) => { const t = +e.target.dataset.t; if (e.target.checked) A.res.add(t); else A.res.delete(t); syncSetup(); };
  $('a-models').onchange = (e) => { const k = e.target.dataset.k; if (!k) return; if (e.target.checked) A.models.add(k); else A.models.delete(k); syncSetup(); };
  $('a-models').onclick = (e) => { if (e.target.closest('[data-pick]') && !A.job) $('a-ckpt').click(); };
  $('a-ckpt').onchange = async () => { const fs = [...$('a-ckpt').files]; $('a-ckpt').value = ''; for (const f of fs) await addCheckpoint(f); };
  $('a-gt1').onchange = async () => { const f = $('a-gt1').files[0]; $('a-gt1').value = ''; if (f) { A.gt1 = { file: f, info: null, err: null }; await checkGt(A.gt1); syncSetup(); } };
  $('a-gt1-l').onclick = (e) => { if (e.target.closest('[data-rm]')) { A.gt1 = null; syncSetup(); } };
  $('a-photos').onchange = async () => { const fs = [...$('a-photos').files]; $('a-photos').value = ''; for (const f of fs) await addPhoto(f, f.name); syncSetup(); };
  $('a-gts').onchange = async () => { const fs = [...$('a-gts').files]; $('a-gts').value = ''; for (const f of fs) await addGt(f); syncSetup(); };
  $('a-cur').onclick = async () => { const c = api.current(); if (c) { A.batch.push({ name: c.name || 'Current photo', rgba: c.rgba, w: c.w, h: c.h, thumb: c.thumb, gt: null }); pairGts(); syncSetup(); } };
  $('a-clear').onclick = () => { if (!A.job) { A.batch = []; syncSetup(); } };
  $('a-list').onclick = (e) => { const b = e.target.closest('[data-rm]'); if (b && !A.job) { A.batch.splice(+b.dataset.rm, 1); syncSetup(); } };
  $('a-u16').onchange = async () => { for (const g of [A.gt1, ...A.batch.map((p) => p.gt)]) if (g) await checkGt(g); syncSetup(); };
  $('a-warm').onchange = () => { A.warmTouched = true; syncSetup(); };
  $('a-full').onchange = () => syncSetup();
  $('a-start').onclick = start;
  $('a-stop').onclick = stop;
  tipInit();
  syncSetup();
}

/** Called when the window opens: pick up the current photo and any model.pt kept or chosen elsewhere. */
export function refreshAnalysis() {
  for (const s of api.stored()) if (!A.files[s.arch]) { A.files[s.arch] = { file: s.file, how: 'kept in this browser' }; }
  const ck = api.picked();
  if (ck && !Object.values(A.files).some((x) => x && x.file === ck)) addCheckpoint(ck);
  if (!A.job) {
    $('a-full').checked = api.full();
    if (!A.warmTouched) $('a-warm').checked = api.hasGpu() && api.ep() !== 'wasm';  // on the CPU there are no GPU programs to build first
  }
  syncSetup();
  if (A.view === 'review') renderReview();
}

async function addCheckpoint(f) {
  try {
    const ck = await openCheckpoint(fileSource(f));
    const arch = { dinov2_vitl14: 'vitl', dinov2_vitg14: 'vitg' }[ck.config?.encoder?.backbone];
    if (!arch) throw new Error('not a MoGe-3 ViT-L or ViT-G checkpoint');
    A.files[arch] = { file: f, how: `${f.name}, ${(f.size / 1e9).toFixed(2)} GB` };
    A.models.add(arch);
    $('a-status').className = 'status'; $('a-status').textContent = `${f.name}: ${arch === 'vitg' ? 'ViT-Giant' : 'ViT-Large'} weights.`;
  } catch (e) {
    $('a-status').className = 'status err'; $('a-status').textContent = `${f.name} cannot be used: ${e.message}.`;
  }
  syncSetup();
}

async function addPhoto(file, name) {
  try {
    const bmp = await createImageBitmap(file);
    const k = Math.min(1, api.MAXPX / Math.max(bmp.width, bmp.height));
    const c = document.createElement('canvas'), s = 120 / Math.max(bmp.width, bmp.height);
    c.width = Math.max(1, Math.round(bmp.width * s)); c.height = Math.max(1, Math.round(bmp.height * s));
    c.getContext('2d').drawImage(bmp, 0, 0, c.width, c.height);
    A.batch.push({ name, file, w: Math.round(bmp.width * k), h: Math.round(bmp.height * k), thumb: c.toDataURL('image/jpeg', 0.7), gt: null });
    bmp.close?.();
    pairGts();
  } catch { $('a-status').className = 'status err'; $('a-status').textContent = `${name} could not be read as an image.`; }
}

const pendingGts = [];
async function addGt(file) {
  const g = { file, info: null, err: null };
  await checkGt(g);
  pendingGts.push(g);
  pairGts();
}
function pairGts() {
  for (const g of pendingGts) {
    const gs = stemOf(g.file.name), bare = gs.replace(STEM_SUFFIX, '');
    const p = A.batch.find((x) => stemOf(x.name) === gs) || A.batch.find((x) => stemOf(x.name) === bare);
    if (p) { p.gt = g; g.paired = true; }
  }
  for (let i = pendingGts.length - 1; i >= 0; i--) if (pendingGts[i].paired) pendingGts.splice(i, 1);
}

async function checkGt(g) {
  try {
    const d = await readDepth(g.file, { u16: $('a-u16').value });
    let n = 0; const vals = [];
    const st = Math.max(1, Math.floor(d.data.length / 200000));
    for (let i = 0; i < d.data.length; i++) { const v = d.data[i]; if (v > 0 && v < Infinity) { n++; if (i % st === 0) vals.push(v); } }
    vals.sort((a, b) => a - b);
    g.info = { W: d.W, H: d.H, format: d.format, valid: n / d.data.length, lo: vals[Math.floor(vals.length * 0.02)], mid: vals[vals.length >> 1], hi: vals[Math.floor(vals.length * 0.98)] };
    g.err = n ? null : 'no valid depth values';
  } catch (e) { g.info = null; g.err = e.message; }
}
const gtLine = (g, w, h) => {
  if (!g) return '';
  if (g.err) return `<span class="err">${esc(g.file.name)}: ${esc(g.err)}</span>`;
  if (!g.info) return `${esc(g.file.name)}: reading…`;
  const i = g.info, ar = w && h ? Math.abs(i.W / i.H - w / h) / (w / h) : 0;
  return `${esc(g.file.name)} · ${esc(i.format)} · ${i.W} × ${i.H} · ${(i.valid * 100).toFixed(0)}% measured · ${mf(i.lo, 2)}–${mf(i.hi, 2)} m${ar > 0.02 ? ' · <span class="err">aspect ratio differs from the photo</span>' : ''}`;
};

function modelAvail(m) {
  if (m.k === 'int8') return { ok: true, how: 'downloaded with the page, kept by the browser' };
  const f = A.files[m.k];
  if (m.k === 'vitg' && !api.hasGpu()) return { ok: false, how: 'needs WebGPU, which this browser does not offer' };
  if (m.k === 'vitg' && api.ep() === 'wasm') return { ok: false, how: 'needs WebGPU; the Model window is set to WebAssembly' };
  return f ? { ok: true, how: f.how } : { ok: false, how: `choose microsoft/moge-3-${m.k}/model.pt` };
}

function photosForPlan() {
  if (A.mode === 'single') {
    const c = api.current();
    return c ? [{ name: c.name || 'Photo', rgba: c.rgba, w: c.w, h: c.h, thumb: c.thumb, gt: A.gt1 && !A.gt1.err ? A.gt1 : null }] : [];
  }
  return A.batch.map((p) => ({ ...p, gt: p.gt && !p.gt.err ? p.gt : null }));
}

function syncSetup() {
  for (const b of $('a-mode').children) b.setAttribute('aria-pressed', b.dataset.m === A.mode);
  $('a-single').hidden = A.mode !== 'single'; $('a-batch').hidden = A.mode !== 'batch';
  const c = api.current();
  $('a-thumb').src = c?.thumb || ''; $('a-thumb').hidden = !c;
  $('a-photo').textContent = c ? `${c.name || 'Photo'} · ${c.w} × ${c.h}` : 'No photo yet: choose one in the Photo window.';
  $('a-gt1-l').innerHTML = A.gt1 ? `${gtLine(A.gt1, c?.w, c?.h)} <button class="btn ghost" data-rm="1">Remove</button>` : '';
  $('a-list').innerHTML = A.batch.map((p, i) => `<div class="a-item"><img src="${esc(p.thumb)}" alt=""><span><b>${esc(p.name)}</b> · ${p.w} × ${p.h}<br><small>${p.gt ? gtLine(p.gt, p.w, p.h) : 'no ground truth'}</small></span><button class="btn ghost" data-rm="${i}" aria-label="Remove ${esc(p.name)}">×</button></div>`).join('')
    + (pendingGts.length ? `<p class="note">Not paired with a photo: ${pendingGts.map((g) => esc(g.file.name)).join(', ')}</p>` : '');
  $('a-models').innerHTML = MODELS.map((m) => {
    const av = modelAvail(m), on = av.ok && A.models.has(m.k);
    return `<div class="a-model"><label class="chk"><input type="checkbox" data-k="${m.k}" ${on ? 'checked' : ''} ${av.ok && !A.job ? '' : 'disabled'}><i style="--c:var(--m-${m.k})"></i><b>${m.name}</b></label><small>${esc(av.how)}</small>${m.k !== 'int8' && !A.files[m.k] ? `<button class="btn ghost" data-pick="1">Choose model.pt</button>` : ''}</div>`;
  }).join('');
  for (const x of $('a-res').querySelectorAll('input')) x.disabled = !!A.job;
  const plan = makePlan();
  A.plan = plan;
  $('a-plan').innerHTML = plan.msg;
  $('a-start').disabled = !plan.ok || !!A.job;
  $('a-start').hidden = !!A.job; $('a-stop').hidden = !A.job;
}

function makePlan() {
  const models = MODELS.filter((m) => A.models.has(m.k) && modelAvail(m).ok);
  const photos = photosForPlan(), tokens = [...A.res].sort((a, b) => b - a);
  const runs = models.length * photos.length * tokens.length;
  let msg;
  if (!photos.length) msg = A.mode === 'single' ? 'Choose a photo in the Photo window first.' : 'Add photos to the batch.';
  else if (!models.length) msg = 'Choose at least one model.';
  else if (!tokens.length) msg = 'Choose at least one resolution.';
  else {
    const gts = photos.filter((p) => p.gt).length;
    msg = `<b>${runs} run${runs > 1 ? 's' : ''}</b>: ${models.length} model${models.length > 1 ? 's' : ''} × ${photos.length} photo${photos.length > 1 ? 's' : ''} × ${tokens.length} resolution${tokens.length > 1 ? 's' : ''}, each measured at passes 0 to 5 (${runs * (P + 1)} results). `
      + `${gts ? `${gts} photo${gts > 1 ? 's have' : ' has'} ground truth. ` : 'No ground truth: the review uses the highest setting and relative measures. '}`
      + `Backend: ${api.ep() === 'wasm' || !api.hasGpu() ? 'WebAssembly (CPU): expect minutes per run' : 'WebGPU'}. The model in the Model window is unloaded while the analysis runs.`;
  }
  return { ok: runs > 0, models, photos, tokens, runs, msg };
}

// ---------------------------------------------------------------- running
function setView(v) {
  A.view = v;
  for (const b of $('a-tabs').children) b.setAttribute('aria-pressed', b.dataset.v === v);
  $('a-setup').hidden = v !== 'setup'; $('a-review').hidden = v !== 'review';
  $('w-analysis').querySelector('.body').scrollTop = 0;
  if (v === 'review') renderReview();
}

function stop() {
  const j = A.job;
  if (!j) return;
  j.stop = true;
  try { j.worker?.terminate(); } catch { /* gone */ }
  j.reject?.(Object.assign(new Error('Stopped'), { stopped: true }));
  status('Stopping…');
}
const status = (t, err = false) => { $('a-status').className = 'status' + (err ? ' err' : ''); $('a-status').textContent = t; };
const logLine = (html) => { const li = document.createElement('li'); li.innerHTML = html; $('a-log').prepend(li); };

function call(w, msg, transfer, note) {
  return new Promise((resolve, reject) => {
    A.job.reject = reject;
    w.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'ready' || m.type === 'analysis') resolve(m);
      else if (m.type === 'error') reject(new Error(m.message));
      else if (m.type === 'progress') note(m.phase === 'download' || m.phase === 'build' ? `${m.phase === 'download' ? 'downloading' : 'reading'} weights ${(100 * m.loaded / m.total).toFixed(0)}%` : (m.label || '').toLowerCase());
      else if (m.type === 'stage') note(m.text.toLowerCase());
    };
    w.onerror = (e) => reject(new Error(e.message || 'the worker stopped'));
    w.postMessage(msg, transfer);
  });
}

async function pixelsOf(ph) {
  if (ph.rgba) return { rgba: ph.rgba, w: ph.w, h: ph.h };
  const bmp = await createImageBitmap(ph.file);
  const c = document.createElement('canvas'); c.width = ph.w; c.height = ph.h;
  const x = c.getContext('2d', { willReadFrequently: true }); x.imageSmoothingQuality = 'high'; x.drawImage(bmp, 0, 0, ph.w, ph.h);
  bmp.close?.();
  return { rgba: x.getImageData(0, 0, ph.w, ph.h).data, w: ph.w, h: ph.h };
}

const WEIGHT = { vitg: 4.2, vitl: 1, int8: 1 };
async function start() {
  const plan = makePlan();
  if (!plan.ok || A.job) return;
  api.suspend();
  const warm = $('a-warm').checked, full = $('a-full').checked, ep = api.ep(), u16 = $('a-u16').value;
  // the sample grid every run of a photo is compared on: about 4 million samples in all (6 passes each, about
  // 100 MB), at most 300 thousand per photo; per-run measures and ground truth use every pixel regardless
  const px = Math.min(3e5, Math.max(2e4, 4e6 / plan.runs));
  A.photos = plan.photos.map((p, i) => ({ i, name: p.name, w: p.w, h: p.h, thumb: p.thumb, gtName: p.gt?.file.name || null, gtFormat: p.gt?.info?.format || null, grid: gridSize(p.w, p.h, px), src: p }));
  A.runs = []; A.skips = []; A.pairs = []; A.modelInfo = {};
  A.settings = { warm, full, ep, u16, tokens: plan.tokens, models: plan.models.map((m) => m.k), mode: A.mode, started: new Date().toISOString() };
  A.v = { model: plan.models[0].k, photo: plan.photos.length > 1 ? 'mean' : 0, metric: 'topAbsRel', cell: null, acc: plan.photos.some((p) => p.gt) ? 'gt' : 'top', pass: P };
  const job = A.job = { stop: false, t0: performance.now(), done: 0, wDone: 0, msDone: 0, worker: null, reject: null };
  const weight = (m, t) => WEIGHT[m] * t * (warm ? 1.35 : 1);
  job.wTotal = plan.models.reduce((a, m) => a + plan.photos.length * plan.tokens.reduce((b, t) => b + weight(m.k, t), 0), 0);
  $('a-log').innerHTML = ''; $('a-prog').hidden = false; $('a-prog').firstElementChild.style.width = '0%';
  syncSetup();
  const tick = setInterval(() => runline(), 1000);
  let cur = '';
  const note = (t) => { status(`${cur}: ${t}`); };
  try {
    for (const m of plan.models) {
      if (job.stop) break;
      let w = null, ready = null;
      const load = async () => {
        w = job.worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
        cur = `Loading ${m.name}`;
        const t0 = performance.now();
        ready = await call(w, { type: 'load', ep, file: m.k === 'int8' ? null : A.files[m.k].file }, [], note);
        A.modelInfo[m.k] = { ep: ready.ep, gpu: ready.gpu?.name || null, precision: ready.precision, loadS: (performance.now() - t0) / 1000, threads: ready.threads };
      };
      try { await load(); } catch (e) {
        if (job.stop) break;
        A.modelInfo[m.k] = { error: e.message };
        logLine(`<b>${m.name}</b> could not load: ${esc(e.message)}`);
        w?.terminate(); continue;
      }
      logLine(`<b>${m.name}</b> loaded in ${A.modelInfo[m.k].loadS.toFixed(0)} s on ${ready.ep === 'webgpu' ? 'WebGPU' : 'WebAssembly'}`);
      const limit = ready.ep === 'webgpu' && ready.gpu ? Math.min(ready.gpu.maxBinding, ready.gpu.maxBuffer) : Infinity;
      for (const ph of A.photos) {
        if (job.stop) break;
        const img = await pixelsOf(ph.src);
        let gt = null;
        if (ph.src.gt) {
          try {
            gt = await readDepth(ph.src.gt.file, { u16 });
            if (!ph.gtGrid) { const gi = gridIndex(gt.W, gt.H, ph.grid.gw, ph.grid.gh); ph.gtGrid = Float32Array.from(gi, (i) => gt.data[i]); }
          } catch (e) { logLine(`Ground truth for ${esc(ph.name)} could not be read: ${esc(e.message)}`); }
        }
        for (const t of plan.tokens) {
          if (job.stop) break;
          const need = bufferNeed(ready, t);
          if (need > limit) {
            A.skips.push({ model: m.k, photo: ph.i, tokens: t, why: `needs a ${(need / 2 ** 20).toFixed(0)} MB GPU buffer; this GPU allows ${(limit / 2 ** 20).toFixed(0)} MB` });
            job.wDone += weight(m.k, t); continue;
          }
          cur = `${m.name} · ${A.photos.length > 1 ? `photo ${ph.i + 1}/${A.photos.length} · ` : ''}${tokName(t)} tokens`;
          note('starting');
          const rgba = new Uint8ClampedArray(img.rgba).buffer;
          const msg = { type: 'analyze', rgba, width: img.w, height: img.h, tokens: t, steps: P, fovX: null, full, warm, grid: ph.grid, gt: gt ? { W: gt.W, H: gt.H, data: gt.data.slice() } : null };
          const t0 = performance.now();
          try {
            const res = await call(w, msg, [rgba, ...(msg.gt ? [msg.gt.data.buffer] : [])], note);
            addRun(m.k, ph, t, res);
            logLine(`<b>${m.name}</b> · ${esc(ph.name)} · ${tokName(t)}: ${secf(res.time.total + res.time.post)} for 5 passes`);
            job.msDone += performance.now() - t0;
          } catch (e) {
            if (job.stop) break;
            A.skips.push({ model: m.k, photo: ph.i, tokens: t, why: e.message });
            logLine(`<b>${m.name}</b> · ${esc(ph.name)} · ${tokName(t)} failed: ${esc(e.message)}`);
            w.terminate();
            try { await load(); } catch (e2) { A.modelInfo[m.k].error = e2.message; logLine(`<b>${m.name}</b> could not reload: ${esc(e2.message)}`); break; }
          }
          job.done++; job.wDone += weight(m.k, t);
          $('a-prog').firstElementChild.style.width = `${(100 * job.wDone / job.wTotal).toFixed(1)}%`;
          A.dirty = true;
          if (A.view === 'review') renderReview();
        }
      }
      try { w.terminate(); } catch { /* gone */ }
    }
  } finally {
    clearInterval(tick);
    const stopped = job.stop, n = A.runs.length;
    A.job = null;
    api.resume();
    $('a-prog').hidden = true;
    status(stopped ? `Stopped after ${n} run${n === 1 ? '' : 's'}. The review covers what finished.` : `Done: ${n} run${n === 1 ? '' : 's'} in ${secf(performance.now() - job.t0)}${A.skips.length ? `, ${A.skips.length} skipped` : ''}.`);
    A.settings.seconds = (performance.now() - job.t0) / 1000;
    runline();
    syncSetup();
    if (n) setView('review');
  }
}

function runline() {
  const j = A.job;
  if (!j) { $('a-runline').textContent = A.runs.length ? `${A.runs.length} runs measured` : ''; return; }
  const el = performance.now() - j.t0;
  let eta = '';
  if (j.wDone > 0 && j.msDone > 0) eta = ` · about ${secf((el / j.wDone) * (j.wTotal - j.wDone))} left`;
  $('a-runline').textContent = `Running · ${secf(el)}${eta}`;
}

function sum(c) {
  if (!c) return null;
  return { absRel: c.depth?.absRel, d101: c.depth?.d101, d105: c.depth?.d105, rmse: c.depth?.rmse, aligned: c.depth?.absRelAligned, normals: c.normals?.mean, iou: c.iou };
}
function addRun(model, ph, tokens, r) {
  const run = { model, photo: ph.i, tokens, W: r.W, H: r.H, nativeW: r.nativeW, nativeH: r.nativeH, bh: r.bh, bw: r.bw, time: r.time, metricScale: r.metricScale, mask: r.mask, passes: r.passes, grid: r.grid, measureMs: r.measureMs, cmp: { ref: [], top: [], prev: [] } };
  const same = A.runs.filter((x) => x.photo === ph.i);
  const ref = same.find((x) => x.model === model) || run;   // highest resolution this model ran on this photo
  const top = same[0] || run;                                 // highest setting of the first model that ran
  const prev = same.filter((x) => x.model === model && x.tokens > tokens).sort((a, b) => a.tokens - b.tokens)[0] || null;
  run.refOf = { model: ref.model, tokens: ref.tokens }; run.topOf = { model: top.model, tokens: top.tokens }; run.prevOf = prev ? prev.tokens : null;
  for (let p = 0; p <= P; p++) {
    run.cmp.ref[p] = { ...sum(compareGrid(run.grid, ref.grid, p, P)), fov: Math.abs(r.passes[p].fovX - ref.passes[P].fovX) };
    run.cmp.top[p] = top === ref ? run.cmp.ref[p] : { ...sum(compareGrid(run.grid, top.grid, p, P)), fov: Math.abs(r.passes[p].fovX - top.passes[P].fovX) };
    run.cmp.prev[p] = prev ? sum(compareGrid(run.grid, prev.grid, p, p)) : null;
  }
  const partner = same.find((x) => x.model === PARTNER[model] && x.tokens === tokens);
  if (partner) {
    for (let p = 0; p <= P; p++) A.pairs.push({ a: model, b: partner.model, photo: ph.i, tokens, pass: p, ...sum(compareGrid(run.grid, partner.grid, p, p)), fov: Math.abs(r.passes[p].fovX - partner.passes[p].fovX) });
  }
  A.runs.push(run);
}

// ---------------------------------------------------------------- rows (one per run x pass, plus means over photos)
function rowOf(run, p) {
  const q = run.passes[p], ref = run.cmp.ref[p], top = run.cmp.top[p], prev = run.cmp.prev[p], gt = q.gt;
  return {
    model: run.model, photo: run.photo, tokens: run.tokens, pass: p, ms: q.ms, fovX: q.fovX, median: q.median, valid: q.valid, edges: q.edges,
    consist: q.consist?.median, change: q.change?.mean,
    refAbsRel: ref?.absRel, refD101: ref?.d101, refNormals: ref?.normals, refFov: ref?.fov,
    topAbsRel: top?.absRel, topNormals: top?.normals, topFov: top?.fov,
    prevAbsRel: prev?.absRel,
    gtAbsRel: gt?.absRel, gtD125: gt?.d125, gtRmse: gt?.rmse, gtRmseLog: gt?.rmseLog, gtAbsRelAligned: gt?.absRelAligned, gtD105Aligned: gt?.d105Aligned, gtScale: gt?.scale,
  };
}
const NUM_KEYS = ['ms', 'fovX', 'median', 'valid', 'edges', 'consist', 'change', 'refAbsRel', 'refD101', 'refNormals', 'refFov', 'topAbsRel', 'topNormals', 'topFov', 'prevAbsRel', 'gtAbsRel', 'gtD125', 'gtRmse', 'gtRmseLog', 'gtAbsRelAligned', 'gtD105Aligned', 'gtScale'];
/** Rows for one model and one photo (index) or the mean over photos ('mean'). */
function rows(model, photo) {
  const out = [];
  const runs = A.runs.filter((r) => r.model === model && (photo === 'mean' || r.photo === photo));
  const toks = [...new Set(runs.map((r) => r.tokens))].sort((a, b) => b - a);
  for (const t of toks) for (let p = 0; p <= P; p++) {
    const rs = runs.filter((r) => r.tokens === t).map((r) => rowOf(r, p));
    if (photo !== 'mean' || rs.length === 1) { if (rs[0]) out.push({ ...rs[0], n: 1 }); continue; }
    const m = { model, photo: 'mean', tokens: t, pass: p, n: rs.length };
    for (const k of NUM_KEYS) m[k] = meanOf(rs.map((x) => x[k]));
    out.push(m);
  }
  return out;
}
const pairRows = (photo) => {
  const ps = A.pairs.filter((x) => photo === 'mean' || x.photo === photo), out = [];
  for (const key of [...new Set(ps.map((x) => `${x.a}|${x.b}|${x.tokens}|${x.pass}`))]) {
    const g = ps.filter((x) => `${x.a}|${x.b}|${x.tokens}|${x.pass}` === key), [a, b, t, p] = key.split('|');
    out.push({ a, b, tokens: +t, pass: +p, n: g.length, absRel: meanOf(g.map((x) => x.absRel)), d101: meanOf(g.map((x) => x.d101)), normals: meanOf(g.map((x) => x.normals)), fov: meanOf(g.map((x) => x.fov)) });
  }
  return out;
};
const modelsRun = () => MODELS.filter((m) => A.runs.some((r) => r.model === m.k)).map((m) => m.k);

// ---------------------------------------------------------------- findings
function findings() {
  const ph = A.v.photo, out = [];
  const best = (rs, key, cond = () => true) => rs.filter((r) => Number.isFinite(r[key]) && cond(r)).sort((a, b) => a[key] - b[key])[0];
  const setting = (r) => `${tokName(r.tokens)} tokens × ${r.pass} pass${r.pass === 1 ? '' : 'es'}`;
  const all = [];
  for (const k of modelsRun()) {
    const rs = rows(k, ph);
    if (!rs.length) continue;
    all.push(...rs);
    const hi = rs[0].tokens, top = rs.find((r) => r.tokens === hi && r.pass === P);
    const parts = [`<b>${MNAME[k]}</b>: highest setting ${setting(top)} takes ${secf(top.ms)}.`];
    const near = (tol) => best(rs, 'ms', (r) => r.refAbsRel <= tol && !(r.tokens === hi && r.pass === P));
    const f1 = near(0.01), f05 = near(0.005), fast = (f) => `${setting(f)}, ${secf(f.ms)} (${(top.ms / f.ms).toFixed(1)}× faster)`;
    if (f05 && f05 === f1) parts.push(`Within 0.5% of it (AbsRel): ${fast(f05)}.`);
    else {
      if (f1) parts.push(`Within 1% of it (AbsRel): ${fast(f1)}.`);
      if (f05) parts.push(`Within 0.5%: ${fast(f05)}.`);
    }
    const conv = rs.filter((r) => r.tokens === hi && r.pass > 0);
    const settle = conv.find((r) => r.change < 0.001);
    if (settle) parts.push(settle.pass === 1 ? `At the highest resolution the first refinement pass already changes depth by only ${pctf(settle.change)} on average.`
      : `At the highest resolution refinement settles after ${settle.pass - 1} pass${settle.pass === 2 ? '' : 'es'}: pass ${settle.pass} changes depth by only ${pctf(settle.change)} on average.`);
    else if (conv.length) parts.push(`Pass 5 still changes depth by ${pctf(conv[conv.length - 1].change)} on average at the highest resolution.`);
    const g = best(rs, 'gtAbsRel');
    if (g) {
      const ga = best(rs, 'gtAbsRelAligned');
      const near = best(rs, 'ms', (r) => r.gtAbsRel <= g.gtAbsRel * 1.02);
      parts.push(`Closest to ground truth: ${setting(g)}, AbsRel ${pctf(g.gtAbsRel)} (δ<1.25 ${shareF(g.gtD125)}); after scale alignment the best is ${pctf(ga.gtAbsRelAligned)} at ${setting(ga)}.`
        + (near && near !== g ? ` Within 2% of that error: ${setting(near)} in ${secf(near.ms)}.` : ''));
    }
    const c0 = rs.find((r) => r.tokens === hi && r.pass === 0), c5 = top;
    if (c0 && Number.isFinite(c0.consist)) parts.push(`Normal consistency at the highest resolution: ${degf(c0.consist)} before refinement, ${degf(c5.consist)} after 5 passes.`);
    out.push(parts.join(' '));
  }
  const pr = pairRows(ph);
  for (const [a, b, label] of [['int8', 'vitl', '8-bit against full-precision ViT-L'], ['vitl', 'vitg', 'ViT-L against ViT-G']]) {
    const x = pr.filter((r) => r.a === a && r.b === b && r.pass === P).sort((u, v) => v.tokens - u.tokens);
    if (x.length) out.push(`<b>${label}</b>, same setting, 5 passes: depth differs by ${x.map((r) => `${pctf(r.absRel)} at ${RESNAME[r.tokens] || r.tokens}`).join(', ')}; normals by ${degf(meanOf(x.map((r) => r.normals)))} on average; field of view by ${degf(meanOf(x.map((r) => r.fov)))}.`);
  }
  if (A.runs.length) {
    const f = pareto(all, (r) => r.ms, (r) => r.topAbsRel).filter((r) => r.topAbsRel > 0);
    const q = all.filter((r) => r.topAbsRel <= 0.01).sort((u, v) => u.ms - v.ms)[0];
    const topRun = A.runs[0];
    if (q) out.push(`<b>Fastest within 1% of the overall reference</b> (${MNAME[topRun.model]} at ${tokName(topRun.tokens)} tokens × 5 passes): ${MNAME[q.model]} at ${setting(q)}, ${secf(q.ms)}. ${f.length} settings are on the speed / accuracy front (chart below).`);
  }
  if (A.skips.length) out.push(`<b>Skipped:</b> ${A.skips.map((s) => `${MNAME[s.model]} ${RESNAME[s.tokens] || s.tokens}${A.photos.length > 1 ? ` (${esc(A.photos[s.photo].name)})` : ''}: ${esc(s.why)}`).join('; ')}.`);
  return out;
}

// ---------------------------------------------------------------- charts (SVG strings: the page and the saved report share them)
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
function palette(light = false) {
  if (light) return { ink: '#143C6D', ink2: '#2C507C', ink3: '#5B7799', ln: 'rgba(20,60,109,.12)', ln3: 'rgba(20,60,109,.45)', pane: '#ffffff', sig: '#E72E8A', m: { vitg: '#E72E8A', vitl: '#1E7FD0', int8: '#B07800' }, res: ['#84b9f3', '#519ced', '#257de0', '#1b64be', '#14509e', '#0b3670'], hm: ['#eef3fa', '#143C6D'] };
  return { ink: css('--ink'), ink2: css('--ink2'), ink3: css('--ink3'), ln: css('--ln'), ln3: css('--ln3'), pane: css('--pane'), sig: css('--sig'), m: { vitg: css('--m-vitg'), vitl: css('--m-vitl'), int8: css('--m-int8') }, res: css('--res-ramp').split(',').map((s) => s.trim()), hm: [css('--hm0'), css('--hm1')] };
}
function niceTicks(a, b, n = 5) {
  const span = b - a || 1, step0 = 10 ** Math.floor(Math.log10(span / n)), err = span / n / step0;
  const step = step0 * (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1), out = [];
  for (let v = Math.ceil(a / step) * step; v <= b + step * 1e-9; v += step) out.push(+v.toPrecision(12));
  return out;
}
function logTicks(a, b) {
  const out = [];
  for (let e = Math.floor(Math.log10(a)); e <= Math.ceil(Math.log10(b)); e++) for (const m of (Math.log10(b / a) < 2.2 ? [1, 2, 5] : [1])) { const v = m * 10 ** e; if (v >= a * 0.999 && v <= b * 1.001) out.push(v); }
  return out;
}
function scaleOf(type, [d0, d1], [r0, r1]) {
  if (type === 'log') { const l0 = Math.log10(d0), l1 = Math.log10(d1); return (v) => r0 + ((Math.log10(v) - l0) / (l1 - l0 || 1)) * (r1 - r0); }
  return (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);
}
/** Axis domain: log axes snap to quarter decades; linear ones to nice steps, from zero only when asked (bars). */
function domainOf(vals, log, zero = false) {
  const v = vals.filter((x) => Number.isFinite(x) && (!log || x > 0));
  if (!v.length) return log ? [1e-4, 1e-2] : [0, 1];
  let lo = Math.min(...v), hi = Math.max(...v);
  if (log) {
    if (hi / lo < 4) { const m = Math.sqrt(hi * lo); lo = Math.min(lo, m / 2); hi = Math.max(hi, m * 2); }
    return [10 ** (Math.floor(Math.log10(lo) * 4) / 4), 10 ** (Math.ceil(Math.log10(hi) * 4) / 4)];
  }
  if (zero) lo = Math.min(lo, 0);
  if (hi - lo < Math.abs(hi) * 1e-6 || hi === lo) { const d = Math.abs(hi) * 0.05 || 1; lo -= zero ? 0 : d; hi += d; }
  const pad = (hi - lo) * 0.08, t = niceTicks(zero ? lo : lo - pad, hi + pad), step = t.length > 1 ? t[1] - t[0] : hi - lo;
  let a = t[0], b = t[t.length - 1];
  while (a > lo - (zero ? 0 : pad) + 1e-12) a -= step;
  while (b < hi + pad - 1e-12) b += step;
  return [zero ? Math.max(a, Math.min(lo, 0)) : a, b];
}

/**
 * A chart as an SVG string plus hover targets. spec: { w, h, pal, x: {type: 'band'|'lin'|'log', cats|domain, fmt, title},
 * y: {type, domain, fmt, title}, lines: [{name, color, pts: [[x, y]]}], dots: [{name, color, pts: [{x, y, tip}]}],
 * bars: [{name, color, vals}], front: [[x, y]] }
 */
function chart(spec) {
  const { w, h, pal } = spec, L = 70, R = spec.lines?.length ? 104 : 18, T = 12, B = 40;
  const pw = Math.max(40, w - L - R), ph = Math.max(40, h - T - B);
  const X = spec.x, Y = spec.y, o = [], hits = [];
  const xfmt = X.type === 'band' ? (i) => X.cats[i] ?? '' : X.fmt;
  const ys = scaleOf(Y.type, Y.domain, [T + ph, T]);
  let xs, band = 0;
  if (X.type === 'band') { band = pw / X.cats.length; xs = (i) => L + band * (i + 0.5); } else xs = scaleOf(X.type, X.domain, [L, L + pw]);
  const yt = Y.type === 'log' ? logTicks(...Y.domain) : niceTicks(...Y.domain);
  const ytf = Y.tick && Y.type !== 'log' && yt.length > 1 ? (v) => Y.tick(v, yt[1] - yt[0]) : Y.fmt;  // tick labels as precise as the step
  for (const t of yt) { const y = ys(t).toFixed(1); o.push(`<line x1="${L}" x2="${L + pw}" y1="${y}" y2="${y}" stroke="${t === 0 ? pal.ln3 : pal.ln}"/><text x="${L - 8}" y="${y}" dy="3.5" text-anchor="end">${esc(ytf(t))}</text>`); }
  if (X.type === 'band') X.cats.forEach((c, i) => o.push(`<text x="${xs(i).toFixed(1)}" y="${T + ph + 16}" text-anchor="middle">${esc(c)}</text>`));
  else for (const t of (X.type === 'log' ? logTicks(...X.domain) : niceTicks(...X.domain))) { const x = xs(t).toFixed(1); o.push(`<line x1="${x}" x2="${x}" y1="${T}" y2="${T + ph}" stroke="${pal.ln}"/><text x="${x}" y="${T + ph + 16}" text-anchor="middle">${esc(X.fmt(t))}</text>`); }
  o.push(`<line x1="${L}" x2="${L + pw}" y1="${T + ph}" y2="${T + ph}" stroke="${pal.ln3}"/>`);
  if (X.title) o.push(`<text x="${L + pw / 2}" y="${h - 6}" text-anchor="middle" class="t">${esc(X.title)}</text>`);
  if (Y.title) o.push(`<text x="12" y="${T + ph / 2}" text-anchor="middle" transform="rotate(-90 12 ${T + ph / 2})" class="t">${esc(Y.title)}</text>`);
  const clampY = (v) => (Y.type === 'log' ? Math.max(v, Y.domain[0]) : v);
  if (spec.bars) {
    const k = spec.bars.length, bw = Math.min(28, (band * 0.7) / k);
    spec.bars.forEach((s, j) => s.vals.forEach((v, i) => {
      if (!Number.isFinite(v)) return;
      const x = xs(i) - (k * bw) / 2 + j * bw + 1, y = ys(clampY(v)), y0 = ys(Y.type === 'log' ? Y.domain[0] : 0);
      o.push(`<rect x="${x.toFixed(1)}" y="${Math.min(y, y0).toFixed(1)}" width="${(bw - 2).toFixed(1)}" height="${Math.max(1, Math.abs(y0 - y)).toFixed(1)}" fill="${s.color}"/>`);
      hits.push({ x: x + bw / 2, y, r: Math.max(14, bw), tip: `<b>${esc(Y.fmt(v))}</b> ${esc(s.name)} · ${esc(X.cats[i])}` });
    }));
  }
  if (spec.front?.length > 1) o.push(`<polyline fill="none" stroke="${pal.ink3}" stroke-width="1" points="${spec.front.map(([x, y]) => `${xs(x).toFixed(1)},${ys(clampY(y)).toFixed(1)}`).join(' ')}"/>`);
  const ends = [];
  for (const s of spec.lines || []) {
    const pts = s.pts.filter(([x, y]) => Number.isFinite(y) && (Y.type !== 'log' || y > 0));
    if (!pts.length) continue;
    const px = (p) => (X.type === 'band' ? xs(p[0]) : xs(p[0]));
    o.push(`<polyline fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" points="${pts.map((p) => `${px(p).toFixed(1)},${ys(p[1]).toFixed(1)}`).join(' ')}"/>`);
    const e = pts[pts.length - 1];
    o.push(`<rect x="${(px(e) - 3.5).toFixed(1)}" y="${(ys(e[1]) - 3.5).toFixed(1)}" width="7" height="7" fill="${s.color}" stroke="${pal.pane}" stroke-width="2"/>`);
    ends.push({ y: ys(e[1]), x: px(e), name: s.name });
  }
  ends.sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 13) ends[i].y = ends[i - 1].y + 13;
  for (const e of ends) o.push(`<text x="${(L + pw + 8).toFixed(1)}" y="${e.y.toFixed(1)}" dy="3.5" class="lbl">${esc(e.name)}</text>`);
  for (const s of spec.dots || []) for (const p of s.pts) {
    if (!Number.isFinite(p.y) || (Y.type === 'log' && p.y <= 0) || (X.type === 'log' && p.x <= 0)) continue;
    const x = xs(p.x), y = ys(p.y);
    o.push(`<rect x="${(x - 4).toFixed(1)}" y="${(y - 4).toFixed(1)}" width="8" height="8" fill="${s.color}" stroke="${pal.pane}" stroke-width="2"${p.hl ? ` style="outline:2px solid ${pal.sig}"` : ''}/>`);
    hits.push({ x, y, r: 14, tip: p.tip });
  }
  if (spec.lines && X.type !== 'log') {  // crosshair columns: every series at one x
    const xsVals = [...new Set(spec.lines.flatMap((s) => s.pts.map((p) => p[0])))].sort((a, b) => a - b);
    for (const xv of xsVals) {
      const rowsAt = spec.lines.map((s) => [s, s.pts.find((p) => p[0] === xv)]).filter(([, p]) => p && Number.isFinite(p[1]));
      hits.push({ x: xs(xv), col: true, tip: `<i>${esc(xfmt(xv))}</i>${rowsAt.sort((a, b) => b[1][1] - a[1][1]).map(([s, p]) => `<span><s style="background:${s.color}"></s><b>${esc(Y.fmt(p[1]))}</b> ${esc(s.name)}</span>`).join('')}` });
    }
  }
  const svg = `<svg class="a-svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" role="img" font-family="IBM Plex Mono, ui-monospace, monospace" font-size="10" fill="${pal.ink3}"><style>.t{fill:${pal.ink2}}.lbl{fill:${pal.ink2}}</style>${o.join('')}</svg>`;
  return { svg, hits, top: T, bottom: T + ph };
}

// tooltip shared by every chart and the heat map
let tip;
function tipInit() { tip = document.createElement('div'); tip.className = 'a-tip'; tip.hidden = true; document.body.append(tip); }
function tipAt(html, cx, cy) {
  tip.innerHTML = html; tip.hidden = false;
  const r = tip.getBoundingClientRect(), x = Math.min(innerWidth - r.width - 8, cx + 14), y = cy - r.height - 12 < 8 ? cy + 16 : cy - r.height - 12;
  tip.style.left = Math.max(8, x) + 'px'; tip.style.top = y + 'px';
}
const tipOff = () => { if (tip) tip.hidden = true; };
function mount(el, c) {
  el.innerHTML = c.svg;
  const svg = el.firstElementChild;
  svg.onpointermove = (e) => {
    const b = svg.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top;
    let bestH = null, bd = Infinity;
    for (const h of c.hits) {
      const d = h.col ? Math.abs(h.x - x) : Math.hypot(h.x - x, h.y - y);
      if (d < bd && d <= (h.col ? 40 : h.r + 10)) { bd = d; bestH = h; }
    }
    if (bestH) tipAt(bestH.tip, e.clientX, e.clientY); else tipOff();
  };
  svg.onpointerleave = tipOff;
}

// ---------------------------------------------------------------- the review
const photoSel = () => (A.photos.length > 1 ? `<label class="a-f"><span class="lab">Photo</span><select id="a-f-photo"><option value="mean">Mean of ${A.photos.length} photos</option>${A.photos.map((p) => `<option value="${p.i}">${esc(p.name)}</option>`).join('')}</select></label>` : '');
function renderReview() {
  const el = $('a-review');
  if (!A.runs.length) { el.innerHTML = `<p class="note" style="margin-top:12px">${A.job ? 'The first results appear here as soon as the first run is measured.' : 'No results yet: start an analysis in Setup.'}</p>`; return; }
  const ms = modelsRun();
  if (!ms.includes(A.v.model)) A.v.model = ms[0];
  const hasGt = A.runs.some((r) => r.passes[P].gt);
  if (!hasGt && A.v.acc === 'gt') A.v.acc = 'top';
  const opts = METRICS.filter((m) => hasGt || !m.k.startsWith('gt'));
  const groups = [...new Set(opts.map((m) => m.g))];
  el.innerHTML = `
  <div class="a-filters"><span class="seg" id="a-f-model" aria-label="Model">${ms.map((k) => `<button data-k="${k}" aria-pressed="${k === A.v.model}"><i style="--c:var(--m-${k})"></i>${MNAME[k]}</button>`).join('')}</span>${photoSel()}</div>
  <div class="slab">Findings</div><ul class="a-find">${findings().map((f) => `<li>${f}</li>`).join('')}</ul>
  <div class="slab">Every resolution × refinement pass</div>
  <label class="a-f"><span class="lab">Show</span><select id="a-f-metric">${groups.map((g) => `<optgroup label="${esc(g)}">${opts.filter((m) => m.g === g).map((m) => `<option value="${m.k}" ${m.k === A.v.metric ? 'selected' : ''}>${esc(m.label)}</option>`).join('')}</optgroup>`).join('')}</select></label>
  <div class="a-scrollx" id="a-heat"></div><p class="note" id="a-heat-n"></p>
  <div id="a-detail"></div>
  <div class="slab">Refinement: change made by each pass</div><div class="a-leg" id="a-conv-l"></div><div class="a-chart" id="a-conv"></div>
  <div class="slab">Accuracy against time</div>
  <div class="a-filters"><span class="seg" id="a-f-acc"><button data-a="top" aria-pressed="${A.v.acc === 'top'}">Against the overall reference</button>${hasGt ? `<button data-a="gt" aria-pressed="${A.v.acc === 'gt'}">Against ground truth</button>` : ''}</span></div>
  <div class="a-leg" id="a-sc-l"></div><div class="a-chart" id="a-sc"></div><p class="note">Every model, resolution and pass count as one point; the line joins the settings no other setting beats on both time and accuracy.</p>
  <div id="a-pairs-w"><div class="slab">Model against model, same setting</div><div class="a-leg" id="a-pairs-l"></div><div class="a-chart" id="a-pairs"></div></div>
  <div id="a-gtres-w"><div class="slab">Ground truth error by resolution (5 passes)</div><div class="a-leg" id="a-gtres-l"></div><div class="a-chart" id="a-gtres"></div></div>
  <div class="slab">All numbers · ${esc(MNAME[A.v.model])}</div><div class="a-scroll" id="a-tab"></div>
  <div class="slab">Save the review</div>
  <div class="row"><button class="btn pri" id="a-save-html">Report · HTML</button><button class="btn" id="a-save-csv">Table · CSV</button><button class="btn" id="a-save-json">Data · JSON</button></div>
  <div class="status" id="a-save-s"></div>
  <details class="a-method"><summary>How each number is measured</summary>${METHOD}</details>`;
  $('a-f-model').onclick = (e) => { const b = e.target.closest('button'); if (b) { A.v.model = b.dataset.k; A.v.cell = null; renderReview(); } };
  if ($('a-f-photo')) { $('a-f-photo').value = String(A.v.photo); $('a-f-photo').onchange = (e) => { A.v.photo = e.target.value === 'mean' ? 'mean' : +e.target.value; renderReview(); }; }
  $('a-f-metric').onchange = (e) => { A.v.metric = e.target.value; drawHeat(); };
  $('a-f-acc').onclick = (e) => { const b = e.target.closest('button'); if (b) { A.v.acc = b.dataset.a; for (const x of $('a-f-acc').children) x.setAttribute('aria-pressed', x === b); drawCharts(); } };
  $('a-save-html').onclick = () => save('html'); $('a-save-csv').onclick = () => save('csv'); $('a-save-json').onclick = () => save('json');
  drawHeat(); drawCharts(); drawTable();
  if (!A.ro) { A.ro = new ResizeObserver(() => { if (A.view === 'review' && A.runs.length) drawCharts(); }); A.ro.observe($('a-review')); }
}

function heatColor(t, pal) {
  const p = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const [a, b] = pal.hm.map(p), c = a.map((x, i) => Math.round(x + (b[i] - x) * t));
  const lum = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255;
  return { bg: `rgb(${c.join(',')})`, fg: lum > 0.55 ? '#143C6D' : '#ffffff' };
}
function heatTable(model, photo, mk, pal, interactive) {
  const m = MET[mk], rs = rows(model, photo), toks = [...new Set(rs.map((r) => r.tokens))];
  const vals = rs.map((r) => r[mk]).filter((v) => Number.isFinite(v) && (!m.log || v > 0));
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const norm = (v) => (!Number.isFinite(v) ? null : m.log ? (v <= 0 ? 0 : Math.log(v / lo) / Math.log(hi / lo || 10)) : (v - lo) / (hi - lo || 1));
  const head = `<tr><th>Tokens</th>${Array.from({ length: P + 1 }, (_, p) => `<th>${p === 0 ? 'No refinement' : `${p} pass${p > 1 ? 'es' : ''}`}</th>`).join('')}</tr>`;
  const body = toks.map((t) => `<tr><th>${esc(tokName(t))}</th>${Array.from({ length: P + 1 }, (_, p) => {
    const r = rs.find((x) => x.tokens === t && x.pass === p), v = r?.[mk], n = norm(v);
    if (n == null) return '<td class="na">–</td>';
    const c = heatColor(Math.max(0, Math.min(1, n)), pal), sel = A.v.cell && A.v.cell.tokens === t && A.v.cell.pass === p;
    const label = `${MNAME[model]}, ${tokName(t)} tokens, ${p} passes: ${m.f(v)} ${m.label}`;
    return interactive
      ? `<td><button style="background:${c.bg};color:${c.fg}" data-t="${t}" data-p="${p}" aria-pressed="${!!sel}" aria-label="${esc(label)}">${esc(m.f(v))}</button></td>`
      : `<td style="background:${c.bg};color:${c.fg}">${esc(m.f(v))}</td>`;
  }).join('')}</tr>`).join('');
  const key = interactive ? '' : `<p class="cap">${esc(m.f(lo))} <span class="ramp" style="background:linear-gradient(90deg,${pal.hm[0]},${pal.hm[1]})"></span> ${esc(m.f(hi))}${m.log ? ' (log scale)' : ''}${m.low === true ? ' · lower is better' : m.low === false ? ' · higher is better' : ''}</p>`;
  return { html: `<table class="a-heat">${head}${body}</table>${key}`, lo, hi };
}
function drawHeat() {
  const pal = palette(), mk = A.v.metric, m = MET[mk];
  const { html, lo, hi } = heatTable(A.v.model, A.v.photo, mk, pal, true);
  $('a-heat').innerHTML = html;
  $('a-heat-n').innerHTML = `${esc(m.label)}${m.low === true ? ', lower is better' : m.low === false ? ', higher is better' : ''}. ${esc(m.f(lo))}<span class="a-ramp" aria-hidden="true"></span>${esc(m.f(hi))}${m.log ? ' (log scale)' : ''}. Pick a cell for its maps and every number.`;
  const t = $('a-heat');
  t.onclick = (e) => { const b = e.target.closest('button'); if (!b) return; A.v.cell = { tokens: +b.dataset.t, pass: +b.dataset.p }; for (const x of t.querySelectorAll('button')) x.setAttribute('aria-pressed', x === b); drawDetail(); };
  const show = (e) => { const b = e.target.closest('button'); if (!b) return tipOff(); const r = b.getBoundingClientRect(); tipAt(cellTip(+b.dataset.t, +b.dataset.p), r.left + r.width / 2, r.top); };
  t.onpointerover = show; t.onfocusin = show; t.onpointerleave = tipOff; t.onfocusout = tipOff;
  drawDetail();
}
function cellTip(t, p) {
  const r = rows(A.v.model, A.v.photo).find((x) => x.tokens === t && x.pass === p);
  if (!r) return '';
  const k = ['ms', 'topAbsRel', 'refAbsRel', 'change', 'gtAbsRel', 'consist'].filter((x) => Number.isFinite(r[x]));
  return `<i>${esc(MNAME[A.v.model])} · ${esc(tokName(t))} · ${p} pass${p === 1 ? '' : 'es'}</i>${k.map((x) => `<span><b>${esc(MET[x].f(r[x]))}</b> ${esc(MET[x].label)}</span>`).join('')}`;
}

// maps of one cell, from the sample grid
const RAMP = [[33, 47, 97], [44, 80, 160], [24, 132, 205], [11, 187, 239], [150, 226, 248], [250, 252, 255]];
function rampAt(t) { t = Math.min(Math.max(t, 0), 1) * (RAMP.length - 1); const i = Math.min(Math.floor(t), RAMP.length - 2), f = t - i, a = RAMP[i], b = RAMP[i + 1]; return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f]; }
function heatAt(t) { t = Math.min(Math.max(t, 0), 1); if (t < 0.6) { const f = t / 0.6; return [20 + 211 * f, 32 + 14 * f, 60 + 78 * f]; } const f = (t - 0.6) / 0.4; return [231 + 24 * f, 46 + 209 * f, 138 + 117 * f]; }
function mapUrl(gw, gh, fn) {
  const c = document.createElement('canvas'); c.width = gw; c.height = gh;
  const x = c.getContext('2d'), img = x.createImageData(gw, gh);
  for (let k = 0; k < gw * gh; k++) { const v = fn(k); if (!v) { img.data[4 * k + 3] = 0; continue; } img.data[4 * k] = v[0]; img.data[4 * k + 1] = v[1]; img.data[4 * k + 2] = v[2]; img.data[4 * k + 3] = 255; }
  x.putImageData(img, 0, 0);
  return c.toDataURL('image/png');
}
function drawDetail() {
  const el = $('a-detail');
  if (!A.v.cell) { el.innerHTML = ''; return; }
  const { tokens: t, pass: p } = A.v.cell, ph = A.v.photo === 'mean' ? 0 : A.v.photo;
  const run = A.runs.find((r) => r.model === A.v.model && r.photo === ph && r.tokens === t);
  const r = rows(A.v.model, A.v.photo).find((x) => x.tokens === t && x.pass === p);
  if (!run || !r) { el.innerHTML = ''; return; }
  const g = run.grid, gn = g.gw * g.gh, d = g.depth.subarray(p * gn, (p + 1) * gn);
  const ok = (v) => v > 0 && v < Infinity;
  const inv = Array.from(d, (v) => (ok(v) ? 1 / v : NaN)).filter(Number.isFinite).sort((a, b) => a - b);
  const i0 = inv[Math.floor(inv.length * 0.02)], i1 = inv[Math.floor(inv.length * 0.98)];
  const maps = [[`Depth, pass ${p}`, mapUrl(g.gw, g.gh, (k) => (ok(d[k]) ? rampAt((1 / d[k] - i0) / (i1 - i0 || 1)) : null)), 'near light, far dark']];
  const diff = (other, label, cap) => {
    const vals = []; const e = new Float32Array(gn);
    for (let k = 0; k < gn; k++) { e[k] = ok(d[k]) && ok(other[k]) ? Math.abs(Math.log(d[k] / other[k])) : NaN; if (Number.isFinite(e[k])) vals.push(e[k]); }
    vals.sort((a, b) => a - b);
    const top = cap || vals[Math.floor(vals.length * 0.98)] || 1e-6;
    maps.push([label, mapUrl(g.gw, g.gh, (k) => (Number.isFinite(e[k]) ? heatAt(e[k] / top) : null)), `0 to ${pctf(top)} difference`]);
  };
  const same = A.runs.filter((x) => x.photo === ph);
  const ref = same.find((x) => x.model === run.refOf.model && x.tokens === run.refOf.tokens);
  const top = same.find((x) => x.model === run.topOf.model && x.tokens === run.topOf.tokens);
  if (top && !(top === run && p === P)) diff(top.grid.depth.subarray(P * gn, (P + 1) * gn), 'Against the overall reference');
  else if (ref && !(ref === run && p === P)) diff(ref.grid.depth.subarray(P * gn, (P + 1) * gn), "Against the model's highest setting");
  if (p > 0) diff(g.depth.subarray((p - 1) * gn, p * gn), `Change from pass ${p - 1}`);
  const gtg = A.photos[ph]?.gtGrid;
  if (gtg) diff(gtg, 'Against ground truth');
  const keys = ['ms', 'fovX', 'median', 'topAbsRel', 'topNormals', 'refAbsRel', 'refD101', 'refNormals', 'refFov', 'prevAbsRel', 'change', 'consist', 'edges', 'gtAbsRel', 'gtD125', 'gtRmse', 'gtAbsRelAligned', 'gtD105Aligned'].filter((k) => Number.isFinite(r[k]));
  el.innerHTML = `<div class="slab">${esc(MNAME[A.v.model])} · ${esc(tokName(t))} tokens · ${p} pass${p === 1 ? '' : 'es'}${A.v.photo === 'mean' && A.photos.length > 1 ? ` · maps of ${esc(A.photos[ph].name)}, numbers are means` : ''}</div>
    <div class="a-maps">${maps.map(([l, u, s]) => `<figure><img src="${u}" alt="${esc(l)}"><figcaption>${esc(l)}<small>${esc(s)}</small></figcaption></figure>`).join('')}</div>
    <dl class="a-dl">${keys.map((k) => `<dt>${esc(MET[k].label)}</dt><dd>${esc(MET[k].f(r[k]))}</dd>`).join('')}<dt>Model map</dt><dd>${run.nativeW} × ${run.nativeH} (${run.bw} × ${run.bh} tokens), output ${run.W} × ${run.H}</dd></dl>`;
}

function legend(el, items) { el.innerHTML = items.map(([name, color, kind]) => `<span><s class="${kind || ''}" style="background:${color}"></s>${esc(name)}</span>`).join(''); }
function chartSpecs(pal, w) {
  const out = {}, ph = A.v.photo, k = A.v.model, rs = rows(k, ph), toks = [...new Set(rs.map((r) => r.tokens))].sort((a, b) => a - b);
  const allToks = [...new Set(A.runs.map((r) => r.tokens))].sort((a, b) => a - b);
  const resColor = (t) => pal.res[Math.round((allToks.indexOf(t) / Math.max(1, allToks.length - 1)) * (pal.res.length - 1))] || pal.res[pal.res.length - 1];
  // convergence
  const conv = toks.map((t) => ({ name: RESNAME[t] || String(t), color: resColor(t), pts: rs.filter((r) => r.tokens === t && r.pass > 0).map((r) => [r.pass, r.change]) }));
  const cv = conv.flatMap((s) => s.pts.map((p) => p[1]));
  out.conv = { leg: conv.map((s) => [s.name, s.color, 'line']), spec: { w, h: 230, pal, x: { type: 'lin', domain: [1, P], fmt: (v) => (Number.isInteger(v) ? `pass ${v}` : ''), title: 'Refinement pass' }, y: { type: 'log', domain: domainOf(cv, true), fmt: (v) => pctf(v), title: 'Mean depth change' }, lines: conv } };
  // accuracy vs time: every model
  const key = A.v.acc === 'gt' ? 'gtAbsRel' : 'topAbsRel';
  const allRows = modelsRun().flatMap((m) => rows(m, ph));
  const dots = modelsRun().map((m) => ({ name: MNAME[m], color: pal.m[m], pts: allRows.filter((r) => r.model === m).map((r) => ({ x: r.ms / 1000, y: r[key], hl: A.v.cell && m === k && r.tokens === A.v.cell.tokens && r.pass === A.v.cell.pass, tip: `<i>${esc(MNAME[m])} · ${esc(tokName(r.tokens))} · ${r.pass} pass${r.pass === 1 ? '' : 'es'}</i><span><b>${esc(pctf(r[key]))}</b> ${A.v.acc === 'gt' ? 'error against ground truth' : 'difference from the overall reference'}</span><span><b>${esc(secf(r.ms))}</b> time</span>` })) }));
  const front = pareto(allRows, (r) => r.ms / 1000, (r) => r[key]).filter((r) => r[key] > 0).map((r) => [r.ms / 1000, r[key]]);
  const yv = allRows.map((r) => r[key]), xv = allRows.map((r) => r.ms / 1000);
  out.sc = { leg: dots.map((s) => [s.name, s.color]), spec: { w, h: 270, pal, x: { type: 'log', domain: domainOf(xv, true), fmt: (v) => (v >= 1 ? `${+v.toPrecision(3)} s` : `${(v * 1000).toFixed(0)} ms`), title: 'Time (log scale)' }, y: { type: A.v.acc === 'gt' ? 'lin' : 'log', domain: domainOf(yv, A.v.acc !== 'gt'), fmt: (v) => pctf(v), tick: pctTick, title: A.v.acc === 'gt' ? 'Error against ground truth' : 'Difference from the reference' }, dots, front } };
  // model pairs
  const pr = pairRows(ph).filter((r) => r.pass === P);
  const pairToks = [...new Set(pr.map((r) => r.tokens))].sort((a, b) => a - b);
  const PAIRS = [['int8', 'vitl', '8-bit vs full ViT-L', pal.m.int8], ['vitl', 'vitg', 'ViT-L vs ViT-G', pal.m.vitg]].filter(([a, b]) => pr.some((r) => r.a === a && r.b === b));
  if (PAIRS.length) {
    const bars = PAIRS.map(([a, b, name, color]) => ({ name, color, vals: pairToks.map((t) => pr.find((r) => r.a === a && r.b === b && r.tokens === t)?.absRel) }));
    out.pairs = { leg: bars.map((b) => [b.name, b.color]), spec: { w, h: 220, pal, x: { type: 'band', cats: pairToks.map((t) => RESNAME[t] || String(t)) }, y: { type: 'lin', domain: domainOf(bars.flatMap((b) => b.vals), false, true), fmt: (v) => pctf(v), tick: pctTick, title: 'Depth difference' }, bars } };
  }
  // ground truth by resolution
  if (A.runs.some((r) => r.passes[P].gt)) {
    const lines = modelsRun().map((m) => ({ name: MNAME[m], color: pal.m[m], pts: allToks.map((t, i) => [i, rows(m, ph).find((r) => r.tokens === t && r.pass === P)?.gtAbsRel]) }));
    out.gtres = { leg: lines.map((s) => [s.name, s.color, 'line']), spec: { w, h: 230, pal, x: { type: 'band', cats: allToks.map((t) => RESNAME[t] || String(t)) }, y: { type: 'lin', domain: domainOf(lines.flatMap((s) => s.pts.map((p) => p[1])), false), fmt: (v) => pctf(v), tick: pctTick, title: 'AbsRel against ground truth' }, lines } };
    for (const s of lines) s.pts = s.pts.map(([i, y]) => [i, y]);
  }
  return out;
}
function drawCharts() {
  const pal = palette(), w = Math.max(320, $('a-conv').clientWidth || 600), sp = chartSpecs(pal, w);
  legend($('a-conv-l'), sp.conv.leg); mount($('a-conv'), chart(sp.conv.spec));
  legend($('a-sc-l'), sp.sc.leg); mount($('a-sc'), chart(sp.sc.spec));
  $('a-pairs-w').hidden = !sp.pairs; if (sp.pairs) { legend($('a-pairs-l'), sp.pairs.leg); mount($('a-pairs'), chart(sp.pairs.spec)); }
  $('a-gtres-w').hidden = !sp.gtres; if (sp.gtres) { legend($('a-gtres-l'), sp.gtres.leg); mount($('a-gtres'), chart(sp.gtres.spec)); }
}

const TABLE_KEYS = ['ms', 'topAbsRel', 'refAbsRel', 'refD101', 'refNormals', 'refFov', 'prevAbsRel', 'change', 'consist', 'edges', 'gtAbsRel', 'gtD125', 'gtRmse', 'gtAbsRelAligned', 'fovX', 'median'];
function tableHtml(model, photo) {
  const rs = rows(model, photo), keys = TABLE_KEYS.filter((k) => rs.some((r) => Number.isFinite(r[k])));
  return `<table class="a-tab"><thead><tr><th>Tokens</th><th>Pass</th>${keys.map((k) => `<th title="${esc(MET[k].label)}">${esc(SHORT[k])}</th>`).join('')}</tr></thead><tbody>${rs.map((r) => `<tr><td>${esc(tokName(r.tokens))}</td><td>${r.pass}</td>${keys.map((k) => `<td>${esc(MET[k].f(r[k]))}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
}
const SHORT = { ms: 'Time', topAbsRel: 'vs overall ref.', refAbsRel: 'vs own highest', refD101: 'within 1%', refNormals: 'normals Δ', refFov: 'FOV Δ', prevAbsRel: 'vs next res.', change: 'pass change', consist: 'consistency', edges: 'edges', gtAbsRel: 'GT AbsRel', gtD125: 'GT δ<1.25', gtRmse: 'GT RMSE m', gtAbsRelAligned: 'GT aligned', fovX: 'FOV x', median: 'median m' };
function drawTable() { $('a-tab').innerHTML = tableHtml(A.v.model, A.v.photo); }

// ---------------------------------------------------------------- saving
const CSV_COLS = [['model', (r) => r.model], ['photo', (r) => (r.photo === 'mean' ? 'mean' : A.photos[r.photo].name)], ['photos_averaged', (r) => r.n], ['tokens', (r) => r.tokens], ['resolution', (r) => RESNAME[r.tokens] || ''], ['pass', (r) => r.pass],
  ['time_s', (r) => r.ms / 1000], ['fov_x_deg', (r) => r.fovX], ['median_depth_m', (r) => r.median], ['valid_share', (r) => r.valid], ['depth_edge_share', (r) => r.edges], ['normal_consistency_median_deg', (r) => r.consist],
  ['change_from_previous_pass', (r) => r.change], ['vs_overall_reference_absrel', (r) => r.topAbsRel], ['vs_overall_reference_normals_deg', (r) => r.topNormals], ['vs_overall_reference_fov_deg', (r) => r.topFov],
  ['vs_model_highest_absrel', (r) => r.refAbsRel], ['vs_model_highest_within_1pct', (r) => r.refD101], ['vs_model_highest_normals_deg', (r) => r.refNormals], ['vs_model_highest_fov_deg', (r) => r.refFov],
  ['vs_next_higher_resolution_absrel', (r) => r.prevAbsRel], ['gt_absrel', (r) => r.gtAbsRel], ['gt_delta_1_25', (r) => r.gtD125], ['gt_rmse_m', (r) => r.gtRmse], ['gt_rmse_log', (r) => r.gtRmseLog],
  ['gt_absrel_median_aligned', (r) => r.gtAbsRelAligned], ['gt_delta_1_05_median_aligned', (r) => r.gtD105Aligned], ['gt_median_scale', (r) => r.gtScale]];
function allRows() {
  const out = [];
  for (const m of modelsRun()) {
    for (const ph of A.photos) out.push(...rows(m, ph.i));
    if (A.photos.length > 1) out.push(...rows(m, 'mean'));
  }
  return out;
}
function csv() {
  const q = (v) => { if (typeof v === 'number') return Number.isFinite(v) ? String(+v.toPrecision(7)) : ''; const s = String(v ?? ''); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
  const pairs = pairRows('mean');
  let s = CSV_COLS.map(([k]) => k).join(',') + '\n' + allRows().map((r) => CSV_COLS.map(([, f]) => q(f(r))).join(',')).join('\n') + '\n';
  if (pairs.length) s += '\nmodel_a,model_b,tokens,pass,photos_averaged,depth_absrel,within_1pct,normals_deg,fov_deg\n' + pairs.map((r) => [r.a, r.b, r.tokens, r.pass, r.n, r.absRel, r.d101, r.normals, r.fov].map(q).join(',')).join('\n') + '\n';
  return s;
}
function json() {
  return JSON.stringify({
    tool: 'MoGe-3 in the browser · analysis', settings: A.settings, models: A.modelInfo,
    photos: A.photos.map((p) => ({ name: p.name, width: p.w, height: p.h, ground_truth: p.gtName, ground_truth_format: p.gtFormat, sample_grid: [p.grid.gw, p.grid.gh] })),
    runs: A.runs.map((r) => ({ model: r.model, photo: A.photos[r.photo].name, tokens: r.tokens, token_grid: [r.bw, r.bh], model_map: [r.nativeW, r.nativeH], output: [r.W, r.H], metric_scale: r.metricScale, mask_share: r.mask, stage_ms: r.time, measure_ms: r.measureMs, passes: r.passes, against: { model_highest: r.refOf, overall_reference: r.topOf, next_higher_resolution: r.prevOf }, comparisons: r.cmp })),
    skipped: A.skips.map((s) => ({ ...s, photo: A.photos[s.photo].name })), pairs: A.pairs.map((x) => ({ ...x, photo: A.photos[x.photo].name })), rows: allRows(),
  }, (k, v) => (typeof v === 'number' && !Number.isFinite(v) ? null : v), 1);
}
function html() {
  const pal = palette(true), w = 880, keep = { ...A.v }, parts = [];
  A.v.cell = null;  // no highlighted cell in the saved charts
  const date = new Date(A.settings.started);
  parts.push(`<h1>MoGe-3 analysis</h1><p class="sub">${esc(date.toLocaleString())} · ${A.photos.length} photo${A.photos.length > 1 ? 's' : ''} · ${modelsRun().map((m) => esc(MNAME[m])).join(', ')} · ${A.settings.tokens.map((t) => esc(RESNAME[t] || t)).join(', ')} · passes 0–5 · ${A.settings.full ? "output at the photo's size" : 'output at the model map size'} · ${A.settings.warm ? 'times after a warm-up run' : 'no warm-up run before timing'} · ${A.runs.length} run${A.runs.length === 1 ? '' : 's'} in ${secf(A.settings.seconds * 1000)}</p>`);
  parts.push(`<div class="ph">${A.photos.map((p) => `<figure><img src="${esc(p.thumb)}" alt=""><figcaption>${esc(p.name)} · ${p.w} × ${p.h}${p.gtName ? `<br>ground truth: ${esc(p.gtName)}` : ''}</figcaption></figure>`).join('')}</div>`);
  parts.push(`<h2>Models</h2><ul>${Object.entries(A.modelInfo).map(([k, i]) => `<li><b>${esc(MNAME[k])}</b>: ${i.error ? `could not run: ${esc(i.error)}` : `${esc(i.ep === 'webgpu' ? `WebGPU${i.gpu ? ` (${i.gpu})` : ''}` : `WebAssembly, ${i.threads} thread${i.threads > 1 ? 's' : ''}`)}, loaded in ${i.loadS.toFixed(0)} s`}</li>`).join('')}</ul>`);
  for (const ph of A.photos.length > 1 ? ['mean', ...A.photos.map((p) => p.i)] : [0]) {
    A.v.photo = ph;
    parts.push(`<h2>${ph === 'mean' ? `Mean of ${A.photos.length} photos` : esc(A.photos[ph].name)}</h2><h3>Findings</h3><ul>${findings().map((f) => `<li>${f}</li>`).join('')}</ul>`);
    for (const m of modelsRun()) {
      A.v.model = m;
      if (!rows(m, ph).length) continue;
      parts.push(`<h3>${esc(MNAME[m])}</h3>`);
      for (const mk of ['topAbsRel', 'refAbsRel', 'change', 'gtAbsRel', 'ms']) {
        if (!rows(m, ph).some((r) => Number.isFinite(r[mk]))) continue;
        parts.push(`<h4>${esc(MET[mk].label)}</h4><div class="scroll">${heatTable(m, ph, mk, pal, false).html}</div>`);
      }
      const sp = chartSpecs(pal, w);
      parts.push(`<h4>Change made by each pass</h4>${legHtml(sp.conv.leg)}${chart(sp.conv.spec).svg}`);
      parts.push(`<h4>All numbers</h4><div class="scroll">${tableHtml(m, ph)}</div>`);
    }
    A.v.model = keep.model;
    const sp = chartSpecs(pal, w);
    for (const acc of ['top', ...(A.runs.some((r) => r.passes[P].gt) ? ['gt'] : [])]) { A.v.acc = acc; const s2 = chartSpecs(pal, w); parts.push(`<h3>Accuracy against time · ${acc === 'gt' ? 'ground truth' : 'overall reference'}</h3>${legHtml(s2.sc.leg)}${chart(s2.sc.spec).svg}`); }
    A.v.acc = keep.acc;
    if (sp.pairs) parts.push(`<h3>Model against model, same setting, 5 passes</h3>${legHtml(sp.pairs.leg)}${chart(sp.pairs.spec).svg}`);
    if (sp.gtres) parts.push(`<h3>Ground truth error by resolution, 5 passes</h3>${legHtml(sp.gtres.leg)}${chart(sp.gtres.spec).svg}`);
  }
  Object.assign(A.v, keep);
  parts.push(`<h2>How each number is measured</h2>${METHOD}`);
  return `<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>MoGe-3 analysis</title><style>
body{margin:0 auto;max-width:960px;padding:28px 24px 60px;font:15px/1.55 "Albert Sans",Calibri,"Segoe UI",Arial,sans-serif;color:#143C6D;background:#fff;font-variant-numeric:tabular-nums}
h1{font-size:34px;line-height:1.1;margin:0 0 6px}h2{font-size:22px;margin:36px 0 8px;padding-top:12px;border-top:2px solid #143C6D}h3{font-size:16px;margin:24px 0 6px}h4{font:500 11px/1.3 "IBM Plex Mono",monospace;letter-spacing:.08em;text-transform:uppercase;color:#2C507C;margin:18px 0 6px}
.sub{color:#2C507C;margin:0 0 16px}li{margin:4px 0;color:#2C507C}li b{color:#143C6D}
table{border-collapse:collapse;font:500 12px/1.3 "IBM Plex Mono",monospace;margin:4px 0 8px}th,td{border:1px solid rgba(20,60,109,.18);padding:5px 8px;text-align:right;white-space:nowrap}th{color:#2C507C;font-weight:500;background:#F3F5F8}
.a-heat td{min-width:74px}.ph{display:flex;flex-wrap:wrap;gap:12px}.ph figure{margin:0;font-size:12px;color:#2C507C}.ph img{display:block;height:90px;border:1px solid rgba(20,60,109,.22)}
.leg{display:flex;flex-wrap:wrap;gap:6px 16px;font:500 11px/1 "IBM Plex Mono",monospace;color:#2C507C;margin:4px 0}.leg s{display:inline-block;width:10px;height:10px;margin-right:6px;vertical-align:-1px}.leg s.line{height:2px;width:14px;vertical-align:3px}
svg{display:block;max-width:100%;height:auto}code{font-family:"IBM Plex Mono",monospace}dl{display:grid;grid-template-columns:max-content 1fr;gap:4px 16px}dt{font-weight:600}dd{margin:0;color:#2C507C}
.scroll{overflow-x:auto}.cap{font:500 11px/1.4 "IBM Plex Mono",monospace;color:#5B7799;margin:2px 0 10px}.ramp{display:inline-block;width:90px;height:9px;vertical-align:-1px;border:1px solid rgba(20,60,109,.22)}</style></head><body>${parts.join('\n')}</body></html>`;
}
const legHtml = (items) => `<div class="leg">${items.map(([n, c, k]) => `<span><s class="${k || ''}" style="background:${c}"></s>${esc(n)}</span>`).join('')}</div>`;

async function save(kind) {
  const st = $('a-save-s');
  const stem = `moge3-analysis-${(A.settings.started || '').slice(0, 16).replace(/[:T]/g, '-')}`;
  try {
    st.className = 'status'; st.textContent = 'Preparing…';
    await new Promise((r) => setTimeout(r, 0));
    const data = kind === 'html' ? html() : kind === 'csv' ? csv() : json();
    const blob = new Blob([data], { type: kind === 'html' ? 'text/html' : kind === 'csv' ? 'text/csv' : 'application/json' });
    st.textContent = `Waiting for the save of ${stem}.${kind}…`;
    const r = await api.saveBlob(`${stem}.${kind}`, blob);
    st.textContent = `${r && r.status === 'delivered' ? 'Handed over' : 'Saved'} ${stem}.${kind} (${(blob.size / 1e3).toFixed(0)} kB).`;
  } catch (e) { st.className = 'status err'; st.textContent = api.saveError(e); }
}

const METHOD = `<dl class="a-mdl">
<dt>Runs</dt><dd>Each model is loaded once. Each photo × resolution is one run with 5 refinement passes; the depth after 0, 1, … 5 passes is kept, exactly as a run stopped after that pass would give it (refinement only ever updates the previous pass's depth). Time for p passes = image preparation + encoder + the first p refinement passes + one pass of post-processing, from the stage timings of that run. With warm-up, a short run at the same size comes first so that GPU programs are already built.</dd>
<dt>Valid pixels</dt><dd>The model's mask (probability above 0.5) where depth is positive and finite. Comparisons use pixels valid in both maps.</dd>
<dt>Sample grid</dt><dd>Comparisons between runs use the same evenly spaced pixels in every run of a photo (up to 300,000 per photo, fewer for large studies), so maps of different sizes line up. Ground truth and the per-run measures below use every pixel.</dd>
<dt>AbsRel</dt><dd>Mean of |d − d*| / d*, where d* is the reference (another run, or ground truth). RMSE in metres; RMSE log = RMS of ln(d / d*). δ < 1.25 (1.05, 1.01) = share of pixels where max(d / d*, d* / d) is below that bound.</dd>
<dt>Scale alignment</dt><dd>d is multiplied by the median of d* / d before measuring: what remains is shape error, without the metric scale error.</dd>
<dt>Overall reference</dt><dd>For each photo, the first model that ran (the most capable one chosen) at its highest resolution after 5 passes. Own highest setting: the same for each model separately.</dd>
<dt>Normals Δ</dt><dd>Mean angle between the normal maps of two runs.</dd>
<dt>Normal consistency</dt><dd>Needs no reference: the median angle between the normal head's prediction and the normal of the surface the depth map itself describes (cross product of central differences of the point map), sign ignored, away from depth edges. Lower means depth and normals agree.</dd>
<dt>Change from the previous pass</dt><dd>Mean |ln(d_p / d_{p−1})|: how much pass p moved the depth. Small values mean refinement has settled.</dd>
<dt>Next-higher resolution</dt><dd>AbsRel against the same model and pass at the next larger token count chosen.</dd>
<dt>Depth edges</dt><dd>Share of valid pixels where the 3 × 3 depth range exceeds 4% of the depth: where the official mesh export cuts the surface.</dd>
<dt>Model against model</dt><dd>8-bit ViT-L against full-precision ViT-L, and ViT-L against ViT-G, at the same resolution and pass.</dd></dl>`;
