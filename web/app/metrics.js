// Measures for the analysis window. Pure functions with no DOM: the worker runs analyzeRun() on each
// full-resolution result, and the page compares runs on a sample grid that every run of a photo shares.
import { depthMapEdge } from './export.js';

export const MAX_PASSES = 5;
const DEG = 180 / Math.PI;
const ok = (d) => d > 0 && d < Infinity;  // false for NaN, 0, negative and infinite values

/** Grid of about px samples with the image's aspect ratio. */
export function gridSize(w, h, px) {
  const gw = Math.max(8, Math.round(Math.sqrt((px * w) / h)));
  return { gw, gh: Math.max(8, Math.round((gw * h) / w)) };
}

/** For each sample of a gw x gh grid laid over a W x H map (cell centres), the index of the nearest map pixel. */
export function gridIndex(W, H, gw, gh) {
  const idx = new Uint32Array(gw * gh);
  for (let i = 0; i < gh; i++) {
    const y = Math.min(H - 1, Math.floor(((i + 0.5) * H) / gh));
    for (let j = 0; j < gw; j++) idx[i * gw + j] = y * W + Math.min(W - 1, Math.floor(((j + 0.5) * W) / gw));
  }
  return idx;
}

/** Quantiles of a list of samples (sorted in place). */
export function quantilesOf(samples, qs) {
  samples.sort();
  const n = samples.length;
  return qs.map((q) => (n ? samples[Math.min(n - 1, Math.round(q * (n - 1)))] : NaN));
}

/** Evenly strided samples (at most cap) of values[i] where keep(i). */
function strided(n, cap, keep, value) {
  const st = Math.max(1, Math.ceil(n / cap)), out = new Float32Array(Math.ceil(n / st));
  let k = 0;
  for (let i = 0; i < n; i += st) if (keep(i)) out[k++] = value(i);
  return out.subarray(0, k);
}

/** Median and 95th percentile from a histogram of 0.01-unit bins. */
function histStats(hist, count) {
  const at = (q) => { let c = 0; const want = q * count; for (let i = 0; i < hist.length; i++) { c += hist[i]; if (c >= want) return i / 100; } return (hist.length - 1) / 100; };
  return count ? { median: at(0.5), p95: at(0.95) } : { median: NaN, p95: NaN };
}

/**
 * Depth a against depth b (the reference), over the pixels where both are positive and finite.
 * absRel = mean |a - b| / b; rmse in metres; rmseLog = RMS of ln(a / b); dX = share with max(a/b, b/a) < X.
 * The aligned figures first scale a by median(b / a), which removes a global scale error.
 */
export function compareDepth(a, b) {
  const n = a.length;
  let cnt = 0, sAbs = 0, sSq = 0, sLog = 0, d125 = 0, d105 = 0, d101 = 0;
  for (let i = 0; i < n; i++) {
    const x = a[i], y = b[i];
    if (!ok(x) || !ok(y)) continue;
    cnt++;
    const e = x - y, l = Math.log(x / y), r = x > y ? x / y : y / x;
    sAbs += Math.abs(e) / y; sSq += e * e; sLog += l * l;
    if (r < 1.25) { d125++; if (r < 1.05) { d105++; if (r < 1.01) d101++; } }
  }
  if (!cnt) return null;
  const [scale] = quantilesOf(strided(n, 1 << 20, (i) => ok(a[i]) && ok(b[i]), (i) => b[i] / a[i]), [0.5]);
  let aAbs = 0, a125 = 0, a105 = 0;
  for (let i = 0; i < n; i++) {
    const y = b[i], x0 = a[i];
    if (!ok(x0) || !ok(y)) continue;
    const x = x0 * scale, r = x > y ? x / y : y / x;
    aAbs += Math.abs(x - y) / y;
    if (r < 1.25) { a125++; if (r < 1.05) a105++; }
  }
  return {
    n: cnt, absRel: sAbs / cnt, rmse: Math.sqrt(sSq / cnt), rmseLog: Math.sqrt(sLog / cnt),
    d125: d125 / cnt, d105: d105 / cnt, d101: d101 / cnt,
    scale, absRelAligned: aAbs / cnt, d125Aligned: a125 / cnt, d105Aligned: a105 / cnt,
  };
}

/** Angle in degrees between two normal maps (xyz interleaved; Int16 maps are scaled by 32767), where keep[i]. */
export function compareNormals(a, b, keep) {
  const hist = new Uint32Array(18001);
  let cnt = 0, sum = 0;
  for (let i = 0; i < keep.length; i++) {
    if (!keep[i]) continue;
    const ax = a[3 * i], ay = a[3 * i + 1], az = a[3 * i + 2], bx = b[3 * i], by = b[3 * i + 1], bz = b[3 * i + 2];
    const la = Math.hypot(ax, ay, az), lb = Math.hypot(bx, by, bz);
    if (!la || !lb) continue;
    const ang = Math.acos(Math.max(-1, Math.min(1, (ax * bx + ay * by + az * bz) / (la * lb)))) * DEG;
    hist[Math.min(18000, Math.round(ang * 100))]++; sum += ang; cnt++;
  }
  return cnt ? { n: cnt, mean: sum / cnt, ...histStats(hist, cnt) } : null;
}

/**
 * Agreement between the normal head and the surface the depth map itself describes: normals from the
 * point map (central differences), against the predicted normals, sign ignored, away from depth edges.
 * At most about a million pixels are visited (an even stride over the map).
 */
export function normalConsistency(d, valid, edge, W, H, K, normal) {
  const fx = K[0], fy = K[4], cx = K[2], cy = K[5];
  const st = Math.max(1, Math.round(Math.sqrt((W * H) / 1e6)));
  const hist = new Uint32Array(9001);
  let cnt = 0, sum = 0;
  const X = (x, z) => (((x + 0.5) / W - cx) / fx) * z, Y = (y, z) => (((y + 0.5) / H - cy) / fy) * z;
  for (let y = 1; y < H - 1; y += st) {
    for (let x = 1; x < W - 1; x += st) {
      const i = y * W + x;
      if (!valid[i] || edge[i]) continue;
      const l = i - 1, r = i + 1, u = i - W, b = i + W;
      if (!valid[l] || !valid[r] || !valid[u] || !valid[b]) continue;
      const zl = d[l], zr = d[r], zu = d[u], zb = d[b];
      const ax = X(x + 1, zr) - X(x - 1, zl), ay = Y(y, zr) - Y(y, zl), az = zr - zl;
      const bx = X(x, zb) - X(x, zu), by = Y(y + 1, zb) - Y(y - 1, zu), bz = zb - zu;
      const nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx, ln = Math.hypot(nx, ny, nz);
      const hx = normal[3 * i], hy = normal[3 * i + 1], hz = normal[3 * i + 2], lh = Math.hypot(hx, hy, hz);
      if (!ln || !lh) continue;
      const ang = Math.acos(Math.min(1, Math.abs(nx * hx + ny * hy + nz * hz) / (ln * lh))) * DEG;
      hist[Math.min(9000, Math.round(ang * 100))]++; sum += ang; cnt++;
    }
  }
  return cnt ? { n: cnt, mean: sum / cnt, ...histStats(hist, cnt) } : null;
}

/** Valid-pixel masks of two depth maps: intersection over union. */
export function maskIoU(a, b) {
  let inter = 0, uni = 0;
  for (let i = 0; i < a.length; i++) { const x = ok(a[i]), y = ok(b[i]); if (x || y) { uni++; if (x && y) inter++; } }
  return uni ? inter / uni : NaN;
}

/** Milliseconds a run stopping after `pass` refinement passes takes, from the stage times of one longer run. */
export function passTime(time, pass, steps) {
  let t = (time.prepare || 0) + (time.dense || 0) + (time.post || 0) / (steps + 1);
  for (let k = 0; k < pass; k++) t += (time['index' + k] || 0) + (time['refine' + k] || 0);
  return t;
}

/**
 * Everything the analysis keeps from one run, computed on the full-resolution maps.
 * depth: per pass Float32Array (W*H); maskBin: model mask; normal: Float32 xyz; intrinsics, fov, shift: per pass.
 * gt: optional {W, H, data} in metres, aligned with the photo (any size). grid: {gw, gh} sample grid to return.
 */
export function analyzeRun({ W, H, depth, maskBin, normal, intrinsics, fov, shift, time, steps, gt = null, grid }) {
  const n = W * H, P = depth.length, { gw, gh } = grid, gn = gw * gh;
  const gi = gridIndex(W, H, gw, gh);
  const gDepth = new Float32Array(P * gn), gNormal = new Int16Array(3 * gn), gMask = new Uint8Array(gn);
  for (let k = 0; k < gn; k++) {
    const i = gi[k];
    gMask[k] = maskBin[i];
    for (let c = 0; c < 3; c++) gNormal[3 * k + c] = Math.round(Math.max(-1, Math.min(1, normal[3 * i + c])) * 32767);
  }
  let gtIdx = null, predAtGt = null;
  if (gt) { gtIdx = gridIndex(W, H, gt.W, gt.H); predAtGt = new Float32Array(gt.W * gt.H); }
  let mask = 0;
  for (let i = 0; i < n; i++) mask += maskBin[i];
  const passes = [];
  let valid = new Uint8Array(n), prevValid = new Uint8Array(n);
  for (let p = 0; p < P; p++) {
    const d = depth[p];
    let cnt = 0;
    for (let i = 0; i < n; i++) { const v = maskBin[i] && ok(d[i]) ? 1 : 0; valid[i] = v; cnt += v; }
    const [p05, median, p95] = quantilesOf(strided(n, 1 << 20, (i) => valid[i], (i) => d[i]), [0.05, 0.5, 0.95]);
    const edge = depthMapEdge(d, valid, H, W, 0.04);
    let edges = 0;
    for (let i = 0; i < n; i++) edges += edge[i];
    const consist = normalConsistency(d, valid, edge, W, H, intrinsics[p], normal);
    let change = null;
    if (p > 0) {
      const prev = depth[p - 1];
      let c = 0, s = 0;
      for (let i = 0; i < n; i++) if (valid[i] && prevValid[i]) { s += Math.abs(Math.log(d[i] / prev[i])); c++; }
      const [p95c] = quantilesOf(strided(n, 1 << 20, (i) => valid[i] && prevValid[i], (i) => Math.abs(Math.log(d[i] / prev[i]))), [0.95]);
      change = c ? { mean: s / c, p95: p95c, n: c } : null;
    }
    for (let k = 0; k < gn; k++) gDepth[p * gn + k] = valid[gi[k]] ? d[gi[k]] : NaN;
    let gtm = null;
    if (gt) {
      for (let j = 0; j < predAtGt.length; j++) predAtGt[j] = valid[gtIdx[j]] ? d[gtIdx[j]] : NaN;
      gtm = compareDepth(predAtGt, gt.data);
      if (gtm) { let g = 0; for (let j = 0; j < gt.data.length; j++) if (ok(gt.data[j])) g++; gtm.coverage = gtm.n / Math.max(g, 1); }
    }
    passes.push({
      pass: p, fovX: fov[p].x, fovY: fov[p].y, shift: shift[p], valid: cnt / n, median, p05, p95,
      edges: cnt ? edges / cnt : NaN, consist, change, gt: gtm, ms: passTime(time, p, steps),
    });
    [valid, prevValid] = [prevValid, valid];
  }
  return { passes, mask: mask / n, grid: { gw, gh, depth: gDepth, normal: gNormal, mask: gMask } };
}

/** Compare two runs of the same photo on their shared grid at passes pa and pb. */
export function compareGrid(A, B, pa, pb = pa) {
  const gn = A.gw * A.gh;
  if (gn !== B.gw * B.gh) return null;
  const da = A.depth.subarray(pa * gn, (pa + 1) * gn), db = B.depth.subarray(pb * gn, (pb + 1) * gn);
  const depth = compareDepth(da, db);
  const keep = new Uint8Array(gn);
  for (let k = 0; k < gn; k++) keep[k] = ok(da[k]) && ok(db[k]) ? 1 : 0;
  return { depth, normals: compareNormals(A.normal, B.normal, keep), iou: maskIoU(da, db) };
}

/** Mean of the finite numbers in a list (NaN if none), and how many there were. */
export function meanOf(xs) {
  let s = 0, c = 0;
  for (const x of xs) if (Number.isFinite(x)) { s += x; c++; }
  return c ? s / c : NaN;
}

/** Cells on the time / error Pareto front: no other cell is both faster and closer. */
export function pareto(cells, time, err) {
  const pts = cells.filter((c) => Number.isFinite(time(c)) && Number.isFinite(err(c))).sort((a, b) => time(a) - time(b) || err(a) - err(b));
  const out = [];
  let best = Infinity;
  for (const c of pts) if (err(c) < best) { out.push(c); best = err(c); }
  return out;
}
