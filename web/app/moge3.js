// MoGe-3 (ViT-L or ViT-G) in the browser: onnxruntime-web for the networks, JS for everything else.
//
// Pipeline (mirrors MoGeModel v3 forward() + infer(); see web/tools/pipeline_py.py):
//   1. resize the image to the 14 x token grid with PyTorch's antialiased bilinear filter
//   2. DINOv2 positional embedding, bicubic-interpolated exactly like interpolate_pos_encoding
//   3. dense.onnx   -> (u, v, log z), normal, mask logit, log metric scale, encoder feature
//   4. refine_steps x { voxelize log z, build sparse index tables, refiner.onnx, log z += delta }
//   5. post-processing: recover focal & shift (MINPACK Levenberg-Marquardt, as scipy),
//      re-project, metric scale, mask
// The networks run at the model's native resolution (16 * token grid); upsampleRaw() then resizes to
// the photo's size before step 5, as the official infer() does.
//
// Weights come either from the hosted 8-bit packing (packedFiller) or from the user's own copy of the
// official checkpoint (checkpointFiller over ckpt.js), placed by the manifest that export_arch.py writes.

import { stridedCopy } from './ckpt.js';

const F = Math.fround;

// ---------------------------------------------------------------- weights

let HALF = null;
function halfTable() {
  if (HALF) return HALF;
  HALF = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    HALF[h] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return HALF;
}

export { stridedCopy };

/** Decode one packed tensor (see web/tools/pack_weights.py) into out[at .. at + numel). */
export function decodeTensor(t, packed, out, at, defaultGroup = 64) {
  const n = t.numel, p = t.packed;
  let enc = t.enc, tr = !!t.tr;
  if (enc === 'q8t') { enc = 'q8'; tr = true; }  // format 1
  if (enc === 'f32') { out.set(new Float32Array(packed.slice(p, p + 4 * n).buffer), at); return; }
  const H = halfTable();
  if (enc === 'f16') {
    const h = new Uint16Array(packed.buffer, packed.byteOffset + p, n);
    for (let i = 0; i < n; i++) out[at + i] = H[h[i]];
    return;
  }
  const group = t.group || defaultGroup, ng = Math.ceil(n / group);
  const sc = new Uint16Array(packed.buffer, packed.byteOffset + p, ng);
  let value;  // value(i): i-th stored element (in stored order)
  if (enc === 'q8') {
    const q = new Int8Array(packed.buffer, packed.byteOffset + p + 2 * ng, ng * group);
    value = (i) => F(q[i] * H[sc[(i / group) | 0]]);
  } else if (enc === 'q4s' || enc === 'q4a') {
    const asym = enc === 'q4a', mn = asym ? new Uint16Array(packed.buffer, packed.byteOffset + p + 2 * ng, ng) : null;
    const q = new Uint8Array(packed.buffer, packed.byteOffset + p + (asym ? 4 : 2) * ng, (ng * group) >> 1);
    value = (i) => {
      const g = (i / group) | 0, v = (q[i >> 1] >> ((i & 1) << 2)) & 15;
      return asym ? F(F(v * H[sc[g]]) + H[mn[g]]) : F((v - 8) * H[sc[g]]);
    };
  } else throw new Error('unknown encoding ' + enc);
  if (!tr) { for (let i = 0; i < n; i++) out[at + i] = value(i); return; }
  // stored as (..., N, K) with groups along K; write back as (..., K, N)
  const K = t.shape[t.shape.length - 2], N = t.shape[t.shape.length - 1], KN = K * N;
  for (let b = 0; b < n; b += KN) for (let nn = 0; nn < N; nn++) {
    const src = b + nn * K;
    for (let k = 0; k < K; k++) out[at + b + k * N + nn] = value(src + k);
  }
}

/** The positional embedding packed with the hosted weights. */
export function decodePosEmbed(manifest, packed) {
  const t = manifest.posEmbed?.packed !== undefined ? manifest.posEmbed : manifest.tensors.find((x) => x.model === 'pos_embed');
  const out = new Float32Array(t.numel);
  decodeTensor(t, packed, out, 0, manifest.group);
  return out;
}

/** Fill a tensor from the hosted packed weights. */
export const packedFiller = (manifest, packed) => (t, out, at) => decodeTensor(t, packed, out, at, manifest.group);

/** Fill a tensor from an official checkpoint (ckpt.js openCheckpoint) through its src view. */
export function checkpointFiller(ck, extras = null) {
  let key = null, src = null;
  return async (t, out, at) => {
    if (t.extra !== undefined) { out.set(new Float32Array(extras.buffer, extras.byteOffset + t.extra, t.numel), at); return; }
    const s = t.src;
    if (s.key !== key) { src = null; src = await ck.read(s.key); key = s.key; }
    stridedCopy(src, s.off, s.shape, s.strides, out, at);
  };
}

/**
 * External-data files of one graph ('dense' | 'refiner'): [{ path, data: Uint8Array }], each
 * tensor written by fill(tensor, Float32Array, elementOffset). Files are at most 1 GiB, as
 * onnxruntime-web addresses external data with 32-bit offsets.
 */
export async function buildFiles(manifest, key, fill, onBytes = () => {}) {
  const m = manifest.models[key], files = m.files || [{ name: m.data, bytes: m.bytes }], out = [];
  for (let f = 0; f < files.length; f++) {
    const buf = new Float32Array(files[f].bytes / 4);
    for (const t of manifest.tensors) {
      if (t.model !== key || (t.file ?? 0) !== f) continue;
      await fill(t, buf, t.offset / 4);
      onBytes(4 * t.numel);
    }
    out.push({ path: files[f].name, data: new Uint8Array(buf.buffer) });
  }
  return out;
}

/** Largest GPU buffer (bytes) a run at numTokens needs, from the manifest's architecture numbers. */
export function bufferNeed(manifest, numTokens) {
  const L = manifest.limits, t = numTokens + 1;
  return Math.max(L.perToken * numTokens, 4 * L.headGroup * t * t, 4 * L.mlp * t);
}

// ---------------------------------------------------------------- preprocessing

export function roundHalfEven(x) {
  const r = Math.round(x);
  return (Math.abs(x % 1) === 0.5 && r % 2 !== 0) ? r - 1 : r;
}

/** MoGe's token grid for an image: (rows, cols) with rows * cols ~= numTokens, matching its aspect ratio. */
export function tokenGrid(h, w, numTokens) {
  const ar = w / h;
  return [roundHalfEven(Math.sqrt(numTokens / ar)), roundHalfEven(Math.sqrt(numTokens * ar))];
}

function aaWeights(inSize, outSize) {
  // PyTorch _upsample_bilinear2d_aa (align_corners=False), PIL-style triangle filter
  const scale = F(inSize / outSize);
  const support = scale >= 1 ? scale : 1;
  const invscale = scale >= 1 ? F(1 / scale) : 1;
  const idx = [], wts = [];
  for (let i = 0; i < outSize; i++) {
    const center = F(scale * (i + 0.5));
    const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
    const xsize = Math.min(Math.trunc(center + support + 0.5), inSize) - xmin;
    const w = new Float64Array(xsize);
    let total = 0;
    for (let j = 0; j < xsize; j++) {
      const x = Math.abs(F((F(j + xmin - center) + 0.5) * invscale));
      w[j] = x < 1 ? F(1 - x) : 0;
      total = F(total + w[j]);
    }
    if (total !== 0) for (let j = 0; j < xsize; j++) w[j] = F(w[j] / total);
    idx.push(xmin); wts.push(w);
  }
  return { idx, wts };
}

/** RGBA uint8 (h, w) -> CHW float32 (3, oh, ow) in [0, 1], antialiased bilinear like F.interpolate(antialias=True). */
export function resizeImageAA(rgba, w, h, ow, oh) {
  const src = new Float32Array(3 * h * w);
  for (let i = 0; i < h * w; i++) for (let c = 0; c < 3; c++) src[c * h * w + i] = F(rgba[4 * i + c] / 255);
  const X = ow === w ? null : aaWeights(w, ow), Y = oh === h ? null : aaWeights(h, oh);
  // horizontal pass first, then vertical (as PyTorch's separable CPU kernel)
  const tmp = X ? new Float32Array(3 * h * ow) : src, tw = X ? ow : w;
  if (X) {
    for (let c = 0; c < 3; c++) for (let y = 0; y < h; y++) {
      const row = c * h * w + y * w, orow = c * h * ow + y * ow;
      for (let x = 0; x < ow; x++) {
        const x0 = X.idx[x], wt = X.wts[x];
        let acc = F(src[row + x0] * wt[0]);
        for (let j = 1; j < wt.length; j++) acc = F(acc + F(src[row + x0 + j] * wt[j]));
        tmp[orow + x] = acc;
      }
    }
  }
  if (!Y) return tmp;
  const out = new Float32Array(3 * oh * ow);
  for (let c = 0; c < 3; c++) for (let y = 0; y < oh; y++) {
    const y0 = Y.idx[y], wt = Y.wts[y];
    for (let x = 0; x < tw; x++) {
      let acc = F(tmp[c * h * tw + y0 * tw + x] * wt[0]);
      for (let j = 1; j < wt.length; j++) acc = F(acc + F(tmp[c * h * tw + (y0 + j) * tw + x] * wt[j]));
      out[c * oh * ow + y * ow + x] = acc;
    }
  }
  return out;
}

function cubicCoeffs(t) {
  const A = -0.75;
  const c1 = (x) => ((A + 2) * x - (A + 3)) * x * x + 1;
  const c2 = (x) => ((A * x - 5 * A) * x + 8 * A) * x - 4 * A;
  return [F(c2(t + 1)), F(c1(t)), F(c1(1 - t)), F(c2(2 - t))];
}

function bicubicAxis(inSize, outSize, scaleFactor) {
  const scale = F(1 / scaleFactor);
  const idx = new Int32Array(outSize * 4), w = new Float32Array(outSize * 4);
  for (let i = 0; i < outSize; i++) {
    const real = F(F(scale * (i + 0.5)) - 0.5);
    const i0 = Math.min(Math.floor(real), inSize - 1);  // not clamped below: guard_index_and_lambda
    const t = Math.min(Math.max(F(real - i0), 0), 1);
    const c = cubicCoeffs(t);
    for (let j = 0; j < 4; j++) {
      idx[4 * i + j] = Math.max(Math.min(i0 - 1 + j, inSize - 1), 0);
      w[4 * i + j] = c[j];
    }
  }
  return { idx, w };
}

/** DINOv2 interpolate_pos_encoding (bicubic, scale_factor = (n + 0.1) / M) -> (1 + bh * bw, C). */
export function interpPosEmbed(pos, shape, bh, bw) {
  const C = shape[2], N = shape[1] - 1, M = Math.round(Math.sqrt(N));
  const Y = bicubicAxis(M, bh, (bh + 0.1) / M), X = bicubicAxis(M, bw, (bw + 0.1) / M);
  const out = new Float32Array((1 + bh * bw) * C);
  out.set(pos.subarray(0, C), 0);
  const row = new Float64Array(4);
  for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) {
    const o = (1 + y * bw + x) * C;
    for (let c = 0; c < C; c++) {
      for (let jy = 0; jy < 4; jy++) {
        const sy = Y.idx[4 * y + jy];
        let acc = 0;
        for (let jx = 0; jx < 4; jx++) {
          const v = pos[(1 + sy * M + X.idx[4 * x + jx]) * C + c];
          acc = jx === 0 ? F(v * X.w[4 * x]) : F(acc + F(v * X.w[4 * x + jx]));
        }
        row[jy] = acc;
      }
      let acc = F(row[0] * Y.w[4 * y]);
      for (let jy = 1; jy < 4; jy++) acc = F(acc + F(row[jy] * Y.w[4 * y + jy]));
      out[o + c] = acc;
    }
  }
  return out;
}

function linspace(a, b, n) {
  // torch.linspace in float32 (scalar path)
  const s = F(a), e = F(b), out = new Float32Array(n);
  if (n === 1) { out[0] = s; return out; }
  const step = F((e - s) / (n - 1)), half = Math.floor(n / 2);
  for (let i = 0; i < n; i++) out[i] = i < half ? F(s + F(step * i)) : F(e - F(step * (n - i - 1)));
  return out;
}

/** normalized_view_plane_uv -> CHW (2, h, w) float32. */
export function viewPlaneUV(w, h, ar) {
  const sx = ar / Math.sqrt(1 + ar * ar), sy = 1 / Math.sqrt(1 + ar * ar);
  const u = linspace(-sx * (w - 1) / w, sx * (w - 1) / w, w), v = linspace(-sy * (h - 1) / h, sy * (h - 1) / h, h);
  const out = new Float32Array(2 * h * w);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { out[y * w + x] = u[x]; out[h * w + y * w + x] = v[y]; }
  return out;
}

// ---------------------------------------------------------------- sparse index tables

const OFFSETS = [];
for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (let c = -1; c <= 1; c++) OFFSETS.push([a, b, c]);

/** Port of web/tools/sparse_index.py build_tables (identical tables, identical order). */
export function buildTables(logz, H, W, levels = 5, resolution = 256) {
  const M0 = H * W;
  const zq = new Int32Array(M0);
  let zmin = Infinity;
  for (let i = 0; i < M0; i++) { zq[i] = roundHalfEven(logz[i] * resolution); if (zq[i] < zmin) zmin = zq[i]; }
  for (let i = 0; i < M0; i++) zq[i] -= zmin;

  const t = {};
  // level 0: height field, one voxel per pixel
  const nbr0 = new Int32Array(27 * M0).fill(M0);
  OFFSETS.forEach(([di, dj, dz], v) => {
    const base = v * M0;
    for (let i = Math.max(0, -di); i < H - Math.max(0, di); i++) {
      for (let j = Math.max(0, -dj); j < W - Math.max(0, dj); j++) {
        const p = i * W + j, n = (i + di) * W + (j + dj);
        if (zq[n] === zq[p] + dz) nbr0[base + p] = n;
      }
    }
  });
  t.nbr0 = { data: nbr0, dims: [27, M0] };

  let ci = new Int32Array(M0), cj = new Int32Array(M0), cz = zq;
  for (let i = 0; i < H; i++) for (let j = 0; j < W; j++) { ci[i * W + j] = i; cj[i * W + j] = j; }
  let h = H, w = W;
  for (let l = 0; l < levels - 1; l++) {
    const M = ci.length, h2 = (h + 1) >> 1, w2 = (w + 1) >> 1;
    let zmax = 0;
    for (let m = 0; m < M; m++) if ((cz[m] >> 1) > zmax) zmax = cz[m] >> 1;
    const Z2 = zmax + 2;
    const key = new Float64Array(M);
    for (let m = 0; m < M; m++) key[m] = ((ci[m] >> 1) * w2 + (cj[m] >> 1)) * Z2 + (cz[m] >> 1);
    const sorted = key.slice().sort();
    let P = 0;
    for (let m = 0; m < M; m++) if (m === 0 || sorted[m] !== sorted[m - 1]) sorted[P++] = sorted[m];
    const ukey = sorted.subarray(0, P);
    const parent = new Int32Array(M);
    for (let m = 0; m < M; m++) {
      let lo = 0, hi = P - 1;
      const k = key[m];
      while (lo < hi) { const mid = (lo + hi) >> 1; if (ukey[mid] < k) lo = mid + 1; else hi = mid; }
      parent[m] = lo;
    }
    const count = new Int32Array(P), children = new Int32Array(8 * P).fill(M);
    for (let m = 0; m < M; m++) { const p = parent[m]; children[count[p]++ * P + p] = m; }
    const poolw = new Float32Array(P);
    for (let p = 0; p < P; p++) poolw[p] = F(1 / count[p]);
    const qi = new Int32Array(P), qj = new Int32Array(P), qz = new Int32Array(P);
    for (let p = 0; p < P; p++) {
      const k = ukey[p], col = Math.floor(k / Z2);
      qz[p] = k - col * Z2; qi[p] = Math.floor(col / w2); qj[p] = col - qi[p] * w2;
    }
    t['up' + l] = { data: parent, dims: [M] };
    t['pool' + l] = { data: children, dims: [8, P] };
    t['poolw' + l] = { data: poolw, dims: [P, 1] };
    ci = qi; cj = qj; cz = qz; h = h2; w = w2;
    // neighbours at level l + 1: voxels are sorted by (column, z) -> column CSR lookup
    const colStart = new Int32Array(h * w + 1);
    for (let p = 0; p < P; p++) colStart[ci[p] * w + cj[p] + 1]++;
    for (let c = 0; c < h * w; c++) colStart[c + 1] += colStart[c];
    const nbr = new Int32Array(27 * P).fill(P);
    OFFSETS.forEach(([di, dj, dz], v) => {
      const base = v * P;
      for (let p = 0; p < P; p++) {
        const ni = ci[p] + di, nj = cj[p] + dj, nz = cz[p] + dz;
        if (ni < 0 || ni >= h || nj < 0 || nj >= w || nz < 0) continue;
        const col = ni * w + nj;
        for (let s = colStart[col], e = colStart[col + 1]; s < e; s++) if (cz[s] === nz) { nbr[base + p] = s; break; }
      }
    });
    t['nbr' + (l + 1)] = { data: nbr, dims: [27, P] };
  }
  const encidx = new Int32Array(ci.length);
  for (let p = 0; p < ci.length; p++) encidx[p] = ci[p] * w + cj[p];
  t.encidx = { data: encidx, dims: [ci.length] };
  return t;
}

// ---------------------------------------------------------------- focal & shift (scipy least_squares 'lm')

function enorm(a) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * a[i]; return Math.sqrt(s); }

function lmpar1(r, diag, qtb, delta, par) {
  // MINPACK lmpar for a single parameter
  const dwarf = 2.2250738585072014e-308;
  let x = r !== 0 ? qtb / r : 0;
  let iter = 0;
  let dxnorm = Math.abs(diag * x), fp = dxnorm - delta;
  if (fp <= 0.1 * delta) return [0, x];
  let parl = 0;
  if (r !== 0) {
    const w = (diag * ((diag * x) / dxnorm)) / r;
    parl = ((fp / delta) / Math.abs(w)) / Math.abs(w);
  }
  const gnorm = Math.abs((r * qtb) / diag);
  let paru = gnorm / delta;
  if (paru === 0) paru = dwarf / Math.min(delta, 0.1);
  par = Math.min(Math.max(par, parl), paru);
  if (par === 0) par = gnorm / dxnorm;
  for (;;) {
    iter++;
    if (par === 0) par = Math.max(dwarf, 0.001 * paru);
    const d = Math.sqrt(par) * diag;
    const s2 = r * r + d * d;
    x = s2 !== 0 ? (r * qtb) / s2 : 0;
    const sdiag = Math.sqrt(s2);
    dxnorm = Math.abs(diag * x);
    const prev = fp;
    fp = dxnorm - delta;
    if (Math.abs(fp) <= 0.1 * delta || (parl === 0 && fp <= prev && prev < 0) || iter === 10) break;
    const w = Math.abs((diag * ((diag * x) / dxnorm)) / sdiag);
    const parc = ((fp / delta) / w) / w;
    if (fp > 0) parl = Math.max(parl, par);
    if (fp < 0) paru = Math.min(paru, par);
    par = Math.max(parl, par + parc);
  }
  return [par, x];
}

/** scipy.optimize.least_squares(fun, x0=0, method='lm', ftol) for one parameter (MINPACK lmder, x_scale='jac'). */
export function leastSquares1(fun, { x0 = 0, ftol = 1e-3, xtol = 1e-8, gtol = 1e-8, maxfev = 100 } = {}) {
  const eps = 2.220446049250313e-16, rel = Math.sqrt(eps);
  let x = x0, fvec = fun(x), nfev = 1, fnorm = enorm(fvec);
  let par = 0, iter = 1, delta = 0, xnorm = 0, diag = 0;
  for (;;) {
    // 2-point finite-difference Jacobian (scipy approx_derivative)
    const h = rel * (x >= 0 ? 1 : -1) * Math.max(1, Math.abs(x)), dx = (x + h) - x;
    const f1 = fun(x + h);
    const J = new Float64Array(fvec.length);
    for (let i = 0; i < J.length; i++) J[i] = (f1[i] - fvec[i]) / dx;
    const jnorm = enorm(J);
    let jf = 0;
    for (let i = 0; i < J.length; i++) jf += J[i] * fvec[i];
    const r = jnorm, qtf = jnorm !== 0 ? jf / jnorm : 0;
    if (iter === 1) {
      diag = jnorm === 0 ? 1 : jnorm;
      xnorm = Math.abs(diag * x);
      delta = 100 * xnorm;
      if (delta === 0) delta = 100;
    }
    const gnorm = fnorm !== 0 && jnorm !== 0 ? Math.abs((r * qtf) / fnorm / jnorm) : 0;
    if (gnorm <= gtol) return x;
    diag = Math.max(diag, jnorm);
    for (;;) {
      let step;
      [par, step] = lmpar1(r, diag, qtf, delta, par);
      const p = -step, xnew = x + p, pnorm = Math.abs(diag * p);
      if (iter === 1) delta = Math.min(delta, pnorm);
      const fnew = fun(xnew);
      nfev++;
      const fnorm1 = enorm(fnew);
      const actred = 0.1 * fnorm1 < fnorm ? 1 - (fnorm1 / fnorm) ** 2 : -1;
      const t1 = Math.abs(r * p) / fnorm, t2 = (Math.sqrt(par) * pnorm) / fnorm;
      const prered = t1 * t1 + (t2 * t2) / 0.5, dirder = -(t1 * t1 + t2 * t2);
      const ratio = prered !== 0 ? actred / prered : 0;
      if (ratio <= 0.25) {
        let temp = actred >= 0 ? 0.5 : (0.5 * dirder) / (dirder + 0.5 * actred);
        if (0.1 * fnorm1 >= fnorm || temp < 0.1) temp = 0.1;
        delta = temp * Math.min(delta, pnorm / 0.1);
        par /= temp;
      } else if (par === 0 || ratio >= 0.75) {
        delta = pnorm / 0.5;
        par *= 0.5;
      }
      if (ratio >= 1e-4) { x = xnew; xnorm = Math.abs(diag * x); fvec = fnew; fnorm = fnorm1; iter++; }
      if ((Math.abs(actred) <= ftol && prered <= ftol && 0.5 * ratio <= 1) || delta <= xtol * xnorm) return x;
      if (nfev >= maxfev || (Math.abs(actred) <= eps && prered <= eps && 0.5 * ratio <= 1) || delta <= eps * xnorm || gnorm <= eps) return x;
      if (ratio >= 1e-4) break;
    }
  }
}

/** recover_focal_shift on an affine point map (H, W, 3) with mask, on a 64 x 64 nearest-downsampled grid. */
export function recoverFocalShift(pts, mask, H, W, focal = null, size = 64) {
  const uv = viewPlaneUV(W, H, W / H);  // aspect of the map itself, as recover_focal_shift
  const sy = F(H / size), sx = F(W / size);
  const xs = [], ys = [], zs = [], us = [], vs = [];
  for (let y = 0; y < size; y++) {
    const iy = size === H ? y : size === 2 * H ? y >> 1 : Math.min(Math.floor(F(y * sy)), H - 1);
    for (let x = 0; x < size; x++) {
      const ix = size === W ? x : size === 2 * W ? x >> 1 : Math.min(Math.floor(F(x * sx)), W - 1);
      const p = iy * W + ix;
      if (mask && !mask[p]) continue;
      xs.push(pts[3 * p]); ys.push(pts[3 * p + 1]); zs.push(pts[3 * p + 2]);
      us.push(uv[p]); vs.push(uv[H * W + p]);
    }
  }
  const n = xs.length;
  if (n < 2) return { focal: focal ?? 1, shift: 0 };
  const proj = (shift) => {
    const px = new Float64Array(n), py = new Float64Array(n);
    for (let i = 0; i < n; i++) { const d = zs[i] + shift; px[i] = xs[i] / d; py[i] = ys[i] / d; }
    return [px, py];
  };
  const bestF = (px, py) => {
    let a = 0, b = 0;
    for (let i = 0; i < n; i++) { a += px[i] * us[i] + py[i] * vs[i]; b += px[i] * px[i] + py[i] * py[i]; }
    return a / b;
  };
  const resid = (shift) => {
    const [px, py] = proj(shift), f = focal ?? bestF(px, py), e = new Float64Array(2 * n);
    for (let i = 0; i < n; i++) { e[2 * i] = f * px[i] - us[i]; e[2 * i + 1] = f * py[i] - vs[i]; }
    return e;
  };
  const shift = F(leastSquares1(resid));
  if (focal != null) return { focal, shift };
  const [px, py] = proj(shift);
  return { focal: F(bestF(px, py)), shift };
}

// ---------------------------------------------------------------- post-processing

/** F.interpolate(x, (oh, ow), mode='bilinear', align_corners=False) of one (h, w) plane. */
export function resizeBilinear(src, h, w, oh, ow, out = new Float32Array(oh * ow)) {
  const sy = F(h / oh), sx = F(w / ow);
  const x0 = new Int32Array(ow), x1 = new Int32Array(ow), lx = new Float32Array(ow), hx = new Float32Array(ow);
  for (let x = 0; x < ow; x++) {
    const r = Math.max(F(F(sx * F(x + 0.5)) - 0.5), 0), i = Math.min(Math.floor(r), w - 1);
    x0[x] = i; x1[x] = i < w - 1 ? i + 1 : i; lx[x] = Math.min(Math.max(F(r - i), 0), 1); hx[x] = F(1 - lx[x]);
  }
  for (let y = 0; y < oh; y++) {
    const r = Math.max(F(F(sy * F(y + 0.5)) - 0.5), 0), i = Math.min(Math.floor(r), h - 1);
    const ly = Math.min(Math.max(F(r - i), 0), 1), hy = F(1 - ly), a = i * w, b = (i < h - 1 ? i + 1 : i) * w, o = y * ow;
    for (let x = 0; x < ow; x++) {
      const p = x0[x], q = x1[x];
      out[o + x] = F(F(hy * F(F(hx[x] * src[a + p]) + F(lx[x] * src[a + q]))) + F(ly * F(F(hx[x] * src[b + p]) + F(lx[x] * src[b + q]))));
    }
  }
  return out;
}

/**
 * The official infer() output size: resize (u, v, log z) of every step, the mask logit and the raw
 * normal to (oh, ow) with bilinear interpolation, as MoGeModel.forward does, before finalize().
 */
export function upsampleRaw(raw, oh, ow) {
  const { H, W } = raw, n = H * W, m = oh * ow;
  const up = (a, at = 0) => resizeBilinear(at ? a.subarray(at, at + n) : a, H, W, oh, ow);
  const logit = up(raw.maskLogit), maskProb = new Float32Array(m);
  for (let i = 0; i < m; i++) maskProb[i] = F(1 / (1 + Math.exp(-logit[i])));
  const nx = up(raw.normalRaw, 0), ny = up(raw.normalRaw, n), nz = up(raw.normalRaw, 2 * n), normal = new Float32Array(3 * m);
  for (let i = 0; i < m; i++) {
    const len = Math.max(Math.sqrt(nx[i] * nx[i] + ny[i] * ny[i] + nz[i] * nz[i]), 1e-12);
    normal[3 * i] = F(nx[i] / len); normal[3 * i + 1] = F(ny[i] / len); normal[3 * i + 2] = F(nz[i] / len);
  }
  return {
    ...raw, H: oh, W: ow, u: up(raw.u), v: up(raw.v), maskProb, normal,
    logzSteps: raw.logzSteps.map((z) => up(z)), maskLogit: null, normalRaw: null,
  };
}

/**
 * Turn one refinement step into camera-space geometry (MoGeModel v3 infer()).
 * raw: { logz, u, v (Float32Array H*W), maskProb, metricScale, H, W, ar }
 */
export function finalize(raw, logz, { fovX = null } = {}) {
  const { H, W, ar, u, v } = raw, n = H * W;
  const affine = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    const z = F(Math.exp(logz[i]));
    affine[3 * i] = F(u[i] * z); affine[3 * i + 1] = F(v[i] * z); affine[3 * i + 2] = z;
  }
  const maskBin = new Uint8Array(n);
  for (let i = 0; i < n; i++) maskBin[i] = raw.maskProb[i] > 0.5 ? 1 : 0;
  let fixed = null;
  if (fovX != null) fixed = F(ar / Math.sqrt(1 + ar * ar) / Math.tan(((fovX * Math.PI) / 180) / 2));
  const { focal, shift } = recoverFocalShift(affine, maskBin, H, W, fixed);
  const k = Math.sqrt(1 + ar * ar);
  const fx = F(((focal / 2) * k) / ar), fy = F((focal / 2) * k);
  const s = raw.metricScale;
  const points = new Float32Array(3 * n), depth = new Float32Array(n), mask = new Uint8Array(n);
  const uc = linspace(0.5 / W, 1 - 0.5 / W, W), vc = linspace(0.5 / H, 1 - 0.5 / H, H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x;
    const d = F(affine[3 * i + 2] + shift);
    points[3 * i] = F(F(F((uc[x] - 0.5) / fx) * d) * s);
    points[3 * i + 1] = F(F(F((vc[y] - 0.5) / fy) * d) * s);
    points[3 * i + 2] = F(d * s);
    depth[i] = F(d * s);
    mask[i] = maskBin[i] && depth[i] > 0 ? 1 : 0;
  }
  const intrinsics = [fx, 0, 0.5, 0, fy, 0.5, 0, 0, 1];
  const fov = { x: (2 * Math.atan(0.5 / fx) * 180) / Math.PI, y: (2 * Math.atan(0.5 / fy) * 180) / Math.PI };
  return { points, depth, mask, intrinsics, focal, shift, fov, W, H };
}

/** utils3d depth_map_edge(depth, ltol) on a masked depth map: 1 where inverse depth has a sharp step. */
export function depthEdges(depth, mask, H, W, ltol = 0.005) {
  const n = H * W, disp = new Float64Array(n), lap = new Float64Array(n), edge = new Uint8Array(n);
  for (let i = 0; i < n; i++) disp[i] = mask[i] ? 1 / depth[i] : 0;  // masked depth is inf -> disparity 0
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let s = 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const yy = Math.min(Math.max(y + dy, 0), H - 1), xx = Math.min(Math.max(x + dx, 0), W - 1);  // edge padding
      s += disp[yy * W + xx];
    }
    const i = y * W + x;
    lap[i] = (disp[i] - s / 9) / disp[i];
  }
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let mx = -Infinity, mn = Infinity;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const yy = y + dy, xx = x + dx;
      if (yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
      const v = lap[yy * W + xx];
      if (Number.isNaN(v)) continue;
      if (v > mx) mx = v;
      if (v < mn) mn = v;
    }
    edge[y * W + x] = mx > ltol && mn < -ltol ? 1 : 0;
  }
  return edge;
}

// ---------------------------------------------------------------- model

export class MoGe3 {
  constructor(ort, sessions, posEmbed, posShape) {
    this.ort = ort; this.dense = sessions.dense; this.refiner = sessions.refiner;
    this.posEmbed = posEmbed; this.posShape = posShape;
  }

  /**
   * Build both sessions. fill(tensor, out, at) writes each initializer (packedFiller or
   * checkpointFiller); a graph's external data exists only until its session is created.
   * graphs: { dense, refiner } Uint8Array; posEmbed: { data, shape }; ep: 'webgpu' | 'wasm'
   */
  static async create(ort, manifest, graphs, fill, posEmbed, ep = 'webgpu', { onStage = () => {}, onBytes = () => {}, options = {} } = {}) {
    const sessions = {};
    for (const key of ['refiner', 'dense']) {
      onStage('decode', key);
      let files = await buildFiles(manifest, key, fill, onBytes);
      onStage('session', key);
      sessions[key] = await ort.InferenceSession.create(graphs[key], {
        executionProviders: [ep],
        graphOptimizationLevel: 'all',
        externalData: files.map((f) => ({ path: f.path, data: f.data })),
        ...options,
      });
      files = null;
    }
    return new MoGe3(ort, sessions, posEmbed.data, posEmbed.shape);
  }

  /** rgba: Uint8(Clamped)Array (h, w, 4). Returns raw per-step predictions; use finalize() for geometry. */
  async infer(rgba, width, height, { numTokens = 1200, steps = 3, onStage = () => {} } = {}) {
    const { ort } = this, T = (type, data, dims) => new ort.Tensor(type, data, dims);
    const time = {}, t0 = performance.now();
    let tick = t0;
    const lap = (name) => { const now = performance.now(); time[name] = now - tick; tick = now; };
    const ar = width / height;
    const [bh, bw] = tokenGrid(height, width, numTokens);
    onStage('Preparing image', 0);
    const image = resizeImageAA(rgba, width, height, 14 * bw, 14 * bh);
    const pos = interpPosEmbed(this.posEmbed, this.posShape, bh, bw);
    const feed = { image: T('float32', image, [1, 3, 14 * bh, 14 * bw]), pos_embed: T('float32', pos, [1, 1 + bh * bw, this.posShape[2]]) };
    for (let l = 0; l < 5; l++) feed['uv' + l] = T('float32', viewPlaneUV(bw << l, bh << l, ar), [1, 2, bh << l, bw << l]);
    lap('prepare');
    onStage('Running DINOv2 encoder + heads', 1);
    const d = await this.dense.run(feed);
    lap('dense');
    const H = 16 * bh, W = 16 * bw, n = H * W;
    const coord = d.coord.data, feat0 = d.feat0;
    const u = coord.slice(0, n), v = coord.slice(n, 2 * n);
    let logz = coord.slice(2 * n, 3 * n);
    const logzSteps = [logz.slice()];
    const feats = new Float32Array(3 * n);
    const featHost = T('float32', feat0.data, feat0.dims);
    for (let s = 0; s < steps; s++) {
      onStage(`Sparse 3D refinement ${s + 1}/${steps}`, 2 + s);
      const tb = buildTables(logz, H, W);
      for (let i = 0; i < n; i++) { feats[3 * i] = u[i]; feats[3 * i + 1] = v[i]; feats[3 * i + 2] = logz[i]; }
      const rf = { feats: T('float32', feats, [n, 3]), feat0: featHost };
      for (const [k, x] of Object.entries(tb)) rf[k] = T(x.data instanceof Float32Array ? 'float32' : 'int32', x.data, x.dims);
      lap('index' + s);
      const out = await this.refiner.run(rf);
      const dz = out.dlogz.data;
      logz = logz.slice();
      for (let i = 0; i < n; i++) logz[i] = F(logz[i] + dz[i]);
      logzSteps.push(logz.slice());
      lap('refine' + s);
    }
    const maskProb = new Float32Array(n), m = d.mask.data;
    for (let i = 0; i < n; i++) maskProb[i] = F(1 / (1 + Math.exp(-m[i])));
    const normal = new Float32Array(3 * n), nr = d.normal.data;
    for (let i = 0; i < n; i++) {
      const a = nr[i], b = nr[n + i], c = nr[2 * n + i], len = Math.max(Math.sqrt(a * a + b * b + c * c), 1e-12);
      normal[3 * i] = F(a / len); normal[3 * i + 1] = F(b / len); normal[3 * i + 2] = F(c / len);
    }
    const metricScale = F(Math.exp(d.scale.data[0]));
    const maskLogit = m.slice(0, n), normalRaw = nr.slice(0, 3 * n);
    for (const t of Object.values(d)) t.dispose?.();
    time.total = performance.now() - t0;
    return { H, W, ar, bh, bw, u, v, logzSteps, maskProb, maskLogit, normal, normalRaw, metricScale, time };
  }
}
