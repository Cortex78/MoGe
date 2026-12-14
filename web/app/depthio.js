// Readers for measured depth maps (ground truth) the person drops into the analysis window.
// Float formats are read as metres; 16-bit integer formats use the unit the person picks (millimetres by
// default). Zero, negative and non-finite values mark pixels with no measurement.
// EXR: scanline, uncompressed / RLE / ZIPS / ZIP, HALF / FLOAT / UINT channels.
// TIFF: strips or tiles, none / LZW / Deflate / PackBits, predictors 1-3, 16/32/64-bit samples.
// PNG: 16-bit greyscale (or the first channel of 16-bit colour), non-interlaced. NPY: 2D float/int. PFM: Pf/PF.

export const U16_UNITS = { mm: 0.001, kitti: 1 / 256, dmm: 0.0001, m: 1 };

const td = new TextDecoder();
async function inflate(bytes) {  // zlib-wrapped deflate, as EXR ZIP, TIFF Deflate and PNG use
  const s = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'));
  return new Uint8Array(await new Response(s).arrayBuffer());
}
const HALF = (() => {
  const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
    t[h] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return t;
})();
const fail = (msg) => { throw new Error(msg); };

/** Read a depth file. Returns {W, H, data: Float32Array metres, format}. */
export async function readDepth(file, { u16 = 'mm' } = {}) {
  const buf = new Uint8Array(await file.arrayBuffer());
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const name = file.name || '';
  if (dv.byteLength >= 4 && dv.getUint32(0, true) === 20000630) return readExr(buf, dv);
  if (buf[0] === 0x49 && buf[1] === 0x49 && dv.getUint16(2, true) === 42) return readTiff(buf, dv, true, u16);
  if (buf[0] === 0x4d && buf[1] === 0x4d && dv.getUint16(2, false) === 42) return readTiff(buf, dv, false, u16);
  if (buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47) return readPng(buf, dv, u16);
  if (buf[0] === 0x93 && td.decode(buf.subarray(1, 6)) === 'NUMPY') return readNpy(buf, dv, u16);
  if (buf[0] === 0x50 && (buf[1] === 0x66 || buf[1] === 0x46)) return readPfm(buf, dv);
  return fail(`${name || 'This file'} is not a depth format the page reads (EXR, float or 16-bit TIFF, 16-bit PNG, NPY or PFM).`);
}

// ---------------------------------------------------------------- OpenEXR
function readExr(buf, dv) {
  const ver = dv.getUint32(4, true);
  if (ver & 0x200) fail('Tiled EXR files are not supported; save the depth as a scanline EXR.');
  if (ver & 0x1800) fail('Multi-part or deep EXR files are not supported.');
  let o = 8;
  const str = () => { const s = o; while (buf[o]) o++; return td.decode(buf.subarray(s, o++)); };
  const att = {};
  for (;;) {
    const name = str();
    if (!name) break;
    const type = str(), size = dv.getInt32(o, true); o += 4;
    att[name] = { type, at: o, size }; o += size;
  }
  if (!att.channels || !att.dataWindow) fail('This EXR has no channel list or data window.');
  const chans = [];
  for (let p = att.channels.at; buf[p];) {
    const s = p; while (buf[p]) p++;
    const cname = td.decode(buf.subarray(s, p)); p++;
    chans.push({ name: cname, type: dv.getInt32(p, true), xs: dv.getInt32(p + 8, true), ys: dv.getInt32(p + 12, true) });
    p += 16;
  }
  const comp = att.compression ? buf[att.compression.at] : 0;
  const w = att.dataWindow.at, x0 = dv.getInt32(w, true), y0 = dv.getInt32(w + 4, true), x1 = dv.getInt32(w + 8, true), y1 = dv.getInt32(w + 12, true);
  const W = x1 - x0 + 1, H = y1 - y0 + 1;
  if (chans.some((c) => c.xs !== 1 || c.ys !== 1)) fail('Subsampled EXR channels are not supported.');
  const lines = { 0: 1, 1: 1, 2: 1, 3: 16 }[comp];
  if (!lines) fail(`This EXR uses ${['none', 'RLE', 'ZIPS', 'ZIP', 'PIZ', 'PXR24', 'B44', 'B44A', 'DWAA', 'DWAB'][comp] || 'an unknown'} compression; save it uncompressed or with ZIP.`);
  const pick = ['Y', 'Z', 'depth', 'Depth', 'D', 'R', 'V'].map((k) => chans.findIndex((c) => c.name === k || c.name.endsWith('.' + k))).find((i) => i >= 0) ?? 0;
  const size = (t) => (t === 1 ? 2 : 4);
  const rowBytes = chans.reduce((a, c) => a + size(c.type) * W, 0);
  const chOff = []; chans.reduce((a, c) => (chOff.push(a), a + size(c.type) * W), 0);
  const ch = chans[pick], out = new Float32Array(W * H);
  const blocks = Math.ceil(H / lines);
  return (async () => {
    let p = o;  // offset table follows the header
    const offs = [];
    for (let b = 0; b < blocks; b++) { offs.push(Number(dv.getBigUint64(p, true))); p += 8; }
    for (const off of offs) {
      const y = dv.getInt32(off, true) - y0, len = dv.getInt32(off + 4, true);
      const nl = Math.min(lines, H - y);
      let data = buf.subarray(off + 8, off + 8 + len);
      if (len < nl * rowBytes) data = comp === 1 ? unpredict(unrle(data, nl * rowBytes)) : unpredict(await inflate(data));
      const bv = new DataView(data.buffer, data.byteOffset, data.byteLength);
      for (let l = 0; l < nl; l++) {
        const base = l * rowBytes + chOff[pick], row = (y + l) * W;
        for (let x = 0; x < W; x++) {
          out[row + x] = ch.type === 1 ? HALF[bv.getUint16(base + 2 * x, true)] : ch.type === 2 ? bv.getFloat32(base + 4 * x, true) : bv.getUint32(base + 4 * x, true);
        }
      }
    }
    return { W, H, data: out, format: `EXR, channel ${ch.name}, ${['uint', 'half', 'float'][ch.type]}` };
  })();
}
function unpredict(t) {  // OpenEXR ZIP/RLE: byte predictor, then the two halves interleaved
  for (let i = 1; i < t.length; i++) t[i] = (t[i - 1] + t[i] - 128) & 255;
  const out = new Uint8Array(t.length), half = (t.length + 1) >> 1;
  for (let i = 0, a = 0, b = half; i < t.length; i++) out[i] = i & 1 ? t[b++] : t[a++];
  return out;
}
function unrle(src, n) {
  const out = new Uint8Array(n);
  let i = 0, o = 0;
  while (i < src.length && o < n) {
    const c = (src[i++] << 24) >> 24;
    if (c < 0) { out.set(src.subarray(i, i - c), o); o -= c; i -= c; } else { out.fill(src[i++], o, o + c + 1); o += c + 1; }
  }
  return out;
}

// ---------------------------------------------------------------- TIFF
async function readTiff(buf, dv, le, u16) {
  const ifd = dv.getUint32(4, le), n = dv.getUint16(ifd, le), tags = {};
  const TYPE = { 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 16: 8 };
  for (let k = 0; k < n; k++) {
    const e = ifd + 2 + 12 * k, tag = dv.getUint16(e, le), type = dv.getUint16(e + 2, le), count = dv.getUint32(e + 4, le);
    const bytes = (TYPE[type] || 1) * count, at = bytes <= 4 ? e + 8 : dv.getUint32(e + 8, le), vals = [];
    for (let c = 0; c < Math.min(count, 1 << 20); c++) {
      const q = at + c * (TYPE[type] || 1);
      vals.push(type === 3 || type === 8 ? dv.getUint16(q, le) : type === 4 || type === 9 ? dv.getUint32(q, le) : type === 16 ? Number(dv.getBigUint64(q, le)) : type === 11 ? dv.getFloat32(q, le) : type === 12 ? dv.getFloat64(q, le) : dv.getUint8(q));
    }
    tags[tag] = vals;
  }
  const W = tags[256][0], H = tags[257][0], bps = (tags[258] || [1])[0], spp = (tags[277] || [1])[0];
  const comp = (tags[259] || [1])[0], pred = (tags[317] || [1])[0], fmt = (tags[339] || [1])[0], planar = (tags[284] || [1])[0];
  if (![16, 32, 64].includes(bps)) fail(`This TIFF has ${bps}-bit samples; depth needs 16-bit integers or 32/64-bit floats.`);
  if (![1, 5, 8, 32946, 32773].includes(comp)) fail('This TIFF uses a compression the page does not read (it reads none, LZW, Deflate and PackBits).');
  const bpsB = bps / 8, px = planar === 2 ? bpsB : bpsB * spp;
  const tiled = !!tags[322];
  const tw = tiled ? tags[322][0] : W, th = tiled ? tags[323][0] : (tags[278] || [H])[0];
  const offs = tiled ? tags[324] : tags[273], lens = tiled ? tags[325] : tags[279];
  const across = Math.ceil(W / tw), out = new Float32Array(W * H);
  const read = (v, q) => (bps === 16 ? (fmt === 3 ? HALF[v.getUint16(q, le)] : fmt === 2 ? v.getInt16(q, le) : v.getUint16(q, le)) : bps === 32 ? (fmt === 3 ? v.getFloat32(q, le) : fmt === 2 ? v.getInt32(q, le) : v.getUint32(q, le)) : v.getFloat64(q, le));
  const blocks = planar === 2 ? offs.length / spp : offs.length;  // planar: only the first plane is read
  for (let b = 0; b < blocks; b++) {
    let data = buf.subarray(offs[b], offs[b] + lens[b]);
    if (comp === 5) data = unlzw(data);
    else if (comp === 8 || comp === 32946) data = await inflate(data);
    else if (comp === 32773) data = unpackbits(data, tw * th * px);
    const rows = tiled ? th : Math.min(th, H - b * th);
    const rowB = tw * px;
    if (pred === 2) undiff(data, rows, tw, px / bpsB, bpsB, le);
    else if (pred === 3) data = unfloatpred(data, rows, tw, px / bpsB, bpsB, le);
    const v = new DataView(data.buffer, data.byteOffset, data.byteLength);
    const bx = tiled ? (b % across) * tw : 0, by = tiled ? Math.floor(b / across) * th : b * th;
    for (let r = 0; r < rows && by + r < H; r++) for (let c = 0; c < tw && bx + c < W; c++) {
      const q = r * rowB + c * px;
      if (q + bpsB <= data.length) out[(by + r) * W + bx + c] = read(v, q);
    }
  }
  const isInt = fmt !== 3 && bps === 16;
  if (isInt) { const k = U16_UNITS[u16] ?? 0.001; for (let i = 0; i < out.length; i++) out[i] *= k; }
  return { W, H, data: out, format: `TIFF, ${bps}-bit ${fmt === 3 ? 'float' : 'integer'}${isInt ? ` (${u16})` : ''}` };
}
function unlzw(src) {  // TIFF LZW: MSB-first codes of 9 to 12 bits, code width grows one entry early
  const prefix = new Int32Array(4096), suffix = new Uint8Array(4096), len = new Int32Array(4096);
  for (let i = 0; i < 256; i++) { prefix[i] = -1; suffix[i] = i; len[i] = 1; }
  let out = new Uint8Array(Math.max(1024, src.length * 3)), o = 0, size = 9, bit = 0, next = 258, prev = -1;
  const total = src.length * 8;
  const read = () => {
    if (bit + size > total) return 257;
    const b = bit >> 3, v = ((src[b] << 16) | ((src[b + 1] | 0) << 8) | (src[b + 2] | 0)) >>> (24 - size - (bit & 7));
    bit += size;
    return v & ((1 << size) - 1);
  };
  const write = (code) => {
    const L = len[code];
    if (o + L > out.length) { const g = new Uint8Array(Math.max(out.length * 2, o + L)); g.set(out); out = g; }
    for (let k = L - 1, c = code; k >= 0; k--, c = prefix[c]) out[o + k] = suffix[c];
    o += L;
    return out[o - L];
  };
  const first = (code) => { while (prefix[code] !== -1) code = prefix[code]; return suffix[code]; };
  const add = (p, c) => {
    if (next >= 4096) return;
    prefix[next] = p; suffix[next] = c; len[next] = len[p] + 1; next++;
    if (next >= (1 << size) - 1 && size < 12) size++;
  };
  for (;;) {
    const code = read();
    if (code === 257) break;
    if (code === 256) { size = 9; next = 258; prev = -1; continue; }
    if (prev < 0) { write(code); prev = code; continue; }
    if (code < next) add(prev, write(code));
    else { add(prev, first(prev)); write(code); }
    prev = code;
  }
  return out.subarray(0, o);
}
function unpackbits(src, n) {
  const out = new Uint8Array(n);
  let i = 0, o = 0;
  while (i < src.length && o < n) {
    const c = (src[i++] << 24) >> 24;
    if (c >= 0) { out.set(src.subarray(i, i + c + 1), o); o += c + 1; i += c + 1; } else if (c !== -128) { out.fill(src[i++], o, o - c + 1); o += 1 - c; }
  }
  return out;
}
function undiff(data, rows, w, spp, bpsB, le) {
  const v = new DataView(data.buffer, data.byteOffset, data.byteLength), row = w * spp * bpsB;
  for (let r = 0; r < rows; r++) for (let c = spp; c < w * spp; c++) {
    const q = r * row + c * bpsB, p = q - spp * bpsB;
    if (bpsB === 2) v.setUint16(q, (v.getUint16(q, le) + v.getUint16(p, le)) & 0xffff, le);
    else if (bpsB === 4) v.setUint32(q, (v.getUint32(q, le) + v.getUint32(p, le)) >>> 0, le);
  }
}
function unfloatpred(data, rows, w, spp, bpsB, le) {  // TIFF floating-point predictor: byte deltas, then byte planes
  const out = new Uint8Array(data.length), row = w * spp * bpsB;
  for (let r = 0; r < rows; r++) {
    const s = data.subarray(r * row, (r + 1) * row);
    for (let i = spp; i < row; i++) s[i] = (s[i] + s[i - spp]) & 255;
    const n = w * spp;
    for (let i = 0; i < n; i++) for (let b = 0; b < bpsB; b++) out[r * row + i * bpsB + (le ? bpsB - 1 - b : b)] = s[b * n + i];
  }
  return out;
}

// ---------------------------------------------------------------- PNG (16-bit)
async function readPng(buf, dv, u16) {
  let o = 8, W = 0, H = 0, depth = 0, ctype = 0, inter = 0;
  const idat = [];
  while (o < buf.length) {
    const len = dv.getUint32(o), type = td.decode(buf.subarray(o + 4, o + 8)), d = o + 8;
    if (type === 'IHDR') { W = dv.getUint32(d); H = dv.getUint32(d + 4); depth = buf[d + 8]; ctype = buf[d + 9]; inter = buf[d + 12]; }
    else if (type === 'IDAT') idat.push(buf.subarray(d, d + len));
    else if (type === 'IEND') break;
    o = d + len + 4;
  }
  if (depth !== 16) fail('This PNG has 8-bit values, which cannot hold metric depth; use a 16-bit PNG, a float TIFF or an EXR.');
  if (inter) fail('Interlaced PNGs are not supported.');
  const ch = { 0: 1, 2: 3, 4: 2, 6: 4 }[ctype];
  if (!ch) fail('Unsupported PNG colour type.');
  const total = idat.reduce((a, b) => a + b.length, 0), z = new Uint8Array(total);
  idat.reduce((a, b) => (z.set(b, a), a + b.length), 0);
  const raw = await inflate(z), bpp = 2 * ch, stride = W * bpp, cur = new Uint8Array(stride), prev = new Uint8Array(stride);
  const out = new Float32Array(W * H), k = U16_UNITS[u16] ?? 0.001;
  for (let y = 0; y < H; y++) {
    const f = raw[y * (stride + 1)], src = raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1));
    for (let i = 0; i < stride; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0, b = prev[i], c = i >= bpp ? prev[i - bpp] : 0;
      let v = src[i];
      if (f === 1) v += a; else if (f === 2) v += b; else if (f === 3) v += (a + b) >> 1;
      else if (f === 4) { const p = a + b - c, pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c); v += pa <= pb && pa <= pc ? a : pb <= pc ? b : c; }
      cur[i] = v & 255;
    }
    for (let x = 0; x < W; x++) out[y * W + x] = ((cur[x * bpp] << 8) | cur[x * bpp + 1]) * k;
    prev.set(cur);
  }
  return { W, H, data: out, format: `PNG, 16-bit (${u16})` };
}

// ---------------------------------------------------------------- NumPy .npy and PFM
function readNpy(buf, dv, u16) {
  const major = buf[6], hl = major >= 2 ? dv.getUint32(8, true) : dv.getUint16(8, true), ho = major >= 2 ? 12 : 10;
  const head = td.decode(buf.subarray(ho, ho + hl));
  const descr = head.match(/'descr':\s*'([^']+)'/)?.[1], fortran = /'fortran_order':\s*True/.test(head);
  const shape = (head.match(/'shape':\s*\(([^)]*)\)/)?.[1] || '').split(',').map((s) => s.trim()).filter(Boolean).map(Number);
  if (fortran) fail('Fortran-ordered .npy arrays are not supported; save with np.ascontiguousarray.');
  if (shape.length < 2 || shape.slice(2).some((s) => s !== 1)) fail(`This .npy array has shape (${shape.join(', ')}); depth needs (H, W).`);
  const [H, W] = shape, le = descr[0] !== '>', t = descr.slice(1), o = ho + hl, n = W * H, out = new Float32Array(n);
  const sz = { f2: 2, f4: 4, f8: 8, u2: 2, i2: 2, u4: 4, i4: 4 }[t];
  if (!sz) fail(`This .npy holds ${descr}; depth needs float16/32/64 or 16/32-bit integers.`);
  for (let i = 0; i < n; i++) {
    const q = o + i * sz;
    out[i] = t === 'f4' ? dv.getFloat32(q, le) : t === 'f8' ? dv.getFloat64(q, le) : t === 'f2' ? HALF[dv.getUint16(q, le)] : t === 'u2' ? dv.getUint16(q, le) : t === 'i2' ? dv.getInt16(q, le) : t === 'u4' ? dv.getUint32(q, le) : dv.getInt32(q, le);
  }
  const isInt = t[0] !== 'f';
  if (isInt) { const k = U16_UNITS[u16] ?? 0.001; for (let i = 0; i < n; i++) out[i] *= k; }
  return { W, H, data: out, format: `NPY, ${descr}${isInt ? ` (${u16})` : ''}` };
}
function readPfm(buf, dv) {
  let o = 0;
  const tok = () => { while (/\s/.test(String.fromCharCode(buf[o]))) o++; const s = o; while (!/\s/.test(String.fromCharCode(buf[o]))) o++; return td.decode(buf.subarray(s, o)); };
  const kind = tok(), W = +tok(), H = +tok(), scale = +tok();
  o++;  // one whitespace byte ends the header
  const ch = kind === 'PF' ? 3 : 1, le = scale < 0, out = new Float32Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) out[(H - 1 - y) * W + x] = dv.getFloat32(o + 4 * ch * (y * W + x), le);
  return { W, H, data: out, format: 'PFM, float' };
}
