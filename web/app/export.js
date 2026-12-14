// Writers for the result files: OpenEXR (float32, uncompressed), float32 TIFF, binary PLY,
// glTF binary (.glb) and ZIP (stored). Pure functions on typed arrays, no DOM, so Node can test them.
// The file set and conventions follow the official moge/scripts/infer.py.

const enc = new TextEncoder();

// ---------- CRC-32 (ZIP)
const CRC = new Uint32Array(256);
for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; CRC[n] = c >>> 0; }
export function crc32(u8, crc = 0) {
  let c = ~crc >>> 0;
  for (let i = 0; i < u8.length; i++) c = CRC[(c ^ u8[i]) & 255] ^ (c >>> 8);
  return ~c >>> 0;
}

const bytesOf = (d) => (d instanceof Uint8Array ? d : new Uint8Array(d.buffer, d.byteOffset, d.byteLength));
const sizeOf = (parts) => parts.reduce((a, p) => a + (p instanceof Blob ? p.size : p.byteLength), 0);

// ---------- ZIP, stored (the maps are float data that barely compresses; PNG and JPEG already are)
// entries: [{ name, parts: [Uint8Array | typed array | Blob, ...] }]
export async function zipStore(entries, onProgress = () => {}) {
  const out = [], central = [], now = new Date();
  const time = (now.getHours() << 11) | (now.getMinutes() << 5) | (now.getSeconds() >> 1);
  const date = ((now.getFullYear() - 1980) << 9) | ((now.getMonth() + 1) << 5) | now.getDate();
  let offset = 0;
  for (const [k, e] of entries.entries()) {
    onProgress(k, e.name);
    let crc = 0, size = 0;
    for (const p of e.parts) {
      if (p instanceof Blob) {  // read big blobs a slice at a time
        for (let at = 0; at < p.size; at += 1 << 26) { const u8 = new Uint8Array(await p.slice(at, at + (1 << 26)).arrayBuffer()); crc = crc32(u8, crc); size += u8.length; }
      } else { const u8 = bytesOf(p); crc = crc32(u8, crc); size += u8.length; }
    }
    const name = enc.encode(e.name);
    const lh = new DataView(new ArrayBuffer(30));
    lh.setUint32(0, 0x04034b50, true); lh.setUint16(4, 20, true); lh.setUint16(6, 0x0800, true); lh.setUint16(8, 0, true);
    lh.setUint16(10, time, true); lh.setUint16(12, date, true); lh.setUint32(14, crc, true);
    lh.setUint32(18, size, true); lh.setUint32(22, size, true); lh.setUint16(26, name.length, true); lh.setUint16(28, 0, true);
    const ch = new DataView(new ArrayBuffer(46));
    ch.setUint32(0, 0x02014b50, true); ch.setUint16(4, 20, true); ch.setUint16(6, 20, true); ch.setUint16(8, 0x0800, true);
    ch.setUint16(10, 0, true); ch.setUint16(12, time, true); ch.setUint16(14, date, true); ch.setUint32(16, crc, true);
    ch.setUint32(20, size, true); ch.setUint32(24, size, true); ch.setUint16(28, name.length, true);
    ch.setUint32(42, offset, true);
    central.push(new Uint8Array(ch.buffer), name);
    out.push(new Uint8Array(lh.buffer), name, ...e.parts);
    offset += 30 + name.length + size;
    if (offset > 0xffffffff) throw new Error('the files add up to more than 4 GB, the limit of a plain ZIP; leave some out');
  }
  const cdSize = sizeOf(central);
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true); end.setUint16(8, entries.length, true); end.setUint16(10, entries.length, true);
  end.setUint32(12, cdSize, true); end.setUint32(16, offset, true);
  return new Blob([...out, ...central, new Uint8Array(end.buffer)], { type: 'application/zip' });
}

// ---------- OpenEXR: single-part scanline, NO_COMPRESSION, FLOAT channels (what cv2 writes with IMWRITE_EXR_TYPE_FLOAT)
// chans: [[name, Float32Array(W*H)], ...]; stored in alphabetical order as the format requires.
export function exr(W, H, chans) {
  chans = [...chans].sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
  const head = [];
  const attr = (name, type, value) => { const v = new Uint8Array(value); head.push(enc.encode(name + '\0' + type + '\0'), new Uint8Array(new Int32Array([v.length]).buffer), v); };
  const i32 = (...a) => new Int32Array(a).buffer, f32 = (...a) => new Float32Array(a).buffer;
  const chl = [];
  for (const [n] of chans) { chl.push(...enc.encode(n + '\0')); chl.push(...new Uint8Array(i32(2)), 0, 0, 0, 0, ...new Uint8Array(i32(1, 1))); }
  chl.push(0);
  attr('channels', 'chlist', new Uint8Array(chl).buffer);
  attr('compression', 'compression', new Uint8Array([0]).buffer);
  attr('dataWindow', 'box2i', i32(0, 0, W - 1, H - 1));
  attr('displayWindow', 'box2i', i32(0, 0, W - 1, H - 1));
  attr('lineOrder', 'lineOrder', new Uint8Array([0]).buffer);
  attr('pixelAspectRatio', 'float', f32(1));
  attr('screenWindowCenter', 'v2f', f32(0, 0));
  attr('screenWindowWidth', 'float', f32(1));
  const headLen = 8 + sizeOf(head) + 1, nc = chans.length, line = 8 + W * nc * 4;
  const total = headLen + 8 * H + H * line;
  const buf = new Uint8Array(total), dv = new DataView(buf.buffer);
  dv.setUint32(0, 20000630, true); dv.setUint32(4, 2, true);
  let o = 8;
  for (const p of head) { buf.set(p, o); o += p.length; }
  buf[o++] = 0;
  const table = o, data0 = table + 8 * H;
  const row = new Float32Array(W);
  for (let y = 0; y < H; y++) {
    const at = data0 + y * line;
    dv.setBigUint64(table + 8 * y, BigInt(at), true);
    dv.setInt32(at, y, true); dv.setInt32(at + 4, W * nc * 4, true);
    for (let c = 0; c < nc; c++) {
      row.set(chans[c][1].subarray(y * W, (y + 1) * W));
      buf.set(new Uint8Array(row.buffer), at + 8 + c * W * 4);
    }
  }
  return buf;
}

// ---------- TIFF, one float32 sample per pixel (depth in metres), one strip, little-endian
export function tiffF32(W, H, f32) {
  const dataLen = W * H * 4, ifdAt = 8 + dataLen + (dataLen & 1);
  const tags = [[256, 4, W], [257, 4, H], [258, 3, 32], [259, 3, 1], [262, 3, 1], [273, 4, 8], [277, 3, 1], [278, 4, H], [279, 4, dataLen], [284, 3, 1], [339, 3, 3]];
  const ifd = new DataView(new ArrayBuffer(2 + 12 * tags.length + 4));
  ifd.setUint16(0, tags.length, true);
  tags.forEach(([tag, type, v], i) => {
    const o = 2 + 12 * i;
    ifd.setUint16(o, tag, true); ifd.setUint16(o + 2, type, true); ifd.setUint32(o + 4, 1, true);
    if (type === 3) ifd.setUint16(o + 8, v, true); else ifd.setUint32(o + 8, v, true);
  });
  const hdr = new DataView(new ArrayBuffer(8));
  hdr.setUint16(0, 0x4949, true); hdr.setUint16(2, 42, true); hdr.setUint32(4, ifdAt, true);
  return new Blob([hdr.buffer, bytesOf(f32), new Uint8Array(dataLen & 1), ifd.buffer], { type: 'image/tiff' });
}

// ---------- depth edges as utils3d.np.depth_map_edge(depth, rtol): (3x3 max - 3x3 min) / depth > rtol.
// Invalid pixels hold infinite depth there, so their valid neighbours count as edges too.
export function depthMapEdge(depth, valid, H, W, rtol = 0.04) {
  const edge = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x;
    if (!valid[i]) continue;
    let mx = -Infinity, mn = Infinity;
    for (let dy = -1; dy <= 1; dy++) {
      const yy = y + dy; if (yy < 0 || yy >= H) continue;
      for (let dx = -1; dx <= 1; dx++) {
        const xx = x + dx; if (xx < 0 || xx >= W) continue;
        const j = yy * W + xx, v = valid[j] ? depth[j] : Infinity;
        if (v > mx) mx = v; if (v < mn) mn = v;
      }
    }
    edge[i] = (mx - mn) / depth[i] > rtol ? 1 : 0;
  }
  return edge;
}

// ---------- per-pixel maps in the official layout: points (x right, y down, z forward, metres), inf where invalid
export function pointMap({ W, H, depth, K, valid }) {
  const n = W * H, pts = new Float32Array(3 * n), dep = new Float32Array(n);
  const fx = K[0], fy = K[4], cx = K[2], cy = K[5];
  for (let i = 0; i < H; i++) for (let j = 0; j < W; j++) {
    const p = i * W + j;
    if (!valid[p]) { dep[p] = pts[3 * p] = pts[3 * p + 1] = pts[3 * p + 2] = Infinity; continue; }
    const z = depth[p];
    dep[p] = z;
    pts[3 * p] = ((j + 0.5) / W - cx) / fx * z; pts[3 * p + 1] = ((i + 0.5) / H - cy) / fy * z; pts[3 * p + 2] = z;
  }
  return { pts, dep };
}

// ---------- mesh as utils3d.np.build_mesh_from_map(..., tri=True): a quad of 4 kept pixels gives two triangles,
// unused vertices are dropped; then OpenGL axes (x right, y up, z backward). uv are pixel centres in glTF's convention.
export function meshFromMap({ W, H, pts, keep, normal, colors }) {
  const id = new Int32Array(W * H).fill(-1);
  let nq = 0;
  for (let i = 0; i < H - 1; i++) for (let j = 0; j < W - 1; j++) {
    const a = i * W + j;
    if (keep[a] && keep[a + 1] && keep[a + W] && keep[a + W + 1]) { id[a] = id[a + 1] = id[a + W] = id[a + W + 1] = 0; nq++; }
  }
  let nv = 0;
  for (let p = 0; p < W * H; p++) if (id[p] === 0) id[p] = nv++;
  const pos = new Float32Array(3 * nv), nrm = new Float32Array(3 * nv), uv = new Float32Array(2 * nv), col = new Uint8Array(4 * nv), idx = new Uint32Array(6 * nq);
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  for (let p = 0; p < W * H; p++) {
    const v = id[p]; if (v < 0) continue;
    const i = Math.floor(p / W), j = p - i * W;
    const x = pts[3 * p], y = -pts[3 * p + 1], z = -pts[3 * p + 2];
    pos[3 * v] = x; pos[3 * v + 1] = y; pos[3 * v + 2] = z;
    if (x < min[0]) min[0] = x; if (y < min[1]) min[1] = y; if (z < min[2]) min[2] = z;
    if (x > max[0]) max[0] = x; if (y > max[1]) max[1] = y; if (z > max[2]) max[2] = z;
    nrm[3 * v] = normal[3 * p]; nrm[3 * v + 1] = -normal[3 * p + 1]; nrm[3 * v + 2] = -normal[3 * p + 2];
    uv[2 * v] = (j + 0.5) / W; uv[2 * v + 1] = (i + 0.5) / H;  // glTF stores v from the top, as trimesh writes infer.py's uv
    col[4 * v] = colors[4 * p]; col[4 * v + 1] = colors[4 * p + 1]; col[4 * v + 2] = colors[4 * p + 2]; col[4 * v + 3] = 255;
  }
  let m = 0;
  for (let i = 0; i < H - 1; i++) for (let j = 0; j < W - 1; j++) {
    const a = i * W + j;
    if (!(keep[a] && keep[a + 1] && keep[a + W] && keep[a + W + 1])) continue;
    // counter-clockwise seen from the camera: top-left, bottom-left, bottom-right; top-left, bottom-right, top-right
    const tl = id[a], tr = id[a + 1], bl = id[a + W], br = id[a + W + 1];
    idx[m++] = tl; idx[m++] = bl; idx[m++] = br; idx[m++] = tl; idx[m++] = br; idx[m++] = tr;
  }
  return { pos, nrm, uv, col, idx, nv, nf: 2 * nq, min, max };
}

// ---------- binary PLY point cloud: position, normal and colour per vertex, as trimesh writes it
export function plyPoints({ pos, nrm, col, nv }) {
  const head = enc.encode(`ply\nformat binary_little_endian 1.0\ncomment MoGe-3 in the browser, OpenGL axes: x right, y up, z backward, metres\nelement vertex ${nv}\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\nend_header\n`);
  const rec = 28, body = new DataView(new ArrayBuffer(nv * rec));
  for (let v = 0; v < nv; v++) {
    const o = v * rec;
    body.setFloat32(o, pos[3 * v], true); body.setFloat32(o + 4, pos[3 * v + 1], true); body.setFloat32(o + 8, pos[3 * v + 2], true);
    body.setFloat32(o + 12, nrm[3 * v], true); body.setFloat32(o + 16, nrm[3 * v + 1], true); body.setFloat32(o + 20, nrm[3 * v + 2], true);
    body.setUint32(o + 24, (col[4 * v] | (col[4 * v + 1] << 8) | (col[4 * v + 2] << 16) | (col[4 * v + 3] << 24)) >>> 0, true);
  }
  return new Blob([head, body.buffer]);
}

// ---------- glTF 2.0 binary: one textured mesh (positions, normals, uv, uint32 indices) and the photo as its base colour
export function glb({ pos, nrm, uv, idx, nv, min, max }, png) {
  const views = [], parts = [];
  let off = 0;
  const add = (arr, target) => {
    const b = bytesOf(arr), pad = (4 - (b.length % 4)) % 4;
    views.push({ buffer: 0, byteOffset: off, byteLength: b.length, ...(target ? { target } : {}) });
    parts.push(b); if (pad) parts.push(new Uint8Array(pad));
    off += b.length + pad;
    return views.length - 1;
  };
  const vp = add(pos, 34962), vn = add(nrm, 34962), vt = add(uv, 34962), vi = add(idx, 34963), vimg = add(png);
  const json = {
    asset: { version: '2.0', generator: 'MoGe-3 in the browser' },
    scene: 0, scenes: [{ nodes: [0] }], nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, material: 0, mode: 4 }] }],
    materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 }, metallicFactor: 0.5, roughnessFactor: 1.0 }, doubleSided: false }],
    textures: [{ source: 0, sampler: 0 }], samplers: [{ magFilter: 9729, minFilter: 9729, wrapS: 33071, wrapT: 33071 }],
    images: [{ bufferView: vimg, mimeType: 'image/png' }],
    accessors: [
      { bufferView: vp, componentType: 5126, count: nv, type: 'VEC3', min, max },
      { bufferView: vn, componentType: 5126, count: nv, type: 'VEC3' },
      { bufferView: vt, componentType: 5126, count: nv, type: 'VEC2' },
      { bufferView: vi, componentType: 5125, count: idx.length, type: 'SCALAR' },
    ],
    bufferViews: views, buffers: [{ byteLength: off }],
  };
  let js = enc.encode(JSON.stringify(json));
  const jpad = (4 - (js.length % 4)) % 4;
  if (jpad) { const t = new Uint8Array(js.length + jpad).fill(0x20); t.set(js); js = t; }
  const total = 12 + 8 + js.length + 8 + off;
  if (total > 0xffffffff) throw new Error('the mesh is over 4 GB, the limit of a .glb file');
  const h = new DataView(new ArrayBuffer(20));
  h.setUint32(0, 0x46546c67, true); h.setUint32(4, 2, true); h.setUint32(8, total, true);
  h.setUint32(12, js.length, true); h.setUint32(16, 0x4e4f534a, true);
  const bh = new DataView(new ArrayBuffer(8));
  bh.setUint32(0, off, true); bh.setUint32(4, 0x004e4942, true);
  return new Blob([h.buffer, js, bh.buffer, ...parts], { type: 'model/gltf-binary' });
}
