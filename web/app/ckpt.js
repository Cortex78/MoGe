// Read a PyTorch checkpoint (torch.save zip format) without loading it whole.
//
// The official MoGe-3 files (microsoft/moge-3-vitl, microsoft/moge-3-vitg on Hugging Face) are
// uncompressed zip archives: <root>/data.pkl holds the pickled {'model_config', 'model'} dict and
// <root>/data/<key> the raw little-endian storages. A source is { size, read(offset, length) }
// returning a Uint8Array; fileSource() wraps a File or Blob picked by the user.
//
// The unpickler only builds plain data (dicts, lists, numbers, strings) and tensor descriptors:
// it calls nothing from the file, so a hostile file can at worst fail to parse.

export const fileSource = (file) => ({
  size: file.size,
  name: file.name,
  read: async (offset, length) => new Uint8Array(await file.slice(offset, offset + length).arrayBuffer()),
});

const u16 = (b, o) => b[o] | (b[o + 1] << 8);
const u32 = (b, o) => (b[o] | (b[o + 1] << 8) | (b[o + 2] << 16)) + b[o + 3] * 2 ** 24;
const u64 = (b, o) => u32(b, o) + u32(b, o + 4) * 2 ** 32;

/** Central directory: Map name -> { local, size, method }. Handles zip64. */
async function zipEntries(src) {
  const tailLen = Math.min(src.size, 65557), tailAt = src.size - tailLen;
  const tail = await src.read(tailAt, tailLen);
  let e = -1;
  for (let i = tail.length - 22; i >= 0; i--) if (u32(tail, i) === 0x06054b50) { e = i; break; }
  if (e < 0) throw new Error('not a zip archive (is this the model.pt file?)');
  let count = u16(tail, e + 10), cdSize = u32(tail, e + 12), cdAt = u32(tail, e + 16);
  if (count === 0xffff || cdSize === 0xffffffff || cdAt === 0xffffffff) {
    const loc = e - 20;
    if (loc < 0 || u32(tail, loc) !== 0x07064b50) throw new Error('zip64 locator missing');
    const z64At = u64(tail, loc + 8);
    const z = await src.read(z64At, 56);
    if (u32(z, 0) !== 0x06064b50) throw new Error('zip64 record missing');
    count = u64(z, 32); cdSize = u64(z, 40); cdAt = u64(z, 48);
  }
  const cd = await src.read(cdAt, cdSize), dec = new TextDecoder();
  const entries = new Map();
  for (let p = 0, k = 0; k < count; k++) {
    if (u32(cd, p) !== 0x02014b50) throw new Error('bad central directory');
    const method = u16(cd, p + 10), nl = u16(cd, p + 28), xl = u16(cd, p + 30), cl = u16(cd, p + 32);
    let size = u32(cd, p + 24), csize = u32(cd, p + 20), local = u32(cd, p + 42);
    const name = dec.decode(cd.subarray(p + 46, p + 46 + nl));
    for (let x = p + 46 + nl; x < p + 46 + nl + xl;) {  // zip64 extra: only the fields that overflowed, in order
      const id = u16(cd, x), len = u16(cd, x + 2);
      if (id === 1) {
        let q = x + 4;
        if (size === 0xffffffff) { size = u64(cd, q); q += 8; }
        if (csize === 0xffffffff) { csize = u64(cd, q); q += 8; }
        if (local === 0xffffffff) { local = u64(cd, q); q += 8; }
      }
      x += 4 + len;
    }
    entries.set(name, { local, size, csize, method });
    p += 46 + nl + xl + cl;
  }
  return entries;
}

async function entryData(src, ent) {
  if (ent.method !== 0) throw new Error('compressed checkpoint entries are not supported');
  if (ent.data === undefined) {
    const h = await src.read(ent.local, 30);
    if (u32(h, 0) !== 0x04034b50) throw new Error('bad local header');
    ent.data = ent.local + 30 + u16(h, 26) + u16(h, 28);
  }
  return ent.data;
}

// ---------------------------------------------------------------- pickle

const STORAGE = {
  FloatStorage: ['float32', 4], HalfStorage: ['float16', 2], BFloat16Storage: ['bfloat16', 2],
  DoubleStorage: ['float64', 8], LongStorage: ['int64', 8], IntStorage: ['int32', 4],
  ShortStorage: ['int16', 2], CharStorage: ['int8', 1], ByteStorage: ['uint8', 1], BoolStorage: ['bool', 1],
};

class Global { constructor(module, name) { this.module = module; this.name = name; } }
class Call { constructor(fn, args) { this.fn = fn; this.args = args; } }

/** Minimal protocol 2-5 unpickler for torch state dicts. */
export function unpickle(b) {
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength), dec = new TextDecoder();
  const stack = [], marks = [], memo = new Map();
  let p = 0;
  const pop = () => stack.pop();
  const popMark = () => { const m = marks.pop(), items = stack.splice(m); return items; };
  const line = () => { const e = b.indexOf(10, p), s = dec.decode(b.subarray(p, e)); p = e + 1; return s; };
  const str = (n) => { const s = dec.decode(b.subarray(p, p + n)); p += n; return s; };
  const setItem = (d, k, v) => { if (d instanceof Map) d.set(k, v); else d[k] = v; };
  const reduce = (fn, args) => {
    const name = fn instanceof Global ? fn.module + '.' + fn.name : '';
    if (name === 'collections.OrderedDict' || name === 'builtins.dict') return new Map();
    if (name === 'torch._utils._rebuild_tensor_v2' || name === 'torch._utils._rebuild_tensor') {
      const [storage, offset, size, stride] = args;
      return { tensor: true, storage, offset, shape: size, stride };
    }
    if (name === 'torch._utils._rebuild_parameter' || name === 'torch._utils._rebuild_parameter_with_state') return args[0];
    return new Call(fn, args);
  };
  for (;;) {
    const op = b[p++];
    switch (op) {
      case 0x80: p++; break;                                   // PROTO
      case 0x95: p += 8; break;                                // FRAME
      case 0x2e: return pop();                                 // STOP
      case 0x28: marks.push(stack.length); break;              // MARK
      case 0x7d: stack.push(new Map()); break;                 // EMPTY_DICT
      case 0x5d: stack.push([]); break;                        // EMPTY_LIST
      case 0x29: stack.push([]); break;                        // EMPTY_TUPLE
      case 0x4e: stack.push(null); break;                      // NONE
      case 0x88: stack.push(true); break;                      // NEWTRUE
      case 0x89: stack.push(false); break;                     // NEWFALSE
      case 0x4b: stack.push(b[p]); p += 1; break;              // BININT1
      case 0x4d: stack.push(dv.getUint16(p, true)); p += 2; break;  // BININT2
      case 0x4a: stack.push(dv.getInt32(p, true)); p += 4; break;   // BININT
      case 0x8a: {                                             // LONG1
        const n = b[p++];
        let v = 0;
        for (let i = n - 1; i >= 0; i--) v = v * 256 + b[p + i];
        if (n && b[p + n - 1] & 0x80) v -= 2 ** (8 * n);
        p += n; stack.push(v); break;
      }
      case 0x47: stack.push(dv.getFloat64(p, false)); p += 8; break;  // BINFLOAT
      case 0x58: { const n = dv.getUint32(p, true); p += 4; stack.push(str(n)); break; }  // BINUNICODE
      case 0x8c: { const n = b[p++]; stack.push(str(n)); break; }                         // SHORT_BINUNICODE
      case 0x54: { const n = dv.getUint32(p, true); p += 4; stack.push(str(n)); break; }  // BINSTRING
      case 0x55: { const n = b[p++]; stack.push(str(n)); break; }                         // SHORT_BINSTRING
      case 0x42: { const n = dv.getUint32(p, true); p += 4; stack.push(b.slice(p, p + n)); p += n; break; }  // BINBYTES
      case 0x43: { const n = b[p++]; stack.push(b.slice(p, p + n)); p += n; break; }                         // SHORT_BINBYTES
      case 0x63: { const m = line(), n = line(); stack.push(new Global(m, n)); break; }   // GLOBAL
      case 0x93: { const n = pop(), m = pop(); stack.push(new Global(m, n)); break; }     // STACK_GLOBAL
      case 0x71: memo.set(b[p++], stack[stack.length - 1]); break;                        // BINPUT
      case 0x72: memo.set(dv.getUint32(p, true), stack[stack.length - 1]); p += 4; break; // LONG_BINPUT
      case 0x94: memo.set(memo.size, stack[stack.length - 1]); break;                     // MEMOIZE
      case 0x68: stack.push(memo.get(b[p++])); break;                                     // BINGET
      case 0x6a: stack.push(memo.get(dv.getUint32(p, true))); p += 4; break;              // LONG_BINGET
      case 0x74: stack.push(popMark()); break;                                            // TUPLE
      case 0x85: stack.push([pop()]); break;                                              // TUPLE1
      case 0x86: { const y = pop(), x = pop(); stack.push([x, y]); break; }               // TUPLE2
      case 0x87: { const z = pop(), y = pop(), x = pop(); stack.push([x, y, z]); break; } // TUPLE3
      case 0x6c: stack.push(popMark()); break;                                            // LIST
      case 0x61: { const v = pop(); stack[stack.length - 1].push(v); break; }             // APPEND
      case 0x65: { const items = popMark(); stack[stack.length - 1].push(...items); break; }  // APPENDS
      case 0x73: { const v = pop(), k = pop(); setItem(stack[stack.length - 1], k, v); break; }  // SETITEM
      case 0x75: {                                                                        // SETITEMS
        const items = popMark(), d = stack[stack.length - 1];
        for (let i = 0; i < items.length; i += 2) setItem(d, items[i], items[i + 1]);
        break;
      }
      case 0x64: { const items = popMark(), d = new Map(); for (let i = 0; i < items.length; i += 2) d.set(items[i], items[i + 1]); stack.push(d); break; }  // DICT
      case 0x52: { const args = pop(), fn = pop(); stack.push(reduce(fn, args)); break; } // REDUCE
      case 0x81: { const args = pop(), cls = pop(); stack.push(reduce(cls, args)); break; }  // NEWOBJ
      case 0x62: pop(); break;                                                            // BUILD: keep the object, drop its state
      case 0x51: {                                                                        // BINPERSID
        const pid = pop();
        if (!Array.isArray(pid) || pid[0] !== 'storage') throw new Error('unexpected persistent id');
        const [, type, key, , numel] = pid;
        const dt = STORAGE[type?.name];
        if (!dt) throw new Error('unsupported storage ' + (type?.name ?? type));
        stack.push({ key: String(key), dtype: dt[0], itemsize: dt[1], numel });
        break;
      }
      default: throw new Error(`unsupported pickle opcode 0x${op?.toString(16)} at ${p - 1}`);
    }
  }
}

const toPlain = (v) => v instanceof Map ? Object.fromEntries([...v].map(([k, x]) => [k, toPlain(x)])) : Array.isArray(v) ? v.map(toPlain) : v;

/**
 * Open a MoGe checkpoint. Returns { config, tensors: Map key -> descriptor, read(key) }.
 * read(key) resolves to a Float32Array of the tensor in row-major order.
 */
export async function openCheckpoint(src) {
  const entries = await zipEntries(src);
  const pkl = [...entries.keys()].find((n) => n.endsWith('/data.pkl') || n === 'data.pkl');
  if (!pkl) throw new Error('no data.pkl: not a PyTorch checkpoint');
  const root = pkl.slice(0, pkl.length - 'data.pkl'.length);
  const bo = entries.get(root + 'byteorder');
  if (bo) {
    const v = new TextDecoder().decode(await src.read(await entryData(src, bo), bo.size));
    if (v.trim() !== 'little') throw new Error('big-endian checkpoints are not supported');
  }
  const pe = entries.get(pkl);
  const obj = unpickle(await src.read(await entryData(src, pe), pe.size));
  if (!(obj instanceof Map) || !obj.has('model')) throw new Error('not a MoGe checkpoint (no "model" entry)');
  const config = toPlain(obj.get('model_config') ?? null), tensors = new Map();
  for (const [k, t] of obj.get('model')) if (t && t.tensor) tensors.set(k, t);

  async function read(key) {
    const t = tensors.get(key);
    if (!t) throw new Error('checkpoint has no tensor ' + key);
    const { storage: s, offset, shape, stride } = t;
    if (s.dtype !== 'float32') throw new Error(`${key}: ${s.dtype} weights are not supported`);
    const ent = entries.get(root + 'data/' + s.key);
    if (!ent) throw new Error('missing storage ' + s.key);
    const at = await entryData(src, ent);
    const numel = shape.reduce((a, b) => a * b, 1);
    let span = 1;
    for (let i = 0; i < shape.length; i++) span += (shape[i] - 1) * stride[i];
    if (numel === 0) return new Float32Array(0);
    if ((offset + span) * 4 > ent.size) throw new Error(`${key}: out of range`);
    const raw = await src.read(at + offset * 4, span * 4);
    const f = new Float32Array(raw.buffer, raw.byteOffset, span);
    let contiguous = true;
    for (let i = shape.length - 1, want = 1; i >= 0; i--) { if (shape[i] > 1 && stride[i] !== want) contiguous = false; want *= shape[i]; }
    if (contiguous) return raw.byteOffset % 4 === 0 ? f : new Float32Array(f);
    const out = new Float32Array(numel);
    stridedCopy(f, 0, shape, stride, out, 0);
    return out;
  }
  return { config, tensors, read };
}

/** out[at + row-major i] = src[off + sum_k i_k * strides_k] over `shape`. */
export function stridedCopy(src, off, shape, strides, out, at) {
  const nd = shape.length;
  if (nd === 0) { out[at] = src[off]; return; }
  const last = shape[nd - 1], ls = strides[nd - 1];
  if (nd === 2 && ls !== 1 && strides[0] === 1) {  // a transpose: copy in tiles so both sides stay in cache
    const R = shape[0], C = last, B = 64;
    for (let r0 = 0; r0 < R; r0 += B) for (let c0 = 0; c0 < C; c0 += B) {
      const r1 = Math.min(R, r0 + B), c1 = Math.min(C, c0 + B);
      for (let r = r0; r < r1; r++) {
        const o = at + r * C, s = off + r;
        for (let c = c0; c < c1; c++) out[o + c] = src[s + c * ls];
      }
    }
    return;
  }
  const idx = new Array(nd - 1).fill(0);
  let rows = 1;
  for (let i = 0; i < nd - 1; i++) rows *= shape[i];
  for (let r = 0; r < rows; r++) {
    let s = off;
    for (let i = 0; i < nd - 1; i++) s += idx[i] * strides[i];
    const o = at + r * last;
    if (ls === 1) out.set(src.subarray(s, s + last), o);
    else for (let c = 0; c < last; c++) out[o + c] = src[s + c * ls];
    for (let i = nd - 2; i >= 0; i--) { if (++idx[i] < shape[i]) break; idx[i] = 0; }
  }
}
