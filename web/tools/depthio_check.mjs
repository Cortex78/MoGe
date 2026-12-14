// Read every file in a folder with depthio.js and compare to the numpy reference written next to them.
import fs from 'node:fs';
import path from 'node:path';
import { readDepth } from '../app/depthio.js';
const dir = process.argv[2];
const npy = (p) => { const b = fs.readFileSync(p); const hl = b.readUInt16LE(8); const H = +/\((\d+),/.exec(b.toString('latin1', 10, 10 + hl))[1]; return new Float32Array(b.buffer.slice(b.byteOffset + 10 + hl, b.byteOffset + b.length)); };
const ref = npy(path.join(dir, 'ref.npy')), refmm = npy(path.join(dir, 'ref_mm.npy'));
const f16 = (x) => { const a = new Float32Array([x]); const i = new Uint32Array(a.buffer)[0]; return x; };
for (const name of fs.readdirSync(dir).sort()) {
  if (name.startsWith('ref')) continue;
  const buf = fs.readFileSync(path.join(dir, name));
  const file = new Blob([buf]); file.name = name;
  try {
    const r = await readDepth(Object.assign(file, { name }));
    const want = /u16/.test(name) ? refmm : ref;
    let maxRel = 0, mism = 0, n = 0;
    for (let i = 0; i < want.length; i++) {
      const a = r.data[i], b = want[i];
      const va = a > 0 && Number.isFinite(a), vb = b > 0 && Number.isFinite(b);
      if (va !== vb) { mism++; continue; }
      if (!va) continue;
      n++; maxRel = Math.max(maxRel, Math.abs(a - b) / b);
    }
    console.log(name.padEnd(22), `${r.W}x${r.H}`, r.format.padEnd(30), 'valid-mismatch', mism, 'max rel', maxRel.toExponential(2), n);
  } catch (e) { console.log(name.padEnd(22), 'ERROR', e.message); }
}
