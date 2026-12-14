// Read a checkpoint's config and tensor shapes without loading its weights, from a local
// model.pt or an https URL (HTTP range requests through curl: about 7 reads, under 300 KB
// for the 5 GB ViT-G file). The output is the --meta input of export_arch.py.
//   node web/tools/ckpt_meta.mjs https://huggingface.co/microsoft/moge-3-vitg/resolve/main/model.pt web/tools/meta/moge-3-vitg.json
import { openSync, readSync, fstatSync, writeFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { openCheckpoint } from '../app/ckpt.js';

const [where, out] = process.argv.slice(2);
if (!where) throw new Error('usage: ckpt_meta.mjs <model.pt path or https URL> [out.json]');
let src, reads = 0, bytes = 0;
if (/^https:/.test(where)) {
  const head = execFileSync('curl', ['-sSIL', where]).toString();
  const size = +[...head.matchAll(/content-length:\s*(\d+)/gi)].pop()[1];
  src = { size, read: async (o, n) => { reads++; bytes += n; return new Uint8Array(execFileSync('curl', ['-sSL', '-r', `${o}-${o + n - 1}`, where], { maxBuffer: 1 << 28 })); } };
} else {
  const fd = openSync(where, 'r');
  src = { size: fstatSync(fd).size, read: async (o, n) => { reads++; bytes += n; const b = new Uint8Array(n); readSync(fd, b, 0, n, o); return b; } };
}
const ck = await openCheckpoint(src);
const shapes = Object.fromEntries([...ck.tensors].map(([k, t]) => [k, t.shape]));
console.log('size', src.size, 'reads', reads, 'bytes read', bytes, 'tensors', ck.tensors.size);
if (out) writeFileSync(out, JSON.stringify({ config: ck.config, shapes }));
