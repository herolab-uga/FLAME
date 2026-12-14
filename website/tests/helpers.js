// Node-side asset reader for engine tests (reads website/public/assets/*).
import { readFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../public/assets');

export async function reader(rel, kind) {
  const buf = await readFile(path.join(ROOT, rel));
  if (kind === 'text') return buf.toString('utf8');
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
}
export const opts = { reader };
// Our lab's data is not part of the open-source release; tests that need it skip without it.
export const HAS_LAB = existsSync(path.join(ROOT, 'data/lab-undersampled.json'));
