// Loader for the <name>.json + <name>.bin pairs written by website/tools/common.py.
// Works in the browser (fetch) and in Node tests (inject a reader).

const CTORS = {
  uint8: Uint8Array, int8: Int8Array, uint16: Uint16Array, int16: Int16Array,
  uint32: Uint32Array, int32: Int32Array, float32: Float32Array,
};

let ASSET_ROOT = null;
let BINARY_MODE = null; // 'b64': binary files are published as base64 text (<file>.b64.txt)

/** Root URL of /assets/ for the current page (pages live at / and /v*-name/). */
export function assetRoot() {
  if (ASSET_ROOT) return ASSET_ROOT;
  if (typeof document !== 'undefined') {
    const meta = document.querySelector('meta[name="flame-assets"]');
    ASSET_ROOT = new URL(meta ? meta.content : './assets/', document.baseURI).href;
  } else ASSET_ROOT = './public/assets/';
  return ASSET_ROOT;
}
export function setAssetRoot(url) { ASSET_ROOT = url; }
// content hashes of the data files, filled in by tools/build.mjs (empty in development and in Node tests)
const VERSIONS = typeof __ASSET_V__ === 'undefined' ? {} : __ASSET_V__;
/** The URL of an asset; a data file carries its content hash (`?v=`), so a release never mixes old and new files. */
export const assetURL = (rel) => {
  const u = new URL(rel, assetRoot()), v = VERSIONS[rel];
  if (v && !u.search) u.searchParams.set('v', v);
  return u.href;
};

/** How binary assets are served. Hosts that do not serve .bin/.glb (the claude.ai preview)
 *  get base64 text copies instead; the page says so with <meta name="flame-binary" content="b64">. */
export function binaryMode() {
  if (BINARY_MODE !== null) return BINARY_MODE;
  BINARY_MODE = typeof document !== 'undefined' ? (document.querySelector('meta[name="flame-binary"]')?.content || '') : '';
  return BINARY_MODE;
}
export function setBinaryMode(mode) { BINARY_MODE = mode || ''; }

function base64ToBuffer(text) {
  const bin = atob(text.trim());
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out.buffer;
}

/** Fetch a binary asset (path relative to assets/) as an ArrayBuffer. */
export async function fetchBinary(rel) {
  const b64 = binaryMode() === 'b64';
  const res = await fetch(assetURL(b64 ? `${rel}.b64.txt` : rel));
  if (!res.ok) throw new Error(`failed to load ${rel} (${res.status})`);
  return b64 ? base64ToBuffer(await res.text()) : res.arrayBuffer();
}

const cache = new Map();

/** Decode a parsed meta + ArrayBuffer into { meta, arrays } (scaled arrays become Float32Array). */
export function decode(meta, buffer) {
  const arrays = {};
  for (const [name, a] of Object.entries(meta.arrays)) {
    const C = CTORS[a.dtype];
    const raw = new C(buffer, a.byteOffset, a.length);
    if (a.scale !== undefined || a.offset !== undefined) {
      const sc = a.scale ?? 1, off = a.offset ?? 0;
      const f = new Float32Array(a.length);
      for (let i = 0; i < a.length; i++) f[i] = raw[i] / sc + off;
      arrays[name] = f;
    } else arrays[name] = raw;
    arrays[name].shape = a.shape;
  }
  return { meta, arrays };
}

/** Load assets/<dir>/<name>.json + .bin (memoised). */
export function loadDataset(dir, name, { reader } = {}) {
  const key = `${dir}/${name}`;
  if (cache.has(key)) return cache.get(key);
  const p = (async () => {
    if (reader) {
      const meta = JSON.parse(await reader(`${dir}/${name}.json`, 'text'));
      const buf = await reader(`${dir}/${meta.bin}`, 'buffer');
      return decode(meta, buf);
    }
    const r = await fetch(assetURL(`${dir}/${name}.json`));
    if (!r.ok) throw new Error(`HTTP ${r.status} for ${dir}/${name}.json`);
    const meta = await r.json();
    return decode(meta, await fetchBinary(`${dir}/${meta.bin}`));
  })();
  cache.set(key, p);
  p.catch(() => { if (cache.get(key) === p) cache.delete(key); });
  return p;
}

export async function loadJSON(rel) {
  if (cache.has(rel)) return cache.get(rel);
  // a failed request (offline, an HTTP error page) is not kept, so the next call tries again
  const p = fetch(assetURL(rel)).then((r) => { if (!r.ok) throw new Error(`HTTP ${r.status} for ${rel}`); return r.json(); });
  cache.set(rel, p);
  p.catch(() => { if (cache.get(rel) === p) cache.delete(rel); });
  return p;
}
