// Low-memory production build (esbuild). Rollup-based `vite build` needs more RAM than the
// 2 GB interactive allocation this was developed on, so the official build is this script:
//
//   node tools/build.mjs            minified build into dist/ (assets copied)
//   node tools/build.mjs --dev      fast build, sourcemaps, dist/assets symlinked to public/assets
//   node tools/build.mjs --watch    --dev + rebuild on change
//
// Layout of dist/:  index.html, v1-signal/, v2-field-notes/, v3-mission/ (HTML),
//                   bundle/ (JS + CSS chunks, worker.js), assets/ (data, media), favicon.svg
import * as esbuild from 'esbuild';
import { readFile, writeFile, mkdir, cp, rm, symlink, lstat, readdir } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { createHash } from 'node:crypto';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DIST = path.join(ROOT, 'dist');
const dev = process.argv.includes('--dev') || process.argv.includes('--watch');
const watch = process.argv.includes('--watch');
const only = (process.env.FLAME_PAGES || '').split(',').filter(Boolean);
// FLAME_PUBLIC=1 builds the open-source site (GitHub Pages). It carries the lab package the owner
// released on 2026-12-16 (data/lab-*: floor plan, rooms, furniture list, ground-truth field and
// pre-collected readings) and, since the owner's ruling of 2026-12-18, the lab's scans for the
// playground (pc/ point clouds, mesh/ meshes). The orthophotos (img/ortho_*) stay out.
const PUBLIC = process.env.FLAME_PUBLIC === '1';
// FLAME_SITE_URL (e.g. https://herolab-uga.github.io/FLAME/) makes the social-card image URL absolute.
const SITE_URL = (process.env.FLAME_SITE_URL || '').replace(/\/?$/, '/');
const LAB_FILE = /^img\/ortho_[^/]*$/;

// The project page and the playground. The three earlier designs and the design chooser are kept in _archive/.
const PAGES = [
  { key: 'site', html: 'index.html', entry: 'site/main.js' },
  { key: 'playground', html: 'playground.html', entry: 'site/playground.js' },
].filter((p) => existsSync(path.join(ROOT, p.html)) && existsSync(path.join(ROOT, p.entry)) && (!only.length || only.includes(p.key)));

/** A short content hash for each data file the pages fetch (lab and FLaME-Sim packages, scans, meshes). The pages
 *  ask for `<file>?v=<hash>`, so after a release a browser never pairs a cached file with a new one (a lab
 *  package's .json with an older .bin put rooms in the wrong places), and unchanged files stay cached. */
async function assetVersions() {
  const out = {};
  for (const dir of ['data', 'pc', 'mesh']) {
    const abs = path.join(ROOT, 'public/assets', dir);
    if (!existsSync(abs)) continue;
    for (const f of await readdir(abs)) {
      if (f.endsWith('.b64.txt')) continue;
      out[`${dir}/${f}`] = createHash('sha1').update(await readFile(path.join(abs, f))).digest('hex').slice(0, 10);
    }
  }
  return out;
}

async function build() {
  const t0 = Date.now();
  const versions = dev ? {} : await assetVersions();
  await rm(path.join(DIST, 'bundle'), { recursive: true, force: true }); // drop stale chunks from earlier builds
  await mkdir(path.join(DIST, 'bundle'), { recursive: true });
  const common = {
    bundle: true, format: 'esm', target: 'es2022', minify: !dev, sourcemap: dev ? 'linked' : false,
    logLevel: 'warning', legalComments: 'none', define: { 'process.env.NODE_ENV': dev ? '"development"' : '"production"', __FLAME_LAB__: 'true', __ASSET_V__: JSON.stringify(versions) },
    loader: { '.woff2': 'file', '.png': 'file', '.svg': 'file' },
  };
  // pages (shared chunks split out)
  const res = await esbuild.build({
    ...common, entryPoints: Object.fromEntries(PAGES.map((p) => [p.key, path.join(ROOT, p.entry)])),
    outdir: path.join(DIST, 'bundle'), splitting: true, chunkNames: 'chunk-[hash]', metafile: true,
  });
  // the engine worker, at the URL `new URL('./worker.js', import.meta.url)` resolves to
  await esbuild.build({ ...common, entryPoints: [path.join(ROOT, 'src/engine/worker.js')], outfile: path.join(DIST, 'bundle/worker.js') });
  // HTML: point each page at its bundle
  for (const p of PAGES) {
    let html = await readFile(path.join(ROOT, p.html), 'utf8');
    const depth = p.html.split('/').length - 1;
    const up = depth ? '../'.repeat(depth) : './';
    const css = existsSync(path.join(DIST, 'bundle', `${p.key}.css`)) ? `<link rel="stylesheet" href="${up}bundle/${p.key}.css" />\n  ` : '';
    // the stylesheet goes in <head> (no unstyled first paint); the module script stays at the end of <body>
    if (css) html = html.replace('</head>', `  ${css.trim()}\n</head>`);
    if (SITE_URL !== '/') html = html.replace(/(<meta property="og:image" content=")\.\//, `$1${SITE_URL}`).replace('</head>', `  <meta property="og:url" content="${SITE_URL}" />\n</head>`);
    html = html.replace(/<script type="module" src="[^"]+"><\/script>/, `<script type="module" src="${up}bundle/${p.key}.js"></script>`);
    await mkdir(path.dirname(path.join(DIST, p.html)), { recursive: true });
    await writeFile(path.join(DIST, p.html), html);
  }
  // static files
  for (const f of await readdir(path.join(ROOT, 'public'))) {
    if (f === 'assets') continue;
    await cp(path.join(ROOT, 'public', f), path.join(DIST, f), { recursive: true });
  }
  const assets = path.join(DIST, 'assets');
  let isLink = false;
  try { isLink = (await lstat(assets)).isSymbolicLink(); } catch { /* missing */ }
  if (dev && PUBLIC) throw new Error('FLAME_PUBLIC=1 needs a production build (dev mode links every asset)');
  if (dev) {
    if (!isLink) { await rm(assets, { recursive: true, force: true }); await symlink(path.join(ROOT, 'public/assets'), assets); }
  } else {
    // start from an empty folder so assets removed from public/ do not linger in dist/
    await rm(assets, { recursive: true, force: true });
    const src = path.join(ROOT, 'public/assets');
    await cp(src, assets, { recursive: true, filter: (f) => !PUBLIC || !LAB_FILE.test(path.relative(src, f).split(path.sep).join('/')) });
  }
  const outs = Object.entries(res.metafile.outputs).filter(([f]) => f.endsWith('.js') || f.endsWith('.css'));
  const kb = (n) => `${(n / 1024).toFixed(0)} kB`;
  console.log(`[build] ${dev ? 'dev' : 'prod'}${PUBLIC ? ' · public (no orthophotos)' : ''} · ${PAGES.map((p) => p.key).join(', ')} · ${outs.length} files · ${Date.now() - t0} ms`);
  for (const [f, o] of outs.filter(([f]) => !f.includes('chunk-')).slice(0, 12)) console.log(`  ${path.relative(DIST, path.resolve(ROOT, f))}  ${kb(o.bytes)}`);
}

await build();
if (watch) {
  const { watch: fsWatch } = await import('node:fs');
  let timer = null;
  for (const dir of ['src', 'v1-signal', 'v2-field-notes', 'v3-mission', '.']) {
    fsWatch(path.join(ROOT, dir), { recursive: dir !== '.' }, (ev, f) => {
      if (!f || f.includes('dist') || f.includes('node_modules')) return;
      clearTimeout(timer); timer = setTimeout(() => build().catch((e) => console.error(e.message)), 150);
    });
  }
  console.log('[build] watching…');
}
