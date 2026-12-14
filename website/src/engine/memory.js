// Hierarchical spatial memory supports + typed descriptors.
//
// Port of release/flame/flame/memory/supports.py and flame/llm/descriptors.py.
// Six support types — global, room, patch (~1.5 m), boundary (0.35 m band around
// mapped structure), object (footprint > 0.15 m²), epistemic (connected pockets of a
// room above its 80th-percentile posterior variance, ≥ 0.25 m²) — capped at 160
// tokens by the deterministic priority rule.
//
// Room supports here are the lab's segmented room masks (irregular rooms), and a
// patch is its rectangle intersected with its room; the Python takes axis-aligned
// rectangles because FLaME-Sim rooms are rectangles. On a rectangular room the two
// coincide.
//
// What is reproduced is the support geometry, the statistics and the exact text
// descriptor the LLM reads. The learned 256-d token embeddings (graph encoder,
// field encoder, cross-attention) are not — there is no trained checkpoint to ship.
import { dilate, components, quantile } from './core.js';

export const TOKEN_TYPES = ['global', 'room', 'patch', 'boundary', 'object', 'epistemic'];
export const PRIORITY = ['global', 'room', 'epistemic', 'boundary', 'object', 'patch'];
export const SUPPORT_DEFAULTS = {
  patchSize: 1.5, boundaryBand: 0.35, minObjectFootprint: 0.15,
  epistemicQuantile: 0.8, minEpistemicArea: 0.25, maxTokens: 160,
};

function stats(belief, mask) {
  const { mean, variance } = belief;
  let n = 0, s = 0, s2 = 0, mn = Infinity, mx = -Infinity, vs = 0, us = 0, umx = 0;
  for (let k = 0; k < mask.length; k++) {
    if (!mask[k]) continue;
    const m = mean[k], v = Math.max(variance[k], 0), u = Math.sqrt(v);
    n++; s += m; s2 += m * m; vs += v; us += u;
    if (m < mn) mn = m; if (m > mx) mx = m; if (u > umx) umx = u;
  }
  if (!n) return { mean: 0, std: 0, min: 0, max: 0, variance_mean: 0, uncertainty_mean: 0, uncertainty_max: 0, cells: 0 };
  const mu = s / n;
  return { mean: mu, std: Math.sqrt(Math.max(s2 / n - mu * mu, 0)), min: mn, max: mx,
    variance_mean: vs / n, uncertainty_mean: us / n, uncertainty_max: umx, cells: n };
}

function bbox(grid, mask) {
  let i0 = Infinity, i1 = -1, j0 = Infinity, j1 = -1;
  for (let k = 0; k < mask.length; k++) {
    if (!mask[k]) continue;
    const i = (k / grid.nx) | 0, j = k - i * grid.nx;
    if (i < i0) i0 = i; if (i > i1) i1 = i; if (j < j0) j0 = j; if (j > j1) j1 = j;
  }
  if (i1 < 0) return null;
  return [grid.x(j0), grid.y(i0), grid.x(j1), grid.y(i1)];
}

function rectMask(grid, rect, within) {
  const [x0, y0, x1, y1] = rect;
  const m = new Uint8Array(grid.n);
  const j0 = Math.max(0, Math.ceil((x0 - grid.x0) / grid.res - 1e-9)), j1 = Math.min(grid.nx - 1, Math.floor((x1 - grid.x0) / grid.res + 1e-9));
  const i0 = Math.max(0, Math.ceil((y0 - grid.y0) / grid.res - 1e-9)), i1 = Math.min(grid.ny - 1, Math.floor((y1 - grid.y0) / grid.res + 1e-9));
  for (let i = i0; i <= i1; i++) for (let j = j0; j <= j1; j++) {
    const k = i * grid.nx + j;
    if (!within || within[k]) m[k] = 1;
  }
  return m;
}

const any = (m) => { for (let k = 0; k < m.length; k++) if (m[k]) return true; return false; };
const count = (m) => { let c = 0; for (let k = 0; k < m.length; k++) c += m[k]; return c; };

/**
 * Cut the six support types out of the current belief.
 * @param belief  { grid, mean, variance, valid }
 * @param scene   { rooms:[{id,label,mask}], objects:[{id,label,rect,room}], occupancy? }
 */
export function buildSupports(belief, scene, cfg = {}) {
  const c = { ...SUPPORT_DEFAULTS, ...cfg };
  const { grid, valid } = belief;
  const out = [];
  out.push({ kind: 'global', rect: [grid.x0, grid.y0, grid.x(grid.nx - 1), grid.y(grid.ny - 1)], mask: valid.slice(), label: 'map', parent: -1 });

  const regionIndex = new Map();
  for (const room of scene.rooms) {
    const m = new Uint8Array(grid.n);
    for (let k = 0; k < grid.n; k++) m[k] = room.mask[k] && valid[k] ? 1 : 0;
    if (!any(m)) continue;
    regionIndex.set(room.id, out.length);
    out.push({ kind: 'room', rect: bbox(grid, m), mask: m, label: room.label ?? room.id, parent: 0, region: room.id, entity: room.id });
  }

  // patches
  for (const [rid, parent] of regionIndex) {
    const room = out[parent];
    const [x0, y0, x1, y1] = room.rect;
    const nx = Math.max(1, Math.round((x1 - x0) / c.patchSize)), ny = Math.max(1, Math.round((y1 - y0) / c.patchSize));
    for (let i = 0; i < ny; i++) for (let j = 0; j < nx; j++) {
      const rect = [x0 + j * (x1 - x0) / nx, y0 + i * (y1 - y0) / ny, x0 + (j + 1) * (x1 - x0) / nx, y0 + (i + 1) * (y1 - y0) / ny];
      const m = rectMask(grid, rect, room.mask);
      if (any(m)) out.push({ kind: 'patch', rect, mask: m, label: 'patch', parent, region: rid });
    }
  }

  // boundary bands around mapped structure
  const r = Math.max(1, Math.round(c.boundaryBand / grid.res));
  let band;
  if (scene.occupancy) {
    band = dilate(scene.occupancy, grid.nx, grid.ny, r);
    for (let k = 0; k < grid.n; k++) band[k] = band[k] && valid[k] ? 1 : 0;
  }
  for (const [rid, parent] of regionIndex) {
    if (!band) break;
    const room = out[parent];
    const m = new Uint8Array(grid.n);
    for (let k = 0; k < grid.n; k++) m[k] = band[k] && room.mask[k] ? 1 : 0;
    if (count(m) < 2) continue;
    out.push({ kind: 'boundary', rect: bbox(grid, m), mask: m, label: 'boundary', parent, region: rid });
  }

  // objects
  for (const o of scene.objects || []) {
    const [x0, y0, x1, y1] = o.rect;
    if ((x1 - x0) * (y1 - y0) < c.minObjectFootprint) continue;
    const m = rectMask(grid, o.rect, valid);
    if (!any(m)) continue;
    out.push({ kind: 'object', rect: o.rect, mask: m, label: o.label, parent: regionIndex.get(o.room) ?? 0, region: o.room, entity: o.id });
  }

  // epistemic pockets
  const cellArea = grid.res * grid.res;
  const minCells = Math.max(1, Math.round(c.minEpistemicArea / cellArea));
  for (const [rid, parent] of regionIndex) {
    const room = out[parent];
    if (count(room.mask) < 4) continue;
    const vals = [];
    for (let k = 0; k < grid.n; k++) if (room.mask[k]) vals.push(belief.variance[k]);
    const thr = quantile(vals, c.epistemicQuantile);
    const unc = new Uint8Array(grid.n);
    for (let k = 0; k < grid.n; k++) unc[k] = room.mask[k] && belief.variance[k] >= thr ? 1 : 0;
    const { labels, count: nc } = components(unc, grid.nx, grid.ny);
    const sizes = new Int32Array(nc + 1);
    for (let k = 0; k < grid.n; k++) sizes[labels[k]]++;
    for (let l = 1; l <= nc; l++) {
      if (sizes[l] < minCells) continue;
      const m = new Uint8Array(grid.n);
      for (let k = 0; k < grid.n; k++) m[k] = labels[k] === l ? 1 : 0;
      out.push({ kind: 'epistemic', rect: bbox(grid, m), mask: m, label: 'uncertain', parent, region: rid });
    }
  }

  for (const s of out) s.statistics = stats(belief, s.mask);
  return applyBudget(out, c.maxTokens);
}

function area(s) { const [x0, y0, x1, y1] = s.rect; return Math.max(x1 - x0, 1e-6) * Math.max(y1 - y0, 1e-6); }

export function applyBudget(supports, maxTokens) {
  if (supports.length <= maxTokens) return supports;
  const keep = [];
  supports.forEach((s, i) => { if (s.kind === 'global' || s.kind === 'room') keep.push(i); });
  let remaining = maxTokens - keep.length;
  for (const kind of PRIORITY.slice(2)) {
    if (remaining <= 0) break;
    const pool = supports.map((s, i) => i).filter((i) => supports[i].kind === kind)
      .sort((a, b) => area(supports[b]) * supports[b].statistics.variance_mean - area(supports[a]) * supports[a].statistics.variance_mean);
    const take = pool.slice(0, remaining);
    keep.push(...take); remaining -= take.length;
  }
  const keepSet = new Set(keep);
  const kept = supports.filter((s, i) => keepSet.has(i));
  const pos = new Map(kept.map((s, i) => [s, i]));
  for (const s of kept) if (s.parent >= 0) s.parent = pos.get(supports[s.parent]) ?? 0;
  return kept;
}

export function centroid(s) { const [x0, y0, x1, y1] = s.rect; return [(x0 + x1) / 2, (y0 + y1) / 2]; }
export function extent(s) { const [x0, y0, x1, y1] = s.rect; return [x1 - x0, y1 - y0]; }

const f2 = (v) => { const s = Number(v).toFixed(2); return s === '0.00' && (v < 0 || Object.is(v, -0)) ? '-0.00' : s; };

/** One typed descriptor, byte-compatible with descriptors.describe_token. */
export function describeToken(index, s, state = 'factual', fmt = 'full') {
  const st = s.statistics || {};
  const [cx, cy] = centroid(s), [w, h] = extent(s);
  const parent = s.parent >= 0 ? s.parent : 0;
  const label = s.label || s.kind;
  const suffix = state === 'counterfactual' ? ' state=edited' : '';
  if (fmt === 'minimal') return `[token=${index} type=${s.kind}${suffix}]`;
  if (fmt === 'compact') {
    return `[token=${index} type=${s.kind} parent=${parent} label=${label} center=(${f2(cx)},${f2(cy)}) mean=${f2(st.mean ?? 0)} std=${f2(st.std ?? 0)}${suffix}]`;
  }
  return `[token=${index} type=${s.kind} parent=${parent} label=${label} center=(${f2(cx)},${f2(cy)}) extent=(${f2(w)},${f2(h)}) `
    + `mean=${f2(st.mean ?? 0)} std=${f2(st.std ?? 0)} min=${f2(st.min ?? 0)} max=${f2(st.max ?? 0)} `
    + `uncertainty_mean=${f2(st.uncertainty_mean ?? 0)} uncertainty_max=${f2(st.uncertainty_max ?? 0)}${suffix}]`;
}

export function describeMemory(supports, state = 'factual', fmt = 'full', offset = 0) {
  return supports.map((s, i) => describeToken(offset + i, s, state, fmt));
}

/** Count tokens per type (for UI badges). */
export function typeCounts(supports) {
  const c = Object.fromEntries(TOKEN_TYPES.map((t) => [t, 0]));
  for (const s of supports) c[s.kind]++;
  return c;
}
