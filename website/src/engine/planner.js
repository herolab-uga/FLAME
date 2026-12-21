// Low-level planner — port of release/flame/flame_sim/planner.py.
// The policy picks a REGION; everything geometric below that decision is
// deterministic: reachable max-variance goal inside the region (with obstacle
// clearance), 8-connected A* without corner cutting, line-of-sight shortcutting,
// and readings sampled along the executed route.
import { distanceTo } from './core.js';

class Heap {
  constructor() { this.k = []; this.v = []; }
  push(key, val) {
    const k = this.k, v = this.v; let i = k.length;
    k.push(key); v.push(val);
    while (i > 0) { const p = (i - 1) >> 1; if (k[p] <= key) break; k[i] = k[p]; v[i] = v[p]; i = p; }
    k[i] = key; v[i] = val;
  }
  pop() {
    const k = this.k, v = this.v, topV = v[0];
    const lk = k.pop(), lv = v.pop();
    if (k.length) {
      let i = 0; const n = k.length;
      while (true) {
        let c = 2 * i + 1; if (c >= n) break;
        if (c + 1 < n && k[c + 1] < k[c]) c++;
        if (k[c] >= lk) break;
        k[i] = k[c]; v[i] = v[c]; i = c;
      }
      k[i] = lk; v[i] = lv;
    }
    return topV;
  }
  get size() { return this.k.length; }
}

const NB = [[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1], [1, 1, Math.SQRT2], [1, -1, Math.SQRT2], [-1, 1, Math.SQRT2], [-1, -1, Math.SQRT2]];

/** A* on a traversability raster. Cells are flat indices; returns index path or null.
 *  `weight` (optional, ≥ 1 per cell) makes some cells dearer, e.g. cells close to walls and furniture. */
export function astar(free, nx, ny, start, goal, weight = null) {
  if (!free[start] || !free[goal]) return null;
  const gi = (goal / nx) | 0, gj = goal - gi * nx;
  const h = (c) => { const i = (c / nx) | 0, j = c - i * nx; return Math.hypot(i - gi, j - gj); };
  const cost = new Float64Array(free.length).fill(Infinity);
  const came = new Int32Array(free.length).fill(-1);
  const closed = new Uint8Array(free.length);
  const open = new Heap();
  cost[start] = 0; open.push(h(start), start);
  while (open.size) {
    const cur = open.pop();
    if (cur === goal) {
      const path = [cur]; let c = cur;
      while (came[c] >= 0) { c = came[c]; path.push(c); }
      return path.reverse();
    }
    if (closed[cur]) continue;
    closed[cur] = 1;
    const ci = (cur / nx) | 0, cj = cur - ci * nx;
    for (const [di, dj, step] of NB) {
      const ii = ci + di, jj = cj + dj;
      if (ii < 0 || jj < 0 || ii >= ny || jj >= nx) continue;
      const nb = ii * nx + jj;
      if (!free[nb]) continue;
      if (di && dj && !(free[(ci + di) * nx + cj] && free[ci * nx + cj + dj])) continue; // no corner cutting
      const nc = cost[cur] + (weight ? step * 0.5 * (weight[cur] + weight[nb]) : step);
      if (nc < cost[nb]) { cost[nb] = nc; came[nb] = cur; open.push(nc + h(nb), nb); }
    }
  }
  return null;
}

function lineOfSight(free, nx, a, b) {
  const ai = (a / nx) | 0, aj = a - ai * nx, bi = (b / nx) | 0, bj = b - bi * nx;
  const steps = Math.max(Math.abs(bi - ai), Math.abs(bj - aj)) + 1;
  for (let k = 0; k <= steps; k++) {
    const t = k / steps;
    const i = Math.round(ai + t * (bi - ai)), j = Math.round(aj + t * (bj - aj));
    if (!free[i * nx + j]) return false;
  }
  return true;
}

/** Shortcut a grid path to the waypoints a controller needs. */
export function smooth(free, nx, path) {
  if (path.length <= 2) return path.slice();
  const out = [path[0]]; let anchor = 0;
  for (let k = 2; k < path.length; k++) {
    if (!lineOfSight(free, nx, path[anchor], path[k])) { out.push(path[k - 1]); anchor = k - 1; }
  }
  out.push(path[path.length - 1]);
  return out;
}

/** Cells reachable from `start` over `free` (4-connected flood). */
export function reachable(free, nx, ny, start) {
  const seen = new Uint8Array(free.length);
  if (!free[start]) return seen;
  const st = [start]; seen[start] = 1;
  while (st.length) {
    const c = st.pop(), i = (c / nx) | 0, j = c - i * nx;
    const nbs = [i > 0 ? c - nx : -1, i < ny - 1 ? c + nx : -1, j > 0 ? c - 1 : -1, j < nx - 1 ? c + 1 : -1];
    for (const q of nbs) if (q >= 0 && free[q] && !seen[q]) { seen[q] = 1; st.push(q); }
  }
  return seen;
}

/** Nearest free cell to a world point. */
export function nearestFree(free, grid, x, y) {
  const c = grid.idx(x, y);
  if (free[c]) return c;
  let best = -1, bd = Infinity;
  const ci = (c / grid.nx) | 0, cj = c - ci * grid.nx;
  for (let k = 0; k < free.length; k++) {
    if (!free[k]) continue;
    const i = (k / grid.nx) | 0, j = k - i * grid.nx;
    const d = (i - ci) ** 2 + (j - cj) ** 2;
    if (d < bd) { bd = d; best = k; }
  }
  return best;
}

export function cellXY(grid, c) { const i = (c / grid.nx) | 0, j = c - i * grid.nx; return [grid.x(j), grid.y(i)]; }

/** World-frame waypoints from start to goal, or null. */
export function planPath(nav, grid, start, goal) {
  const s = nearestFree(nav, grid, start[0], start[1]);
  const g = nearestFree(nav, grid, goal[0], goal[1]);
  if (s < 0 || g < 0) return null;
  const cells = astar(nav, grid.nx, grid.ny, s, g);
  if (!cells) return null;
  const wp = smooth(nav, grid.nx, cells).map((c) => cellXY(grid, c));
  wp[0] = [start[0], start[1]];
  return wp;
}

/**
 * Waypoints that keep the robot's body off walls and furniture (FLaME-Sim). `clear` holds each cell's distance in
 * metres to the nearest obstacle surface, `at(x, y)` the same distance at any point. The route keeps at least
 * `radius` of clearance (the largest of `radii` whose route is not much longer than the shortest one: `detour`),
 * prefers cells with more room than `soft`, and its straight shortcuts are checked against the exact geometry.
 * Without a connection at any radius it falls back to planPath.
 * A wider radius alone used to win: where furniture leaves a gap narrower than 0.22 m of clearance inside a room,
 * moving between the room's two halves went round the whole house (16 m instead of 5 m, sim-simple-5011 Room_1).
 */
export function planPathSafe(nav, grid, start, goal, { clear, at = null, radii = [0.26, 0.22, 0.19], soft = 0.55, move = 1.2, region = null, detour = [1.3, 1.0] } = {}) {
  const n = nav.length;
  const weight = new Float32Array(n);
  for (let k = 0; k < n; k++) { const e = Math.max(0, (soft - clear[k]) / soft); weight[k] = 1 + 6 * e * e; }
  const masks = radii.map((r) => { const ok = new Uint8Array(n); for (let k = 0; k < n; k++) ok[k] = nav[k] && clear[k] >= r ? 1 : 0; return ok; });
  const near = (c, p) => { const q = cellXY(grid, c); return Math.hypot(q[0] - p[0], q[1] - p[1]); };
  const route = (ok, r, s, g) => {
    const cells = astar(ok, grid.nx, grid.ny, s, g, weight);
    if (!cells) return null;
    const pts = cells.map((c) => cellXY(grid, c));
    // a shortcut is taken only where every point on it keeps the radius (exact geometry, 4 cm steps)
    const sight = (a, b) => {
      const L = Math.hypot(b[0] - a[0], b[1] - a[1]), m = Math.max(1, Math.ceil(L / 0.04));
      for (let q = 0; q <= m; q++) {
        const x = a[0] + (b[0] - a[0]) * q / m, y = a[1] + (b[1] - a[1]) * q / m;
        if (at ? at(x, y) < r - 0.005 : !ok[grid.idx(x, y)]) return false;
      }
      return true;
    };
    const wp = [pts[0]]; let anchor = 0;
    for (let k = 2; k < pts.length; k++) if (!sight(pts[anchor], pts[k])) { wp.push(pts[k - 1]); anchor = k - 1; }
    if (pts.length > 1) wp.push(pts[pts.length - 1]);
    // the robot starts where it stands; a first step off a tight spot goes to the route's first cell
    if (Math.hypot(wp[0][0] - start[0], wp[0][1] - start[1]) > 1e-6) wp.unshift([start[0], start[1]]);
    return wp;
  };
  // 1. the goal itself, with as much room as the way there allows, unless the roomier way is a long detour
  const found = [];
  for (let i = 0; i < radii.length; i++) {
    const ok = masks[i], s = nearestFree(ok, grid, start[0], start[1]), g = nearestFree(ok, grid, goal[0], goal[1]);
    if (s < 0 || g < 0 || near(s, start) > 0.5 || near(g, goal) > 0.6) continue;
    const wp = route(ok, radii[i], s, g);
    if (wp) found.push({ wp, L: pathLength(wp) });
  }
  if (found.length) {
    const shortest = Math.min(...found.map((f) => f.L));
    return found.find((f) => f.L <= detour[0] * shortest + detour[1]).wp;
  }
  // 2. a goal behind a gap narrower than the robot: measure from the nearest point the robot's body can reach,
  //    inside the goal's region when one is given
  for (let i = radii.length - 1; i >= 0; i--) {
    const ok = masks[i], s = nearestFree(ok, grid, start[0], start[1]);
    if (s < 0 || near(s, start) > 0.5) continue;
    let cand = reachable(ok, grid.nx, grid.ny, s), limit = move;
    if (region) {
      const both = new Uint8Array(n); let any = false;
      for (let k = 0; k < n; k++) if (cand[k] && region[k]) { both[k] = 1; any = true; }
      if (any) { cand = both; limit = Infinity; }
    }
    const g = nearestFree(cand, grid, goal[0], goal[1]);
    if (g < 0 || near(g, goal) > limit) continue;
    const wp = route(ok, radii[i], s, g);
    if (wp) return wp;
  }
  return planPath(nav, grid, start, goal);
}

export function pathLength(wp) { let L = 0; for (let k = 1; k < wp.length; k++) L += Math.hypot(wp[k][0] - wp[k - 1][0], wp[k][1] - wp[k - 1][1]); return L; }

/** Points spaced along a polyline (where RSSI is recorded while driving). */
export function sampleAlong(wp, spacing) {
  if (wp.length < 2) return wp.map((p) => p.slice());
  const out = [wp[0].slice()]; let carry = 0;
  for (let k = 1; k < wp.length; k++) {
    const a = wp[k - 1], b = wp[k], seg = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (seg <= 1e-9) continue;
    let tr = spacing - carry;
    while (tr < seg) { const t = tr / seg; out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]); tr += spacing; }
    carry = seg - (tr - spacing);
  }
  const last = wp[wp.length - 1];
  if (Math.hypot(out[out.length - 1][0] - last[0], out[out.length - 1][1] - last[1]) > 1e-6) out.push(last.slice());
  return out;
}

/** Densify a polyline for smooth animation (constant step). */
export function densify(wp, step = 0.05) { return sampleAlong(wp, step); }

/** Clearance raster: 1 where the distance to any non-free cell ≥ clearance. */
export function clearanceMask(free, grid, clearance = 0.3) {
  const occ = new Uint8Array(free.length);
  for (let k = 0; k < free.length; k++) occ[k] = free[k] ? 0 : 1;
  const d = distanceTo(occ, grid.nx, grid.ny);
  const r = clearance / grid.res;
  const out = new Uint8Array(free.length);
  for (let k = 0; k < free.length; k++) out[k] = free[k] && d[k] >= r ? 1 : 0;
  return out;
}

/**
 * Reachable point of maximum posterior variance inside a region.
 * @param regionMask  Uint8Array on the nav grid
 * @param varianceAt  (x, y) => variance
 */
export function selectMeasurementPoint({ grid, nav, clear, reach, regionMask, varianceAt, exclude = [], exclusion = 0.4, stride = 2 }) {
  const cands = [];
  for (let i = 0; i < grid.ny; i += stride) for (let j = 0; j < grid.nx; j += stride) {
    const k = i * grid.nx + j;
    if (!regionMask[k] || !nav[k] || (reach && !reach[k])) continue;
    cands.push(k);
  }
  if (!cands.length) return null;
  let pool = cands.filter((k) => clear[k]);
  if (!pool.length) pool = cands;
  if (exclude.length) {
    const far = pool.filter((k) => { const [x, y] = cellXY(grid, k); return exclude.every((p) => Math.hypot(p[0] - x, p[1] - y) > exclusion); });
    if (far.length) pool = far;
  }
  let best = pool[0], bv = -Infinity;
  for (const k of pool) { const [x, y] = cellXY(grid, k); const v = varianceAt(x, y); if (v > bv) { bv = v; best = k; } }
  return cellXY(grid, best);
}
