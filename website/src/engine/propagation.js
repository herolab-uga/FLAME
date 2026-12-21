// Radio propagation — two faithful ports behind one module.
//
// LAB MODEL  = port of our Python `wifi_floor.rssi_field`, the multi-wall model the lab
//              console uses to recompute the field after an edit: 2.4 GHz log-distance
//              path loss with a 1 m reference loss, multi-wall transmission integrated
//              along the direct ray (dB per metre of wall / furniture), four first-order
//              image sources (+6 dB each) and a diffuse-scatter floor, combined in linear
//              power. `samples: 48` follows the Python sampling exactly; `samples: 'fine'`
//              integrates at res/2 steps so that thin edits (a closed door, a new
//              barrier) are never stepped over.
//
// SIM MODEL  = release/flame/flame_sim/propagation.py (paper Eq. 22–25): per-source
//              log-distance from d0 = 1 m minus one material loss per crossed support
//              (wall parts, closed door leaves, object footprints counted once),
//              combined in the linear domain.
import { rint } from './core.js';

// ------------------------------------------------------------------ LAB ----
function rayInto(out, sx, sy, srcH, grid, db, n, pl0, pTx, extraDb, samples, mask, add, ev = grid) {
  const { x0, y0, res, nx, ny } = grid;              // physics raster (db lookups)
  const exs = ev.xs, eys = ev.ys;                   // numpy coordinates when exported
  const half = res * 0.5;
  for (let i = 0; i < ev.ny; i++) {
    const gy = eys ? eys[i] : ev.y0 + i * ev.res;
    for (let j = 0; j < ev.nx; j++) {
      const k = i * ev.nx + j;
      if (mask && !mask[k]) continue;
      const gx = exs ? exs[j] : ev.x0 + j * ev.res;
      const dx = gx - sx, dy = gy - sy;
      const dist = Math.hypot(dx, dy);
      const T = samples === 'fine' ? Math.max(48, Math.ceil(dist / half) + 1) : samples;
      let acc = 0;
      const step = 1 / (T - 1);                       // numpy.linspace: t_i = i * step, last = 1
      for (let t = 0; t < T; t++) {
        const f = t === T - 1 ? 1 : t * step;
        let jj = rint((sx + dx * f - x0) / res);
        let ii = rint((sy + dy * f - y0) / res);
        if (jj < 0) jj = 0; else if (jj > nx - 1) jj = nx - 1;
        if (ii < 0) ii = 0; else if (ii > ny - 1) ii = ny - 1;
        acc += db[ii * nx + jj];
      }
      const att = acc * (dist / (T - 1));
      const d3 = Math.sqrt(dist * dist + srcH * srcH);
      const pl = pl0 + 10 * n * Math.log10(Math.max(d3, 1));
      const p = pTx - pl - att - extraDb;
      if (add) out[k] += Math.pow(10, p / 10);
      else out[k] = p;
    }
  }
}

/**
 * Lab field in dBm on `grid`.
 * @param {object} o
 * @param {Grid} o.grid
 * @param {Float32Array} o.db           attenuation in dB per metre per cell (walls, furniture, doors, barriers)
 * @param {Array<{x:number,y:number,pTx?:number,on?:boolean}>} o.aps
 * @param {object} o.phys              { pl0, n, apHeight, reflFloorDb, reflLossDb, bounds:[x0,x1,y0,y1], pTx }
 * @param {48|'fine'} [o.samples]
 * @param {Uint8Array} [o.mask]        only cells with mask[k] are computed (others -> NaN)
 * @param {boolean} [o.reflections]
 */
export function labField({ grid, db, aps, phys, samples = 48, mask = null, reflections = true, evalGrid = grid }) {
  const ev = evalGrid;
  const lin = new Float64Array(ev.n);
  const { pl0, n, apHeight: h, reflFloorDb, reflLossDb } = phys;
  const [bx0, bx1, by0, by1] = phys.bounds;
  const tmp = new Float64Array(ev.n);
  for (const ap of aps) {
    if (ap.on === false) continue;
    const pTx = ap.pTx ?? phys.pTx;
    const ax = ap.x, ay = ap.y;
    tmp.fill(0);
    rayInto(tmp, ax, ay, h, grid, db, n, pl0, pTx, 0, samples, mask, true, ev);
    if (reflections) {
      const images = [[2 * bx0 - ax, ay], [2 * bx1 - ax, ay], [ax, 2 * by0 - ay], [ax, 2 * by1 - ay]];
      for (const [ix, iy] of images) rayInto(tmp, ix, iy, h, grid, db, n, pl0, pTx, reflLossDb, samples, mask, true, ev);
    }
    // diffuse-scatter floor (direct distance, no wall term)
    for (let i = 0; i < ev.ny; i++) {
      const gy = ev.ys ? ev.ys[i] : ev.y0 + i * ev.res;
      for (let j = 0; j < ev.nx; j++) {
        const k = i * ev.nx + j;
        if (mask && !mask[k]) continue;
        const gx = ev.xs ? ev.xs[j] : ev.x0 + j * ev.res;
        const d3 = Math.sqrt((gx - ax) ** 2 + (gy - ay) ** 2 + h * h);
        tmp[k] += Math.pow(10, (pTx - (pl0 + 10 * n * Math.log10(Math.max(d3, 1))) - reflFloorDb) / 10);
      }
    }
    for (let k = 0; k < ev.n; k++) lin[k] += tmp[k];
  }
  const out = new Float32Array(ev.n);
  for (let k = 0; k < ev.n; k++) out[k] = (mask && !mask[k]) || lin[k] <= 0 ? NaN : 10 * Math.log10(lin[k]);
  return out;
}

/** Lab field at one point (fine integration) — used for robot readings. */
export function labFieldAt(x, y, { grid, db, aps, phys, reflections = true }) {
  let total = 0;
  const { pl0, n, apHeight: h, reflFloorDb, reflLossDb } = phys;
  const [bx0, bx1, by0, by1] = phys.bounds;
  for (const ap of aps) {
    if (ap.on === false) continue;
    const pTx = ap.pTx ?? phys.pTx;
    const srcs = [[ap.x, ap.y, 0]];
    if (reflections) srcs.push([2 * bx0 - ap.x, ap.y, reflLossDb], [2 * bx1 - ap.x, ap.y, reflLossDb],
      [ap.x, 2 * by0 - ap.y, reflLossDb], [ap.x, 2 * by1 - ap.y, reflLossDb]);
    for (const [sx, sy, extra] of srcs) total += Math.pow(10, rayPoint(sx, sy, x, y, h, grid, db, n, pl0, pTx, extra) / 10);
    const d3 = Math.sqrt((x - ap.x) ** 2 + (y - ap.y) ** 2 + h * h);
    total += Math.pow(10, (pTx - (pl0 + 10 * n * Math.log10(Math.max(d3, 1))) - reflFloorDb) / 10);
  }
  return 10 * Math.log10(total);
}

function rayPoint(sx, sy, gx, gy, h, grid, db, n, pl0, pTx, extraDb) {
  const { x0, y0, res, nx, ny } = grid;
  const dx = gx - sx, dy = gy - sy, dist = Math.hypot(dx, dy);
  const T = Math.max(48, Math.ceil(dist / (res * 0.5)) + 1);
  let acc = 0;
  for (let t = 0; t < T; t++) {
    const f = t / (T - 1);
    let jj = rint((sx + dx * f - x0) / res), ii = rint((sy + dy * f - y0) / res);
    if (jj < 0) jj = 0; else if (jj > nx - 1) jj = nx - 1;
    if (ii < 0) ii = 0; else if (ii > ny - 1) ii = ny - 1;
    acc += db[ii * nx + jj];
  }
  const d3 = Math.sqrt(dist * dist + h * h);
  return pTx - (pl0 + 10 * n * Math.log10(Math.max(d3, 1))) - acc * (dist / (T - 1)) - extraDb;
}

/** Distance vs structure decomposition of the DIRECT ray (explanatory questions). */
export function labBreakdown(x, y, ap, { grid, db, phys, wall = null }) {
  const h = phys.apHeight, { x0, y0, res, nx, ny } = grid;
  const dx = x - ap.x, dy = y - ap.y, dist = Math.hypot(dx, dy);
  const T = Math.max(48, Math.ceil(dist / (res * 0.5)) + 1);
  let acc = 0, wallM = 0, objM = 0;
  const seg = dist / (T - 1);
  for (let t = 0; t < T; t++) {
    const f = t / (T - 1);
    const jj = Math.min(nx - 1, Math.max(0, rint((ap.x + dx * f - x0) / res)));
    const ii = Math.min(ny - 1, Math.max(0, rint((ap.y + dy * f - y0) / res)));
    const k = ii * nx + jj, v = db[k];
    acc += v;
    // wall cells by the wall mask: a fitted wall loss below 30 dB/m used to count every wall as furniture ("0.0 m of wall")
    if (wall ? wall[k] && v > 0 : v >= 30) wallM += seg; else if (v > 0) objM += seg;
  }
  const d3 = Math.sqrt(dist * dist + h * h);
  const distanceLoss = phys.pl0 + 10 * phys.n * Math.log10(Math.max(d3, 1));
  const structureLoss = acc * seg;
  return { distance: d3, distanceLoss, structureLoss, wallMetres: wallM, furnitureMetres: objM,
    distanceFraction: distanceLoss / (distanceLoss + structureLoss), structureFraction: structureLoss / (distanceLoss + structureLoss) };
}

// ------------------------------------------------------------------ SIM ----
export const MATERIAL_DB = { drywall: 3, brick: 8, tile: 5, wood: 4, glass: 2, metal: 10, plastic: 2, fabric: 1 };
const attenuation = (m) => MATERIAL_DB[m] ?? MATERIAL_DB.drywall;

function splitWall(wall, doors, tol = 1e-6) {
  const [[x0, y0], [x1, y1]] = wall.segment;
  const vertical = Math.abs(x1 - x0) <= tol;
  const a0 = vertical ? y0 : x0, a1 = vertical ? y1 : x1;
  const lo = Math.min(a0, a1), hi = Math.max(a0, a1);
  const cuts = [];
  for (const d of doors) {
    const [[dx0, dy0], [dx1, dy1]] = d.segment;
    let dlo, dhi;
    if (vertical) {
      if (Math.abs(dx0 - x0) > 1e-3 || Math.abs(dx1 - x0) > 1e-3) continue;
      dlo = Math.min(dy0, dy1); dhi = Math.max(dy0, dy1);
    } else {
      if (Math.abs(dy0 - y0) > 1e-3 || Math.abs(dy1 - y0) > 1e-3) continue;
      dlo = Math.min(dx0, dx1); dhi = Math.max(dx0, dx1);
    }
    if (Math.min(hi, dhi) - Math.max(lo, dlo) > tol) cuts.push([Math.max(lo, dlo), Math.min(hi, dhi)]);
  }
  cuts.sort((a, b) => a[0] - b[0]);
  const parts = [];
  let cursor = lo;
  for (const [clo, chi] of cuts) {
    if (clo - cursor > 1e-3) parts.push([cursor, clo]);
    cursor = Math.max(cursor, chi);
  }
  if (hi - cursor > 1e-3) parts.push([cursor, hi]);
  return parts.map(([a, b]) => (vertical ? [[x0, a], [x0, b]] : [[a, y0], [b, y0]]));
}

const segDistP = (p, a, b) => { const dx = b[0] - a[0], dy = b[1] - a[1], L = dx * dx + dy * dy; let t = L ? ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L : 0; t = Math.max(0, Math.min(1, t)); return Math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy); };

/**
 * Where the leaf of each open door rests: hinged at one end of the opening and swung a quarter turn to one
 * side. Of the four choices (either end, either side) the leaf goes where it keeps the most room from the
 * other walls, the furniture and the other doorways, as a real door opens against free wall space (room
 * beyond 0.6 m counts the same, and ties keep the hinge at segment[0] swung counter-clockwise).
 * src/three/home.js draws the leaf there and the planner (SimWorld.obstacles) steers round it.
 * Returns Map door_id → { hinge, tip, angle, length } (angle: hinge to tip, radians, in the scene frame).
 */
export function doorLeaves(scene) {
  const out = new Map();
  const open = scene.doors.filter((d) => d.is_open);
  if (!open.length) return out;
  const parts = wallParts(scene).map((p) => p.seg);
  const rects = scene.objects.map((o) => { const [px, py] = o.position, [sx, sy] = o.size; return [px - sx / 2, py - sy / 2, px + sx / 2, py + sy / 2]; });
  for (const d of open) {
    const [a, b] = d.segment, dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy);
    if (L < 0.05) continue;
    const N = [-dy / L, dx / L];
    // the door's own wall runs through the hinge whatever the choice, so it does not count
    const onLine = (p) => Math.abs((p[0] - a[0]) * N[0] + (p[1] - a[1]) * N[1]) < 0.02;
    const walls = parts.filter(([p, q]) => !(onLine(p) && onLine(q)));
    const others = scene.doors.filter((x) => x !== d).map((x) => x.segment);
    let best = null;
    for (const hinge of [a, b]) for (const s of [1, -1]) {
      const n = [N[0] * s, N[1] * s];
      let m = 0.6;
      for (let k = 0; k <= 8; k++) {
        const t = 0.12 + (L - 0.135) * k / 8, p = [hinge[0] + n[0] * t, hinge[1] + n[1] * t];
        for (const [c, e] of walls) m = Math.min(m, segDistP(p, c, e) - 0.06);
        for (const r of rects) m = Math.min(m, Math.hypot(Math.max(r[0] - p[0], 0, p[0] - r[2]), Math.max(r[1] - p[1], 0, p[1] - r[3])));
        for (const [c, e] of others) m = Math.min(m, segDistP(p, c, e) - 0.35);   // never across another doorway
      }
      if (!best || m > best.m + 1e-9) best = { m, hinge, n };
    }
    const { hinge, n } = best;
    out.set(d.door_id, { hinge, tip: [hinge[0] + n[0] * L, hinge[1] + n[1] * L], angle: Math.atan2(n[1], n[0]), length: L });
  }
  return out;
}

/** Solid wall parts of a FLaME-Sim scene (door openings cut out), for drawing. */
export function wallParts(scene) {
  const out = [];
  for (const w of scene.walls) for (const seg of splitWall(w, scene.doors)) out.push({ seg, material: w.material, id: w.wall_id });
  return out;
}

/** Attenuating supports: solid wall parts, door leaves, object footprints. */
export function buildBlockers(scene) {
  const out = [];
  for (const w of scene.walls) {
    const loss = attenuation(w.material);
    for (const part of splitWall(w, scene.doors)) out.push({ seg: part, db: loss, kind: 'wall', id: w.wall_id, material: w.material });
  }
  for (const d of scene.doors) out.push({ seg: d.segment, db: d.is_open ? 0 : attenuation(d.material), kind: 'door', id: d.door_id, material: d.material });
  for (const o of scene.objects) {
    const [px, py] = o.position, [sx, sy] = o.size;
    const r = [px - sx / 2, py - sy / 2, px + sx / 2, py + sy / 2];
    out.push({ seg: [[r[0], r[1]], [r[2], r[3]]], db: attenuation(o.material), kind: 'object', id: o.object_id, material: o.material });
  }
  for (const b of scene.barriers || []) out.push({ seg: b.segment, db: attenuation(b.material), kind: 'barrier', id: b.id, material: b.material });
  return out;
}

function crosses(sx, sy, px, py, ax, ay, bx, by) {
  const abx = bx - ax, aby = by - ay;
  const d1 = abx * (sy - ay) - aby * (sx - ax);
  const d2 = abx * (py - ay) - aby * (px - ax);
  const spx = px - sx, spy = py - sy;
  const d3 = spx * (ay - sy) - spy * (ax - sx);
  const d4 = spx * (by - sy) - spy * (bx - sx);
  return d1 * d2 < 0 && d3 * d4 < 0;
}

function structureLoss(sx, sy, px, py, blockers) {
  let total = 0;
  for (const b of blockers) {
    if (b.db <= 0) continue;
    const [[x0, y0], [x1, y1]] = b.seg;
    let hit;
    if (b.kind === 'object') {
      hit = crosses(sx, sy, px, py, x0, y0, x1, y0) || crosses(sx, sy, px, py, x1, y0, x1, y1)
        || crosses(sx, sy, px, py, x1, y1, x0, y1) || crosses(sx, sy, px, py, x0, y1, x0, y0);
    } else hit = crosses(sx, sy, px, py, x0, y0, x1, y1);
    if (hit) total += b.db;
  }
  return total;
}

/** Blockers flattened for the inner loop: same semantics as structureLoss, without allocations. */
function compileBlockers(blockers) {
  const segs = [], rects = [];
  for (const b of blockers) {
    if (b.db <= 0) continue;
    const [[x0, y0], [x1, y1]] = b.seg;
    (b.kind === 'object' ? rects : segs).push(x0, y0, x1, y1, b.db);
  }
  return { segs: Float64Array.from(segs), rects: Float64Array.from(rects) };
}

// A proper crossing needs overlapping bounding boxes, so the box test only skips misses.
function structureLossC(sx, sy, px, py, C) {
  let total = 0;
  const minx = sx < px ? sx : px, maxx = sx < px ? px : sx, miny = sy < py ? sy : py, maxy = sy < py ? py : sy;
  const S = C.segs, R = C.rects;
  for (let q = 0; q < S.length; q += 5) {
    const ax = S[q], ay = S[q + 1], bx = S[q + 2], by = S[q + 3];
    if ((ax > bx ? ax : bx) < minx || (ax < bx ? ax : bx) > maxx || (ay > by ? ay : by) < miny || (ay < by ? ay : by) > maxy) continue;
    if (crosses(sx, sy, px, py, ax, ay, bx, by)) total += S[q + 4];
  }
  for (let q = 0; q < R.length; q += 5) {
    const x0 = R[q], y0 = R[q + 1], x1 = R[q + 2], y1 = R[q + 3];
    if ((x0 > x1 ? x0 : x1) < minx || (x0 < x1 ? x0 : x1) > maxx || (y0 > y1 ? y0 : y1) < miny || (y0 < y1 ? y0 : y1) > maxy) continue;
    if (crosses(sx, sy, px, py, x0, y0, x1, y0) || crosses(sx, sy, px, py, x1, y0, x1, y1)
      || crosses(sx, sy, px, py, x1, y1, x0, y1) || crosses(sx, sy, px, py, x0, y1, x0, y0)) total += R[q + 4];
  }
  return total;
}

function activeSources(scene) {
  return scene.sources.filter((s) => s.on !== false).map((s) => [s.position[0], s.position[1], s.power_dbm, s.path_loss_exponent]);
}

function dbmAt(px, py, src, C) {
  let lin = 0;
  for (let q = 0; q < src.length; q++) {
    const sx = src[q][0], sy = src[q][1];
    const d = Math.max(Math.hypot(px - sx, py - sy), 1.0);
    const p = src[q][2] - 10 * src[q][3] * Math.log10(d) - structureLossC(sx, sy, px, py, C);
    lin += Math.pow(10, p / 10);
  }
  return 10 * Math.log10(Math.max(lin, 1e-30));
}

/** Combined dBm at points [[x,y],...] for a FLaME-Sim scene (Eq. 22–24, no noise). */
export function simFieldAt(points, scene, blockers = buildBlockers(scene)) {
  const C = compileBlockers(blockers), src = activeSources(scene);
  const out = new Float32Array(points.length);
  for (let k = 0; k < points.length; k++) out[k] = dbmAt(points[k][0], points[k][1], src, C);
  return out;
}

/** Dense sim field on a grid (cell centres), optionally only inside `mask`. */
export function simField(scene, grid, mask = null) {
  const C = compileBlockers(buildBlockers(scene)), src = activeSources(scene);
  const out = new Float32Array(grid.n).fill(NaN);
  for (let i = 0; i < grid.ny; i++) {
    const y = grid.y0 + i * grid.res;
    for (let j = 0; j < grid.nx; j++) {
      const k = i * grid.nx + j;
      if (mask && !mask[k]) continue;
      out[k] = dbmAt(grid.x0 + j * grid.res, y, src, C);
    }
  }
  return out;
}

/** Distance vs structure breakdown at a point for the dominant source (sim). */
export function simBreakdown(x, y, scene) {
  const blockers = buildBlockers(scene);
  const entries = scene.sources.filter((s) => s.on !== false).map((s) => {
    const [sx, sy] = s.position;
    const dist = Math.max(Math.hypot(x - sx, y - sy), 1.0);
    const distanceLoss = 10 * s.path_loss_exponent * Math.log10(dist);
    const crossed = blockers.filter((b) => b.db > 0 && (b.kind === 'object'
      ? (() => { const [[x0, y0], [x1, y1]] = b.seg; return crosses(sx, sy, x, y, x0, y0, x1, y0) || crosses(sx, sy, x, y, x1, y0, x1, y1) || crosses(sx, sy, x, y, x1, y1, x0, y1) || crosses(sx, sy, x, y, x0, y1, x0, y0); })()
      : crosses(sx, sy, x, y, b.seg[0][0], b.seg[0][1], b.seg[1][0], b.seg[1][1])));
    const structure = crossed.reduce((a, b) => a + b.db, 0);
    return { source: s.source_id, distance: dist, distanceLoss, structureLoss: structure, crossed, received: s.power_dbm - distanceLoss - structure };
  });
  const dom = entries.reduce((a, b) => (b.received > a.received ? b : a), entries[0]);
  const tot = dom.distanceLoss + dom.structureLoss;
  return { ...dom, distanceFraction: tot > 0 ? dom.distanceLoss / tot : 1, structureFraction: tot > 0 ? dom.structureLoss / tot : 0 };
}
