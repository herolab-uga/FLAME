// Embodied sensing: what happens below a Navigate(region) decision, and the
// region-selection baselines of supplement Table 17 (random, global greedy
// information gain, question-restricted greedy IG). Everything is deterministic
// given the seeded RNG used for receiver noise.
import { clearanceMask, reachable, nearestFree, planPath, planPathSafe, pathLength, sampleAlong, selectMeasurementPoint } from './planner.js';

const navCache = new WeakMap();

function navBundle(world) {
  const nav = world.nav();
  let b = navCache.get(nav);
  if (!b) {
    b = { nav, clear: clearanceMask(nav, world.grid, 0.3) };
    // FLaME-Sim scenes know their walls and furniture exactly: routes keep the robot's body clear of them
    if (typeof world.clearance === 'function') b.safety = { clear: world.clearance(), at: (x, y) => world.clearanceAt(x, y) };
    navCache.set(nav, b);
  }
  return b;
}

export const SENSING_DEFAULTS = { samplesInRegion: 6, spacing: 0.15, stride: 2 };

/**
 * Execute one high-level sensing action (release flame_sim/environment.py navigate()).
 * Mutates `robot` ({x, y, theta, travelled, measurements}) and `belief`.
 * @returns {{ok, region, segments:[{path, points, values}], distance, measurements, reason?}}
 */
export function executeNavigate({ world, belief, robot, regionId, rand, cfg = {} }) {
  const c = { ...SENSING_DEFAULTS, ...cfg };
  const room = world.rooms.find((r) => r.id === regionId);
  if (!room) return { ok: false, region: regionId, reason: 'unknown region', segments: [], distance: 0, measurements: 0 };
  const { nav, clear, safety } = navBundle(world);
  const g = world.grid;
  const start = nearestFree(nav, g, robot.x, robot.y);
  const reach = reachable(nav, g.nx, g.ny, start);

  const scoreVar = (pts) => belief.varianceAtPoints(pts);
  const pick = (exclude) => {
    // candidate cells inside the region; variance from the GP at the candidates only
    const cands = [];
    for (let i = 0; i < g.ny; i += c.stride) for (let j = 0; j < g.nx; j += c.stride) {
      const k = i * g.nx + j;
      if (room.mask[k] && nav[k] && reach[k]) cands.push([g.x(j), g.y(i)]);
    }
    if (!cands.length) return null;
    const v = scoreVar(cands);
    const lookup = new Map(cands.map((p, i) => [`${p[0].toFixed(3)},${p[1].toFixed(3)}`, v[i]]));
    return selectMeasurementPoint({ grid: g, nav, clear, reach, regionMask: room.mask, varianceAt: (x, y) => lookup.get(`${x.toFixed(3)},${y.toFixed(3)}`) ?? -1, exclude, stride: c.stride });
  };

  const segments = [];
  let distance = 0, measurements = 0;
  const visited = [];
  const drive = (goal) => {
    const path = safety ? planPathSafe(nav, g, [robot.x, robot.y], goal, { ...safety, region: room.mask }) : planPath(nav, g, [robot.x, robot.y], goal);
    if (!path) return false;
    const pts = sampleAlong(path, c.spacing);
    const vals = pts.map(([x, y]) => world.reading(x, y, rand));
    belief.add(pts, vals);
    const L = pathLength(path);
    const last = path[path.length - 1], prev = path.length > 1 ? path[path.length - 2] : [robot.x, robot.y];
    robot.theta = Math.atan2(last[1] - prev[1], last[0] - prev[0]);
    robot.x = last[0]; robot.y = last[1];
    robot.travelled += L; robot.measurements += pts.length;
    distance += L; measurements += pts.length;
    visited.push(last);
    segments.push({ path, points: pts, values: vals });
    return true;
  };

  const goal = pick([]);
  if (!goal) return { ok: false, region: regionId, reason: 'no reachable point in region', segments, distance, measurements };
  if (!drive(goal)) return { ok: false, region: regionId, reason: 'planner failure', segments, distance, measurements };
  for (let s = 0; s < c.samplesInRegion; s++) {
    const p = pick(visited);
    if (!p) break;
    if (Math.hypot(p[0] - robot.x, p[1] - robot.y) < 0.2) break;
    drive(p);
  }
  return { ok: true, region: regionId, segments, distance, measurements };
}

/**
 * Drive to one goal and stop (the fine-tuned agent's go_to action): one planned route to the reachable free
 * cell nearest `goal` (inside `regionMask` when given; with `fallback`, anywhere when no cell of the region can be
 * reached), readings taken along the route as on every drive, and none of navigate's sensing sweep inside the
 * region. Mutates `robot` and `belief` like executeNavigate.
 * @returns {{ok, segments, distance, measurements, end:[x,y], gap, already?, reason?}}  gap = metres left to the goal
 */
export function executeGoTo({ world, belief, robot, goal, regionMask = null, fallback = false, rand, cfg = {} }) {
  const c = { ...SENSING_DEFAULTS, ...cfg };
  const { nav, safety } = navBundle(world);
  const g = world.grid;
  const start = nearestFree(nav, g, robot.x, robot.y);
  const reach = reachable(nav, g.nx, g.ny, start);
  const nearest = (mask) => {
    let b = -1, bdist = Infinity;
    for (let k = 0; k < reach.length; k++) {
      if (!reach[k] || !nav[k] || (mask && !mask[k])) continue;
      const d = Math.hypot(g.x(k % g.nx) - goal[0], g.y((k / g.nx) | 0) - goal[1]);
      if (d < bdist) { bdist = d; b = k; }
    }
    return b;
  };
  let best = nearest(regionMask);
  if (best < 0 && regionMask && fallback) { best = nearest(null); regionMask = null; }
  const none = { segments: [], distance: 0, measurements: 0, end: [robot.x, robot.y] };
  if (best < 0) return { ok: false, reason: regionMask ? 'no reachable point in region' : 'goal not reachable', ...none, gap: Math.hypot(robot.x - goal[0], robot.y - goal[1]) };
  const target = [g.x(best % g.nx), g.y((best / g.nx) | 0)];
  if (Math.hypot(target[0] - robot.x, target[1] - robot.y) < 0.2) return { ok: true, already: true, ...none, gap: Math.hypot(robot.x - goal[0], robot.y - goal[1]) };
  const path = safety ? planPathSafe(nav, g, [robot.x, robot.y], target, { ...safety, region: regionMask }) : planPath(nav, g, [robot.x, robot.y], target);
  if (!path) return { ok: false, reason: 'planner failure', ...none, gap: Math.hypot(robot.x - goal[0], robot.y - goal[1]) };
  const pts = sampleAlong(path, c.spacing);
  const vals = pts.map(([x, y]) => world.reading(x, y, rand));
  belief.add(pts, vals);
  const L = pathLength(path);
  const last = path[path.length - 1], prev = path.length > 1 ? path[path.length - 2] : [robot.x, robot.y];
  robot.theta = Math.atan2(last[1] - prev[1], last[0] - prev[0]);
  robot.x = last[0]; robot.y = last[1];
  robot.travelled += L; robot.measurements += pts.length;
  return { ok: true, segments: [{ path, points: pts, values: vals }], distance: L, measurements: pts.length, end: [robot.x, robot.y], gap: Math.hypot(robot.x - goal[0], robot.y - goal[1]) };
}

/** Expected information gain of sensing each region: Σ over its top-k candidates of ½ log(1 + σ²/σn²). */
export function regionInformationGain(world, belief, { k = 6, stride = 3 } = {}) {
  const g = world.grid, nav = world.nav();
  const sn2 = belief.gp.hp.noiseStd ** 2;
  const out = {};
  for (const room of world.rooms) {
    const cands = [];
    for (let i = 0; i < g.ny; i += stride) for (let j = 0; j < g.nx; j += stride) {
      const c = i * g.nx + j;
      if (room.mask[c] && nav[c]) cands.push([g.x(j), g.y(i)]);
    }
    if (!cands.length) { out[room.id] = 0; continue; }
    const v = Array.from(belief.varianceAtPoints(cands)).sort((a, b) => b - a).slice(0, k);
    out[room.id] = v.reduce((a, s2) => a + 0.5 * Math.log(1 + s2 / sn2), 0);
  }
  return out;
}

/** Softmax over IG within a candidate set (paper Eq. 18, temperature 0.2 on normalised IG). */
export function softTargets(ig, candidates, temperature = 0.2) {
  const vals = candidates.map((r) => ig[r] ?? 0);
  const mx = Math.max(...vals, 1e-9);
  const ex = vals.map((v) => Math.exp((v / mx) / temperature));
  const s = ex.reduce((a, b) => a + b, 0);
  return Object.fromEntries(candidates.map((r, i) => [r, ex[i] / s]));
}

/** Region-selection baselines. */
export const POLICIES = {
  random: ({ world, rand }) => world.rooms[Math.floor(rand() * world.rooms.length)].id,
  globalGreedy: ({ world, belief }) => {
    const ig = regionInformationGain(world, belief);
    return Object.entries(ig).sort((a, b) => b[1] - a[1])[0][0];
  },
  questionGreedy: ({ world, belief, relevant }) => {
    const ig = regionInformationGain(world, belief);
    const pool = relevant?.length ? relevant : world.rooms.map((r) => r.id);
    return pool.slice().sort((a, b) => (ig[b] ?? 0) - (ig[a] ?? 0))[0];
  },
};

export function robotStart(world, which = 'slam') {
  const p = which === 'slam' && world.slam?.length ? world.slam[0] : world.rooms[0].centroid;
  let nav = world.nav();
  // FLaME-Sim: the robot starts with room around it, not with its body against a wall or a cabinet
  if (typeof world.clearance === 'function') {
    const cl = world.clearance();
    for (const r of [0.26, 0.19]) { const ok = nav.map((v, k) => (v && cl[k] >= r ? 1 : 0)); if (ok.some(Boolean)) { nav = ok; break; } }
  }
  const c = nearestFree(nav, world.grid, p[0], p[1]);
  const [x, y] = [world.grid.x(c % world.grid.nx), world.grid.y(Math.floor(c / world.grid.nx))];
  return { x, y, theta: 0, travelled: 0, measurements: 0 };
}
