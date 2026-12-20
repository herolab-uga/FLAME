// Web Worker hosting the engine so the pages never block on physics or GP algebra.
// Protocol: postMessage({ id, method, args }) -> postMessage({ id, result | error }).
import { setAssetRoot, setBinaryMode } from './assets.js';
import { loadWorld } from './world.js';
import { Session } from './session.js';
import { applyIntervention, roomDeltas } from './interventions.js';
import { demonstrationSet } from './prompt.js';
import { Belief } from './belief.js';
import { toolboxOf, agentPrompt, agentGoTo } from './tools.js';

const worlds = new Map();
const sessions = new Map();

async function baseWorld(id) {
  if (!worlds.has(id)) worlds.set(id, loadWorld(id));
  return worlds.get(id);
}

/** Apply a UI state { aps, doors:{id:open}, barriers, n, wallDbPerM, doorDbPerM } to a clone. */
function withState(world, state) {
  if (!state) return world;
  const w = world.clone();
  if (w.kind === 'lab') {
    if (state.aps) w.aps = state.aps.map((a) => ({ pTx: w.phys.pTx, on: true, ...a }));
    if (state.doors) for (const d of w.doors) if (d.id in state.doors) d.open = !!state.doors[d.id];
    if (state.barriers) w.barriers = state.barriers.map((b) => ({ ...b }));
    if (state.n) w.phys.n = state.n;
    if (state.wallDbPerM) w.phys.wallDbPerM = state.wallDbPerM;
    if (state.doorDbPerM) w.phys.doorDbPerM = state.doorDbPerM;
  } else if (w.kind === 'sim') {
    if (state.aps) {
      const base = w.scene.sources[0];
      w.scene.sources = state.aps.map((a, i) => ({ ...(w.scene.sources[i] ?? base), source_id: a.id, position: [a.x, a.y], power_dbm: a.pTx ?? base.power_dbm, on: a.on !== false, path_loss_exponent: state.n ?? (w.scene.sources[i] ?? base).path_loss_exponent }));
    }
    if (state.doors) for (const d of w.scene.doors) if (d.door_id in state.doors) d.is_open = !!state.doors[d.door_id];
    if (state.barriers) w.scene.barriers = state.barriers.map((b) => ({ id: b.id, segment: [b.a, b.b], material: b.material ?? 'drywall' }));
    if (state.materials) for (const wl of w.scene.walls) if (state.materials[wl.wall_id]) wl.material = state.materials[wl.wall_id];
    w._cache = new Map();
  }
  return w;
}

function fieldStats(world, F) {
  let n = 0, s = 0, mn = Infinity, mx = -Infinity;
  for (let k = 0; k < F.length; k++) if (world.valid[k] && Number.isFinite(F[k])) { n++; s += F[k]; if (F[k] < mn) mn = F[k]; if (F[k] > mx) mx = F[k]; }
  return { mean: s / n, min: mn, max: mx };
}

function supportsForWire(supports) {
  return supports.map((s, i) => {
    const o = { index: i, kind: s.kind, rect: s.rect, label: s.label, parent: s.parent, region: s.region ?? null, statistics: s.statistics };
    if (s.kind === 'boundary' || s.kind === 'epistemic' || s.kind === 'room') {
      const cells = [];
      for (let k = 0; k < s.mask.length; k++) if (s.mask[k]) cells.push(k);
      o.cells = Uint32Array.from(cells);
    }
    return o;
  });
}

function snapshot(S, { fmt = 'full', cap = 160, withMemory = true } = {}) {
  const r = S.belief.raster();
  const out = {
    grid: { x0: r.grid.x0, y0: r.grid.y0, res: r.grid.res, nx: r.grid.nx, ny: r.grid.ny },
    mean: r.mean.slice(), variance: r.variance.slice(), valid: r.valid.slice(),
    readings: S.belief.readings.map((p) => [p.x, p.y, p.v]),
    robot: { ...S.robot }, steps: S.steps, precollected: S.precollected, nReadings: S.belief.readings.length,
    qSteps: S.questionSteps ?? S.steps, qTravelled: S.questionTravelled ?? S.robot.travelled,
    roomStats: S.belief.roomStats(), hp: { ...S.belief.gp.hp }, nSupport: S.belief.gp.n, objectIds: S.world.objects.map((o) => o.id),
    perception: S.perception?.state() ?? null,   // FLaME-Sim: the scene graph the robot has built so far
  };
  if (withMemory) {
    const m = S.memory({ fmt, cap });
    out.memory = { supports: supportsForWire(m.supports), lines: m.lines, counts: m.counts };
  }
  return out;
}

const api = {
  init({ assetRoot, binary }) { setAssetRoot(assetRoot); setBinaryMode(binary); return true; },

  async field({ worldId, state, samples = 'fine', coarse = 1, refine = 1 }) {
    const w = withState(await baseWorld(worldId), state);
    if (refine > 1 && typeof w.truthFine === 'function') {
      // display resolution: the simulator's propagation model evaluated on a finer grid
      const { field, grid, valid } = w.truthFine(refine);
      return { field: field.slice(), valid: valid.slice(), grid: { x0: grid.x0, y0: grid.y0, res: grid.res, nx: grid.nx, ny: grid.ny }, stats: fieldStats(w, w.truth()) };
    }
    const grid = coarse > 1 ? w.grid.coarsen(coarse) : w.grid;
    const F = w.truth({ samples: w.kind === 'lab' ? samples : undefined, grid, mask: coarse > 1 ? null : undefined });
    return { field: F.slice(), grid: { x0: grid.x0, y0: grid.y0, res: grid.res, nx: grid.nx, ny: grid.ny }, stats: fieldStats(w, coarse > 1 ? w.truth() : F) };
  },

  async counterfactual({ worldId, state, intervention, threshold = -55 }) {
    const w = withState(await baseWorld(worldId), state);
    const { world: cf, label } = applyIntervention(w, intervention);
    const F0 = w.truth(), F1 = cf.truth();
    const D = new Float32Array(F0.length);
    for (let k = 0; k < D.length; k++) D[k] = F1[k] - F0[k];
    return { label, factual: F0.slice(), counterfactual: F1.slice(), delta: D, rooms: roomDeltas(w, F0, F1, threshold) };
  },

  async breakdown({ worldId, state, x, y }) {
    const w = withState(await baseWorld(worldId), state);
    return w.breakdown(x, y);
  },

  async sessionCreate({ sid, worldId, seed = 7, precollect = true, state = null, startAt = 'slam', graph = 'full' }) {
    const w = withState(await baseWorld(worldId), state);
    sessions.set(sid, new Session(w, { seed, precollect, startAt, graph }));
    return snapshot(sessions.get(sid));
  },

  sessionSnapshot({ sid, fmt, cap, withMemory }) { return snapshot(sessions.get(sid), { fmt, cap, withMemory }); },

  sessionAddReadings({ sid, points }) {
    const S = sessions.get(sid);
    const vals = points.map(([x, y]) => S.world.reading(x, y, S.rand));
    S.belief.add(points, vals);
    return snapshot(S);
  },

  /** A new question on the session: its step limit and travel distance start again. */
  sessionBegin({ sid }) { const S = sessions.get(sid); if (!S) throw new Error('session ended'); S.beginQuestion(); return snapshot(S, { withMemory: false }); },

  sessionNavigate({ sid, region, fmt, cap }) {
    const S = sessions.get(sid);
    const res = S.navigate(region);
    return { result: res, snapshot: snapshot(S, { fmt, cap }) };
  },

  sessionPrompt({ sid, question, cf = null, fmt = 'full', cap = 160, cfCap = 60, demos = 5, demoSet = 'paper', budget = null }) {
    const S = sessions.get(sid);
    const p = S.prompt(question, { cf, fmt, cap, cfCap, budget, ...demonstrationSet(demoSet, demos) });
    return { system: p.system, user: p.user, text: p.text, fit: p.fit, factual: p.memory.lines, counterfactual: p.cfMemory ? p.cfMemory.lines : [], cfSupports: p.cfMemory ? supportsForWire(p.cfMemory.supports) : [] };
  },

  sessionQuestions({ sid }) {
    const S = sessions.get(sid);
    return S.questions().map((q) => ({ id: q.id, category: q.category, text: q.text, relevant: q.relevant, cf: q.cf ?? null, kind: q.kind, autoGrade: q.autoGrade !== false }));
  },

  sessionTruth({ sid, qid }) { const S = sessions.get(sid); return S.truthOf(qid); },
  sessionGrounded({ sid, qid }) { return sessions.get(sid).groundedAnswer(qid); },
  sessionGrade({ sid, qid, text }) { return sessions.get(sid).grade(qid, text); },
  sessionStandin({ sid, qid }) { return sessions.get(sid).standinReply(qid); },
  sessionIG({ sid }) { return sessions.get(sid).informationGain(); },
  sessionCF({ sid, intervention }) {
    const S = sessions.get(sid);
    const r = S.cfRaster(intervention);
    return { grid: { x0: r.grid.x0, y0: r.grid.y0, res: r.grid.res, nx: r.grid.nx, ny: r.grid.ny }, mean: r.mean.slice(), variance: r.variance.slice() };
  },
  sessionDispose({ sid }) { sessions.delete(sid); return true; },

  // FLaME web agent (tool-augmented actions; src/engine/tools.js)
  sessionAgentPrompt({ sid, question, mustAnswer = false, demos = null }) {
    const S = sessions.get(sid), tb = toolboxOf(S);
    const p = agentPrompt(S, tb, question, { mustAnswer, demos });
    return { system: p.system, user: p.user, text: p.text, factual: p.factual, toolResults: tb.lines(), toolCalls: tb.count };
  },
  sessionTool({ sid, name, args }) { return toolboxOf(sessions.get(sid)).call(name, args ?? {}); },
  sessionToolReset({ sid }) { toolboxOf(sessions.get(sid)).reset(); return true; },
  sessionAgentNavigate({ sid, region, fmt = 'compact', cap = 24 }) {
    const S = sessions.get(sid), tb = toolboxOf(S);
    const res = S.navigate(region);
    tb.refresh();
    return { result: res, snapshot: snapshot(S, { fmt, cap }), toolResults: tb.lines() };
  },
  sessionAgentGoTo({ sid, target, fmt = 'compact', cap = 24 }) {
    const S = sessions.get(sid), tb = toolboxOf(S);
    const res = agentGoTo(S, tb, target);
    tb.refresh();
    return { result: res, snapshot: snapshot(S, { fmt, cap }), toolResults: tb.lines() };
  },

  /** Readings sampled along a path (e.g. the real SLAM trajectory) and the GP belief after k of them. */
  async beliefAlong({ worldId, path, spacing = 0.45, counts = [10, 30, 60, 120], seed = 11 }) {
    const w = await baseWorld(worldId);
    const { sampleAlong } = await import('./planner.js');
    const { rng } = await import('./core.js');
    const rand = rng(seed);
    const nav = w.nav();
    const pts = sampleAlong(path, spacing).filter(([x, y]) => w.grid.inside(x, y) && w.valid[w.grid.idx(x, y)]);
    void nav;
    const vals = pts.map(([x, y]) => w.reading(x, y, rand));
    const snaps = [];
    for (const c of counts) {
      const b = new Belief(w, { factor: 2 });
      const n = Math.min(c, pts.length);
      b.add(pts.slice(0, n), vals.slice(0, n));
      const r = b.raster();
      snaps.push({ n, mean: r.mean.slice(), variance: r.variance.slice() });
    }
    const g = w.grid.coarsen(2);
    return { points: pts, values: vals, snapshots: snaps, grid: { x0: g.x0, y0: g.y0, res: g.res, nx: g.nx, ny: g.ny } };
  },

  /** GP belief of the recorded Qwen episode after its first `upto` readings. */
  async traceBelief({ upto }) {
    const w = await baseWorld('sim-home');
    const b = new Belief(w, { factor: 2 });
    const n = Math.max(0, Math.min(upto, w.take.length));
    if (n) b.add(w.take.slice(0, n).map((i) => w.path[i]), w.readings.slice(0, n));
    const r = b.raster();
    return { grid: { x0: r.grid.x0, y0: r.grid.y0, res: r.grid.res, nx: r.grid.nx, ny: r.grid.ny }, mean: r.mean.slice(), variance: r.variance.slice(), n };
  },
};

function transferables(obj, out = []) {
  if (!obj || typeof obj !== 'object') return out;
  if (ArrayBuffer.isView(obj)) { if (!out.includes(obj.buffer)) out.push(obj.buffer); return out; }
  for (const v of Array.isArray(obj) ? obj : Object.values(obj)) transferables(v, out);
  return out;
}

/** Run one engine call. Used by the worker below and by the in-thread fallback in client.js. */
export async function handle(method, args) {
  if (!api[method]) throw new Error(`unknown method ${method}`);
  return api[method](args || {});
}

// Only install the message handler inside a worker. When client.js imports this module on the
// main thread (fallback when workers are blocked), it must not take over window.onmessage.
if (typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope) {
  self.onmessage = async (e) => {
    const { id, method, args } = e.data;
    try {
      const result = await handle(method, args);
      self.postMessage({ id, result }, transferables(result));
    } catch (err) {
      self.postMessage({ id, error: String(err?.stack || err) });
    }
  };
}

