// Deterministic belief tools for the FLaME web agent (tool-augmented actions).
//
// The language model may call these tools instead of doing arithmetic itself
// ({"action":"tool","name":...,"args":{...}}). Every tool reads ONLY what an
// embodied agent has: its own readings and GP belief, the mapped geometry (rooms,
// walls, doors and their current state, barriers, objects with semantic labels)
// and textbook physics tables (reference loss at 1 m, material losses, closed-door
// loss, the rated transmit power of a typical access point). The simulator's
// source positions, transmit powers, path-loss exponent and wall attenuation are
// NOT read: they are estimated from the readings by fitting the same propagation
// model the engine renders with (profile likelihood over candidate positions, then
// robust Nelder–Mead refinement, then a GP on the residuals).
//
// Every result carries an `evidence` verdict ("sufficient" / "insufficient") and,
// when evidence is insufficient, the region whose sensing is expected to resolve it
// (`next_region`). These verdicts encode the sensing policy that the fine-tuned
// agent imitates; their thresholds are tuned for the paper's embodied score.
import { rint, bilinear, poolMask, farthestPointSampling } from './core.js';
import { simFieldAt, buildBlockers } from './propagation.js';
import { GaussianProcess, nelderMead } from './gp.js';
import { applyIntervention, describeIntervention } from './interventions.js';
import { regionInformationGain } from './sensing.js';
import { reachable, nearestFree } from './planner.js';
import { buildAgentPrompt, sceneGraphJSON, AGENT_PROMPT_CONFIG, TOOL_NAMES } from './prompt.js';

export { TOOL_NAMES };

// ------------------------------------------------------------- constants ----
export const TOOL_CAP = 4;
export const COVERAGE_THRESHOLDS = [-55, -67, -70, -75];

/** Generic priors (spec sheet / textbook), NOT the simulator's constants. */
export const AGENT_PRIORS = {
  lab: { p: 20, pStd: 4, n: 2.5, nStd: 0.7, w: 30, wStd: 15, pB: [5, 35], nB: [1.6, 4.5], wB: [0, 80] },
  sim: { p: -28, pStd: 10, n: 2.8, nStd: 0.8, pB: [-60, 0], nB: [1.6, 4.5] },
};

/**
 * Evidence rules. A tool reports evidence "sufficient" only when its answer (a) is
 * precise enough under the fitted model (GP residual + source-location and parameter
 * uncertainty) and (b) survives every hidden source the readings cannot rule out
 * (Estimate.hidden). Otherwise it names the region to sense next ("insufficient"),
 * until the sensing budget of that kind of answer is spent or nothing reachable is
 * left to sense ("limited": answer with the best estimate). Thresholds and budgets are
 * set per environment kind (lab / FLaME-Sim home) and tuned on TRAIN worlds for the
 * embodied score A/(1 + 0.5·l/10) by tools/sft/tune.mjs.
 */
const RULE_DEFAULTS = {
  room: { sigma: 1.0, hidden: 1.5, budget: 4 },               // room mean: σ (dB); worst hidden rise (dB)
  rankMean: { z: 1.5, hidden: 0.5, budget: 5 },               // leader over all rooms: z; worst lead under a hidden source (1 dB units)
  rankPair: { z: 1.5, hidden: 0.5, budget: 4 },               // the same for two named rooms
  rankCoverage: { z: 1.5, hidden: 0.5, budget: 5 },           // coverage leader (2 pp units; near-ties by the mean)
  coverage: { sigma: 0.02, hidden: 0.025, budget: 6 },        // floor fraction: σ; worst hidden rise
  coverageRoom: { sigma: 0.03, hidden: 0.03, budget: 4 },     // one room's fraction
  locate: { prob: 0.95, hidden: -1.0, budget: 5 },            // P(main room); strongest hidden source minus the main one (dB at 5 m)
  exponent: { rel: 0.04, prob: 0.95, hidden: 0.05, budget: 6 },   // σ(n)/n; P(main room); worst hidden change / n
  cfSource: { ratio: 0.5, prob: 0.95, hidden: 0.5, budget: 5 },   // source edits: σ(Δ)/tol; P(main room); worst hidden change / tol
  cfStructure: { ratio: 0.5, prob: 0, hidden: 0.5, budget: 4 },  // door / barrier / material edits
};
// Values written by `node tools/sft/tune.mjs report --evidence ... --apply` (null: RULE_DEFAULTS).
// <tuned>
const TUNED = { lab: null, sim: null };
// </tuned>
export const EVIDENCE = {
  minReadings: 6,           // below this many readings no model is fitted
  wellCovered: 0.85,        // a region this densely sensed is not sensed again
  hiddenMinDist: 1.5,       // a region can hide a source only where no reading is this close (m)
  hiddenRiseDb: 2.0,        // a hidden source may raise no reading by more than this above max(reading, model)
  hiddenCapDb: 3.0,         // ... and is at most this much stronger (power at 1 m) than the strongest estimated source
  lab: { ...structuredClone(RULE_DEFAULTS), ...(TUNED.lab ?? {}) },
  sim: { ...structuredClone(RULE_DEFAULTS), ...(TUNED.sim ?? {}) },
};

/** Evidence verdict from a call's statistics (shared by the tools and the tuner). */
const rankRule = (s, t) => s.z >= t.z && s.hiddenMargin >= t.hidden;
const covRule = (s, t) => s.sigma <= t.sigma && s.hidden <= t.hidden;
const cfRule = (s, t) => s.ratio <= t.ratio && (s.prob >= t.prob || !s.sourceEdit || s.tiny) && s.hidden <= t.hidden;
export const RULES = {
  room: (s, t) => s.sigma <= t.sigma && s.hidden <= t.hidden,
  rankMean: rankRule, rankPair: rankRule, rankCoverage: rankRule,
  coverage: covRule, coverageRoom: covRule,
  locate: (s, t) => s.prob >= t.prob && s.hidden <= t.hidden,
  exponent: (s, t) => s.rel <= t.rel && s.prob >= t.prob && s.hidden <= t.hidden,
  cfSource: cfRule, cfStructure: cfRule,
};

const SOFT = 3.0;                                   // soft-L1 scale (dB), as source_mle in make_videos.py
const softL1 = (r) => 2 * SOFT * SOFT * (Math.sqrt(1 + (r / SOFT) ** 2) - 1);
const r1 = (v) => Math.round(v * 10) / 10;
const r2 = (v) => Math.round(v * 100) / 100;
const strength = (s) => s.p - 10 * s.n * Math.log10(5);   // free-space signal at 5 m: "the main access point"

// --------------------------------------------------------------- helpers ----
/** Voxel-averaged readings (0.3 m) used for model fitting; ≤ maxN by farthest-point subsampling. */
export function thinReadings(readings, cell = 0.3, maxN = 140) {
  const m = new Map();
  for (const r of readings) {
    const key = `${Math.floor(r.x / cell)},${Math.floor(r.y / cell)}`;
    const a = m.get(key);
    if (a) { a.x += r.x; a.y += r.y; a.v += r.v; a.c++; } else m.set(key, { x: r.x, y: r.y, v: r.v, c: 1 });
  }
  let pts = [...m.values()].map((a) => ({ x: a.x / a.c, y: a.y / a.c, v: a.v / a.c, c: a.c }));
  if (pts.length > maxN) pts = farthestPointSampling(pts.map((p) => [p.x, p.y]), maxN, 0).map((i) => pts[i]);
  return pts;
}

function solveSym(A, b) {            // small dense solve (Gaussian elimination with partial pivoting)
  const n = b.length, M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    if (Math.abs(M[c][c]) < 1e-12) return null;
    for (let r = c + 1; r < n; r++) { const f = M[r][c] / M[c][c]; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) { let s = M[r][n]; for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k]; x[r] = s / M[r][r]; }
  return x;
}

const clampTo = (v, [lo, hi]) => Math.min(hi, Math.max(lo, v));

/**
 * Robust ridge regression t ≈ A·β with Gaussian priors (IRLS with soft-L1 weights).
 * rows: A as array of arrays; t: targets; w: weights; prior: {mu:[], sd:[]}; bounds: [[lo,hi],...]
 */
function robustRidge(rows, t, w, prior, bounds, sigma0 = 2) {
  const d = prior.mu.length;
  let beta = prior.mu.slice(), u = w.slice();
  for (let it = 0; it < 3; it++) {
    const A = Array.from({ length: d }, () => new Array(d).fill(0)), b = new Array(d).fill(0);
    for (let i = 0; i < rows.length; i++) {
      const a = rows[i], wi = u[i];
      for (let p = 0; p < d; p++) { b[p] += wi * a[p] * t[i]; for (let q = 0; q < d; q++) A[p][q] += wi * a[p] * a[q]; }
    }
    for (let p = 0; p < d; p++) { const lam = (sigma0 / prior.sd[p]) ** 2; A[p][p] += lam; b[p] += lam * prior.mu[p]; }
    const x = solveSym(A, b);
    if (!x) break;
    beta = x.map((v, p) => clampTo(v, bounds[p]));
    for (let i = 0; i < rows.length; i++) {
      let f = 0; for (let p = 0; p < d; p++) f += rows[i][p] * beta[p];
      const r = t[i] - f;
      u[i] = w[i] / Math.sqrt(1 + (r / SOFT) ** 2);
    }
  }
  let cost = 0;
  for (let i = 0; i < rows.length; i++) {
    let f = 0; for (let p = 0; p < d; p++) f += rows[i][p] * beta[p];
    cost += w[i] * softL1(t[i] - f);
  }
  for (let p = 0; p < d; p++) cost += (sigma0 * (beta[p] - prior.mu[p]) / prior.sd[p]) ** 2;
  return { beta, cost };
}

// ========================================================== source model ====
/**
 * The agent's propagation model of a world: geometry + semantic labels + priors.
 * Fits sources (position, power at 1 m, exponent) and, for the lab, the wall
 * attenuation, from readings only.
 */
export class SourceModel {
  constructor(world) {
    this.world = world;
    this.kind = world.kind;
    const g = world.grid;
    this.grid = g;
    const stride = Math.max(1, Math.round(0.4 / g.res));
    this.cands = [];
    for (let i = 0; i < g.ny; i += stride) for (let j = 0; j < g.nx; j += stride) {
      const k = i * g.nx + j;
      if (world.valid[k]) this.cands.push({ x: g.x(j), y: g.y(i), room: world.roomAt(g.x(j), g.y(i))?.id ?? null });
    }
    if (this.kind === 'lab') {
      const c = world.clone();
      c.phys.wallDbPerM = 0;
      this.fixedDb = c.dbGrid();                    // furniture (labels), closed doors, barriers — walls excluded
      this.h = world.phys.apHeight; this.pl0 = world.phys.pl0;
      this.dbCache = new Map();
    } else {
      this.blockers = buildBlockers(world.scene);  // walls/doors/objects with their material labels
    }
    this.coarse = g.coarsen(4);
    this.coarseValid = poolMask(world.valid, g, this.coarse, 'majority');
    this.coarseRooms = world.rooms.map((r) => ({ id: r.id, mask: poolMask(r.mask, g, this.coarse, 'majority') }));
  }

  labDb(w) {
    const key = Math.round(w * 20);
    let db = this.dbCache.get(key);
    if (!db) {
      const wall = this.world.wall, f = this.fixedDb;
      db = new Float32Array(f.length);
      for (let k = 0; k < f.length; k++) db[k] = wall[k] ? Math.max(w, f[k]) : f[k];
      if (this.dbCache.size > 12) this.dbCache.delete(this.dbCache.keys().next().value);
      this.dbCache.set(key, db);
    }
    return db;
  }

  /**
   * Model prediction (dBm) at points for θ = {sources:[{x,y,p,n}], n?, w?}.
   * Lab: the wifi_floor model (direct ray + four image sources + diffuse floor) with
   * the ray integrated every `step` metres (res = cell size; the renderer uses res/2).
   */
  predict(theta, pts, { step = null, only = null } = {}) {
    const srcs = only ? [only] : theta.sources;
    if (this.kind === 'sim') {
      const scene = { sources: srcs.map((s) => ({ position: [s.x, s.y], power_dbm: s.p, path_loss_exponent: s.n, on: true })) };
      return Float64Array.from(simFieldAt(pts, scene, this.blockers));
    }
    const db = this.labDb(theta.w);
    const { pl0, apHeight: h, reflFloorDb, reflLossDb, bounds } = this.world.phys;
    const [bx0, bx1, by0, by1] = bounds, n = theta.n, h2 = h * h, st = step ?? this.grid.res / 2;
    const out = new Float64Array(pts.length);
    for (let q = 0; q < pts.length; q++) {
      const [x, y] = pts[q];
      let tot = 0;
      for (const s of srcs) {
        const imgs = [[s.x, s.y, 0], [2 * bx0 - s.x, s.y, reflLossDb], [2 * bx1 - s.x, s.y, reflLossDb], [s.x, 2 * by0 - s.y, reflLossDb], [s.x, 2 * by1 - s.y, reflLossDb]];
        for (const [sx, sy, extra] of imgs) {
          const dist = Math.hypot(x - sx, y - sy);
          const att = this.march(db, sx, sy, x, y, dist, st);
          tot += 10 ** ((s.p - (pl0 + 10 * n * Math.log10(Math.max(Math.sqrt(dist * dist + h2), 1))) - att - extra) / 10);
        }
        const d3 = Math.sqrt((x - s.x) ** 2 + (y - s.y) ** 2 + h2);
        tot += 10 ** ((s.p - (pl0 + 10 * n * Math.log10(Math.max(d3, 1))) - reflFloorDb) / 10);
      }
      out[q] = 10 * Math.log10(tot);
    }
    return out;
  }

  /** dB accumulated on a raster `db` along a segment, sampled every ≈ st metres (as rayPoint). */
  march(db, sx, sy, gx, gy, dist, st) {
    const { x0, y0, res, nx, ny } = this.grid;
    const T = Math.max(8, Math.ceil(dist / st) + 1), inv = 1 / (T - 1);
    let fx = (sx - x0) / res, fy = (sy - y0) / res;
    const ix = ((gx - sx) / res) * inv, iy = ((gy - sy) / res) * inv;
    let acc = 0;
    for (let t = 0; t < T; t++) {
      let jj = Math.round(fx), ii = Math.round(fy);
      if (jj < 0) jj = 0; else if (jj >= nx) jj = nx - 1;
      if (ii < 0) ii = 0; else if (ii >= ny) ii = ny - 1;
      acc += db[ii * nx + jj];
      fx += ix; fy += iy;
    }
    return acc * dist * inv;
  }

  /**
   * Lab, one source at (cx, cy): per reading the six model terms (direct, four images,
   * diffuse floor) as {g, m, o, e}, so p, n, w can be profiled without new rays.
   */
  labTerms(cx, cy, pts) {
    const { reflFloorDb, reflLossDb, bounds } = this.world.phys, [bx0, bx1, by0, by1] = bounds, h2 = this.h * this.h;
    const wallDb = this.wallUnit ?? (this.wallUnit = Float32Array.from(this.world.wall, (v) => (v ? 1 : 0)));
    const imgs = [[cx, cy, 0], [2 * bx0 - cx, cy, reflLossDb], [2 * bx1 - cx, cy, reflLossDb], [cx, 2 * by0 - cy, reflLossDb], [cx, 2 * by1 - cy, reflLossDb]];
    return pts.map(([x, y]) => {
      const T = imgs.map(([sx, sy, e]) => {
        const dist = Math.hypot(x - sx, y - sy), st = e ? this.grid.res : this.grid.res / 2;
        return { g: 10 * Math.log10(Math.max(Math.sqrt(dist * dist + h2), 1)), m: this.march(wallDb, sx, sy, x, y, dist, st), o: this.march(this.fixedDb, sx, sy, x, y, dist, st), e };
      });
      T.push({ g: T[0].g, m: 0, o: 0, e: reflFloorDb });
      return T;
    });
  }

  /** Lab: best (p, n, w) for a source at a fixed position, by a (n, w) grid with closed-form robust p. */
  labProfileFull(R, terms) {
    const P = AGENT_PRIORS.lab;
    let best = null;
    const u = new Float64Array(R.pts.length);
    for (let n = 1.8; n <= 3.81; n += 0.2) for (let w = 0; w <= 60.1; w += 5) {
      for (let i = 0; i < u.length; i++) {
        let tot = 0;
        for (const t of terms[i]) tot += 10 ** ((-(this.pl0 + n * t.g + w * t.m + t.o + t.e)) / 10);
        u[i] = 10 * Math.log10(tot);
      }
      // robust weighted mean of v − u with the rated-power prior
      let p = P.p;
      for (let it = 0; it < 3; it++) {
        let sw = (2 / P.pStd) ** 2, sp = sw * P.p;
        for (let i = 0; i < u.length; i++) { const r = R.v[i] - u[i] - p; const wi = R.w[i] / Math.sqrt(1 + (r / SOFT) ** 2); sw += wi; sp += wi * (R.v[i] - u[i]); }
        p = clampTo(sp / sw, P.pB);
      }
      let c = (2 * (p - P.p) / P.pStd) ** 2 + (2 * (n - P.n) / P.nStd) ** 2 + (2 * (w - P.w) / P.wStd) ** 2;
      for (let i = 0; i < u.length; i++) c += R.w[i] * softL1(R.v[i] - u[i] - p);
      if (!best || c < best.cost) best = { cost: c, p, n, w };
    }
    return best;
  }

  /** A clone of the world in which every unknown is replaced by the estimate (for fields and edits). */
  agentWorld(theta) {
    const a = this.world.clone();
    if (this.kind === 'lab') {
      a.phys.n = theta.n; a.phys.wallDbPerM = theta.w; a.phys.pTx = AGENT_PRIORS.lab.p;
      a.aps = theta.sources.map((s, i) => ({ id: `est_${i + 1}`, x: s.x, y: s.y, pTx: s.p, on: true }));
    } else {
      a.scene.sources = theta.sources.map((s, i) => ({ source_id: `est_${i + 1}`, position: [s.x, s.y], power_dbm: s.p, path_loss_exponent: s.n, on: true }));
      a._cache = new Map();
    }
    return a;
  }

  /** Direct-path features from (cx, cy) to every point: lab {g, m: wall metres, o: fixed loss}, sim {g, m: structure loss}. */
  features(cx, cy, pts) {
    const N = pts.length, g = new Float64Array(N), m = new Float64Array(N), o = new Float64Array(N);
    if (this.kind === 'lab') {
      const G = this.grid, { x0, y0, res, nx, ny } = G, wall = this.world.wall, f = this.fixedDb, h2 = this.h * this.h;
      for (let i = 0; i < N; i++) {
        const [px, py] = pts[i], dx = px - cx, dy = py - cy, dist = Math.hypot(dx, dy);
        const T = Math.max(2, Math.ceil(dist / res) + 1);
        let wc = 0, oa = 0;
        for (let t = 0; t < T; t++) {
          const s = t / (T - 1);
          let jj = rint((cx + dx * s - x0) / res), ii = rint((cy + dy * s - y0) / res);
          if (jj < 0) jj = 0; else if (jj > nx - 1) jj = nx - 1;
          if (ii < 0) ii = 0; else if (ii > ny - 1) ii = ny - 1;
          const k = ii * nx + jj;
          if (wall[k]) wc++; else oa += f[k];
        }
        const seg = dist / (T - 1);
        g[i] = 10 * Math.log10(Math.max(Math.sqrt(dist * dist + h2), 1));
        m[i] = wc * seg; o[i] = oa * seg;
      }
    } else {
      const s = simFieldAt(pts, { sources: [{ position: [cx, cy], power_dbm: 0, path_loss_exponent: 0, on: true }] }, this.blockers);
      for (let i = 0; i < N; i++) { g[i] = 10 * Math.log10(Math.max(Math.hypot(pts[i][0] - cx, pts[i][1] - cy), 1)); m[i] = -s[i]; }
    }
    return { g, m, o };
  }

  /**
   * Profile ONE source over all candidate positions (direct-path features `feats`), the
   * other sources fixed at `others`. Power (lab: and exponent, wall loss unless `glob`)
   * are solved in closed form per candidate. Returns [{cost, p, n, w}] or null.
   */
  profile(R, feats, others = null, glob = null) {
    const P = AGENT_PRIORS[this.kind], N = R.pts.length;
    const Lother = others && others.sources.length ? Array.from(this.predict(others, R.pts), (v) => 10 ** (v / 10)) : null;
    const lin = R.v.map((v) => 10 ** (v / 10));
    const use = [];
    for (let i = 0; i < N; i++) if (!Lother || lin[i] - Lother[i] > 0.5 * lin[i]) use.push(i);
    if (use.length < 4) return null;
    const tgt = use.map((i) => (Lother ? 10 * Math.log10(lin[i] - Lother[i]) : R.v[i]));
    const wts = use.map((i) => R.w[i]);
    const out = new Array(feats.length);
    for (let c = 0; c < feats.length; c++) out[c] = this.profileOne(R, feats[c], use, tgt, wts, Lother, glob, P);
    return out;
  }

  profileOne(R, F, use, tgt, wts, Lother, glob, P) {
    let fit;
    if (this.kind === 'lab') {
      if (glob) {
        const t = use.map((i, q) => tgt[q] + this.pl0 + glob.n * F.g[i] + glob.w * F.m[i] + F.o[i]);
        const r = robustRidge(use.map(() => [1]), t, wts, { mu: [P.p], sd: [P.pStd] }, [P.pB]);
        fit = { p: r.beta[0], n: glob.n, w: glob.w };
      } else {
        const t = use.map((i, q) => tgt[q] + this.pl0 + F.o[i]);
        const r = robustRidge(use.map((i) => [1, -F.g[i], -F.m[i]]), t, wts, { mu: [P.p, P.n, P.w], sd: [P.pStd, P.nStd, P.wStd] }, [P.pB, P.nB, P.wB]);
        fit = { p: r.beta[0], n: r.beta[1], w: r.beta[2] };
      }
    } else {
      const t = use.map((i, q) => tgt[q] + F.m[i]);
      const r = robustRidge(use.map((i) => [1, -F.g[i]]), t, wts, { mu: [P.p, P.n], sd: [P.pStd, P.nStd] }, [P.pB, P.nB]);
      fit = { p: r.beta[0], n: r.beta[1] };
    }
    let cost = 0;
    for (let i = 0; i < R.pts.length; i++) {
      const own = this.kind === 'lab' ? fit.p - this.pl0 - fit.n * F.g[i] - fit.w * F.m[i] - F.o[i] : fit.p - fit.n * F.g[i] - F.m[i];
      const tot = (Lother ? Lother[i] : 0) + 10 ** (own / 10);
      cost += R.w[i] * softL1(R.v[i] - 10 * Math.log10(tot));
    }
    return { cost, ...fit };
  }

  /** θ ↔ vector for Nelder–Mead (unit steps: 1 m, 2 dB, 0.2 exponent, 5 dB/m). */
  pack(theta) {
    const z = [];
    for (const s of theta.sources) { z.push(s.x, s.y, s.p / 2); if (this.kind === 'sim') z.push(s.n / 0.2); }
    if (this.kind === 'lab') z.push(theta.n / 0.2, theta.w / 5);
    return z;
  }

  unpack(z, K) {
    const sources = [], per = this.kind === 'sim' ? 4 : 3;
    for (let k = 0; k < K; k++) {
      const b = k * per;
      sources.push({ x: z[b], y: z[b + 1], p: z[b + 2] * 2, n: this.kind === 'sim' ? z[b + 3] * 0.2 : z[K * per] * 0.2 });
    }
    return this.kind === 'lab' ? { sources, n: z[K * per] * 0.2, w: z[K * per + 1] * 5 } : { sources };
  }

  bounds(K) {
    const P = AGENT_PRIORS[this.kind], g = this.grid;
    const lo = [], hi = [];
    for (let k = 0; k < K; k++) {
      lo.push(g.x0, g.y0, P.pB[0] / 2); hi.push(g.x(g.nx - 1), g.y(g.ny - 1), P.pB[1] / 2);
      if (this.kind === 'sim') { lo.push(P.nB[0] / 0.2); hi.push(P.nB[1] / 0.2); }
    }
    if (this.kind === 'lab') { lo.push(P.nB[0] / 0.2, P.wB[0] / 5); hi.push(P.nB[1] / 0.2, P.wB[1] / 5); }
    return { lo, hi };
  }

  /** Robust cost of θ on the (thinned) readings + the generic priors. */
  cost(R, theta) {
    const P = AGENT_PRIORS[this.kind];
    const f = this.predict(theta, R.pts);
    let c = 0;
    for (let i = 0; i < f.length; i++) c += R.w[i] * softL1(R.v[i] - f[i]);
    for (const s of theta.sources) {
      c += (2 * (s.p - P.p) / P.pStd) ** 2;
      if (this.kind === 'sim') c += (2 * (s.n - P.n) / P.nStd) ** 2;
    }
    if (this.kind === 'lab') c += (2 * (theta.n - P.n) / P.nStd) ** 2 + (2 * (theta.w - P.w) / P.wStd) ** 2;
    return c;
  }

  /**
   * Robust Levenberg–Marquardt on the packed parameters (IRLS soft-L1 weights, forward
   * differences, generic priors as pseudo-residuals, box bounds by clipping).
   */
  polish(R, theta, maxIt = 10) {
    const K = theta.sources.length, { lo, hi } = this.bounds(K), P = AGENT_PRIORS[this.kind];
    const per = this.kind === 'sim' ? 4 : 3, N = R.pts.length;
    let z = this.pack(theta).map((v, i) => Math.min(hi[i], Math.max(lo[i], v)));
    const D = z.length;
    const fd = z.map((_, i) => { const j = i < K * per ? i % per : 10 + (i - K * per); return j < 2 ? 0.15 : j === 2 ? 0.25 : j === 3 ? 0.25 : j === 10 ? 0.25 : 0.4; });
    // prior residuals e(z) and their constant derivatives (in z units)
    const priorRes = (zz) => {
      const e = [], g = [];
      for (let k = 0; k < K; k++) {
        e.push(2 * (zz[k * per + 2] * 2 - P.p) / P.pStd); g.push([k * per + 2, 4 / P.pStd]);
        if (this.kind === 'sim') { e.push(2 * (zz[k * per + 3] * 0.2 - P.n) / P.nStd); g.push([k * per + 3, 0.4 / P.nStd]); }
      }
      if (this.kind === 'lab') {
        e.push(2 * (zz[K * per] * 0.2 - P.n) / P.nStd); g.push([K * per, 0.4 / P.nStd]);
        e.push(2 * (zz[K * per + 1] * 5 - P.w) / P.wStd); g.push([K * per + 1, 10 / P.wStd]);
      }
      return { e, g };
    };
    const robustCost = (f, zz) => {
      let c = 0;
      for (let i = 0; i < N; i++) c += R.w[i] * softL1(R.v[i] - f[i]);
      for (const v of priorRes(zz).e) c += v * v;
      return c;
    };
    let f = this.predict(this.unpack(z, K), R.pts), cost = robustCost(f, z), lam = 1e-2;
    for (let it = 0; it < maxIt; it++) {
      const J = [];
      for (let d = 0; d < D; d++) {
        const zz = z.slice(); zz[d] = Math.min(hi[d], zz[d] + fd[d]);
        const step = zz[d] - z[d] || -fd[d];
        if (step < 0) zz[d] = z[d] + step;
        const fdv = this.predict(this.unpack(zz, K), R.pts);
        J.push(Float64Array.from(fdv, (v, i) => (v - f[i]) / step));
      }
      const A = Array.from({ length: D }, () => new Array(D).fill(0)), b = new Array(D).fill(0);
      for (let i = 0; i < N; i++) {
        const r = R.v[i] - f[i], u = R.w[i] / Math.sqrt(1 + (r / SOFT) ** 2);
        for (let a = 0; a < D; a++) { b[a] += u * J[a][i] * r; for (let c = a; c < D; c++) A[a][c] += u * J[a][i] * J[c][i]; }
      }
      const pr = priorRes(z);
      pr.g.forEach(([d, gd], q) => { A[d][d] += gd * gd; b[d] -= gd * pr.e[q]; });
      for (let a = 0; a < D; a++) for (let c = 0; c < a; c++) A[a][c] = A[c][a];
      let improved = false;
      for (let tries = 0; tries < 5; tries++) {
        const M = A.map((row, a) => row.map((v, c) => (a === c ? v * (1 + lam) + 1e-9 : v)));
        const dz = solveSym(M, b);
        if (!dz) { lam *= 4; continue; }
        const zn = z.map((v, d) => Math.min(hi[d], Math.max(lo[d], v + dz[d])));
        const fn = this.predict(this.unpack(zn, K), R.pts), cn = robustCost(fn, zn);
        if (cn < cost) {
          const rel = (cost - cn) / cost;
          z = zn; f = fn; cost = cn; lam = Math.max(1e-4, lam / 3); improved = true;
          if (rel < 1e-4) it = maxIt;
          break;
        }
        lam *= 4;
      }
      if (!improved) break;
    }
    return { theta: this.unpack(z, K), cost };
  }

  /** Distinct best candidates (≥ minSep apart) from a profile. */
  static topDistinct(cands, prof, k, minSep = 1.5) {
    const order = prof.map((p, i) => i).filter((i) => prof[i]).sort((a, b) => prof[a].cost - prof[b].cost);
    const out = [];
    for (const i of order) {
      if (out.every((j) => Math.hypot(cands[i].x - cands[j].x, cands[i].y - cands[j].y) >= minSep)) out.push(i);
      if (out.length >= k) break;
    }
    return out;
  }

  srcFrom(c, q) { return { x: c.x, y: c.y, p: q.p, n: q.n }; }

  withSource(theta, k, src, q) {
    const sources = theta.sources.slice();
    sources[k] = src;
    if (this.kind === 'lab') return { sources, n: q && theta.sources.length === 1 ? q.n : theta.n, w: q && theta.sources.length === 1 ? q.w : theta.w };
    return { sources };
  }

  /** Re-place every source in turn by its profile optimum (others fixed). */
  sweep(R, feats, theta) {
    const K = theta.sources.length;
    for (let k = 0; k < K; k++) {
      const others = { ...theta, sources: theta.sources.filter((_, j) => j !== k) };
      const glob = this.kind === 'lab' && K > 1 ? { n: theta.n, w: theta.w } : null;
      const prof = this.profile(R, feats, K > 1 ? others : null, glob);
      if (!prof) continue;
      const [i] = SourceModel.topDistinct(this.cands, prof, 1);
      const cand = this.withSource(theta, k, this.srcFrom(this.cands[i], prof[i]), prof[i]);
      if (this.cost(R, cand) < this.cost(R, theta)) theta = cand;
    }
    return theta;
  }

  /**
   * Fit sources to readings. Returns θ̂, the main source's location posterior (tempered
   * profile likelihood over candidates), room probabilities and location hypotheses.
   */
  fit(readings, { warm = null, maxSources = 3, temper = 3 } = {}) {
    const thin = thinReadings(readings);
    const wmean = thin.reduce((a, p) => a + Math.min(p.c, 3), 0) / Math.max(1, thin.length);
    const R = { pts: thin.map((p) => [p.x, p.y]), v: thin.map((p) => p.v), w: thin.map((p) => Math.min(p.c, 3) / wmean) };
    const N = R.pts.length;
    if (readings.length < EVIDENCE.minReadings || N < 4) return { ok: false, reason: `only ${readings.length} readings`, readings: readings.length };
    const feats = this.cands.map((c) => this.features(c.x, c.y, R.pts));
    const prof1 = this.profile(R, feats);
    if (!prof1) return { ok: false, reason: 'too few readings', readings: readings.length };
    // one source: best distinct profile optima (+ the previous estimate), polished on the full model
    let starts;
    if (this.kind === 'lab') {
      // direct-path profile shortlists positions; the full model (images + floor) picks the starts
      const short = SourceModel.topDistinct(this.cands, prof1, 6, 1.0).map((i) => {
        const c = this.cands[i], q = this.labProfileFull(R, this.labTerms(c.x, c.y, R.pts));
        return { cost: q.cost, theta: { sources: [{ x: c.x, y: c.y, p: q.p, n: q.n }], n: q.n, w: q.w } };
      }).sort((a, b) => a.cost - b.cost);
      starts = short.slice(0, 2).map((s) => s.theta);
    } else {
      starts = SourceModel.topDistinct(this.cands, prof1, 2).map((i) => this.withSource({ sources: [null] }, 0, this.srcFrom(this.cands[i], prof1[i]), prof1[i]));
    }
    if (warm?.sources?.length) starts.push(this.kind === 'lab' ? { sources: [warm.sources[0]], n: warm.n, w: warm.w } : { sources: [warm.sources[0]] });
    let best = null;
    for (const s of starts) { const r = this.polish(R, s); if (!best || r.cost < best.cost) best = r; }
    let theta = best.theta, cost = best.cost, sigma = this.residualSigma(theta, R);
    // more sources: profile a new one, alternate, polish; accept only a large penalised gain
    for (let K = 2; K <= maxSources; K++) {
      const glob = this.kind === 'lab' ? { n: theta.n, w: theta.w } : null;
      const prof = this.profile(R, feats, theta, glob);
      if (!prof) break;
      const [i] = SourceModel.topDistinct(this.cands, prof, 1);
      if (i === undefined) break;
      const dk = this.kind === 'lab' ? 3 : 4;
      const need = Math.max(0.15 * cost, 2 * sigma * sigma * Math.log(N) * dk);
      if (cost - prof[i].cost < 0.5 * need) break;          // the best extra source cannot pay for itself
      let th = { ...theta, sources: [...theta.sources, this.srcFrom(this.cands[i], prof[i])] };
      th = this.sweep(R, feats, th);
      const r = this.polish(R, th, 8);
      const gain = cost - r.cost;
      if (gain > need) {
        theta = r.theta; cost = r.cost; sigma = this.residualSigma(theta, R);
      } else break;
    }
    theta.sources.sort((a, b) => strength(b) - strength(a));
    // location posterior of the main source, the others fixed
    const K = theta.sources.length;
    const others = K > 1 ? { ...theta, sources: theta.sources.slice(1) } : null;
    const prof = others ? (this.profile(R, feats, others, this.kind === 'lab' ? { n: theta.n, w: theta.w } : null) ?? prof1) : prof1;
    let cmin = Infinity;
    for (const q of prof) if (q && q.cost < cmin) cmin = q.cost;
    const s2 = Math.max(sigma, 0.8) ** 2;
    const post = prof.map((q) => (q ? Math.exp(-(q.cost - cmin) / (2 * s2 * temper)) : 0));
    const Z = post.reduce((a, b) => a + b, 0);
    const roomProb = {};
    let spread = 0;
    const m = theta.sources[0];
    for (let i = 0; i < post.length; i++) {
      post[i] /= Z;
      if (!post[i]) continue;
      const c = this.cands[i], key = c.room ?? 'none';
      roomProb[key] = (roomProb[key] ?? 0) + post[i];
      spread += post[i] * ((c.x - m.x) ** 2 + (c.y - m.y) ** 2);
    }
    const mainRoom = this.world.roomAt(m.x, m.y)?.id ?? this.world.nearestRoom(m.x, m.y).id;
    // location hypotheses (distinct candidates by posterior mass) for uncertainty propagation
    const hyp = [];
    const order = post.map((p, i) => i).filter((i) => post[i] > 1e-4).sort((a, b) => post[b] - post[a]);
    for (const i of order) {
      const c = this.cands[i];
      if (hyp.every((h) => Math.hypot(this.cands[h].x - c.x, this.cands[h].y - c.y) >= 0.8)) hyp.push(i);
      if (hyp.length >= 6) break;
    }
    const PH = hyp.reduce((a, i) => a + post[i], 0);
    const hypotheses = hyp.map((i) => ({ theta: this.withSource(theta, 0, this.srcFrom(this.cands[i], prof[i]), K === 1 ? prof[i] : null), P: post[i] / PH }));
    const cov = this.paramCov(R, theta, sigma);
    return { ok: true, theta, cost, sigma, N, readings: readings.length, roomProb, mainRoom, spread: Math.sqrt(spread), hypotheses, cov };
  }

  /** Global parameters of the main source (lab: p, n, w; sim: p, n) and finite-difference steps. */
  paramSpec() {
    const P = AGENT_PRIORS[this.kind];
    return this.kind === 'lab'
      ? [{ k: 'p', d: 1.5, sd: P.pStd }, { k: 'n', d: 0.15, sd: P.nStd }, { k: 'w', d: 6, sd: P.wStd }]
      : [{ k: 'p', d: 1.5, sd: P.pStd }, { k: 'n', d: 0.15, sd: P.nStd }];
  }

  perturb(theta, k, d) {
    const th = { ...theta, sources: theta.sources.map((s) => ({ ...s })) };
    if (k === 'p') th.sources[0].p += d;
    else if (k === 'n') { if (this.kind === 'lab') { th.n += d; for (const s of th.sources) s.n = th.n; } else th.sources[0].n += d; }
    else if (k === 'w') th.w += d;
    return th;
  }

  /**
   * Laplace covariance of the global parameters: Σ = c·σ̂²·(JᵀWJ + prior)⁻¹ with the
   * Jacobian by forward differences and robust weights; c = 2 for correlated readings.
   */
  paramCov(R, theta, sigma, inflate = 2) {
    const spec = this.paramSpec(), f0 = this.predict(theta, R.pts);
    const J = spec.map((p) => { const f = this.predict(this.perturb(theta, p.k, p.d), R.pts); return Array.from(f, (v, i) => (v - f0[i]) / p.d); });
    const d = spec.length, A = Array.from({ length: d }, () => new Array(d).fill(0));
    for (let i = 0; i < f0.length; i++) {
      const r = R.v[i] - f0[i], u = R.w[i] / Math.sqrt(1 + (r / SOFT) ** 2);
      for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) A[a][b] += u * J[a][i] * J[b][i];
    }
    for (let a = 0; a < d; a++) A[a][a] += 4 / (spec[a].sd ** 2);
    const inv = [];
    for (let a = 0; a < d; a++) { const e = new Array(d).fill(0); e[a] = 1; inv.push(solveSym(A, e) ?? e.map(() => 0)); }
    const s2 = inflate * Math.max(sigma, 0.8) ** 2;
    return { spec, Sigma: inv.map((row) => row.map((v) => v * s2)) };
  }

  residualSigma(theta, R) {
    const f = this.predict(theta, R.pts);
    const r = R.v.map((v, i) => Math.abs(v - f[i])).sort((a, b) => a - b);
    return Math.max(0.8, 1.4826 * r[Math.floor(r.length / 2)]);
  }
}

// ======================================================== field estimate ====
// F̂ = agent model (fitted θ) + GP on the residuals, on the fine world grid. When no
// model can be fitted yet, F̂ is the plain GP belief. Uncertainty of a derived
// quantity = GP residual std (data term) + the spread of that quantity over the
// source-location hypotheses (model term, discounted where readings are close).
const SQ2PI = 1 / Math.sqrt(2 * Math.PI);

function maskMean(mask, F) {
  let n = 0, s = 0;
  for (let k = 0; k < mask.length; k++) if (mask[k] && Number.isFinite(F[k])) { n++; s += F[k]; }
  return n ? s / n : NaN;
}
function maskFrac(mask, F, thr) {
  let n = 0, c = 0;
  for (let k = 0; k < mask.length; k++) if (mask[k] && Number.isFinite(F[k])) { n++; if (F[k] >= thr) c++; }
  return n ? c / n : 0;
}
const wstd = (vals, P) => {
  if (vals.length < 2) return 0;
  let m = 0; for (let i = 0; i < vals.length; i++) m += P[i] * vals[i];
  let v = 0; for (let i = 0; i < vals.length; i++) v += P[i] * (vals[i] - m) ** 2;
  return Math.sqrt(v);
};

export class Estimate {
  constructor(model, belief, fit, ev = EVIDENCE) {
    this.model = model; this.world = model.world; this.belief = belief; this.fit = fit; this.ev = ev;
    const w = this.world, g = w.grid, cg = model.coarse, rd = belief.readings;
    this.F = new Float32Array(g.n).fill(NaN);
    this.S = new Float32Array(g.n).fill(NaN);
    this.modelOk = !!(fit.ok && fit.sigma <= 4.0);
    if (this.modelOk) {
      this.aw = model.agentWorld(fit.theta);
      this.Fm = w.kind === 'lab' ? this.aw.truth({ samples: 'fine' }) : this.aw.truth();
      const pts = rd.map((r) => [r.x, r.y]);
      const pred = model.predict(fit.theta, pts);
      const gp = new GaussianProcess({ optimiseMaxPoints: 100 });
      gp.add(pts, rd.map((r, i) => r.v - pred[i]));
      const res = gp.grid(cg, null);
      for (let i = 0; i < g.ny; i++) for (let j = 0; j < g.nx; j++) {
        const k = i * g.nx + j;
        if (!w.valid[k] || !Number.isFinite(this.Fm[k])) continue;
        const x = g.x(j), y = g.y(i);
        this.F[k] = this.Fm[k] + bilinear(res.mean, cg, x, y);
        this.S[k] = Math.sqrt(Math.max(0, bilinear(res.variance, cg, x, y)));
      }
      this.hyps = fit.hypotheses.map((h) => ({ P: h.P, theta: h.theta, F: this.coarseField(model.agentWorld(h.theta)) }));
      this.F0c = this.coarseField(this.aw);
      this.pert = fit.cov.spec.map((p) => ({ ...p, theta: model.perturb(fit.theta, p.k, p.d) }));
      for (const p of this.pert) p.F = this.coarseField(model.agentWorld(p.theta));
    } else {
      const r = belief.raster();
      for (let i = 0; i < g.ny; i++) for (let j = 0; j < g.nx; j++) {
        const k = i * g.nx + j;
        if (!w.valid[k]) continue;
        const x = g.x(j), y = g.y(i);
        this.F[k] = bilinear(r.mean, r.grid, x, y);
        this.S[k] = Math.sqrt(Math.max(0, bilinear(r.variance, r.grid, x, y)));
      }
      this.hyps = []; this.pert = [];
    }
    // distance (m) from every coarse cell to the nearest sensed cell; fine cells within 1 m are "near"
    const seen = new Uint8Array(cg.n), occ = [];
    for (const p of rd) { const q = cg.idx(p.x, p.y); if (!seen[q]) { seen[q] = 1; occ.push(q); } }
    const ox = occ.map((q) => cg.x(q % cg.nx)), oy = occ.map((q) => cg.y(Math.floor(q / cg.nx)));
    const dc = new Float32Array(cg.n).fill(1e9);
    if (occ.length) {
      for (let k = 0; k < cg.n; k++) {
        const x = cg.x(k % cg.nx), y = cg.y(Math.floor(k / cg.nx));
        let m = Infinity;
        for (let i = 0; i < occ.length; i++) { const d = (ox[i] - x) ** 2 + (oy[i] - y) ** 2; if (d < m) m = d; }
        dc[k] = Math.sqrt(m);
      }
    }
    this.dc = dc;
    this.near = new Uint8Array(g.n);
    for (let i = 0; i < g.ny; i++) for (let j = 0; j < g.nx; j++) {
      const k = i * g.nx + j;
      if (w.valid[k] && dc[cg.idx(g.x(j), g.y(i))] <= 1.0) this.near[k] = 1;
    }
    this._rooms = new Map();
  }

  coarseField(aw) {
    const M = this.model;
    return aw.kind === 'lab' ? aw.truth({ samples: 48, grid: M.coarse, mask: M.coarseValid }) : aw.truth({ grid: M.coarse, mask: M.coarseValid });
  }

  /** Std of a quantity Q(F_coarse) from the parameter covariance (linearised by the perturbed fields). */
  paramStd(Q, base = null) {
    if (!this.pert?.length) return 0;
    const q0 = base ?? Q(this.F0c, null);
    const g = this.pert.map((p) => (Q(p.F, p) - q0) / p.d);
    const S = this.fit.cov.Sigma;
    let v = 0;
    for (let a = 0; a < g.length; a++) for (let b = 0; b < g.length; b++) v += g[a] * S[a][b] * g[b];
    return Number.isFinite(v) ? Math.sqrt(Math.max(0, v)) : 0;
  }

  /** Per-room summary on F̂ with the uncertainty of its mean. */
  room(id) {
    if (this._rooms.has(id)) return this._rooms.get(id);
    const w = this.world, r = w.rooms.find((x) => x.id === id);
    let n = 0, s = 0, s2 = 0, near = 0;
    for (let k = 0; k < r.mask.length; k++) if (r.mask[k] && Number.isFinite(this.F[k])) { n++; s += this.F[k]; s2 += this.S[k] ** 2; near += this.near[k]; }
    const cover = n ? near / n : 0;
    const cr = this.model.coarseRooms.find((x) => x.id === id).mask;
    const hv = this.hyps.map((h) => maskMean(cr, h.F)).filter(Number.isFinite);
    const hs = hv.length === this.hyps.length ? wstd(hv, this.hyps.map((h) => h.P)) : 0;
    const ps = this.paramStd((F) => maskMean(cr, F));
    const hypStd = Math.hypot(hs, ps);
    const dataSd = n ? Math.sqrt(s2 / n) : 10;
    const sigma = Math.sqrt(dataSd * dataSd + (1 - cover) * hypStd * hypStd);
    this._bstats ??= this.belief.roomStats();
    const st = this._bstats.find((x) => x.id === id);
    const out = { id, name: r.name ?? null, mean: n ? s / n : NaN, sigma, dataSd, hypStd, cover, readings: st?.readings ?? 0,
      beliefSigma: st?.sigma ?? NaN, area: n * w.grid.res * w.grid.res, mask: r.mask, coarse: cr };
    this._rooms.set(id, out);
    return out;
  }

  /** Fraction of a mask above thr on F̂ and its uncertainty. */
  fraction(mask, coarseMask, thr) {
    let n = 0, c = 0, dens = 0, near = 0;
    for (let k = 0; k < mask.length; k++) {
      if (!mask[k] || !Number.isFinite(this.F[k])) continue;
      n++; if (this.F[k] >= thr) c++;
      const sd = Math.max(this.S[k], 0.3);
      dens += SQ2PI * Math.exp(-0.5 * ((this.F[k] - thr) / sd) ** 2);
      near += this.near[k];
    }
    if (!n) return { value: 0, sigma: 1 };
    const hv = this.hyps.map((h) => maskFrac(coarseMask, h.F, thr));
    const hypStd = Math.hypot(this.hyps.length ? wstd(hv, this.hyps.map((h) => h.P)) : 0, this.paramStd((F) => maskFrac(coarseMask, F, thr)));
    const dataSd = dens / n;
    return { value: c / n, sigma: Math.sqrt(dataSd * dataSd + (1 - near / n) * hypStd * hypStd), cover: near / n };
  }

  /** Model-predicted change of every room under an intervention (agent model, factual vs edited). */
  counterfactual(e) {
    if (!this.modelOk) return null;
    const w = this.world;
    const cfw = applyIntervention(this.aw, e).world;
    const F1 = w.kind === 'lab' ? cfw.truth({ samples: 'fine' }) : cfw.truth();
    const hd = this.hyps.map((h) => {
      const aw = this.model.agentWorld(h.theta);
      const F0 = this.coarseField(aw), F1h = this.coarseField(applyIntervention(aw, e).world);
      return this.model.coarseRooms.map((cr) => {
        let n = 0, d = 0;
        for (let k = 0; k < cr.mask.length; k++) if (cr.mask[k] && Number.isFinite(F0[k]) && Number.isFinite(F1h[k])) { n++; d += F1h[k] - F0[k]; }
        return n ? d / n : 0;
      });
    });
    const coarseDelta = (F0, F1c) => this.model.coarseRooms.map((cr) => {
      let n = 0, d = 0;
      for (let k = 0; k < cr.mask.length; k++) if (cr.mask[k] && Number.isFinite(F0[k]) && Number.isFinite(F1c[k])) { n++; d += F1c[k] - F0[k]; }
      return n ? d / n : 0;
    });
    const base = coarseDelta(this.F0c, this.coarseField(applyIntervention(this.aw, e).world));
    const pd = this.pert.map((p) => { const aw = this.model.agentWorld(p.theta); return coarseDelta(p.F, this.coarseField(applyIntervention(aw, e).world)); });
    const S = this.fit.cov.Sigma;
    const hid = this.hidden().map((h) => {
      const aw = this.model.agentWorld(h.theta);
      return { room: h.room, d: coarseDelta(h.Fc, this.coarseField(applyIntervention(aw, e).world)).map((v, ri) => v - base[ri]) };
    });
    return w.rooms.map((r, ri) => {
      let n = 0, d = 0;
      for (let k = 0; k < r.mask.length; k++) if (r.mask[k] && Number.isFinite(this.Fm[k]) && Number.isFinite(F1[k])) { n++; d += F1[k] - this.Fm[k]; }
      const delta = n ? d / n : 0, before = this.room(r.id).mean;
      const g = this.pert.map((p, q) => (pd[q][ri] - base[ri]) / p.d);
      let pv = 0;
      for (let a = 0; a < g.length; a++) for (let b = 0; b < g.length; b++) pv += g[a] * S[a][b] * g[b];
      const sd = Math.hypot(hd.length ? wstd(hd.map((v) => v[ri]), this.hyps.map((h) => h.P)) : 0, Math.sqrt(Math.max(0, pv)));
      return { id: r.id, name: r.name ?? null, before, after: before + delta, delta, sigma: sd, hidden: hid.map((h) => ({ room: h.room, d: h.d[ri] })) };
    });
  }

  /** Effective exponent: least squares of F̂ on 10·log10(d) from the main estimated source (d ≥ 1 m). */
  exponent() {
    if (!this.modelOk) return null;
    const src = this.fit.theta.sources[0];
    const reg = (F, g, valid) => {
      let n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
      for (let i = 0; i < g.ny; i++) for (let j = 0; j < g.nx; j++) {
        const k = i * g.nx + j;
        if (!valid[k] || !Number.isFinite(F[k])) continue;
        const d = Math.hypot(g.x(j) - src.x, g.y(i) - src.y);
        if (d < 1) continue;
        const x = 10 * Math.log10(d), y = F[k];
        n++; sx += x; sy += y; sxx += x * x; sxy += x * y;
      }
      return -(n * sxy - sx * sy) / (n * sxx - sx * sx);
    };
    const value = reg(this.F, this.world.grid, this.world.valid);
    const cg = this.model.coarse, cv = this.model.coarseValid;
    const hv = this.hyps.map((h) => reg(h.F, cg, cv));
    const ps = this.paramStd((F) => reg(F, cg, cv));
    const r0 = reg(this.F0c, cg, cv);
    return { value, sigma: Math.hypot(this.hyps.length ? wstd(hv, this.hyps.map((h) => h.P)) : 0, ps),
      hidden: this.hidden().map((h) => ({ room: h.room, d: reg(h.Fc, cg, cv) - r0 })) };
  }

  /**
   * Hidden-source check (a robustness test, not a posterior). For every region with cells
   * farther than hiddenMinDist from any reading: the strongest extra source at its
   * least-observed cell that the readings cannot rule out — it may raise no fitted reading
   * by more than hiddenRiseDb above max(reading, model) — capped at the strongest
   * estimated source + hiddenCapDb. An answer is safe only if it survives each of them.
   */
  hidden() {
    if (this._hidden) return this._hidden;
    const out = (this._hidden = []);
    if (!this.modelOk) return out;
    const M = this.model, cg = M.coarse, th = this.fit.theta, ev = this.ev;
    const thin = thinReadings(this.belief.readings);
    const pts = thin.map((p) => [p.x, p.y]);
    const f = M.predict(th, pts);
    const lim = thin.map((p, i) => { const b = Math.max(f[i], p.v) + ev.hiddenRiseDb; return 10 * Math.log10(10 ** (b / 10) - 10 ** (f[i] / 10)); });
    const main = th.sources[0], nRef = M.kind === 'lab' ? th.n : main.n;
    const pCap = Math.max(...th.sources.map((q) => q.p)) + ev.hiddenCapDb;
    for (const cr of M.coarseRooms) {
      let best = -1, bd = ev.hiddenMinDist;
      for (let k = 0; k < cr.mask.length; k++) if (cr.mask[k] && this.dc[k] > bd) { bd = this.dc[k]; best = k; }
      if (best < 0) continue;
      const src = { x: cg.x(best % cg.nx), y: cg.y(Math.floor(best / cg.nx)), p: main.p, n: nRef };
      const gq = M.predict({ ...th, sources: [src] }, pts);
      let dp = Infinity;
      for (let i = 0; i < pts.length; i++) dp = Math.min(dp, lim[i] - gq[i]);
      const p = Math.min(main.p + dp, pCap);
      if (!(p > pCap - 25)) continue;                       // too weak to matter anywhere
      const hs = { ...src, p };
      const theta = { ...th, sources: [...th.sources, hs] };
      out.push({ room: cr.id, src: hs, theta, Fc: this.coarseField(M.agentWorld(theta)) });
    }
    return out;
  }

  /** Per hidden source: change of every room's mean (coarse), room id → dB. */
  hiddenRoomDeltas() {
    return this.hidden().map((h) => {
      if (!h.dm) {
        h.dm = new Map();
        for (const cr of this.model.coarseRooms) { const d = maskMean(cr.mask, h.Fc) - maskMean(cr.mask, this.F0c); h.dm.set(cr.id, Number.isFinite(d) ? d : 0); }
      }
      return { room: h.room, dm: h.dm };
    });
  }

  /** Per hidden source: change of the fraction of a (coarse) mask above thr. */
  hiddenFracDeltas(coarseMask, thr) {
    if (!this.hidden().length) return [];
    const f0 = maskFrac(coarseMask, this.F0c, thr);
    return this.hidden().map((h) => ({ room: h.room, d: maskFrac(coarseMask, h.Fc, thr) - f0 }));
  }

  /** Room whose sensing best separates the location hypotheses (falls back to the least sampled). */
  disagreementRoom(candidates) {
    let best = null, bv = -1;
    for (const id of candidates) {
      const r = this.room(id);
      const v = r.hypStd * r.hypStd * (1 - r.cover) + r.dataSd * r.dataSd;
      if (v > bv) { bv = v; best = id; }
    }
    return best;
  }
}

// ================================================================= tools ====
const fmtRoom = (w, id) => { const r = w.rooms.find((x) => x.id === id); return r?.name ? `${id} (${r.name})` : id; };

/**
 * Per-session tool host: caches the estimate per belief state, executes calls,
 * refreshes earlier calls after every navigation and renders TOOL_RESULTS.
 */
export class ToolBox {
  /**
   * @param o.evidence  thresholds (EVIDENCE)
   * @param o.explore   tuning mode: every result names a next_region (even when evidence is
   *                    sufficient) and carries its statistics in a non-enumerable `_stats`
   */
  constructor(session, { evidence = EVIDENCE, explore = false } = {}) {
    this.s = session;
    this.model = new SourceModel(session.world);
    this.evidence = evidence;
    this.explore = explore;
    this.calls = [];          // [{name, args, result}] latest result per distinct call
    this.moves = [];          // [{target, result}] go_to outcomes of this question, in order
    this.count = 0;           // explicit calls made by the agent
    this.navStart = session.steps;
    this._est = null; this._estKey = -1; this._warm = null;
  }

  get world() { return this.s.world; }

  /** The robot's own scene graph while it explores (FLaME-Sim), else null: the whole graph is known. */
  get perception() { return this.s.perception ?? null; }
  /** Has the robot seen this region (always true without a Perception)? */
  seen(id) { return !this.perception || this.perception.hasRoom(id); }
  /** Reachable regions the robot has not been inside yet, nearest first. */
  unexplored() {
    if (!this.perception) return [];
    const rb = this.s.robot, reach = new Set(this.reachableRooms());
    return this.world.rooms.filter((r) => reach.has(r.id) && !this.perception.visited.has(r.id))
      .sort((a, b) => Math.hypot(a.centroid[0] - rb.x, a.centroid[1] - rb.y) - Math.hypot(b.centroid[0] - rb.x, b.centroid[1] - rb.y)).map((r) => r.id);
  }

  /** A result as the robot may know it: the room type of a region it has not seen is withheld (name null). */
  hideUnseen(v) {
    if (!this.perception || v == null || typeof v !== 'object') return v;
    if (Array.isArray(v)) return v.map((x) => this.hideUnseen(x));
    const out = {};
    for (const [k, x] of Object.entries(v)) out[k] = this.hideUnseen(x);
    const rid = typeof v.room === 'string' ? v.room : typeof v.id === 'string' && /^Room_/.test(v.id) ? v.id : null;
    if ('name' in v && rid && !this.seen(rid)) out.name = null;
    return out;
  }

  estimate() {
    const n = this.s.belief.readings.length;
    if (this._est && this._estKey === n) return this._est;
    const fit = this.model.fit(this.s.belief.readings, { warm: this._warm });
    if (fit.ok) this._warm = fit.theta;
    this._est = new Estimate(this.model, this.s.belief, fit, this.evidence);
    this._estKey = n;
    return this._est;
  }

  /** Start a new question (episode): no calls, budget counted from the current step. */
  reset() { this.calls = []; this.moves = []; this.count = 0; this.navStart = this.s.steps; return this; }

  /** Navigations since the question started. */
  get navs() { return this.s.steps - this.navStart; }

  /** Thresholds of one evidence rule for this environment kind. */
  thresholds(rule) { return (this.evidence[this.world.kind === 'lab' ? 'lab' : 'sim'] ?? this.evidence)[rule]; }

  /** Rooms the robot can currently reach (planner traversability from its pose). */
  reachableRooms() {
    const w = this.world, g = w.grid, nav = w.nav();
    const key = `${this.s.robot.x.toFixed(2)},${this.s.robot.y.toFixed(2)}:${w.stateKey ? w.stateKey() : ''}`;
    if (this._reachKey === key) return this._reach;
    const start = nearestFree(nav, g, this.s.robot.x, this.s.robot.y);
    const reach = reachable(nav, g.nx, g.ny, start);
    this._reach = w.rooms.filter((r) => { for (let k = 0; k < r.mask.length; k++) if (r.mask[k] && reach[k] && nav[k]) return true; return false; }).map((r) => r.id);
    this._reachKey = key;
    return this._reach;
  }

  /** The region to sense next among `pool` (reachable only); information gain breaks ties when nothing is fitted. */
  nextRegion(est, pool, { prefer = 'disagreement', hidden = [] } = {}) {
    const reach = new Set(this.reachableRooms());
    const open = (id) => reach.has(id) && est.room(id).cover < this.evidence.wellCovered;
    // a region whose hidden source could change the answer (score ≥ 1) is sensed first
    const hs = hidden.filter((h) => h.score >= 1 && open(h.room)).sort((a, b) => b.score - a.score);
    if (hs.length) return hs[0].room;
    const cands = pool.filter(open);
    if (!cands.length) return null;
    if (!est.modelOk || prefer === 'ig') {
      const ig = regionInformationGain(this.world, this.s.belief);
      return cands.slice().sort((a, b) => (ig[b] ?? 0) - (ig[a] ?? 0))[0];
    }
    return est.disagreementRoom(cands);
  }

  normaliseRoom(v) {
    if (v == null) return null;
    const ids = this.world.rooms.map((r) => r.id);
    if (ids.includes(v)) return v;
    const n = String(v).toLowerCase().replace(/[^a-z0-9]/g, '');
    for (const id of ids) if (id.toLowerCase().replace(/[^a-z0-9]/g, '') === n) return id;
    const m = n.match(/^r(?:oom)?(\d+)$/);
    if (m && ids.includes(`Room_${m[1]}`)) return `Room_${m[1]}`;
    // a room type ("kitchen") names a region only once the robot has seen it
    for (const r of this.world.rooms) if (r.name && this.seen(r.id) && r.name.toLowerCase().replace(/[^a-z0-9]/g, '') === n) return r.id;
    return null;
  }

  /** Execute one tool. Returns {name, args, result}; result.error on bad arguments. */
  run(name, args = {}) {
    const fn = TOOLS[name];
    if (!fn) return { name, args, result: { error: `unknown tool ${JSON.stringify(name)}; tools: ${TOOL_NAMES.join(', ')}` } };
    let result;
    try { result = fn(this, args ?? {}); } catch (e) { result = { error: String(e.message || e) }; }
    // a room named by its type that the robot has not seen yet: explore before answering
    if (this.perception && /^unknown room/.test(result?.error ?? '')) {
      const todo = this.unexplored();
      if (todo.length) result = { status: 'no region seen so far has that name', unexplored: todo, evidence: 'insufficient', next_region: todo[0] };
    }
    return { name, args, result: this.hideUnseen(result) };
  }

  /** An explicit call by the agent (counted against TOOL_CAP). */
  call(name, args = {}) {
    this.count += 1;
    const r = this.run(name, args);
    const key = JSON.stringify([name, args]);
    this.calls = this.calls.filter((c) => JSON.stringify([c.name, c.args]) !== key);
    this.calls.push(r);
    return r;
  }

  /** Re-run every earlier call on the current belief (after a navigation). */
  refresh() { this.calls = this.calls.map((c) => this.run(c.name, c.args)); return this.calls; }

  /** Record a go_to outcome (listed in TOOL_RESULTS, not counted against TOOL_CAP). */
  noteMove(target, res) {
    const o = { ok: res.ok, stopped_in: res.region, x: r1(res.end[0]), y: r1(res.end[1]) };
    if (res.already) o.already_there = true;
    if (res.gap != null) o.gap_m = r1(res.gap);
    if (res.goal) o.goal = { room: res.goal.room, x: r1(res.goal.x), y: r1(res.goal.y) };
    if (!res.ok) o.reason = res.reason;
    this.moves.push({ target, result: o });
  }

  /** TOOL_RESULTS lines: one per distinct call, latest result, then the go_to outcomes. */
  lines() {
    return [...this.calls.map((c) => `${c.name}(${JSON.stringify(c.args)}) -> ${JSON.stringify(c.result)}`),
      ...this.moves.map((m) => `go_to(${JSON.stringify(m.target)}) -> ${JSON.stringify(m.result)}`)];
  }
}

const pct = (f) => Math.round(f * 1000) / 10;

/**
 * Evidence verdict of one call. `stats` feed RULES[rule]; `next` is the region to sense,
 * chosen without the thresholds so tools/sft/tune.mjs can replay trajectories exactly.
 * "limited": the answer is not yet safe but the budget is spent or nothing is left to sense.
 */
function verdict(tb, rule, stats, next) {
  const t = tb.thresholds(rule);
  const ok = RULES[rule](stats, t);
  if (ok && !tb.explore) return { evidence: 'sufficient' };
  const nx = typeof next === 'function' ? next() : next;
  if (ok) return nx ? { evidence: 'sufficient', next_region: nx } : { evidence: 'sufficient' };
  if (!nx || (!tb.explore && tb.navs >= t.budget)) return { evidence: 'limited' };
  return { evidence: 'insufficient', next_region: nx };
}
const withStats = (obj, rule, stats) => Object.defineProperty(obj, '_stats', { value: { rule, ...stats }, enumerable: false });
const allRooms = (w) => w.rooms.map((x) => x.id);

// ----------------------------------------------------------- scene graph ----
// What the robot knows of the home's layout (regions, objects with semantic labels, doors) and where it is.
// The scene tool and the go_to action read these; tools/sft/questions.mjs grades with the same functions.

/** Region containing (x, y), else the nearest one (a robot in a doorway belongs to the closer room). */
export function regionAt(world, x, y) { return (world.roomAt(x, y) ?? world.nearestRoom(x, y))?.id ?? null; }
export const objectCenter = (o) => [(o.rect[0] + o.rect[2]) / 2, (o.rect[1] + o.rect[3]) / 2];
/** Region of an object: its scene-graph parent, else the region containing its centre (null: outside every region). */
export function objectRegion(world, o) {
  if (o.room && world.rooms.some((r) => r.id === o.room)) return o.room;
  const [x, y] = objectCenter(o);
  return world.roomAt(x, y)?.id ?? null;
}
const LABEL_SYNONYMS = {
  fridge: 'refrigerator', tv: 'television', telly: 'television', couch: 'sofa', settee: 'sofa', bin: 'trash can',
  'trash bin': 'trash can', 'garbage can': 'trash can', 'waste bin': 'trash can', 'rubbish bin': 'trash can', washer: 'washing machine',
  ac: 'air conditioner', 'air conditioning': 'air conditioner', bookcase: 'bookshelf', closet: 'wardrobe', cupboard: 'cabinet',
  'computer desk': 'desk', 'work desk': 'desk', box: 'cardboard box', bath: 'bathtub', tub: 'bathtub', 'potted plant': 'plant',
};
const IRREGULAR = { shelves: 'shelf', knives: 'knife', people: 'person' };
const singular = (w) => IRREGULAR[w] ?? (w.endsWith('ies') && w.length > 4 ? `${w.slice(0, -3)}y`
  : /(xes|ches|shes|sses)$/.test(w) ? w.slice(0, -2) : w.endsWith('s') && !w.endsWith('ss') && w.length > 3 ? w.slice(0, -1) : w);
/** Canonical object label: lower case, singular, common synonyms ("Fridges" -> "refrigerator", "TV" -> "television"). */
export function canonLabel(s) {
  const t = String(s ?? '').toLowerCase().replace(/[^a-z]+/g, ' ').trim().split(' ').filter(Boolean).map(singular).join(' ');
  if (LABEL_SYNONYMS[t]) return LABEL_SYNONYMS[t];
  const ws = t.split(' '), last = ws.pop();
  return LABEL_SYNONYMS[last] && ws.length ? `${ws.join(' ')} ${LABEL_SYNONYMS[last]}` : t;
}
/** Does an object label answer a query? Exact canonical match, or the query is its head noun ("chair" finds "office chair"). */
export function labelMatches(label, query) {
  const l = canonLabel(label), q = canonLabel(query);
  if (!q) return false;
  if (l === q || l.endsWith(` ${q}`)) return true;
  return q === 'cardboard box' && l.endsWith(' box');      // "boxes" asks for every box
}
/** Objects of the scene graph with their region and centre. */
export function sceneObjects(world) { return world.objects.map((o) => ({ o, room: objectRegion(world, o), c: objectCenter(o) })); }
/** {label: count}, most frequent first. */
export function labelCounts(list) {
  const m = new Map();
  for (const { o } of list) m.set(o.label, (m.get(o.label) ?? 0) + 1);
  return Object.fromEntries([...m].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])));
}
const doorRooms = (d) => d.rooms.map((x) => (typeof x === 'number' ? `Room_${x}` : x));
const ROUTER_TARGET = /^(the\s+)?(main\s+)?(wifi\s+|wireless\s+)?(router|access\s*point|ap|source|wifi)$/i;

/**
 * Goal of a go_to target: a region id (stop at the reachable point nearest its centre, inside the region),
 * an object id (stop beside it, on its side of the walls when that side can be reached), or "router" (the
 * agent's own estimate of the strongest source, never the simulator's, approached from inside the region the
 * estimate falls in when possible). Returns {kind, target, goal, regionMask?, fallback?, room?} or {error}.
 */
export function goToGoal(tb, target) {
  const w = tb.world, t = String(target ?? '').trim();
  const rid = tb.normaliseRoom(t);
  if (rid) { const r = w.rooms.find((x) => x.id === rid); return { kind: 'region', target: rid, goal: r.centroid, regionMask: r.mask }; }
  const o = w.objects.find((x) => String(x.id).toLowerCase() === t.toLowerCase() && (!tb.perception || tb.perception.hasObject(x.id)));
  if (o) { const rr = w.rooms.find((r) => r.id === objectRegion(w, o)); return { kind: 'object', target: o.id, label: o.label, goal: objectCenter(o), regionMask: rr?.mask ?? null, fallback: true }; }
  if (ROUTER_TARGET.test(t)) {
    const est = tb.estimate();
    if (!est.modelOk) return { error: 'no estimate of the router yet' };
    const m = est.fit.theta.sources[0], room = regionAt(w, m.x, m.y);
    return { kind: 'router', target: 'router', goal: [m.x, m.y], room, regionMask: w.rooms.find((r) => r.id === room)?.mask ?? null, fallback: true };
  }
  return { error: `unknown go_to target ${JSON.stringify(t)}` };
}

/** Tool implementations: (toolbox, args) → compact JSON-able result. */
export const TOOLS = {
  room_stats(tb, { room }) {
    const id = tb.normaliseRoom(room);
    if (!id) return { error: `unknown room ${JSON.stringify(room)}` };
    const est = tb.estimate(), r = est.room(id), w = tb.world;
    const cov = {};
    for (const t of COVERAGE_THRESHOLDS) cov[t] = pct(est.fraction(r.mask, r.coarse, t).value);
    const hid = est.hiddenRoomDeltas().map((h) => ({ room: h.room, d: h.dm.get(id) ?? 0 }));
    const stats = { sigma: r.sigma, hidden: Math.max(0, ...hid.map((h) => h.d)) };
    const hiddenScores = hid.map((h) => ({ room: h.room, score: h.d / 1.5 }));
    const next = () => (r.dataSd >= r.hypStd * Math.sqrt(1 - r.cover)
      ? tb.nextRegion(est, [id], { prefer: 'ig', hidden: hiddenScores }) ?? tb.nextRegion(est, allRooms(w))
      : tb.nextRegion(est, allRooms(w), { hidden: hiddenScores }));
    return withStats({ room: id, name: r.name, mean_dbm: r1(r.mean), uncertainty_db: r1(r.sigma), belief_sigma_db: r1(r.beliefSigma), readings: r.readings,
      area_m2: r1(r.area), coverage_pct: cov, ...verdict(tb, 'room', stats, next) }, 'room', stats);
  },

  rank_rooms(tb, { metric = 'mean', order = 'desc', rooms = null, threshold_dbm = -55 }) {
    const w = tb.world;
    let ids = allRooms(w);
    if (Array.isArray(rooms) && rooms.length) {
      const norm = rooms.map((x) => tb.normaliseRoom(x));
      const bad = rooms.filter((x, i) => !norm[i]);
      if (bad.length) return { error: `unknown room(s) ${JSON.stringify(bad)}` };
      ids = [...new Set(norm)];
    }
    if (order !== 'asc' && order !== 'desc') return { error: 'order must be "desc" or "asc"' };
    if (metric === 'sigma' || metric === 'uncertainty') {
      // the GP belief's own uncertainty, sorted exactly as the uncertainty question is graded
      const st = tb.s.belief.roomStats().filter((s) => ids.includes(s.id)).sort((a, b) => b.sigma - a.sigma);
      if (order === 'asc') st.reverse();
      return { metric: 'sigma', order, ranking: st.map((s) => ({ room: s.id, sigma_db: r1(s.sigma) })), top: st[0]?.id ?? null, evidence: 'sufficient' };
    }
    const est = tb.estimate();
    const cov = metric === 'coverage', thr = Number(threshold_dbm);
    if (cov && !Number.isFinite(thr)) return { error: 'threshold_dbm must be a number' };
    if (!cov && metric !== 'mean') return { error: `metric must be mean, coverage or sigma (got ${JSON.stringify(metric)})` };
    const rule = cov ? 'rankCoverage' : ids.length === 2 ? 'rankPair' : 'rankMean';
    const rows = ids.map((id) => {
      const r = est.room(id);
      if (!cov) return { id, v: r.mean, m: r.mean, sd: r.sigma, sdm: r.sigma };
      const f = est.fraction(r.mask, r.coarse, thr);
      return { id, v: f.value, m: r.mean, sd: f.sigma, sdm: r.sigma };
    });
    // as graded: coverage by fraction, exact ties by the mean
    const dir = order === 'asc' ? -1 : 1;
    rows.sort((p, q) => dir * (q.v - p.v) || dir * (q.m - p.m));
    // signed lead of p over q in margin units (1 dB of mean; 2 pp of coverage, near-ties by the mean)
    const lead = (pv, pm, qv, qm) => (cov && Math.abs(pv - qv) >= 0.005 ? dir * (pv - qv) / 0.02 : dir * (pm - qm) / 1.0);
    const [a, b] = rows;
    const z = !b ? Infinity : cov && Math.abs(a.v - b.v) < 0.005 ? Math.abs(a.m - b.m) / Math.max(1e-6, Math.hypot(a.sdm, b.sdm))
      : Math.abs(a.v - b.v) / Math.max(1e-6, Math.hypot(a.sd, b.sd));
    // the leader's lead over its best competitor under every hidden source (negative = overturned)
    const md = est.hiddenRoomDeltas();
    const fd = cov ? new Map(rows.map((r) => [r.id, est.hiddenFracDeltas(est.room(r.id).coarse, thr)])) : null;
    const marg = md.map((h, hi) => {
      const dv = (id) => (cov ? fd.get(id)[hi].d : h.dm.get(id) ?? 0), dmn = (id) => h.dm.get(id) ?? 0;
      let m = Infinity;
      for (const r of rows) if (r.id !== a.id) m = Math.min(m, lead(a.v + dv(a.id), a.m + dmn(a.id), r.v + dv(r.id), r.m + dmn(r.id)));
      return { room: h.room, m };
    });
    const stats = { z, hiddenMargin: Math.min(Infinity, ...marg.map((x) => x.m)) };
    const hiddenScores = marg.map((x) => ({ room: x.room, score: 1 - x.m }));
    const next = () => {
      const lr = [a, b].filter(Boolean).sort((p, q) => q.sd - p.sd)[0];
      const r = est.room(lr.id);
      return r.dataSd >= r.hypStd * Math.sqrt(1 - r.cover)
        ? (tb.nextRegion(est, [lr.id], { prefer: 'ig', hidden: hiddenScores }) ?? tb.nextRegion(est, ids))
        : tb.nextRegion(est, allRooms(w), { hidden: hiddenScores });
    };
    const ranking = rows.map((r) => (cov ? { room: r.id, coverage_pct: pct(r.v), mean_dbm: r1(r.m) } : { room: r.id, mean_dbm: r1(r.v) }));
    return withStats({ metric, order, ...(cov ? { threshold_dbm: thr } : {}), ranking, top: a.id,
      margin: cov ? pct(Math.abs(a.v - (b?.v ?? a.v))) : r1(Math.abs(a.v - (b?.v ?? a.v))),
      confidence_z: Number.isFinite(z) ? r1(z) : null, ...verdict(tb, rule, stats, next) }, rule, stats);
  },

  coverage(tb, { threshold_dbm = -55, room = null }) {
    const thr = Number(threshold_dbm);
    if (!Number.isFinite(thr)) return { error: 'threshold_dbm must be a number' };
    const est = tb.estimate(), w = tb.world;
    let mask = w.valid, cm = tb.model.coarseValid, id = null;
    if (room != null) {
      id = tb.normaliseRoom(room);
      if (!id) return { error: `unknown room ${JSON.stringify(room)}` };
      const r = est.room(id); mask = r.mask; cm = r.coarse;
    }
    const f = est.fraction(mask, cm, thr);
    const hid = est.hiddenFracDeltas(cm, thr);
    const stats = { sigma: est.modelOk || id ? f.sigma : Infinity, hidden: Math.max(0, ...hid.map((h) => h.d)) };
    const hiddenScores = hid.map((h) => ({ room: h.room, score: h.d / 0.025 }));
    const next = () => tb.nextRegion(est, id ? [id] : allRooms(w), { prefer: est.modelOk ? 'disagreement' : 'ig', hidden: hiddenScores });
    const rule = id ? 'coverageRoom' : 'coverage';
    return withStats({ scope: id ?? 'floor', threshold_dbm: thr, coverage_pct: pct(f.value), uncertainty_pct: pct(f.sigma), ...verdict(tb, rule, stats, next) }, rule, stats);
  },

  locate_source(tb) {
    const est = tb.estimate(), w = tb.world;
    if (!est.modelOk) {
      const stats = { prob: 0, hidden: Infinity };
      return withStats({ status: est.fit.ok ? `no consistent source model (fit rms ${r1(est.fit.sigma)} dB)` : `not enough readings (${est.fit.readings})`,
        ...verdict(tb, 'locate', stats, () => tb.nextRegion(est, allRooms(w), { prefer: 'ig' })) }, 'locate', stats);
    }
    const th = est.fit.theta, m = th.sources[0];
    const room = est.fit.mainRoom, prob = est.fit.roomProb[room] ?? 0;
    const hid = est.hidden().map((h) => ({ room: h.room, d: strength(h.src) - strength(m) }));
    const stats = { prob, hidden: Math.max(-Infinity, ...hid.map((h) => h.d)) };
    const hiddenScores = hid.map((h) => ({ room: h.room, score: (h.d + 3) / 3 }));
    const p1 = (s) => r1(w.kind === 'lab' ? s.p - tb.model.pl0 : s.p);
    return withStats({ room, name: w.rooms.find((r) => r.id === room)?.name ?? null, x: r2(m.x), y: r2(m.y), room_probability: r2(prob), spread_m: r1(est.fit.spread),
      sources: th.sources.map((s) => ({ room: w.roomAt(s.x, s.y)?.id ?? w.nearestRoom(s.x, s.y).id, x: r1(s.x), y: r1(s.y), power_1m_dbm: p1(s) })),
      fit_rms_db: r1(est.fit.sigma), readings: est.fit.readings, ...verdict(tb, 'locate', stats, () => tb.nextRegion(est, allRooms(w), { hidden: hiddenScores })) }, 'locate', stats);
  },

  fit_path_loss(tb) {
    const est = tb.estimate(), w = tb.world;
    if (!est.modelOk) {
      const stats = { rel: Infinity, prob: 0, hidden: Infinity };
      return withStats({ status: 'not enough evidence for a propagation fit', ...verdict(tb, 'exponent', stats, () => tb.nextRegion(est, allRooms(w), { prefer: 'ig' })) }, 'exponent', stats);
    }
    const ex = est.exponent(), th = est.fit.theta, n = Math.max(0.5, Math.abs(ex.value));
    const stats = { rel: ex.sigma / n, prob: est.fit.roomProb[est.fit.mainRoom] ?? 0, hidden: Math.max(0, ...ex.hidden.map((h) => Math.abs(h.d) / n)) };
    const hiddenScores = ex.hidden.map((h) => ({ room: h.room, score: Math.abs(h.d) / (0.05 * n) }));
    const model = w.kind === 'lab' ? { path_loss_exponent: r2(th.n), wall_db_per_m: r1(th.w), tx_power_dbm: r1(th.sources[0].p) }
      : { sources: th.sources.map((s) => ({ room: w.roomAt(s.x, s.y)?.id ?? null, path_loss_exponent: r2(s.n), power_1m_dbm: r1(s.p) })) };
    return withStats({ effective_exponent: r2(ex.value), uncertainty: r2(ex.sigma), source_room: est.fit.mainRoom, model,
      ...verdict(tb, 'exponent', stats, () => tb.nextRegion(est, allRooms(w), { hidden: hiddenScores })) }, 'exponent', stats);
  },

  counterfactual(tb, { intervention = null, room = null }) {
    const w = tb.world;
    if (!intervention || typeof intervention !== 'object') return { error: 'intervention object required, e.g. {"type":"move_source","room":"Room_4"}' };
    const est = tb.estimate();
    const e = { ...intervention };
    const roomArg = (k) => { if (e[k] == null) return true; const id = tb.normaliseRoom(e[k]); if (!id) return false; e[k] = id; return true; };
    if (!roomArg('room') || !roomArg('from_room')) return { error: 'unknown room in intervention' };
    const types = ['move_source', 'add_source', 'remove_source', 'change_power', 'change_path_loss', 'open_door', 'close_door', 'add_barrier', 'null'];
    if (!types.includes(e.type)) return { error: `intervention type must be one of ${types.join(', ')}` };
    if ((e.type === 'move_source' || e.type === 'add_source') && !e.room && !e.xy) return { error: `${e.type} needs a target room` };
    if (e.type === 'change_power' && !Number.isFinite(Number(e.delta_db ?? e.deltaDb))) return { error: 'change_power needs delta_db' };
    if ((e.type === 'open_door' || e.type === 'close_door') && e.door == null) e.door = '*';
    if ((e.type === 'open_door' || e.type === 'close_door') && e.door !== '*' && !w.doors.some((d) => d.id === e.door)) return { error: `unknown door ${JSON.stringify(e.door)}` };
    let id = null;
    if (room != null) { id = tb.normaliseRoom(room); if (!id) return { error: `unknown room ${JSON.stringify(room)}` }; }
    const sourceEdit = ['move_source', 'remove_source', 'change_power'].includes(e.type);
    const rule = ['move_source', 'remove_source', 'change_power', 'add_source'].includes(e.type) ? 'cfSource' : 'cfStructure';
    if (!est.modelOk) {
      const stats = { ratio: Infinity, prob: 0, sourceEdit, tiny: false, hidden: Infinity };
      return withStats({ status: 'not enough evidence for a propagation model', ...verdict(tb, rule, stats, () => tb.nextRegion(est, allRooms(w), { prefer: 'ig' })) }, rule, stats);
    }
    // map the edit onto the agent's estimated sources
    const ae = { type: e.type };
    if (e.room) ae.room = e.room;
    if (e.xy) ae.xy = e.xy;
    if (e.type === 'change_power') ae.deltaDb = Number(e.delta_db ?? e.deltaDb);
    if (e.type === 'change_path_loss') ae.n = Number(e.n);
    if (e.door != null) ae.door = e.door;
    if (e.type === 'add_barrier') { ae.a = e.a; ae.b = e.b; ae.material = e.material; }
    if (sourceEdit) {
      const srcs = est.fit.theta.sources;
      let k = 0;
      if (e.from_room) { const f = srcs.findIndex((s) => (w.roomAt(s.x, s.y)?.id ?? w.nearestRoom(s.x, s.y).id) === e.from_room); if (f >= 0) k = f; }
      ae.source = `est_${k + 1}`;
    }
    let deltas;
    try { deltas = est.counterfactual(ae); } catch (err) { return { error: String(err.message || err) }; }
    const pick = id ? deltas.filter((d) => d.id === id) : deltas;
    const tol = (d) => Math.max(1, 0.1 * Math.abs(d.delta));
    const hidRooms = new Map();
    for (const d of pick) for (const h of d.hidden) hidRooms.set(h.room, Math.max(hidRooms.get(h.room) ?? 0, Math.abs(h.d) / tol(d)));
    const stats = { ratio: Math.max(...pick.map((d) => d.sigma / tol(d))), prob: est.fit.roomProb[est.fit.mainRoom] ?? 0, sourceEdit,
      tiny: pick.every((d) => d.sigma <= 0.3), hidden: Math.max(0, ...hidRooms.values()) };
    const hiddenScores = [...hidRooms].map(([r, v]) => ({ room: r, score: v / 0.5 }));
    const rows = pick.map((d) => ({ room: d.id, before_dbm: r1(d.before), after_dbm: r1(d.after), delta_db: Math.abs(d.delta) < 0.1 ? r2(d.delta) : r1(d.delta) }));
    return withStats({ intervention: describeIntervention(ae.source ? { ...ae, source: 'the router' } : ae, w), predicted: true, ...(id ? rows[0] : { rooms: rows }),
      ...verdict(tb, rule, stats, () => tb.nextRegion(est, allRooms(w), { hidden: hiddenScores })) }, rule, stats);
  },

  explain(tb, { room, compare = null }) {
    const w = tb.world;
    const id = tb.normaliseRoom(room);
    if (!id) return { error: `unknown room ${JSON.stringify(room)}` };
    const est = tb.estimate();
    if (!est.modelOk) {
      const stats = { prob: 0, hidden: Infinity };
      return withStats({ status: 'no source model yet', ...verdict(tb, 'locate', stats, () => tb.nextRegion(est, allRooms(w), { prefer: 'ig' })) }, 'locate', stats);
    }
    const one = (rid) => {
      const r = w.rooms.find((x) => x.id === rid);
      const b = est.aw.breakdown(r.centroid[0], r.centroid[1]);
      const o = { room: rid, mean_dbm: r1(est.room(rid).mean), distance_m: r1(b.distance), distance_loss_db: r1(b.distanceLoss), structure_loss_db: r1(b.structureLoss),
        distance_share_pct: Math.round(b.distanceFraction * 100) };
      if (w.kind === 'lab') { o.wall_m = r2(b.wallMetres); o.furniture_m = r2(b.furnitureMetres); }
      else o.crossed = (b.crossed || []).map((c) => `${c.kind}:${c.material}`).slice(0, 8);
      return o;
    };
    const out = { source_room: est.fit.mainRoom, target: one(id) };
    if (compare != null) { const cid = tb.normaliseRoom(compare); if (cid) out.reference = one(cid); }
    const m = est.fit.theta.sources[0];
    const hid = est.hidden().map((h) => ({ room: h.room, d: strength(h.src) - strength(m) }));
    const stats = { prob: est.fit.roomProb[est.fit.mainRoom] ?? 0, hidden: Math.max(-Infinity, ...hid.map((h) => h.d)) };
    const hiddenScores = hid.map((h) => ({ room: h.room, score: (h.d + 3) / 3 }));
    return withStats({ ...out, ...verdict(tb, 'locate', stats, () => tb.nextRegion(est, allRooms(w), { hidden: hiddenScores })) }, 'locate', stats);
  },
  scene(tb, { room = null, object = null, all = false }) {
    const w = tb.world, rb = tb.s.robot, P = tb.perception;
    const here = regionAt(w, rb.x, rb.y);
    const robot = { room: here, x: r1(rb.x), y: r1(rb.y) };
    // while the robot explores (FLaME-Sim), only what its camera has seen; a region's contents are complete once it has been inside
    const objs = sceneObjects(w).filter((x) => !P || P.hasObject(x.o.id));
    const todo = tb.unexplored();
    const explore = todo.length ? { unexplored: todo, evidence: 'insufficient', next_region: todo[0] } : { evidence: 'sufficient' };
    const sure = todo.length ? { unexplored: todo, evidence: 'sufficient' } : { evidence: 'sufficient' };
    const away = (p) => r1(Math.hypot(p[0] - rb.x, p[1] - rb.y));
    const named = (id) => w.rooms.find((r) => r.id === id)?.name ?? null;
    if (object != null && String(object).trim()) {
      const hits = objs.filter((x) => labelMatches(x.o.label, object)).map((x) => ({ id: x.o.id, label: x.o.label, room: x.room, x: r1(x.c[0]), y: r1(x.c[1]), distance_m: away(x.c) }))
        .sort((a, b) => a.distance_m - b.distance_m);
      const per = new Map();
      for (const h of hits) per.set(h.room, (per.get(h.room) ?? 0) + 1);
      return { object: String(object), count: hits.length, rooms: [...per].map(([id, n]) => ({ room: id, name: id ? named(id) : null, count: n })),
        nearest: hits.slice(0, 6), robot, ...(all || !hits.length ? explore : sure) };
    }
    if (room != null && String(room).trim()) {
      const id = tb.normaliseRoom(room);
      if (!id) return { error: `unknown room ${JSON.stringify(room)}` };
      const r = w.rooms.find((x) => x.id === id), inside = objs.filter((x) => x.room === id);
      let cells = 0;
      for (let k = 0; k < r.mask.length; k++) if (r.mask[k]) cells++;
      const doors = (w.doors || []).filter((d) => doorRooms(d).includes(id)).map((d) => ({ door: d.id, to: doorRooms(d).find((x) => x !== id) ?? null, open: d.open !== false }));
      const done = !P || P.visited.has(id);
      return { room: id, name: r.name ?? null, object_count: inside.length, objects: labelCounts(inside), area_m2: r1(cells * w.grid.res * w.grid.res),
        doors, robot_here: here === id, distance_m: here === id ? 0 : away(r.centroid), robot,
        ...(done ? { evidence: 'sufficient' } : { status: 'not looked inside yet', evidence: 'insufficient', next_region: id }) };
    }
    const mine = objs.filter((x) => x.room === here);
    return { robot: { ...robot, name: here ? named(here) : null, objects: labelCounts(mine) },
      regions: w.rooms.map((r) => ({ room: r.id, name: r.name ?? null, objects: objs.filter((x) => x.room === r.id).length, ...(P ? { explored: P.visited.has(r.id) } : {}) })),
      object_count: objs.length, ...(all ? explore : sure) };
  },
};

// ======================================================== agent prompt ====
/** Toolboxes per session (worker + generator share this). */
const toolboxes = new WeakMap();
export function toolboxOf(session) {
  let tb = toolboxes.get(session);
  if (!tb) { tb = new ToolBox(session); toolboxes.set(session, tb); }
  return tb;
}

/**
 * The go_to action: resolve the target with goToGoal and drive there (Session.goTo). The same function serves
 * the worker (sessionAgentGoTo) and the SFT shim. Returns the drive result with kind, target and the region
 * where the robot stopped.
 */
export function agentGoTo(session, tb, target) {
  const g = goToGoal(tb, target);
  const res = g.error ? session.goTo(null, { target: String(target), reason: g.error })
    : session.goTo(g.goal, { regionMask: g.regionMask ?? null, fallback: !!g.fallback, target: g.target });
  const out = { ...res, kind: g.kind ?? null, target: g.target ?? String(target), region: regionAt(session.world, session.robot.x, session.robot.y) };
  if (g.kind === 'router') out.goal = { room: g.room, x: g.goal[0], y: g.goal[1] };      // where the estimate was when the robot set off
  tb.noteMove(out.target, out);
  return out;
}

export const FORCE_ANSWER_NOTE = '(The interaction limit is reached: you must answer now with the current evidence.)';

/**
 * The fine-tuned agent's prompt for the current step of `session` — the ONE code path used by
 * the site (worker RPC sessionAgentPrompt) and by the SFT generator (tools/sft/generate.mjs).
 */
export function agentPrompt(session, toolbox, question, { mustAnswer = false, cfg = AGENT_PROMPT_CONFIG, demos = null } = {}) {
  const mem = session.memory({ fmt: cfg.fmt, cap: cfg.cap });
  const p = buildAgentPrompt({
    question: mustAnswer ? `${question}\n${FORCE_ANSWER_NOTE}` : question,
    robotState: session.robotState(), validRegions: session.validRegions,
    sceneGraph: session.sceneGraph({ maxObjects: cfg.maxObjects }),
    factual: mem.lines, toolResults: toolbox.lines(), toolCalls: toolbox.count, toolCap: cfg.toolCap,
    demonstrations: (demos ?? []).map((text) => ({ render: () => text })),
    explore: cfg.spec === 'explore' || !!session.perception,
  });
  return { ...p, factual: mem.lines };
}
