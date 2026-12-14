// Gaussian Process field estimation — port of release/flame/flame_sim/gp.py.
//
// Isotropic squared-exponential kernel, constant prior mean equal to the median of
// the current measurements, Cholesky conditioning, hyper-parameters by maximum
// marginal likelihood (after 20 observations, then every 25) within the
// supplement's bounds, 0.15 m measurement thinning and a 300-point support cap
// (all recent points kept, older ones farthest-point sampled).
//
// One deliberate difference: SciPy's L-BFGS-B is replaced by a bounded Nelder–Mead
// in log space (no SciPy in a browser). It maximises the same objective.
import { cholesky, forward, backward, median, farthestPointSampling } from './core.js';

export const GP_DEFAULTS = {
  lengthScale: 1.0, signalStd: 10.0, noiseStd: 2.0,
  lengthBounds: [0.25, 8.0], signalBounds: [1.0, 30.0], noiseBounds: [0.5, 8.0],
  optimiseAfter: 20, optimiseEvery: 25, jitter: 1e-5, maxSupport: 300, thinning: 0.15,
  priorMean: -70.0, optimiseMaxPoints: 160,
};

function kernelMatrix(X, l, sf, extraDiag) {
  const n = X.length, K = new Float64Array(n * n), s2 = sf * sf, inv = -0.5 / (l * l);
  for (let i = 0; i < n; i++) {
    K[i * n + i] = s2 + extraDiag;
    for (let j = 0; j < i; j++) {
      const dx = X[i][0] - X[j][0], dy = X[i][1] - X[j][1];
      const v = s2 * Math.exp(inv * (dx * dx + dy * dy));
      K[i * n + j] = v; K[j * n + i] = v;
    }
  }
  return K;
}

/** log p(y | X, θ) with the median-centred targets (gp.py:109). */
export function logMarginalLikelihood(X, y, l, sf, sn, jitter = GP_DEFAULTS.jitter) {
  const n = X.length;
  const m = median(y);
  const K = kernelMatrix(X, l, sf, sn * sn + jitter);
  if (!cholesky(K, n)) return -Infinity;
  const c = Float64Array.from(y, (v) => v - m);
  const alpha = backward(K, n, forward(K, n, c));
  let quad = 0, logdet = 0;
  for (let i = 0; i < n; i++) { quad += c[i] * alpha[i]; logdet += Math.log(K[i * n + i]); }
  return -0.5 * quad - logdet - 0.5 * n * Math.log(2 * Math.PI);
}

/** Bounded Nelder–Mead minimiser on R^d. */
export function nelderMead(f, x0, lo, hi, { maxIter = 150, step = 0.5, tol = 1e-5 } = {}) {
  const d = x0.length;
  const clip = (x) => x.map((v, i) => Math.min(hi[i], Math.max(lo[i], v)));
  let simplex = [clip(x0)];
  for (let i = 0; i < d; i++) {
    const p = x0.slice(); p[i] += step;
    if (p[i] > hi[i]) p[i] = x0[i] - step;
    simplex.push(clip(p));
  }
  let vals = simplex.map(f);
  for (let it = 0; it < maxIter; it++) {
    const order = vals.map((v, i) => i).sort((a, b) => vals[a] - vals[b]);
    simplex = order.map((i) => simplex[i]); vals = order.map((i) => vals[i]);
    if (Math.abs(vals[d] - vals[0]) < tol) break;
    const cen = new Array(d).fill(0);
    for (let i = 0; i < d; i++) for (let k = 0; k < d; k++) cen[k] += simplex[i][k] / d;
    const refl = clip(cen.map((c, k) => c + (c - simplex[d][k])));
    const fr = f(refl);
    if (fr < vals[0]) {
      const exp = clip(cen.map((c, k) => c + 2 * (c - simplex[d][k])));
      const fe = f(exp);
      if (fe < fr) { simplex[d] = exp; vals[d] = fe; } else { simplex[d] = refl; vals[d] = fr; }
    } else if (fr < vals[d - 1]) { simplex[d] = refl; vals[d] = fr; }
    else {
      const con = clip(cen.map((c, k) => c + 0.5 * (simplex[d][k] - c)));
      const fc = f(con);
      if (fc < vals[d]) { simplex[d] = con; vals[d] = fc; }
      else {
        for (let i = 1; i <= d; i++) { simplex[i] = clip(simplex[i].map((v, k) => simplex[0][k] + 0.5 * (v - simplex[0][k]))); vals[i] = f(simplex[i]); }
      }
    }
  }
  let best = 0; for (let i = 1; i <= d; i++) if (vals[i] < vals[best]) best = i;
  return { x: simplex[best], fx: vals[best] };
}

/** Fit hyper-parameters (returns { lengthScale, signalStd, noiseStd }). */
export function optimiseHyper(X, y, cfg, init) {
  if (X.length < 3) return init;
  let Xs = X, ys = y;
  if (X.length > cfg.optimiseMaxPoints) {       // bounded cost in the browser
    const keep = farthestPointSampling(X, cfg.optimiseMaxPoints, 0);
    Xs = keep.map((i) => X[i]); ys = keep.map((i) => y[i]);
  }
  const lo = [Math.log(cfg.lengthBounds[0]), Math.log(cfg.signalBounds[0]), Math.log(cfg.noiseBounds[0])];
  const hi = [Math.log(cfg.lengthBounds[1]), Math.log(cfg.signalBounds[1]), Math.log(cfg.noiseBounds[1])];
  const obj = (t) => {
    const v = logMarginalLikelihood(Xs, ys, Math.exp(t[0]), Math.exp(t[1]), Math.exp(t[2]), cfg.jitter);
    return Number.isFinite(v) ? -v : 1e12;
  };
  const starts = [[init.lengthScale, init.signalStd, init.noiseStd], [cfg.lengthScale, cfg.signalStd, cfg.noiseStd], [2.5, 8, 2]];
  let best = null;
  for (const s of starts) {
    const r = nelderMead(obj, s.map(Math.log), lo, hi);
    if (!best || r.fx < best.fx) best = r;
  }
  const [l, sf, sn] = best.x.map(Math.exp);
  return { lengthScale: l, signalStd: sf, noiseStd: sn };
}

/** Factorise once, then predict anywhere. */
export function factorise(X, y, hp, jitter = GP_DEFAULTS.jitter) {
  const n = X.length;
  const mean = median(y);
  const L = kernelMatrix(X, hp.lengthScale, hp.signalStd, hp.noiseStd ** 2 + jitter);
  if (!cholesky(L, n)) throw new Error('GP covariance not positive definite');
  const c = Float64Array.from(y, (v) => v - mean);
  const alpha = backward(L, n, forward(L, n, c));
  return { X, n, L, alpha, mean, hp };
}

/** Posterior mean/variance at points (Array<[x,y]>). */
export function predictPoints(F, pts, priorMean = GP_DEFAULTS.priorMean) {
  const q = pts.length;
  const mean = new Float64Array(q), variance = new Float64Array(q);
  if (!F || F.n === 0) {
    const s2 = (F?.hp?.signalStd ?? GP_DEFAULTS.signalStd) ** 2;
    mean.fill(priorMean); variance.fill(s2);
    return { mean, variance };
  }
  const { X, n, L, alpha, hp } = F;
  const s2 = hp.signalStd ** 2, inv = -0.5 / (hp.lengthScale ** 2);
  const ks = new Float64Array(n), v = new Float64Array(n);
  for (let p = 0; p < q; p++) {
    const [px, py] = pts[p];
    let m = F.mean;
    for (let i = 0; i < n; i++) {
      const dx = px - X[i][0], dy = py - X[i][1];
      ks[i] = s2 * Math.exp(inv * (dx * dx + dy * dy));
      m += ks[i] * alpha[i];
    }
    forward(L, n, ks, v);
    let ss = 0; for (let i = 0; i < n; i++) ss += v[i] * v[i];
    mean[p] = m;
    variance[p] = Math.max(s2 - ss, 1e-9);
  }
  return { mean, variance };
}

/** Posterior on every cell of `grid` where mask[k] (others NaN). */
export function predictGrid(F, grid, mask = null, priorMean = GP_DEFAULTS.priorMean) {
  const pts = [], idx = [];
  for (let i = 0; i < grid.ny; i++) for (let j = 0; j < grid.nx; j++) {
    const k = i * grid.nx + j;
    if (mask && !mask[k]) continue;
    pts.push([grid.x0 + j * grid.res, grid.y0 + i * grid.res]); idx.push(k);
  }
  const { mean, variance } = predictPoints(F, pts, priorMean);
  const M = new Float32Array(grid.n).fill(NaN), V = new Float32Array(grid.n).fill(NaN);
  for (let t = 0; t < idx.length; t++) { M[idx[t]] = mean[t]; V[idx[t]] = variance[t]; }
  return { mean: M, variance: V };
}

/** Online GP with thinning, support cap and scheduled hyper-parameter optimisation. */
export class GaussianProcess {
  constructor(config = {}) {
    this.cfg = { ...GP_DEFAULTS, ...config };
    this.X = []; this.y = []; this.order = [];
    this.counter = 0;
    this.hp = { lengthScale: this.cfg.lengthScale, signalStd: this.cfg.signalStd, noiseStd: this.cfg.noiseStd };
    this.nextOptimise = this.cfg.optimiseAfter;
    this._F = null;
    this.optimiseEnabled = true;
  }
  get n() { return this.y.length; }

  /** Add measurements, applying spatial thinning. Returns the number kept. */
  add(points, values) {
    let kept = 0;
    for (let t = 0; t < points.length; t++) {
      const [px, py] = points[t];
      let close = false;
      for (const q of this.X) if (Math.hypot(q[0] - px, q[1] - py) < this.cfg.thinning) { close = true; break; }
      if (close) continue;
      this.X.push([px, py]); this.y.push(values[t]); this.order.push(this.counter++); kept++;
    }
    if (kept) {
      this._prune();
      this._F = null;
      if (this.optimiseEnabled && this.counter >= this.nextOptimise) {
        this.optimise();
        this.nextOptimise = this.counter + this.cfg.optimiseEvery;
      }
    }
    return kept;
  }

  _prune() {
    const limit = this.cfg.maxSupport;
    if (this.y.length <= limit) return;
    const recent = Math.floor(limit / 2);
    const byAge = this.order.map((o, i) => i).sort((a, b) => this.order[a] - this.order[b]);
    const idxRecent = byAge.slice(-recent);
    const recentSet = new Set(idxRecent);
    const older = byAge.filter((i) => !recentSet.has(i));
    const keepOld = farthestPointSampling(older.map((i) => this.X[i]), limit - recent, 0).map((k) => older[k]);
    const keep = [...idxRecent, ...keepOld].sort((a, b) => a - b);
    this.X = keep.map((i) => this.X[i]); this.y = keep.map((i) => this.y[i]); this.order = keep.map((i) => this.order[i]);
  }

  optimise() {
    if (this.n < 3) return;
    this.hp = optimiseHyper(this.X, this.y, this.cfg, this.hp);
    this._F = null;
  }

  factor() {
    if (this.n === 0) return null;
    if (!this._F) this._F = factorise(this.X, this.y, this.hp, this.cfg.jitter);
    return this._F;
  }

  predict(points) {
    const F = this.factor();
    return F ? predictPoints(F, points, this.cfg.priorMean)
      : predictPoints({ n: 0, hp: this.hp }, points, this.cfg.priorMean);
  }

  grid(grid, mask) {
    const F = this.factor();
    return predictGrid(F ?? { n: 0, hp: this.hp }, grid, mask, this.cfg.priorMean);
  }

  snapshot() { return { X: this.X.map((p) => p.slice()), y: this.y.slice(), hp: { ...this.hp } }; }

  clone() {
    const g = new GaussianProcess(this.cfg);
    g.X = this.X.map((p) => p.slice()); g.y = this.y.slice(); g.order = this.order.slice();
    g.counter = this.counter; g.hp = { ...this.hp }; g.nextOptimise = this.nextOptimise;
    g.optimiseEnabled = this.optimiseEnabled;
    return g;
  }
}
