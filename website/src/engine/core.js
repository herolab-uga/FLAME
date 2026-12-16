// Numerical core shared by every engine module: seeded RNG, grid geometry,
// morphology on boolean rasters, quantiles and dense Cholesky algebra.
// Pure functions, no DOM — runs in the page, in the Web Worker and in Node tests.

// ----------------------------------------------------------------- RNG ----
/** Mulberry32: small, fast, seedable PRNG returning floats in [0, 1). */
export function rng(seed = 1) {
  let a = seed >>> 0;
  const next = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare = null;
  next.normal = (mu = 0, sd = 1) => {
    if (spare !== null) { const v = spare; spare = null; return mu + sd * v; }
    let u = 0, v = 0;
    while (u <= 1e-12) u = next();
    v = next();
    const m = Math.sqrt(-2 * Math.log(u));
    spare = m * Math.sin(2 * Math.PI * v);
    return mu + sd * m * Math.cos(2 * Math.PI * v);
  };
  next.int = (n) => Math.floor(next() * n);
  return next;
}

/** numpy-compatible rounding (round half to even). */
export function rint(x) {
  const r = Math.round(x);
  if (Math.abs(x - Math.trunc(x)) === 0.5) return 2 * Math.round(x / 2);
  return r;
}

export const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
export const lerp = (a, b, t) => a + (b - a) * t;

// ---------------------------------------------------------------- grid ----
/** Regular raster: cell (i = row along y, j = col along x) centred at x0 + j*res, y0 + i*res. */
export class Grid {
  constructor({ x0, y0, res, nx, ny, xs = null, ys = null }) {
    Object.assign(this, { x0, y0, res, nx, ny });
    this.n = nx * ny;
    // exact per-cell coordinates when the exporter supplied them (numpy.arange parity)
    this.xs = xs && xs.length === nx ? Float64Array.from(xs) : null;
    this.ys = ys && ys.length === ny ? Float64Array.from(ys) : null;
  }
  x(j) { return this.x0 + j * this.res; }
  y(i) { return this.y0 + i * this.res; }
  col(x) { return clamp(rint((x - this.x0) / this.res), 0, this.nx - 1); }
  row(y) { return clamp(rint((y - this.y0) / this.res), 0, this.ny - 1); }
  idx(x, y) { return this.row(y) * this.nx + this.col(x); }
  inside(x, y) {
    const j = Math.round((x - this.x0) / this.res), i = Math.round((y - this.y0) / this.res);
    return i >= 0 && j >= 0 && i < this.ny && j < this.nx;
  }
  get width() { return this.nx * this.res; }
  get height() { return this.ny * this.res; }
  /** A finer grid over the same cells: each cell split into k x k sub-cells (display resolution). */
  refine(k) {
    if (k <= 1) return this;
    return new Grid({ x0: this.x0 - this.res / 2 + this.res / (2 * k), y0: this.y0 - this.res / 2 + this.res / (2 * k),
      res: this.res / k, nx: this.nx * k, ny: this.ny * k });
  }
  /** A coarser grid covering the same extent (factor k). */
  coarsen(k) {
    return new Grid({ x0: this.x0 + (k - 1) * this.res / 2, y0: this.y0 + (k - 1) * this.res / 2,
      res: this.res * k, nx: Math.ceil(this.nx / k), ny: Math.ceil(this.ny / k) });
  }
}

/** Nearest-cell resample of a raster from grid a onto grid b. */
export function resample(src, ga, gb, Out = Float32Array) {
  const out = new Out(gb.n);
  for (let i = 0; i < gb.ny; i++) {
    const si = ga.row(gb.y(i));
    for (let j = 0; j < gb.nx; j++) out[i * gb.nx + j] = src[si * ga.nx + ga.col(gb.x(j))];
  }
  return out;
}

/** Fraction-of-cells pooling of a mask onto a coarser grid ("any" or majority). */
export function poolMask(mask, ga, gb, mode = 'majority') {
  const out = new Uint8Array(gb.n);
  const cnt = new Float32Array(gb.n), tot = new Float32Array(gb.n);
  for (let i = 0; i < ga.ny; i++) {
    const bi = gb.row(ga.y(i));
    for (let j = 0; j < ga.nx; j++) {
      const b = bi * gb.nx + gb.col(ga.x(j));
      tot[b] += 1; if (mask[i * ga.nx + j]) cnt[b] += 1;
    }
  }
  for (let k = 0; k < gb.n; k++) out[k] = mode === 'any' ? (cnt[k] > 0 ? 1 : 0) : (cnt[k] * 2 >= tot[k] && cnt[k] > 0 ? 1 : 0);
  return out;
}

/** Bilinear sample of a raster at world (x, y). */
export function bilinear(F, g, x, y) {
  const fx = clamp((x - g.x0) / g.res, 0, g.nx - 1), fy = clamp((y - g.y0) / g.res, 0, g.ny - 1);
  const j0 = Math.floor(fx), i0 = Math.floor(fy);
  const j1 = Math.min(j0 + 1, g.nx - 1), i1 = Math.min(i0 + 1, g.ny - 1);
  const tx = fx - j0, ty = fy - i0;
  const a = F[i0 * g.nx + j0], b = F[i0 * g.nx + j1], c = F[i1 * g.nx + j0], d = F[i1 * g.nx + j1];
  return (1 - ty) * ((1 - tx) * a + tx * b) + ty * ((1 - tx) * c + tx * d);
}

// ---------------------------------------------------------- morphology ----
export function dilate(mask, nx, ny, ry, rx = ry) {
  const out = new Uint8Array(mask.length);
  for (let i = 0; i < ny; i++) for (let j = 0; j < nx; j++) {
    if (!mask[i * nx + j]) continue;
    for (let di = -ry; di <= ry; di++) {
      const ii = i + di; if (ii < 0 || ii >= ny) continue;
      for (let dj = -rx; dj <= rx; dj++) {
        const jj = j + dj; if (jj < 0 || jj >= nx) continue;
        out[ii * nx + jj] = 1;
      }
    }
  }
  return out;
}

export function erode(mask, nx, ny, ry, rx = ry) {
  const inv = new Uint8Array(mask.length);
  for (let k = 0; k < mask.length; k++) inv[k] = mask[k] ? 0 : 1;
  const d = dilate(inv, nx, ny, ry, rx);
  for (let k = 0; k < mask.length; k++) d[k] = d[k] ? 0 : 1;
  return d;
}

/** 4-connected components. Returns { labels: Int32Array, count }. */
export function components(mask, nx, ny) {
  const labels = new Int32Array(mask.length);
  let current = 0;
  const stack = [];
  for (let s = 0; s < mask.length; s++) {
    if (!mask[s] || labels[s]) continue;
    current += 1;
    labels[s] = current; stack.push(s);
    while (stack.length) {
      const c = stack.pop();
      const i = (c / nx) | 0, j = c - i * nx;
      if (i > 0) { const q = c - nx; if (mask[q] && !labels[q]) { labels[q] = current; stack.push(q); } }
      if (i < ny - 1) { const q = c + nx; if (mask[q] && !labels[q]) { labels[q] = current; stack.push(q); } }
      if (j > 0) { const q = c - 1; if (mask[q] && !labels[q]) { labels[q] = current; stack.push(q); } }
      if (j < nx - 1) { const q = c + 1; if (mask[q] && !labels[q]) { labels[q] = current; stack.push(q); } }
    }
  }
  return { labels, count: current };
}

/** Euclidean distance (in cells) to the nearest set cell — two-pass chamfer (3-4) approximation. */
export function distanceTo(mask, nx, ny) {
  const INF = 1e9, d = new Float32Array(mask.length);
  for (let k = 0; k < d.length; k++) d[k] = mask[k] ? 0 : INF;
  const a = 1, b = Math.SQRT2;
  for (let i = 0; i < ny; i++) for (let j = 0; j < nx; j++) {
    const k = i * nx + j; let v = d[k];
    if (j > 0) v = Math.min(v, d[k - 1] + a);
    if (i > 0) { v = Math.min(v, d[k - nx] + a); if (j > 0) v = Math.min(v, d[k - nx - 1] + b); if (j < nx - 1) v = Math.min(v, d[k - nx + 1] + b); }
    d[k] = v;
  }
  for (let i = ny - 1; i >= 0; i--) for (let j = nx - 1; j >= 0; j--) {
    const k = i * nx + j; let v = d[k];
    if (j < nx - 1) v = Math.min(v, d[k + 1] + a);
    if (i < ny - 1) { v = Math.min(v, d[k + nx] + a); if (j < nx - 1) v = Math.min(v, d[k + nx + 1] + b); if (j > 0) v = Math.min(v, d[k + nx - 1] + b); }
    d[k] = v;
  }
  return d;
}

// ------------------------------------------------------------ statistics ----
/** numpy.quantile with the default 'linear' method. */
export function quantile(values, q) {
  const a = Float64Array.from(values).sort();
  if (!a.length) return NaN;
  const pos = (a.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos);
  return a[lo] + (a[hi] - a[lo]) * (pos - lo);
}

export function median(values) { return quantile(values, 0.5); }

export function meanOf(values) { let s = 0; for (const v of values) s += v; return values.length ? s / values.length : NaN; }

// --------------------------------------------------------- linear algebra ----
/** In-place lower Cholesky of a symmetric n×n matrix stored row-major in a Float64Array. Returns false if not PD. */
export function cholesky(A, n) {
  for (let j = 0; j < n; j++) {
    let s = A[j * n + j];
    for (let k = 0; k < j; k++) s -= A[j * n + k] * A[j * n + k];
    if (!(s > 0)) return false;
    const d = Math.sqrt(s);
    A[j * n + j] = d;
    for (let i = j + 1; i < n; i++) {
      let t = A[i * n + j];
      for (let k = 0; k < j; k++) t -= A[i * n + k] * A[j * n + k];
      A[i * n + j] = t / d;
    }
    for (let k = j + 1; k < n; k++) A[j * n + k] = 0;
  }
  return true;
}

/** Solve L x = b (forward). */
export function forward(L, n, b, out = new Float64Array(n)) {
  for (let i = 0; i < n; i++) {
    let s = b[i];
    const row = i * n;
    for (let k = 0; k < i; k++) s -= L[row + k] * out[k];
    out[i] = s / L[row + i];
  }
  return out;
}

/** Solve L^T x = b (backward). */
export function backward(L, n, b, out = new Float64Array(n)) {
  for (let i = n - 1; i >= 0; i--) {
    let s = b[i];
    for (let k = i + 1; k < n; k++) s -= L[k * n + i] * out[k];
    out[i] = s / L[i * n + i];
  }
  return out;
}

/** Farthest point sampling, numpy-free port of geometry.farthest_point_sampling (seeded start). */
export function farthestPointSampling(pts, k, start = 0) {
  const n = pts.length;
  if (k >= n) return [...Array(n).keys()];
  const idx = [start];
  const d = new Float64Array(n);
  for (let i = 0; i < n; i++) d[i] = Math.hypot(pts[i][0] - pts[start][0], pts[i][1] - pts[start][1]);
  while (idx.length < k) {
    let best = 0, bv = -1;
    for (let i = 0; i < n; i++) if (d[i] > bv) { bv = d[i]; best = i; }
    idx.push(best);
    for (let i = 0; i < n; i++) d[i] = Math.min(d[i], Math.hypot(pts[i][0] - pts[best][0], pts[i][1] - pts[best][1]));
  }
  return idx;
}
