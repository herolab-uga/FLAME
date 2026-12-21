// Worlds: the physical state an agent senses. A world owns the static geometry of a
// scenario plus the mutable state an intervention edits (APs, doors, barriers,
// propagation parameters), and renders its ground-truth field through the SAME
// propagation code for factual and counterfactual states.
import { Grid, rng as makeRng } from './core.js';
import { labField, labFieldAt, labBreakdown, simField, simFieldAt, simBreakdown, MATERIAL_DB, doorLeaves } from './propagation.js';
import { loadDataset } from './assets.js';

/** Bilinear sample of a field stored on `grid` at (x, y); NaN cells are skipped. */
function sampleGrid(F, grid, x, y) {
  const fx = (x - grid.x0) / grid.res, fy = (y - grid.y0) / grid.res;
  const j0 = Math.floor(fx), i0 = Math.floor(fy), tx = fx - j0, ty = fy - i0;
  let s = 0, wsum = 0;
  for (const [di, dj, wgt] of [[0, 0, (1 - tx) * (1 - ty)], [0, 1, tx * (1 - ty)], [1, 0, (1 - tx) * ty], [1, 1, tx * ty]]) {
    const i = i0 + di, j = j0 + dj;
    if (i < 0 || j < 0 || i >= grid.ny || j >= grid.nx) continue;
    const v = F[i * grid.nx + j];
    if (Number.isFinite(v) && wgt > 0) { s += v * wgt; wsum += wgt; }
  }
  return wsum > 0 ? s / wsum : NaN;
}

export const LAB_SCENARIOS = ['undersampled', 'well-sampled', 'empty'];

function rasterLine(grid, a, b, halfWidth, fn) {
  const L = Math.hypot(b[0] - a[0], b[1] - a[1]);
  const steps = Math.max(2, Math.ceil(L / (grid.res * 0.5)));
  const r = Math.max(0, Math.round(halfWidth / grid.res));
  for (let s = 0; s <= steps; s++) {
    const t = s / steps;
    const x = a[0] + (b[0] - a[0]) * t, y = a[1] + (b[1] - a[1]) * t;
    const j0 = grid.col(x), i0 = grid.row(y);
    for (let di = -r; di <= r; di++) for (let dj = -r; dj <= r; dj++) {
      const i = i0 + di, j = j0 + dj;
      if (i >= 0 && j >= 0 && i < grid.ny && j < grid.nx) fn(i * grid.nx + j);
    }
  }
}

// =========================================================================== LAB
const WALL_HALF = 0.06;
const DOOR_LEAF_HALF = 0.03;   // half the 4 cm leaf plus its handle
const segDist = (p, a, b) => {
  const dx = b[0] - a[0], dy = b[1] - a[1], L = dx * dx + dy * dy;
  const t = L ? Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L)) : 0;
  return Math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy);
};

export class LabWorld {
  static async load(id, opts) {
    return new LabWorld(await loadDataset('data', `lab-${id}`, opts));
  }

  constructor({ meta, arrays }, shared = null) {
    this.kind = 'lab';
    this.meta = meta;
    this.id = meta.id;
    if (shared) { Object.assign(this, shared); }
    else {
      this.grid = new Grid(meta.grid);
      const n = this.grid.n;
      this.zone = new Int8Array(n);
      for (let k = 0; k < n; k++) this.zone[k] = arrays.zone[k] - 1;
      this.wall = arrays.wall; this.interior = arrays.interior; this.free = arrays.free;
      this.objOcc = arrays.objOcc;
      this.objDb = arrays.objDb;
      this.gtStored = arrays.gt; this.estStored = arrays.est ?? null; this.uncStored = arrays.unc ?? null;
      this.valid = new Uint8Array(n);
      for (let k = 0; k < n; k++) this.valid[k] = this.interior[k] && !this.wall[k] ? 1 : 0;
      this.rooms = meta.rooms.map((r) => {
        const mask = new Uint8Array(n);
        for (let k = 0; k < n; k++) mask[k] = this.zone[k] === r.zone && !this.wall[k] ? 1 : 0;
        return { ...r, label: r.id, mask };
      });
      this.objects = meta.objects.map((o) => ({ ...o, rect: [o.bmin[0], o.bmin[1], o.bmax[0], o.bmax[1]], room: o.room ? `Room_${o.room}` : null }));
      const P = arrays.measP, Y = arrays.measY;
      this.precollection = { P: Array.from({ length: Y.length }, (_, i) => [P[2 * i], P[2 * i + 1]]), y: Array.from(Y) };
      // where the robot starts: the published package keeps only the first pose of the capture (`start`)
      const C = arrays.camXY;
      this.slam = meta.start ? [meta.start.slice(0, 2)] : C ? Array.from({ length: C.length / 2 }, (_, i) => [C[2 * i], C[2 * i + 1]]) : [];
    }
    const ph = meta.physics;
    this.phys = {
      pTx: ph.pTx, pl0: ph.pl0, n: ph.n, apHeight: ph.apHeight, reflFloorDb: ph.reflFloorDb,
      reflLossDb: ph.reflLossDb, bounds: ph.bounds, wallDbPerM: ph.wallDbPerM, doorDbPerM: ph.doorDbPerM ?? 20,
      measNoiseDb: ph.measNoiseDb,
    };
    this.aps = meta.aps.map((a) => ({ id: a.id, x: a.xy[0], y: a.xy[1], pTx: ph.pTx, on: true }));
    this.doors = meta.openings.filter((d) => d.kind === 'door').map((d) => ({ ...d, open: true }));
    this.barriers = [];
    this._cache = new Map();
    this._baseKey ??= this.stateKey();   // the lab as recorded; edits change the key
  }

  get title() { return this.meta.title; }

  /** True while the world is the lab as recorded (no edits): its field is the stored ground truth. */
  get recorded() { return !!this.gtStored && this.stateKey() === this._baseKey; }

  /** Shallow structural copy with independent mutable state (counterfactual worlds). */
  clone() {
    const w = new LabWorld({ meta: this.meta, arrays: null }, {
      grid: this.grid, zone: this.zone, wall: this.wall, interior: this.interior, free: this.free,
      objOcc: this.objOcc, objDb: this.objDb, gtStored: this.gtStored, estStored: this.estStored,
      uncStored: this.uncStored, valid: this.valid, rooms: this.rooms, objects: this.objects,
      precollection: this.precollection, slam: this.slam, _baseKey: this._baseKey,
    });
    w.phys = { ...this.phys };
    w.aps = this.aps.map((a) => ({ ...a }));
    w.doors = this.doors.map((d) => ({ ...d }));
    w.barriers = this.barriers.map((b) => ({ ...b, a: b.a.slice(), b: b.b.slice() }));
    return w;
  }

  stateKey() {
    return JSON.stringify([this.aps.map((a) => [a.x.toFixed(3), a.y.toFixed(3), a.pTx, a.on]),
      this.doors.map((d) => d.open), this.barriers, this.phys.n, this.phys.wallDbPerM]);
  }

  /** Attenuation raster (dB per metre): walls, furniture, closed doors, barriers. */
  dbGrid() {
    const { n } = this.grid, out = new Float32Array(n);
    const wDb = this.phys.wallDbPerM;
    for (let k = 0; k < n; k++) out[k] = this.wall[k] ? wDb : this.objDb[k];
    for (const d of this.doors) if (!d.open) for (const c of d.cells) out[c] = Math.max(out[c], this.phys.doorDbPerM);
    for (const b of this.barriers) rasterLine(this.grid, b.a, b.b, b.halfWidth ?? 0.06, (c) => { out[c] = Math.max(out[c], b.dbPerM); });
    return out;
  }

  /** Traversable cells for the planner (closed doors and barriers block). */
  nav() {
    const key = 'nav:' + JSON.stringify([this.doors.map((d) => d.open), this.barriers]);
    if (this._cache.has(key)) return this._cache.get(key);
    const m = this.free.slice();
    for (const d of this.doors) if (!d.open) for (const c of d.cells) m[c] = 0;
    for (const b of this.barriers) rasterLine(this.grid, b.a, b.b, 0.15, (c) => { m[c] = 0; });
    this._cache.set(key, m);
    return m;
  }

  physicsInput() { return { grid: this.grid, db: this.dbGrid(), aps: this.aps, phys: this.phys, wall: this.wall }; }

  /** Ground-truth field (dBm) on the fine grid: the stored lab ground truth for the lab as recorded;
   *  an edited lab (counterfactual) is re-rendered with the propagation model. */
  truth({ samples = 'fine', grid = this.grid, mask = null } = {}) {
    if (this.recorded && grid.nx === this.grid.nx && grid.ny === this.grid.ny) {
      if (!this._gtField) { const F = new Float32Array(this.grid.n).fill(NaN); for (let k = 0; k < F.length; k++) if (this.interior[k] && Number.isFinite(this.gtStored[k])) F[k] = this.gtStored[k]; this._gtField = F; }
      return this._gtField;
    }
    const key = `truth:${samples}:${grid.res}:${grid.x0}:${mask ? 'm' : ''}:${this.stateKey()}`;
    if (this._cache.has(key)) return this._cache.get(key);
    const inp = this.physicsInput();
    const msk = mask ?? (grid === this.grid ? this.interior : null);
    const F = labField({ ...inp, evalGrid: grid, samples, mask: msk });
    this._cache.set(key, F);
    if (this._cache.size > 24) this._cache.delete(this._cache.keys().next().value);
    return F;
  }

  /** Field value at a point: sampled from the stored ground truth for the lab as recorded. */
  fieldAt(x, y) {
    if (this.recorded) { const v = sampleGrid(this.gtStored, this.grid, x, y); if (Number.isFinite(v)) return v; }
    return labFieldAt(x, y, this.physicsInput());
  }

  reading(x, y, rand) { return this.fieldAt(x, y) + (rand ? rand.normal(0, this.phys.measNoiseDb) : 0); }

  breakdown(x, y, apIndex = 0) {
    const inp = this.physicsInput();
    return labBreakdown(x, y, this.aps[apIndex], inp);
  }

  roomAt(x, y) {
    const z = this.zone[this.grid.idx(x, y)];
    return this.rooms.find((r) => r.zone === z) ?? null;
  }

  /** Nearest room to a point (by zone, else by centroid). */
  nearestRoom(x, y) {
    return this.roomAt(x, y) ?? this.rooms.reduce((a, b) => (Math.hypot(b.centroid[0] - x, b.centroid[1] - y) < Math.hypot(a.centroid[0] - x, a.centroid[1] - y) ? b : a));
  }
}

// =========================================================================== SIM
/** A FLaME-Sim scene (release generator) rendered with the paper's Eq. 22–25. */
export class SimWorld {
  static async load(id, opts) { return new SimWorld(await loadDataset('data', id, opts)); }

  constructor({ meta, arrays }) {
    this.kind = 'sim';
    this.meta = meta; this.id = meta.id;
    this.scene = JSON.parse(JSON.stringify(meta.scene));
    this.scene.barriers = [];
    this.grid = new Grid(meta.grid);
    this.fieldStored = arrays?.field ?? null;
    const g = this.grid, n = g.n;
    const names = Object.keys(this.scene.rooms).sort((a, b) => Number(a.split('_')[1]) - Number(b.split('_')[1]));
    this.zone = new Int8Array(n).fill(-1);
    this.rooms = names.map((name, zi) => {
      const [x0, y0, x1, y1] = this.scene.rooms[name].rect;
      const mask = new Uint8Array(n);
      for (let i = 0; i < g.ny; i++) for (let j = 0; j < g.nx; j++) {
        const x = g.x(j), y = g.y(i);
        if (x >= x0 && x <= x1 && y >= y0 && y <= y1) { mask[i * g.nx + j] = 1; this.zone[i * g.nx + j] = zi; }
      }
      const num = Number(name.split('_')[1]);
      return { zone: zi, number: num, id: name, label: name, name: this.scene.rooms[name].room_type,
        rect: [x0, y0, x1, y1], centroid: [(x0 + x1) / 2, (y0 + y1) / 2], bbox: [x0, y0, x1, y1],
        area: (x1 - x0) * (y1 - y0), mask };
    });
    this.valid = new Uint8Array(n);
    for (let k = 0; k < n; k++) this.valid[k] = this.zone[k] >= 0 ? 1 : 0;
    this.interior = this.valid;
    this.objects = this.scene.objects.map((o) => {
      const [px, py] = o.position, [sx, sy] = o.size;
      return { id: o.object_id, label: o.category, material: o.material, rect: [px - sx / 2, py - sy / 2, px + sx / 2, py + sy / 2], room: o.room };
    });
    this.phys = { measNoiseDb: this.scene.noise_std_db ?? 2 };
    this._cache = new Map();
  }

  /** Floor mask (inside a room) on any grid, e.g. a refined display grid. */
  validOn(grid) {
    if (grid === this.grid) return this.valid;
    const key = `valid:${grid.res}:${grid.x0}:${grid.y0}:${grid.nx}`;
    if (this._cache.has(key)) return this._cache.get(key);
    const m = new Uint8Array(grid.n);
    for (const name of Object.keys(this.scene.rooms)) {
      const [x0, y0, x1, y1] = this.scene.rooms[name].rect;
      const j0 = Math.max(0, Math.ceil((x0 - grid.x0) / grid.res - 1e-9)), j1 = Math.min(grid.nx - 1, Math.floor((x1 - grid.x0) / grid.res + 1e-9));
      const i0 = Math.max(0, Math.ceil((y0 - grid.y0) / grid.res - 1e-9)), i1 = Math.min(grid.ny - 1, Math.floor((y1 - grid.y0) / grid.res + 1e-9));
      for (let i = i0; i <= i1; i++) m.fill(1, i * grid.nx + j0, i * grid.nx + j1 + 1);
    }
    this._cache.set(key, m);
    return m;
  }

  /** Ground-truth field on a k-times finer display grid: { field, grid, valid }. */
  truthFine(k = 3) {
    const grid = this.grid.refine(k), valid = this.validOn(grid);
    return { field: this.truth({ grid, mask: valid }), grid, valid };
  }

  get title() { return `FLaME-Sim ${this.meta.level} · seed ${this.meta.seed}`; }
  get aps() { return this.scene.sources.map((s) => ({ id: s.source_id, x: s.position[0], y: s.position[1], pTx: s.power_dbm, on: s.on !== false, n: s.path_loss_exponent })); }
  get doors() { return this.scene.doors.map((d) => ({ id: d.door_id, open: d.is_open, segment: d.segment, rooms: d.rooms, material: d.material })); }

  clone() {
    const w = Object.create(SimWorld.prototype);
    Object.assign(w, this);
    w.scene = JSON.parse(JSON.stringify(this.scene));
    w._cache = new Map();
    return w;
  }

  stateKey() { return JSON.stringify([this.scene.sources, this.scene.doors.map((d) => d.is_open), this.scene.barriers, this.scene.walls.map((w) => w.material)]); }

  /**
   * What the robot's body must stay clear of: wall pieces (open doorways cut out), barriers and furniture
   * footprints. Walls are drawn WALL_HALF either side of their line (src/three/home.js WALL_T = 0.12 m).
   */
  obstacles() {
    const key = 'obs:' + this.stateKey();
    if (this._cache.has(key)) return this._cache.get(key);
    const segs = [], open = this.scene.doors.filter((d) => d.is_open).map((d) => d.segment);
    for (const w of this.scene.walls) {
      const [a, b] = w.segment, dx = b[0] - a[0], dy = b[1] - a[1], L2 = dx * dx + dy * dy;
      if (!L2) continue;
      const t = (p) => ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L2;
      const cuts = open.filter(([c, d]) => segDist(c, a, b) < 0.08 && segDist(d, a, b) < 0.08).map(([c, d]) => [Math.min(t(c), t(d)), Math.max(t(c), t(d))]).sort((u, v) => u[0] - v[0]);
      const at = (u) => [a[0] + dx * u, a[1] + dy * u];
      let u0 = 0;
      for (const [c0, c1] of cuts) { if (c0 > u0) segs.push([at(u0), at(Math.min(1, c0)), WALL_HALF]); u0 = Math.max(u0, c1); }
      if (u0 < 1) segs.push([at(Math.max(0, u0)), b, WALL_HALF]);
    }
    for (const r of this.scene.barriers) segs.push([r.segment[0], r.segment[1], WALL_HALF]);
    // the leaf of each open door, where src/three/home.js draws it (doorLeaves), so a route goes round it
    for (const { hinge: h, angle, length: L } of doorLeaves(this.scene).values()) {
      const c = Math.cos(angle), s = Math.sin(angle);
      segs.push([[h[0] + c * 0.015, h[1] + s * 0.015], [h[0] + c * (L - 0.015), h[1] + s * (L - 0.015)], DOOR_LEAF_HALF]);
    }
    const out = { segs, rects: this.objects.map((o) => o.rect) };
    this._cache.set(key, out);
    return out;
  }

  /** Distance in metres from (x, y) to the nearest obstacle surface (negative inside one). */
  clearanceAt(x, y) {
    const { segs, rects } = this.obstacles();
    let d = Infinity;
    for (const [a, b, h] of segs) d = Math.min(d, segDist([x, y], a, b) - h);
    for (const r of rects) {
      const ex = Math.max(r[0] - x, 0, x - r[2]), ey = Math.max(r[1] - y, 0, y - r[3]);
      d = Math.min(d, ex || ey ? Math.hypot(ex, ey) : -Math.min(x - r[0], r[2] - x, y - r[1], r[3] - y));
    }
    return d;
  }

  /** clearanceAt() at every cell centre of the planning grid. */
  clearance() {
    const key = 'clear:' + this.stateKey();
    if (this._cache.has(key)) return this._cache.get(key);
    const g = this.grid, c = new Float32Array(g.n).fill(-1);
    for (let i = 0; i < g.ny; i++) for (let j = 0; j < g.nx; j++) if (this.valid[i * g.nx + j]) c[i * g.nx + j] = this.clearanceAt(g.x(j), g.y(i));
    this._cache.set(key, c);
    return c;
  }

  /** Wall raster for display/planning (thickness ≈ 1 cell), doors cut out when open. */
  wallRaster() {
    const key = 'walls:' + JSON.stringify(this.scene.doors.map((d) => d.is_open));
    if (this._cache.has(key)) return this._cache.get(key);
    const m = new Uint8Array(this.grid.n);
    for (const w of this.scene.walls) rasterLine(this.grid, w.segment[0], w.segment[1], 0.05, (c) => { m[c] = 1; });
    for (const d of this.scene.doors) if (d.is_open) rasterLine(this.grid, d.segment[0], d.segment[1], 0.06, (c) => { m[c] = 0; });
    for (const b of this.scene.barriers) rasterLine(this.grid, b.segment[0], b.segment[1], 0.05, (c) => { m[c] = 1; });
    this._cache.set(key, m);
    return m;
  }
  get wall() { return this.wallRaster(); }

  nav() {
    const key = 'nav:' + this.stateKey();
    if (this._cache.has(key)) return this._cache.get(key);
    const g = this.grid, wall = this.wallRaster();
    const m = new Uint8Array(g.n);
    for (let k = 0; k < g.n; k++) m[k] = this.valid[k] && !wall[k] ? 1 : 0;
    for (const o of this.objects) {
      const [x0, y0, x1, y1] = o.rect;
      for (let i = 0; i < g.ny; i++) for (let j = 0; j < g.nx; j++) {
        const x = g.x(j), y = g.y(i);
        if (x >= x0 - 0.1 && x <= x1 + 0.1 && y >= y0 - 0.1 && y <= y1 + 0.1) m[i * g.nx + j] = 0;
      }
    }
    // inflate walls by one cell for the robot body, but never close a doorway completely
    const out = m.slice();
    for (let i = 1; i < g.ny - 1; i++) for (let j = 1; j < g.nx - 1; j++) {
      const k = i * g.nx + j;
      if (m[k] && (wall[k - 1] || wall[k + 1] || wall[k - g.nx] || wall[k + g.nx])) out[k] = 0;
    }
    this._cache.set(key, out);
    return out;
  }
  get free() { return this.nav(); }

  truth({ grid = this.grid, mask = null } = {}) {
    const key = `truth:${grid.res}:${grid.x0}:${mask ? 'm' : ''}:${this.stateKey()}`;
    if (this._cache.has(key)) return this._cache.get(key);
    const F = simField(this.scene, grid, mask ?? (grid === this.grid ? this.valid : null));
    this._cache.set(key, F);
    return F;
  }

  fieldAt(x, y) { return simFieldAt([[x, y]], this.scene)[0]; }
  reading(x, y, rand) { return this.fieldAt(x, y) + (rand ? rand.normal(0, this.phys.measNoiseDb) : 0); }
  breakdown(x, y) { return simBreakdown(x, y, this.scene); }
  roomAt(x, y) { const z = this.zone[this.grid.idx(x, y)]; return this.rooms.find((r) => r.zone === z) ?? null; }
  nearestRoom(x, y) { return this.roomAt(x, y) ?? this.rooms[0]; }
  get materials() { return MATERIAL_DB; }
}

// ============================================================== SIMULATED HOME
/** The FLaME-Sim home (seed 4, complex) + the recorded Qwen episode (replay only). */
export class TraceWorld {
  static async load(opts) { return new TraceWorld(await loadDataset('traces', 'sim-home', opts)); }

  constructor({ meta, arrays }) {
    this.kind = 'trace';
    this.meta = meta; this.id = meta.id;
    this.grid = new Grid(meta.grid);
    const n = this.grid.n;
    this.zone = new Int8Array(n);
    for (let k = 0; k < n; k++) this.zone[k] = arrays.zone[k] - 1;
    this.wall = arrays.wall; this.interior = arrays.interior; this.free = arrays.free;
    this.gtStored = arrays.gt;
    this.valid = new Uint8Array(n);
    for (let k = 0; k < n; k++) this.valid[k] = this.interior[k] && !this.wall[k] ? 1 : 0;
    this.rooms = meta.rooms.map((r) => {
      const mask = new Uint8Array(n);
      for (let k = 0; k < n; k++) mask[k] = this.zone[k] === r.zone && !this.wall[k] ? 1 : 0;
      return { ...r, label: r.id, mask };
    });
    this.objects = [];
    this.aps = meta.aps.map((a) => ({ id: a.id, x: a.xy[0], y: a.xy[1], on: true }));
    this.trace = meta.trace;
    const P = arrays.path;
    this.path = Array.from({ length: P.length / 2 }, (_, i) => [P[2 * i], P[2 * i + 1]]);
    this.take = Array.from(arrays.take);
    this.readings = Array.from(arrays.readings);
    this.phys = { measNoiseDb: meta.trace.receiverNoiseDb };
  }
  get title() { return this.meta.title; }
  truth() { return this.gtStored; }
  nav() { return this.free; }
  roomAt(x, y) { const z = this.zone[this.grid.idx(x, y)]; return this.rooms.find((r) => r.zone === z) ?? null; }
}

export async function loadWorld(id, opts) {
  if (LAB_SCENARIOS.includes(id)) return LabWorld.load(id, opts);
  if (id === 'sim-home') return TraceWorld.load(opts);
  return SimWorld.load(id, opts);
}

export { makeRng };
