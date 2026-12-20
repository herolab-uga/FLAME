// The agent's spatial belief: a GP over the readings it has collected, evaluated on a
// coarse belief raster (0.2 m for the lab), plus the room/object/occupancy supports
// the hierarchical memory is cut from. Nothing here sees the ground truth.
import { poolMask, bilinear } from './core.js';
import { GaussianProcess, predictPoints } from './gp.js';
import { buildSupports, describeMemory, typeCounts } from './memory.js';

export class Belief {
  constructor(world, { factor = 2, gp = {} } = {}) {
    this.world = world;
    this.fine = world.grid;
    this.grid = world.grid.coarsen(factor);
    this.valid = poolMask(world.valid, this.fine, this.grid, 'majority');
    this.rooms = world.rooms.map((r) => {
      const m = poolMask(r.mask, this.fine, this.grid, 'majority');
      for (let k = 0; k < m.length; k++) m[k] = m[k] && this.valid[k] ? 1 : 0;
      return { id: r.id, label: r.id, name: r.name, number: r.number, mask: m };
    });
    this.objects = (world.objects || []).map((o) => ({ id: o.id, label: o.label, rect: o.rect, room: o.room }));
    this.occupancy = poolMask(world.wall, this.fine, this.grid, 'any');
    this.gp = new GaussianProcess({ optimiseMaxPoints: 100, ...gp });
    this.readings = [];
    this._raster = null;
  }

  clone(world = this.world) {
    const b = Object.create(Belief.prototype);
    Object.assign(b, this);
    b.world = world;
    b.gp = this.gp.clone();
    b.readings = this.readings.slice();
    b._raster = null;
    return b;
  }

  add(points, values) {
    for (let i = 0; i < points.length; i++) this.readings.push({ x: points[i][0], y: points[i][1], v: values[i] });
    const kept = this.gp.add(points, values);
    if (kept) this._raster = null;
    return kept;
  }

  get n() { return this.readings.length; }

  /** Posterior raster { grid, mean, variance, valid }. */
  raster() {
    if (!this._raster) {
      const { mean, variance } = this.gp.grid(this.grid, this.valid);
      this._raster = { grid: this.grid, mean, variance, valid: this.valid };
    }
    return this._raster;
  }

  varianceAtPoints(points) {
    const F = this.gp.factor();
    return predictPoints(F ?? { n: 0, hp: this.gp.hp }, points, this.gp.cfg.priorMean).variance;
  }

  meanAt(x, y) { const r = this.raster(); return bilinear(r.mean, this.grid, x, y); }
  sigmaAt(x, y) { const r = this.raster(); return Math.sqrt(Math.max(0, bilinear(r.variance, this.grid, x, y))); }

  /** Memory tokens. seen (optional): ids of the objects the robot has seen; only those get object tokens. */
  supports(cfg = {}) {
    const { seen = null, ...rest } = cfg;
    const objects = seen ? this.objects.filter((o) => seen.has(o.id)) : this.objects;
    return buildSupports(this.raster(), { rooms: this.rooms, objects, occupancy: this.occupancy }, rest);
  }

  /** Per-room belief summary (mean, σ, #readings). */
  roomStats() {
    const r = this.raster();
    return this.rooms.map((room) => {
      let n = 0, s = 0, v = 0;
      for (let k = 0; k < room.mask.length; k++) if (room.mask[k]) { n++; s += r.mean[k]; v += r.variance[k]; }
      const inRoom = this.readings.filter((p) => this.world.roomAt(p.x, p.y)?.id === room.id).length;
      return { id: room.id, name: room.name, mean: n ? s / n : NaN, sigma: n ? Math.sqrt(v / n) : NaN, readings: inRoom };
    });
  }
}

/** Memory bundle for the LLM: supports + descriptors (+ counts). */
export function memoryOf(belief, { fmt = 'full', state = 'factual', cap = 160 } = {}) {
  const supports = belief.supports({ maxTokens: cap });
  return { supports, lines: describeMemory(supports, state, fmt), counts: typeCounts(supports) };
}
