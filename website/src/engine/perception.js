// The scene graph a FLaME-Sim robot builds while it explores (release flame/perception/incremental_graph.py and
// flame_sim/environment.py _observe_here). The robot starts with the floor plan only: where the rooms are, not
// what they are or what is in them. Its camera (87 degree field of view, 5 m range) sees a room when the room's
// centre is in view with a clear line of sight, or when the robot is inside it, and sees an object when the
// object's centre is in view. A room or object joins the graph after 3 sightings from at least 2 camera poses.
// The camera updates every 0.5 m of travel or 30 degrees of turn.
//
// Walls, closed doors, open door leaves and barriers block the line of sight. Furniture does not: in the release
// the line of sight runs over the occupancy grid, which includes each object's own footprint, so no object is ever
// seen there. The object nearest the camera would hide the ones behind it at floor level, but not at the camera's
// height, so the site leaves furniture out of the check.
//
// Our laboratory has no Perception: its graph comes from the real mapping run, which covered every room.

export const CAMERA = { fovDeg: 87, rangeM: 5, updateM: 0.5, turnDeg: 30 };
export const PERSIST = { observations: 3, poses: 2 };

const angDiff = (a, b) => Math.abs(((a - b + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI);
const ccw = (a, b, c) => (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0]);
/** Do segments ab and cd cross (touching ends do not count)? */
const crosses = (a, b, c, d) => {
  const d1 = ccw(c, d, a), d2 = ccw(c, d, b), d3 = ccw(a, b, c), d4 = ccw(a, b, d);
  return ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0));
};
const objectCentre = (o) => [(o.rect[0] + o.rect[2]) / 2, (o.rect[1] + o.rect[3]) / 2];
const inRect = (r, x, y) => x >= r[0] && x <= r[2] && y >= r[1] && y <= r[3];

export class Perception {
  constructor(world) {
    this.world = world;
    this.tracks = new Map();   // 'room:Room_2' | 'object:object_7' -> { n, poses: Set, persistent, since }
    this.pose = 0;
    this.last = null;
    this.order = [];           // keys in the order they joined the graph
    this.visited = new Set();  // rooms the robot has looked around in: their contents are complete
  }

  /** Line-of-sight blockers: the walls with their open doorways cut out, closed doors, door leaves, barriers. */
  blockers() {
    const key = this.world.stateKey?.() ?? '';
    if (this._bk !== key) { this._bk = key; this._blk = this.world.obstacles().segs.map(([a, b]) => [a, b]); }
    return this._blk;
  }

  /** Is point p in the camera's view from (x, y, theta)? */
  visible(x, y, theta, p) {
    const dx = p[0] - x, dy = p[1] - y, d = Math.hypot(dx, dy);
    if (d > CAMERA.rangeM) return false;
    if (d > 1e-6 && angDiff(Math.atan2(dy, dx), theta) > (CAMERA.fovDeg * Math.PI / 180) / 2) return false;
    for (const [a, b] of this.blockers()) if (crosses([x, y], p, a, b)) return false;
    return true;
  }

  /** One camera update at pose (x, y, theta). Skipped when the robot moved < 0.5 m and turned < 30 degrees, unless forced. */
  observe(x, y, theta, { force = false } = {}) {
    if (!force && this.last && Math.hypot(x - this.last[0], y - this.last[1]) < CAMERA.updateM && angDiff(theta, this.last[2]) < CAMERA.turnDeg * Math.PI / 180) return false;
    this.last = [x, y, theta];
    this.pose += 1;
    for (const r of this.world.rooms) if (inRect(r.rect ?? r.bbox, x, y) || this.visible(x, y, theta, r.centroid)) this.see(`room:${r.id}`);
    for (const o of this.world.objects) if (this.visible(x, y, theta, objectCentre(o))) this.see(`object:${o.id}`);
    return true;
  }

  see(key) {
    const t = this.tracks.get(key) ?? { n: 0, poses: new Set(), persistent: false, since: null };
    t.n += 1; t.poses.add(this.pose);
    if (!t.persistent && t.n >= PERSIST.observations && t.poses.size >= PERSIST.poses) { t.persistent = true; t.since = this.pose; this.order.push(key); }
    this.tracks.set(key, t);
  }

  /**
   * Turn in place once, with a camera update every 15 degrees (24 in all), so everything in view is seen five or
   * six times. The robot does this where it starts and where each navigation ends; the room it stands in counts
   * as explored from then on.
   */
  lookAround(x, y, theta = 0, n = 24) {
    for (let k = 0; k < n; k++) this.observe(x, y, theta + (2 * Math.PI * k) / n, { force: true });
    const here = this.world.rooms.find((r) => inRect(r.rect ?? r.bbox, x, y));
    if (here) this.visited.add(here.id);
  }

  /** Camera updates along a driven path [[x, y], ...], facing the direction of travel. Returns the last heading. */
  follow(path, theta = null) {
    let th = theta;
    for (let i = 1; i < (path?.length ?? 0); i++) {
      const [x0, y0] = path[i - 1], [x1, y1] = path[i];
      if (x1 === x0 && y1 === y0) continue;
      th = Math.atan2(y1 - y0, x1 - x0);
      this.observe(x1, y1, th);
    }
    return th;
  }

  has(key) { return !!this.tracks.get(key)?.persistent; }
  hasRoom(id) { return this.has(`room:${id}`); }
  hasObject(id) { return this.has(`object:${id}`); }
  /** Rooms the robot has seen (persistent), in the floor plan's order. */
  rooms() { return new Set(this.world.rooms.filter((r) => this.hasRoom(r.id)).map((r) => r.id)); }
  /** Objects the robot has seen (persistent). */
  objects() { return new Set(this.world.objects.filter((o) => this.hasObject(o.id)).map((o) => o.id)); }
  observations(key) { return this.tracks.get(key)?.n ?? 0; }

  /** Plain state for the page (worker snapshot) and for tests. */
  state() { return { rooms: [...this.rooms()], objects: [...this.objects()], visited: [...this.visited], poses: this.pose, order: this.order.slice() }; }

  clone(world = this.world) {
    const p = new Perception(world);
    p.pose = this.pose; p.last = this.last && [...this.last]; p.order = this.order.slice(); p.visited = new Set(this.visited);
    for (const [k, t] of this.tracks) p.tracks.set(k, { ...t, poses: new Set(t.poses) });
    return p;
  }
}
