// The lab in 3-D without its scan: the mapped floor plan and the mapped objects of the reduced lab
// package. Walls are extruded from the wall raster with a smooth outline and cut at the section height
// of the FLaME-Sim homes; every mapped object gets a stock CC0 model of its class, sized and turned to
// its box. The building stands at an angle to the map axes, so boxes are solved for that angle first.
// This file is appearance only: the field and the planner use the rasters.
import { THREE } from './stage.js';
import { manifest, surface, mats, rbox, cyl, put, loadModel, shadowed, redraws, WALL_H } from './home.js';

const W = (x, y, h = 0) => new THREE.Vector3(x, h, -y);

// ---------------------------------------------------------------- rasters ----
function blur(S, nx, ny, sigma) {
  const r = Math.ceil(3 * sigma), K = Array.from({ length: 2 * r + 1 }, (_, i) => Math.exp(-((i - r) ** 2) / (2 * sigma * sigma)));
  const sum = K.reduce((a, b) => a + b, 0), T = new Float32Array(S.length), O = new Float32Array(S.length);
  for (let i = 0; i < ny; i++) for (let j = 0; j < nx; j++) { let v = 0; for (let k = -r; k <= r; k++) { const q = j + k; if (q >= 0 && q < nx) v += K[k + r] * S[i * nx + q]; } T[i * nx + j] = v / sum; }
  for (let i = 0; i < ny; i++) for (let j = 0; j < nx; j++) { let v = 0; for (let k = -r; k <= r; k++) { const q = i + k; if (q >= 0 && q < ny) v += K[k + r] * T[q * nx + j]; } O[i * nx + j] = v / sum; }
  return O;
}
function dilate(M, nx, ny, r) {
  const O = new Uint8Array(M.length);
  for (let i = 0; i < ny; i++) for (let j = 0; j < nx; j++) if (M[i * nx + j]) for (let a = -r; a <= r; a++) for (let b = -r; b <= r; b++) {
    if (a * a + b * b > r * r + 0.5) continue;
    const p = i + a, q = j + b; if (p >= 0 && q >= 0 && p < ny && q < nx) O[p * nx + q] = 1;
  }
  return O;
}

/** The region S > t of a node grid: vertices (grid units), triangles, and its outline (inside on the left). */
export function isoRegion(S, nx, ny, t) {
  const P = [], I = [], O = [], node = new Int32Array(nx * ny).fill(-1), edge = new Map();
  const at = (j, i) => { const k = i * nx + j; if (node[k] < 0) { node[k] = P.length / 2; P.push(j, i); } return node[k]; };
  const cross = (j0, i0, j1, i1) => {   // shared by the two cells that meet at this grid edge
    if (i1 < i0 || (i1 === i0 && j1 < j0)) [j0, i0, j1, i1] = [j1, i1, j0, i0];
    const key = (i0 * nx + j0) * 2 + (i1 > i0 ? 1 : 0);
    let v = edge.get(key);
    if (v === undefined) {
      const a = S[i0 * nx + j0], b = S[i1 * nx + j1], f = (t - a) / (b - a);
      v = P.length / 2; P.push(j0 + (j1 - j0) * f, i0 + (i1 - i0) * f); edge.set(key, v);
    }
    return v;
  };
  for (let i = 0; i < ny - 1; i++) for (let j = 0; j < nx - 1; j++) {
    const c = [[j, i], [j + 1, i], [j + 1, i + 1], [j, i + 1]], q = c.map(([a, b]) => S[b * nx + a] > t);
    if (!q[0] && !q[1] && !q[2] && !q[3]) continue;
    const poly = [], ev = [];
    for (let e = 0; e < 4; e++) {
      const n = (e + 1) % 4;
      if (q[e]) poly.push(at(...c[e]));
      if (q[e] !== q[n]) { const v = cross(...c[e], ...c[n]); poly.push(v); ev.push([v, q[e]]); }
    }
    for (let k = 1; k < poly.length - 1; k++) I.push(poly[0], poly[k], poly[k + 1]);
    ev.forEach(([v, leaves], k) => { if (leaves) O.push(v, ev[(k + 1) % ev.length][0]); });
  }
  return { P, I, O };
}

/** Main direction of the walls, in (-45°, 45°], from the gradients of the smoothed wall raster. */
export function wallAngle(S, nx, ny) {
  let c = 0, s = 0;
  for (let i = 1; i < ny - 1; i++) for (let j = 1; j < nx - 1; j++) {
    const gx = S[i * nx + j + 1] - S[i * nx + j - 1], gy = S[(i + 1) * nx + j] - S[(i - 1) * nx + j], g = Math.hypot(gx, gy);
    if (g < 0.05) continue;
    const a = 4 * Math.atan2(gy, gx); c += g * Math.cos(a); s += g * Math.sin(a);
  }
  return Math.atan2(s, c) / 4;
}

// --------------------------------------------------------------- furniture ----
// class -> stock model, range of the long and the short side, height (metres)
const KINDS = {
  desk: { model: 'desk', w: [1.0, 1.9], d: [0.6, 0.9], h: 0.75, wall: true },
  table: { model: 'dining table', w: [1.1, 2.8], d: [0.7, 1.9], h: 0.75 },
  cabinet: { model: 'dresser', w: [0.7, 1.2], d: [0.42, 0.62], h: 1.08, wall: true },
  shelf: { model: 'bookshelf', w: [0.8, 1.4], d: [0.35, 0.55], h: 1.6, wall: true },
  chair: { model: 'chair', w: [0.44, 0.52], d: [0.5, 0.6], h: 0.92, seat: true },
  'office chair': { model: 'office chair', w: [0.62, 0.72], d: [0.66, 0.78], h: 0.95, seat: true },
  box: { model: 'cardboard boxes', w: [0.4, 0.6], d: [0.3, 0.5], h: 0.36, loose: true },
};
const SCREENS = new Set(['tv', 'television', 'computer screen']);

function screen() {
  const p = mats(), g = new THREE.Group();
  put(g, rbox(0.24, 0.015, 0.18, p.dark, 0.006), 0, 0.008, 0);
  put(g, cyl(0.016, 0.12, p.dark, 10), 0, 0.07, -0.02);
  put(g, rbox(0.6, 0.36, 0.028, p.dark, 0.008), 0, 0.3, 0);
  put(g, new THREE.Mesh(new THREE.PlaneGeometry(0.57, 0.33), p.glass), 0, 0.3, 0.0155);
  return shadowed(g);
}
function bin() { const p = mats(), g = new THREE.Group(); put(g, cyl(0.17, 0.52, p.dark, 24), 0, 0.26, 0); put(g, cyl(0.15, 0.005, p.glass, 24), 0, 0.523, 0); return shadowed(g); }
function crate(w, h, d, m, r) { const g = new THREE.Group(); put(g, rbox(w, h, d, m, r), 0, h / 2, 0); return shadowed(g); }

/**
 * Sides and heading of an object from its axis-aligned box [a, b]: the box of a w x d rectangle turned by
 * the building's angle is a = w|cos| + d|sin|, b = w|sin| + d|cos|; the best fit within the class's range wins.
 */
export function solveBox(a, b, phi, K) {
  let best = null;
  for (const q of [0, 1]) {
    const al = phi + q * Math.PI / 2, c = Math.abs(Math.cos(al)), s = Math.abs(Math.sin(al));
    for (let i = 0; i <= 10; i++) for (let j = 0; j <= 6; j++) {
      const w = K.w[0] + (K.w[1] - K.w[0]) * i / 10, d = K.d[0] + (K.d[1] - K.d[0]) * j / 6;
      const e = (w * c + d * s - a) ** 2 + (w * s + d * c - b) ** 2;
      if (!best || e < best.e) best = { e, w, d, al };
    }
  }
  return best;
}

const frames = new WeakMap();

/**
 * The laboratory's own axes. It stands at an angle to its map, so views and the furnished model use these:
 * phi = the walls' main direction, box = the rooms' extent along (u, v) = the walls' axes, center (three.js, floor).
 * Also returns the smoothed wall raster on its finer grid (S, nx, ny, F, pad), which buildLabRoom draws.
 */
export function buildingFrame(world) {
  if (frames.has(world)) return frames.get(world);
  const g = world.grid, n = g.n;
  // walls that border the mapped rooms, 30 cm deep at most, on a grid twice as fine with a margin
  const near = dilate(world.valid, g.nx, g.ny, 3), F = 2, pad = 6, nx = g.nx * F + 2 * pad, ny = g.ny * F + 2 * pad;
  const fine = new Float32Array(nx * ny);
  for (let k = 0; k < n; k++) if (world.wall[k] && near[k]) {
    const i = (k / g.nx) | 0, j = k - i * g.nx;
    for (let a = 0; a < F; a++) for (let b = 0; b < F; b++) fine[(i * F + a + pad) * nx + j * F + b + pad] = 1;
  }
  const S = blur(fine, nx, ny, 2), phi = wallAngle(S, nx, ny);
  const cs = Math.cos(phi), sn = Math.sin(phi);
  // extents of the rooms along the building's own axes
  const box = { u0: Infinity, u1: -Infinity, v0: Infinity, v1: -Infinity };
  for (let k = 0; k < n; k++) if (world.valid[k]) {
    const i = (k / g.nx) | 0, x = g.x(k - i * g.nx), y = g.y(i), u = x * cs + y * sn, v = -x * sn + y * cs;
    box.u0 = Math.min(box.u0, u); box.u1 = Math.max(box.u1, u); box.v0 = Math.min(box.v0, v); box.v1 = Math.max(box.v1, v);
  }
  const cu = (box.u0 + box.u1) / 2, cv = (box.v0 + box.v1) / 2;
  const f = { S, nx, ny, F, pad, phi, box, center: W(cu * cs - cv * sn, cu * sn + cv * cs), span: Math.max(box.u1 - box.u0, box.v1 - box.v0) };
  frames.set(world, f);
  return f;
}

/**
 * @param world LabWorld (reduced package: rasters and mapped objects)
 * @param opts  { invalidate, compile } as in buildHome()
 * @returns group with userData { center, span, yaw, box, outline, ready, dispose }; yaw is the building's angle
 */
export function buildLabRoom(world, { invalidate = () => {}, compile = null } = {}) {
  const root = new THREE.Group(); root.name = 'lab-room';
  redraws.add(invalidate);
  const g = world.grid, n = g.n;
  const { S, nx, ny, F, pad, phi, box, span } = buildingFrame(world), center = buildingFrame(world).center.clone();
  const X = (u) => g.x0 + ((u - pad + 0.5) / F - 0.5) * g.res, Y = (v) => g.y0 + ((v - pad + 0.5) / F - 0.5) * g.res;
  const cs = Math.cos(phi), sn = Math.sin(phi);
  // the rooms' outline (cells on their border) at the floor and at the wall tops, for framing the view
  const outline = [];
  for (let k = 0; k < n; k++) if (world.valid[k]) {
    const i = (k / g.nx) | 0, j = k - i * g.nx;
    const edge = j === 0 || i === 0 || j === g.nx - 1 || i === g.ny - 1 || !world.valid[k - 1] || !world.valid[k + 1] || !world.valid[k - g.nx] || !world.valid[k + g.nx];
    if (edge) { const x = g.x(j), y = g.y(i); outline.push(W(x, y, 0), W(x, y, WALL_H)); }
  }

  const walls = (M) => {
    const R = isoRegion(S, nx, ny, 0.36), grp = new THREE.Group(); grp.name = 'walls';
    const nv = R.P.length / 2, cap = new Float32Array(nv * 3), up = new Float32Array(nv * 3);
    for (let i = 0; i < nv; i++) { cap[3 * i] = X(R.P[2 * i]); cap[3 * i + 1] = WALL_H; cap[3 * i + 2] = -Y(R.P[2 * i + 1]); up[3 * i + 1] = 1; }
    const cg = new THREE.BufferGeometry();
    cg.setAttribute('position', new THREE.BufferAttribute(cap, 3)); cg.setAttribute('normal', new THREE.BufferAttribute(up, 3)); cg.setIndex(R.I);
    const top = new THREE.Mesh(cg, mats().cap); top.castShadow = true; top.receiveShadow = true; grp.add(top);
    // sides: one quad per outline segment, shaded with the smooth gradient of the raster
    const grad = (u, v) => {
      const j = Math.min(nx - 2, Math.max(1, Math.round(u))), i = Math.min(ny - 2, Math.max(1, Math.round(v)));
      const gx = S[i * nx + j + 1] - S[i * nx + j - 1], gy = S[(i + 1) * nx + j] - S[(i - 1) * nx + j], L = Math.hypot(gx, gy) || 1;
      return [-gx / L, -gy / L];
    };
    const m = R.O.length / 2, pos = new Float32Array(m * 12), nor = new Float32Array(m * 12), uv = new Float32Array(m * 8), idx = [];
    const metres = M.textures?.wall_plaster?.metres ?? 2;
    for (let s = 0; s < m; s++) {
      const ends = [R.O[2 * s], R.O[2 * s + 1]].map((k) => [R.P[2 * k], R.P[2 * k + 1]]), xy = ends.map(([u, v]) => [X(u), Y(v)]), nn = ends.map(([u, v]) => grad(u, v));
      const along = Math.abs((xy[1][0] - xy[0][0]) * cs + (xy[1][1] - xy[0][1]) * sn) >= Math.abs(-(xy[1][0] - xy[0][0]) * sn + (xy[1][1] - xy[0][1]) * cs);
      [[0, 0], [1, 0], [1, 1], [0, 1]].forEach(([e, h], q) => {
        const o = s * 12 + q * 3, w = s * 8 + q * 2, [x, y] = xy[e];
        pos[o] = x; pos[o + 1] = h * WALL_H; pos[o + 2] = -y;
        nor[o] = nn[e][0]; nor[o + 2] = -nn[e][1];
        uv[w] = (along ? x * cs + y * sn : -x * sn + y * cs) / metres; uv[w + 1] = h * WALL_H / metres;
      });
      const b = s * 4; idx.push(b, b + 1, b + 2, b, b + 2, b + 3);
    }
    const sg = new THREE.BufferGeometry();
    sg.setAttribute('position', new THREE.BufferAttribute(pos, 3)); sg.setAttribute('normal', new THREE.BufferAttribute(nor, 3)); sg.setAttribute('uv', new THREE.BufferAttribute(uv, 2)); sg.setIndex(idx);
    const side = new THREE.Mesh(sg, surface(M, 'wall_plaster')); side.castShadow = true; side.receiveShadow = true; grp.add(side);
    return grp;
  };

  const floor = (M) => {
    // the rooms' floor reaches a little under the walls, so no gap shows at their feet
    const fx = g.nx + 4, fy = g.ny + 4, G = new Float32Array(fx * fy), D = dilate(world.valid, g.nx, g.ny, 2);
    for (let k = 0; k < n; k++) if (D[k]) { const i = (k / g.nx) | 0; G[(i + 2) * fx + (k - i * g.nx) + 2] = 1; }
    const R = isoRegion(blur(G, fx, fy, 0.8), fx, fy, 0.5), nv = R.P.length / 2, metres = M.textures?.floor_concrete?.metres ?? 3;
    const pos = new Float32Array(nv * 3), nor = new Float32Array(nv * 3), uv = new Float32Array(nv * 2);
    for (let i = 0; i < nv; i++) {
      const x = g.x0 + (R.P[2 * i] - 2) * g.res, y = g.y0 + (R.P[2 * i + 1] - 2) * g.res;
      pos[3 * i] = x; pos[3 * i + 2] = -y; nor[3 * i + 1] = 1;
      uv[2 * i] = (x * cs + y * sn) / metres; uv[2 * i + 1] = (-x * sn + y * cs) / metres;
    }
    const fg = new THREE.BufferGeometry();
    fg.setAttribute('position', new THREE.BufferAttribute(pos, 3)); fg.setAttribute('normal', new THREE.BufferAttribute(nor, 3)); fg.setAttribute('uv', new THREE.BufferAttribute(uv, 2)); fg.setIndex(R.I);
    const mesh = new THREE.Mesh(fg, surface(M, 'floor_concrete', { color: '#eadfce' })); mesh.receiveShadow = true;
    return mesh;
  };

  /** Distance from (x, y) to the nearest wall along a heading, up to 2 m. */
  const wallAhead = (x, y, al) => {
    for (let s = 0.1; s <= 2; s += 0.05) { const j = Math.round((x + s * Math.cos(al) - g.x0) / g.res), i = Math.round((y + s * Math.sin(al) - g.y0) / g.res); if (i < 0 || j < 0 || i >= g.ny || j >= g.nx || world.wall[i * g.nx + j]) return s; }
    return Infinity;
  };
  // a model's front is three's +Z, the world heading al - 90°; turn it so that the back is at the wall
  const backToWall = (x, y, al) => (wallAhead(x, y, al - Math.PI / 2) < wallAhead(x, y, al + Math.PI / 2) ? al + Math.PI : al);

  const items = world.objects.map((o) => {
    const [x0, y0, x1, y1] = o.rect, K = KINDS[o.label], x = (x0 + x1) / 2, y = (y0 + y1) / 2, z = o.bmin[2] - world.meta.floorZ;
    const s = K ? solveBox(x1 - x0, y1 - y0, phi, K) : { al: phi };
    return { o, K, x, y, z, ...s };
  });
  const supports = items.filter((t) => t.o.label === 'desk' || t.o.label === 'table');
  const nearest = (t, list, max) => list.reduce((b, q) => { const d = Math.hypot(q.x - t.x, q.y - t.y); return q !== t && d < b.d ? { q, d } : b; }, { q: null, d: max }).q;

  async function node(M, t) {
    const { o, K, x, y } = t, grp = new THREE.Group(), p = mats();
    let m = null, al = t.al, h = 0;
    if (K) {
      const file = M.models[K.model]?.file, src = file ? await loadModel(file) : null;
      if (!src) return null;
      m = src.clone(true);
      const b = new THREE.Box3().setFromObject(m), size = b.getSize(new THREE.Vector3());
      m.scale.set(t.w / size.x, K.h / size.y, t.d / size.z);
      if (K.wall) al = backToWall(x, y, al);
      if (K.seat) { const q = nearest(t, supports, 2.4); al = q ? Math.atan2(q.y - y, q.x - x) + Math.PI / 2 : backToWall(x, y, al); }
      if (K.loose && t.z > 0.45) { const q = nearest(t, items.filter((v) => v.K && !v.K.seat && !v.K.loose), 1.1); h = q ? q.K.h : 0; }
    } else if (SCREENS.has(o.label)) {
      m = screen();
      const q = nearest(t, supports, 1.2); al = backToWall(x, y, q ? q.al : al); h = q ? q.K.h : 0.75;
      if (!q) put(m, rbox(0.7, 0.75, 0.45, p.cabinet, 0.01), 0, -0.375, 0);
    } else if (o.label === 'trash can') m = bin();
    else if (o.label === 'appliance') m = crate(0.5, 0.88, 0.5, p.enamel, 0.02);
    else if (o.label === 'air conditioner') m = crate(0.72, 0.8, 0.36, p.enamel, 0.03);
    else if (o.label === 'bag') m = crate(0.46, 0.34, 0.28, p.dark, 0.11);
    else return null;   // unclear detections (toy, headboard) are left out of the picture; they stay in the scene graph
    grp.add(m); grp.name = `object:${o.id ?? o.label}`;
    grp.position.copy(W(x, y, h)); grp.rotation.y = al;
    return grp;
  }

  const shown = async (o) => { if (compile) { try { await compile(o); } catch { /* compiles on first draw */ } } return o; };
  const ready = manifest().then(async (M) => {
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(span * 6, span * 6).rotateX(-Math.PI / 2), mats().ground);
    ground.position.copy(center).setY(-0.012); ground.receiveShadow = true;
    const shell = new THREE.Group(); shell.add(ground, floor(M), walls(M));
    root.add(await shown(shell)); invalidate();
    const objs = new THREE.Group(); objs.name = 'objects'; root.add(objs);
    await Promise.all(items.map(async (t) => { const o = await node(M, t); if (o) { objs.add(await shown(o)); invalidate(); } }));
    return root;
  });
  root.userData = { center, span, yaw: phi, box, outline, ready, dispose() { redraws.delete(invalidate); } };
  return root;
}
