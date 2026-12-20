// Twin3D — the interactive 3-D digital twin used by the demo consoles.
// Real scan (TSDF mesh or point cloud, lab build only) or a furnished model (FLaME-Sim homes:
// src/three/home.js; the lab's mapped plan: src/three/labroom.js), a field painted on the floor,
// the routers, the TurtleBot2e, its readings and its trail. Frames are drawn only when something
// changes, and the shadow map only when the scene does, so a still view is a still picture.
import { Stage, THREE } from '../three/stage.js';
import { prefersReducedMotion } from './dom.js';
import { assetURL, loadJSON } from '../engine/assets.js';
import { loadPoints, loadMesh, fieldFloor, makeRouter, makeTurtleBot, makeReadings, makeTrail, label, toThree, flyTo } from '../three/lab.js';
import { buildSceneGraph } from '../three/graph3d.js';
import { buildHome, lightHome, routerStand } from '../three/home.js';
import { buildLabRoom, buildingFrame } from '../three/labroom.js';

/** On white pages additive glow disappears: use normal blending and drop the router halo. */
function onPaper(root) {
  root.traverse((o) => {
    for (const m of [].concat(o.material ?? [])) if (m.blending === THREE.AdditiveBlending) { m.blending = THREE.NormalBlending; m.needsUpdate = true; }
    if (o.isMesh && o.geometry?.parameters?.radius === 0.09 && o.material?.transparent) o.visible = false;
  });
  return root;
}

export class Twin3D {
  static async create(el, world, opts = {}) {
    const t = new Twin3D(el, world, opts);
    await t.init();
    return t;
  }

  constructor(el, world, opts) {
    this.el = el; this.world = world;
    this.debug = typeof location !== 'undefined' && /[?&]debug3d\b/.test(location.search);
    if (this.debug) window.__twin = this;   // inspection hook for tests
    this.opts = { mode: world.kind === 'lab' ? 'mesh' : 'model', theme: 'dark', bloom: false, labels: true, wallHeight: 1.1, ...opts };
    const dark = this.opts.theme !== 'light';
    this.stage = new Stage(el, { bloom: this.opts.bloom, background: this.opts.background ?? (dark ? '#070b12' : '#f4f1ea'), labels: this.opts.labels, bloomStrength: 0.55, bloomThreshold: 0.55, exposure: dark ? 1.0 : 1.05 });
    if (this.debug) this.stage.debug = true;
    const cv = this.stage.renderer.domElement;
    cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', this.opts.ariaLabel ?? (world.kind === 'lab' ? 'Three-dimensional view of the laboratory with the WiFi field on the floor' : 'Three-dimensional view of the scene with the WiFi field on the floor'));
    // phones: a vertical swipe scrolls the page, a sideways drag turns the view
    if (typeof matchMedia !== 'undefined' && matchMedia('(pointer: coarse)').matches) cv.style.touchAction = 'pan-y';
    const s = this.stage.scene;
    this.hemi = new THREE.HemisphereLight(dark ? 0xbfd8ff : 0xffffff, dark ? 0x0b1220 : 0xd8d2c4, dark ? 1.1 : 1.6); s.add(this.hemi);
    this.key = new THREE.DirectionalLight(0xffffff, dark ? 1.4 : 1.8); this.key.position.set(6, 14, 4); s.add(this.key);
    this.lit0 = { hemi: this.hemi.intensity, key: this.key.intensity, tone: this.stage.renderer.toneMapping, exposure: this.stage.renderer.toneMappingExposure };
    this.root = new THREE.Group(); s.add(this.root);
    this.content = new THREE.Group(); this.root.add(this.content);
    this.apNodes = [];
    this.readingsMesh = makeReadings(6000, { cmap: 'viridis', radius: 0.065, height: 0.3 });
    this.root.add(this.readingsMesh);
    this.trail = makeTrail(dark ? '#22d3ee' : '#0e7490', 0.05);
    this.root.add(this.trail);
    this.robot = makeTurtleBot({ accent: dark ? '#22d3ee' : '#0891b2' });
    if (!dark) onPaper(this.robot);
    this.robot.visible = false;
    this.root.add(this.robot);
    // a pin with the robot icon above the robot: at true scale it is a few pixels across over a whole floor,
    // and the dense point cloud can hide it. The pin moves and hides with the robot
    const pin = label('', 'fl-3d-robot');
    const icon = document.createElement('img');
    icon.src = assetURL('img/robot.webp'); icon.alt = ''; icon.width = 28; icon.height = 28; icon.decoding = 'async';
    pin.element.append(icon);
    pin.position.set(0, 0.8, 0);   // below the room names (1.6 m), which the robot starts next to
    this.robot.add(pin);
    this.pin = pin;
    // reduced motion, and every white page: the router rings hold one pose, so an idle view stops redrawing
    const still = prefersReducedMotion() || this.opts.theme === 'light';
    this.stage.onFrame((dt, t) => {
      for (const a of this.apNodes) a.userData.tick(still ? 0.9 : t);
      this.robot.userData.tick(still ? 0 : t);
      return (!still && this.apNodes.length > 0) || this._animating;
    });
  }

  async init() {
    const w = this.world, g = w.grid;
    // camera framing from the valid floor bbox
    let i0 = g.ny, i1 = 0, j0 = g.nx, j1 = 0;
    for (let k = 0; k < g.n; k++) if (w.valid[k]) { const i = (k / g.nx) | 0, j = k - i * g.nx; i0 = Math.min(i0, i); i1 = Math.max(i1, i); j0 = Math.min(j0, j); j1 = Math.max(j1, j); }
    this.bounds = { x0: g.x(j0), x1: g.x(j1), y0: g.y(i0), y1: g.y(i1) };
    this.center = toThree((this.bounds.x0 + this.bounds.x1) / 2, (this.bounds.y0 + this.bounds.y1) / 2, 0);
    this.span = Math.max(this.bounds.x1 - this.bounds.x0, this.bounds.y1 - this.bounds.y0);
    this.floor = fieldFloor(g, { height: 0.02, bleed: w.kind === 'lab' ? 1 : 0 });
    this.floor.userData.grid = g;
    this.floor.visible = false;
    this.root.add(this.floor);
    await this.setMode(this.opts.mode);
    if (this.opts.autoRotate && this.stage.controls) { this.stage.controls.autoRotate = true; this.stage.controls.autoRotateSpeed = 0.35; }
    if (this.opts.labels) for (const r of w.rooms) {
      const nm = r.name ? r.name.charAt(0).toUpperCase() + r.name.slice(1) : '';
      const full = innerWidth < 600 || !nm ? `R${r.number}` : `R${r.number}, ${nm}`;
      const l = label(full, 'fl-3d-label');
      const c = r.anchor ?? r.centroid; l.position.copy(toThree(c[0], c[1], 1.6));
      l.userData.room = r.id; l.userData.full = full; l.userData.short = `R${r.number}`; this.root.add(l);
      (this.labels ||= []).push(l);
    }
    if (this.labels) this.stage.afterLabels.add((cam) => this.declutter(cam));
    this.setAPs(w.aps);
    this.overview(0);
  }

  async setMode(mode) {
    this.opts.mode = mode;
    const w = this.world, st = this.stage;
    if (mode !== 'mesh' && mode !== 'points' && mode !== 'semantic') st.renderer.shadowMap.needsUpdate = true;
    let obj;
    if ((mode === 'mesh' || mode === 'semantic') && w.kind === 'lab') {
      const k = mode === 'semantic' ? 'semMesh' : 'mesh';
      this[k] ??= await this.loadOnce(k, async () => {
        const semantic = mode === 'semantic' ? (await loadJSON(`pc/semantic-${w.id}.json`)).classes : null;
        const m = await loadMesh(w.id, { floorZ: w.meta.floorZ, clay: !!this.opts.clay, semantic });
        // compile the shaders before the first frame that shows the mesh, so turning to it does not stall
        await st.renderer.compileAsync(m, st.camera, st.scene).catch(() => {});
        return m;
      });
      obj = this[k];
    } else if (mode === 'points' && w.kind === 'lab') {
      if (!this.points) { const p = await this.loadOnce('points', () => loadPoints(w.id)); if (!this.points) { this.points = p; st.trackScale(p.material); } }
      obj = this.points;
    } else {
      this.model ??= this.realistic ? this.buildFurnished() : this.buildModel();
      obj = this.model;
    }
    if (this.disposed) { obj?.traverse((x) => { x.geometry?.dispose(); for (const m of [].concat(x.material ?? [])) m.dispose?.(); }); return; }
    if (this.opts.mode !== mode) return;   // a newer view was chosen while this one loaded
    this.content.clear();
    this.content.add(obj);
    this.linkFloor();
    this.light();
    st.invalidate();
  }

  /** One load per scan at a time: choosing a view again while it loads waits for the same load. A failed load
   *  is forgotten, so the next choice tries again. */
  loadOnce(key, make) {
    const L = (this._loads ??= new Map());
    if (!L.has(key)) { const p = make(); L.set(key, p); p.catch(() => { if (L.get(key) === p) L.delete(key); }); }
    return L.get(key);
  }

  /** Point cloud: the floor's own points are dropped where the field layer covers the floor (no speckle through it). */
  linkFloor() {
    const u = this.points?.material.uniforms, f = this.floor;
    if (!u || !f) return;
    const g = f.userData.grid;
    u.uFieldTex.value = f.material.map;
    u.uFieldBox.value.set(g.x0 - g.res / 2, g.y0 - g.res / 2, g.nx * g.res, g.ny * g.res);
    u.uFloorCut.value = f.visible ? 0.07 : -1;
  }

  /**
   * The 3-D scene graph above the scan (rooms, objects and their relations, doors), or none. seen: what the robot
   * has seen so far ({ rooms, objects }) when it builds the graph as it explores (FLaME-Sim); fly 0 keeps the camera.
   */
  setGraph(edges, { fly = 1.2, seen = null, keep = false } = {}) {
    if (this.graph) { this.root.remove(this.graph); this.graph.userData.dispose(); this.graph = null; }
    if (edges) {
      // a FLaME-Sim object's node hangs over the top of its model (the scene stores only footprints)
      const box = new THREE.Box3(), top = (o) => { const g = this.model?.getObjectByName(`object:${o.id}`); if (!g) return null; box.setFromObject(g); return box.isEmpty() ? null : box.max.y; };
      this.graph = buildSceneGraph(this.world, edges, { stage: this.stage, el: this.el, top, seen });
      this.root.add(this.graph);
    }
    // the room names sit on the room nodes while the graph is shown; a room the robot has not seen has no type yet
    const known = edges && seen ? new Set(seen.rooms) : null;
    for (const l of this.labels || []) {
      l.position.y = edges ? this.graph.userData.roomY + 0.45 : 1.6;
      const text = known && !known.has(l.userData.room) ? l.userData.short : l.userData.full;
      if (text && l.element.textContent !== text) l.element.textContent = text;
      l.element.classList.toggle('is-unseen', !!known && !known.has(l.userData.room));
    }
    this.opts.layered = !!edges;
    this.stage.invalidate();
    return keep ? Promise.resolve() : this.overview(fly);
  }

  /** The furnished model is shown: CC0 furniture, textured floors and walls, soft shadows. */
  get realistic() {
    if (this.opts.realistic === false || (this.opts.mode !== 'model' && this.world.kind === 'lab')) return false;
    return this.world.kind === 'lab' || (this.world.kind === 'sim' && !!this.world.scene);
  }

  /** Environment light and the sun for the furnished model; the scan keeps its plain lights. */
  light() {
    const real = this.realistic, st = this.stage, r = st.renderer;
    if (real && !this.sun && this.model?.userData.center) {
      this.sun = lightHome(st, this.model.userData.center, this.model.userData.span);
      this.env = st.scene.environment;
    }
    if (!this.sun) return;
    this.sun.visible = real; st.scene.environment = real ? this.env : null;
    this.hemi.intensity = real ? 0.45 : this.lit0.hemi; this.key.intensity = real ? 0 : this.lit0.key;
    r.toneMapping = real ? THREE.NeutralToneMapping : this.lit0.tone; r.toneMappingExposure = real ? 1 : this.lit0.exposure;
    r.shadowMap.enabled = real; r.shadowMap.needsUpdate = true;
  }

  /** FLaME-Sim homes (src/three/home.js) and the lab's mapped plan (src/three/labroom.js). */
  buildFurnished() {
    const st = this.stage;
    const compile = (o) => {
      const t0 = performance.now();
      return st.renderer.compileAsync(o, st.camera, st.scene).then((r) => { if (this.debug) console.warn(`[3d] compile ${o.name || o.type}: ${Math.round(performance.now() - t0)} ms, ${st.renderer.info.programs?.length ?? 0} programs`); return r; });
    };
    const invalidate = () => { st.renderer.shadowMap.needsUpdate = true; st.invalidate(); };
    const m = this.world.kind === 'lab' ? buildLabRoom(this.world, { invalidate, compile }) : buildHome(this.world, { invalidate, compile });
    if (this.world.kind !== 'lab') this.home = m;
    m.userData.ready.then(invalidate);
    return m;
  }

  /** Redraw doors and barriers after an edit of the world's scene; rebuild everything if walls changed. */
  refreshHome({ walls = false } = {}) {
    if (!this.home) return;
    // only the edited parts are drawn again (a whole new home would reload every model and leak its buffers)
    this.home.userData.update(this.world.scene, { walls });
    this.stage.renderer.shadowMap.needsUpdate = true;
    this.stage.invalidate();
  }

  /** Clean architectural model: instanced wall prisms + furniture boxes. */
  buildModel() {
    const w = this.world, g = w.grid, dark = this.opts.theme !== 'light';
    const grp = new THREE.Group();
    const wall = typeof w.wallRaster === 'function' ? w.wallRaster() : w.wall;
    let n = 0; for (let k = 0; k < g.n; k++) if (wall[k]) n++;
    const H = this.opts.wallHeight;
    const box = new THREE.BoxGeometry(g.res, H, g.res);
    const mat = new THREE.MeshStandardMaterial({ color: dark ? '#cbd5e1' : '#f8f7f4', roughness: 0.85, metalness: 0.0 });
    const inst = new THREE.InstancedMesh(box, mat, n);
    const m4 = new THREE.Matrix4(); let q = 0;
    for (let i = 0; i < g.ny; i++) for (let j = 0; j < g.nx; j++) if (wall[i * g.nx + j]) { m4.makeTranslation(g.x(j), H / 2, -g.y(i)); inst.setMatrixAt(q++, m4); }
    grp.add(inst);
    const floorGeo = new THREE.PlaneGeometry(g.nx * g.res, g.ny * g.res); floorGeo.rotateX(-Math.PI / 2);
    const fl = new THREE.Mesh(floorGeo, new THREE.MeshStandardMaterial({ color: dark ? '#0f172a' : '#ffffff', roughness: 1 }));
    fl.position.copy(toThree(g.x0 - g.res / 2 + g.nx * g.res / 2, g.y0 - g.res / 2 + g.ny * g.res / 2, -0.01));
    grp.add(fl);
    const fm = new THREE.MeshStandardMaterial({ color: dark ? '#475569' : '#c9c2b6', roughness: 0.8, transparent: true, opacity: 0.85 });
    for (const o of w.objects || []) {
      const [x0, y0, x1, y1] = o.rect;
      const hgt = o.bmin && o.bmax ? Math.max(0.2, Math.min(1.4, o.bmax[2] - o.bmin[2])) : 0.75;
      const b = new THREE.Mesh(new THREE.BoxGeometry(Math.max(0.05, x1 - x0), hgt, Math.max(0.05, y1 - y0)), fm);
      b.position.copy(toThree((x0 + x1) / 2, (y0 + y1) / 2, hgt / 2)); grp.add(b);
    }
    return grp;
  }

  // -------------------------------------------------------------- layers ----
  setField(F, grid, { cmap = 'viridis', lo, hi, mask = null, opacity = 0.9 } = {}) {
    if (!F) { this.floor.visible = false; this.linkFloor(); this.stage.invalidate(); return; }
    if (!this.floor.userData.grid || this.floor.userData.grid.nx !== grid.nx || this.floor.userData.grid.res !== grid.res) {
      this.root.remove(this.floor);
      this.floor = fieldFloor(grid, { height: 0.02, cmap, bleed: this.world.kind === 'lab' ? 1 : 0 });
      this.floor.userData.grid = grid;
      this.root.add(this.floor);
    }
    let fineMask = mask;
    if (!fineMask && grid.nx === this.world.grid.nx && grid.ny === this.world.grid.ny) fineMask = this.world.valid;
    this.floor.userData.set(F, fineMask, lo, hi, cmap);
    // in the textured home the floor (wood, tile, carpet) shows through the field a little
    this.floor.material.opacity = this.realistic ? Math.min(opacity, 0.62) : opacity;
    this.floor.visible = true;
    this.linkFloor();
    this.stage.invalidate();
  }

  setAPs(aps) {
    const on = aps.filter((a) => a.on !== false), real = this.realistic;
    const place = (r, a) => r.position.copy(toThree(a.x, a.y, real ? 0.735 : this.world.kind === 'lab' ? 0.75 : 0.05));
    // the same sources moved (a drag, a slider): move the routers instead of building new ones every frame
    if (on.length === this.apNodes.length && this._apReal === real) {
      on.forEach((a, i) => place(this.apNodes[i], a));
      this.stage.renderer.shadowMap.needsUpdate = true;
      this.stage.invalidate();
      return;
    }
    for (const n of this.apNodes) { this.root.remove(n); n.traverse((o) => o.geometry?.dispose()); }
    this._apReal = real;
    this.apNodes = on.map((a) => {
      const r = makeRouter({ color: this.opts.theme === 'light' ? '#d97706' : '#facc15' });
      if (this.opts.theme === 'light') onPaper(r);
      if (this.realistic) {
        // a router stands on a small side table, as in a real home
        const t = routerStand(); t.position.copy(toThree(a.x, a.y, 0));
        r.add(t); t.position.set(0, -0.735, 0);
        r.position.copy(toThree(a.x, a.y, 0.735));
        r.traverse((o) => { if (o.geometry?.type === 'RingGeometry') o.visible = false; });
      } else r.position.copy(toThree(a.x, a.y, this.world.kind === 'lab' ? 0.75 : 0.05));
      this.root.add(r); return r;
    });
    this.stage.renderer.shadowMap.needsUpdate = true;
    this.stage.invalidate();
  }

  setReadings(list, lo, hi) { this.readingsMesh.userData.set(list, lo, hi); this.stage.invalidate(); }
  setTrail(pts) { this.trail.userData.set(pts); this.stage.invalidate(); }

  setRobot(x, y, theta = 0) {
    this.robot.visible = true;
    this.robot.position.copy(toThree(x, y, 0));
    this.robot.rotation.y = theta;
    this.stage.invalidate();
  }

  /** Drive the robot along world points at `speed` m/s (scaled), calling onPoint(i). */
  drive(points, { speed = 2.2, onPoint } = {}) {
    if (!points?.length) return Promise.resolve();
    if (prefersReducedMotion()) {   // no motion: jump to the end of the route
      for (let k = 1; k < points.length; k++) onPoint?.(k);
      const a = points[Math.max(0, points.length - 2)], b = points[points.length - 1];
      this.robot.visible = true;
      this.robot.position.copy(toThree(b[0], b[1], 0));
      this.robot.rotation.y = Math.atan2(b[1] - a[1], b[0] - a[0]);
      this.stage.invalidate();
      return Promise.resolve();
    }
    this._animating = true;
    return new Promise((resolve) => {
      let i = 0, acc = 0, last = performance.now();
      const off = this.stage.onFrame(() => {
        // advance by wall-clock time, so slow frame rates do not slow the drive (capped after a stall)
        const now = performance.now(); acc += Math.min(0.5, (now - last) / 1000) * speed; last = now;
        while (i < points.length - 1) {
          const d = Math.hypot(points[i + 1][0] - points[i][0], points[i + 1][1] - points[i][1]);
          if (acc < d) break;
          acc -= d; i++; onPoint?.(i);
        }
        const a = points[i], b = points[Math.min(i + 1, points.length - 1)];
        const d = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, t = Math.min(1, acc / d);
        const x = a[0] + (b[0] - a[0]) * t, y = a[1] + (b[1] - a[1]) * t;
        const th = Math.atan2(b[1] - a[1], b[0] - a[0]);
        this.robot.visible = true;
        this.robot.position.copy(toThree(x, y, 0));
        this.robot.rotation.y = th;
        if (i >= points.length - 1) { off(); this._animating = false; resolve(); return false; }
        return true;
      });
    });
  }

  /** Room labels that would cover each other on screen: each one, from the lowest up, rises just above
   * those already placed beneath it. Their sizes are measured once (they do not change). */
  declutter(cam) {
    const L = this.labels, el = this.stage.renderer.domElement, W = el.clientWidth, H = el.clientHeight;
    if (!L?.length || !W) return;
    const v = this._v ||= new THREE.Vector3(), gap = 3, placed = [];
    // the robot's pin stays where it is: the names move off it
    const pin = this.pin, pe = pin?.element;
    if (pin && this.robot?.visible && pe && pe.style.display !== 'none' && pe.offsetWidth) {
      pin.getWorldPosition(v).project(cam);
      placed.push({ x: (v.x + 1) / 2 * W, y: (1 - v.y) / 2 * H, w: pe.offsetWidth, h: pe.offsetHeight });
    }
    const items = L.filter((l) => l.visible && l.element.style.display !== 'none').map((l) => {
      const e = l.element;
      if (!l.userData.wh || !l.userData.wh[0]) l.userData.wh = [e.offsetWidth, e.offsetHeight];
      l.getWorldPosition(v).project(cam);
      return { e, x: (v.x + 1) / 2 * W, y: (1 - v.y) / 2 * H, w: l.userData.wh[0], h: l.userData.wh[1] };
    }).sort((a, b) => b.y - a.y);
    for (const it of items) {
      let y = it.y;
      for (let pass = 0; pass < items.length; pass++) {
        const hit = placed.find((p) => Math.abs(p.x - it.x) < (p.w + it.w) / 2 + gap && Math.abs(p.y - y) < (p.h + it.h) / 2 + gap);
        if (!hit) break;
        y = hit.y - (hit.h + it.h) / 2 - gap;
      }
      placed.push({ ...it, y });
      const dy = Math.round(y - it.y), m = dy ? `${dy}px` : '';
      if (it.e.style.marginTop !== m) it.e.style.marginTop = m;
    }
  }

  highlightRooms(ids = []) {
    for (const l of this.labels || []) l.element.classList.toggle('is-hot', ids.includes(l.userData.room));
    this.stage.invalidate();
  }

  overview(duration = 1.4) {
    const cam = this.stage.camera, ud = this.model?.userData ?? {}, Y = new THREE.Vector3(0, 1, 0);
    // a building at an angle to the map (the lab) is framed along its own axes, its long side across the view
    let c = this.center, sx = this.bounds.x1 - this.bounds.x0, sy = this.bounds.y1 - this.bounds.y0, yaw = 0;
    if (this.realistic && ud.box) {
      c = ud.center; yaw = ud.yaw; sx = ud.box.u1 - ud.box.u0; sy = ud.box.v1 - ud.box.v0;
      if (sy > 1.15 * sx) { yaw += Math.PI / 2; [sx, sy] = [sy, sx]; }
    } else if (this.world.kind === 'lab' && this.world.wall) {
      // the scans and the scene graph too: along the laboratory's own axes, its long side across the view
      const f = buildingFrame(this.world);
      c = f.center; yaw = f.phi; sx = f.box.u1 - f.box.u0; sy = f.box.v1 - f.box.v0;
      if (sy > 1.15 * sx) { yaw += Math.PI / 2; [sx, sy] = [sy, sx]; }
    }
    const vf = THREE.MathUtils.degToRad(cam.fov) / 2, hf = Math.atan(Math.tan(vf) * cam.aspect);
    // the same view with the scene graph on: its nodes sit low over their rooms, so they read from above
    const dir = (this.realistic ? new THREE.Vector3(0.3, 0.82, 0.5) : new THREE.Vector3(0.12, 0.82, 0.56)).normalize().applyAxisAngle(Y, yaw);
    // every point of what stands on the floor fits the frame: centre the points' projection, then move back until
    // each is inside. The furnished lab has its rooms' outline; otherwise the floor's corners at the floor and at the
    // top of what stands on it (walls, room labels, the scene graph), padded by the walls' thickness
    let pts = this.realistic && ud.outline?.length ? ud.outline : null;
    if (!pts) {
      const lab = this.world.kind === 'lab', top = this.opts.layered ? (this.graph?.userData.top ?? 6.9) : lab ? 2.4 : 1.8;
      pts = [];
      if (lab) {
        // the laboratory stands at an angle to its map, so its bounding box is mostly empty: use the floor's edge
        const g = this.world.grid, v = this.world.valid, at = (i, j) => i >= 0 && j >= 0 && i < g.ny && j < g.nx && v[i * g.nx + j];
        const edge = [];
        for (let i = 0; i < g.ny; i++) for (let j = 0; j < g.nx; j++) if (at(i, j) && !(at(i - 1, j) && at(i + 1, j) && at(i, j - 1) && at(i, j + 1))) edge.push([g.x(j), g.y(i)]);
        const step = Math.max(1, Math.ceil(edge.length / 1500));
        for (let k = 0; k < edge.length; k += step) for (const z of [0, top]) pts.push(toThree(edge[k][0], edge[k][1], z));
      }
      if (!pts.length) {
        const b = this.bounds, pad = 0.2;
        for (const x of [b.x0 - pad, b.x1 + pad]) for (const y of [b.y0 - pad, b.y1 + pad]) for (const z of [0, top]) pts.push(toThree(x, y, z));
      }
    }
    const r = new THREE.Vector3().crossVectors(dir.clone().negate(), Y).normalize(), u = new THREE.Vector3().crossVectors(r, dir.clone().negate());
    const q = new THREE.Vector3();
    let r0 = Infinity, r1 = -Infinity, u0 = Infinity, u1 = -Infinity;
    for (const p of pts) { q.subVectors(p, c); const a = q.dot(r), b = q.dot(u); r0 = Math.min(r0, a); r1 = Math.max(r1, a); u0 = Math.min(u0, b); u1 = Math.max(u1, b); }
    const target = c.clone().addScaledVector(r, (r0 + r1) / 2).addScaledVector(u, (u0 + u1) / 2);
    const m = this.opts.fit ?? 1.08, th = Math.tan(hf), tv = Math.tan(vf);
    let d = 0;
    for (const p of pts) { q.subVectors(p, target); const f = q.dot(dir); d = Math.max(d, f + m * Math.abs(q.dot(r)) / th, f + m * Math.abs(q.dot(u)) / tv); }
    const pos = target.clone().addScaledVector(dir, d);
    if (!duration) { this.stage.camera.position.copy(pos); this.stage.controls?.target.copy(target); this.stage.invalidate(); return Promise.resolve(); }
    return flyTo(this.stage, pos, target, duration);
  }

  topDown(duration = 1.2) {
    const c = this.center;
    return flyTo(this.stage, new THREE.Vector3(c.x, this.span * 1.35, c.z + 0.01), c, duration);
  }

  focus(x, y, dist = 6, duration = 1.2) {
    const t = toThree(x, y, 0);
    return flyTo(this.stage, new THREE.Vector3(t.x + dist * 0.4, dist * 0.9, t.z + dist * 0.8), t, duration);
  }

  dispose() {
    this.disposed = true;
    this.graph?.userData.dispose();
    this.model?.userData.dispose?.(); this.home?.userData.dispose?.();
    // free the GPU buffers of the scan too: a page that switches scenarios many times must not grow
    for (const o of [this.points, this.mesh, this.semMesh]) o?.traverse((x) => { x.geometry?.dispose(); for (const m of [].concat(x.material ?? [])) m.dispose?.(); });
    this.stage.dispose();
  }
}
