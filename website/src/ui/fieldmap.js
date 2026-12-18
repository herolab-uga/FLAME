// FieldMap — a crisp, theme-aware 2-D canvas map of a world: real orthophoto basemap,
// field rasters (any grid) through a colormap, walls, room outlines and labels,
// doors, hierarchical-memory tokens, readings, the robot and its trail, and
// draggable access points. All coordinates are world metres (x right, y up).
import { lut } from '../shared/colormaps.js';
import { assetURL } from '../engine/assets.js';
import { wallParts } from '../engine/propagation.js';

const TOKEN_COLORS = {
  global: '#94a3b8', room: '#64748b', patch: '#38bdf8', boundary: '#f59e0b', object: '#a78bfa', epistemic: '#f43f5e',
};
export { TOKEN_COLORS };

function cssVar(el, name, fallback) {
  const v = getComputedStyle(el).getPropertyValue(name).trim();
  return v || fallback;
}

/** Marching-squares-lite: boundary segments of a mask (cell-edge aligned). */
function maskEdges(mask, nx, ny) {
  const segs = [];
  for (let i = 0; i < ny; i++) for (let j = 0; j < nx; j++) {
    if (!mask[i * nx + j]) continue;
    if (j === 0 || !mask[i * nx + j - 1]) segs.push([j - 0.5, i - 0.5, j - 0.5, i + 0.5]);
    if (j === nx - 1 || !mask[i * nx + j + 1]) segs.push([j + 0.5, i - 0.5, j + 0.5, i + 0.5]);
    if (i === 0 || !mask[(i - 1) * nx + j]) segs.push([j - 0.5, i - 0.5, j + 0.5, i - 0.5]);
    if (i === ny - 1 || !mask[(i + 1) * nx + j]) segs.push([j - 0.5, i + 0.5, j + 0.5, i + 0.5]);
  }
  return segs;
}

export class FieldMap {
  /**
   * @param el     container element (the canvas fills it)
   * @param world  LabWorld | SimWorld | TraceWorld (static geometry is read once)
   * @param opts   { basemap: true, basemapOpacity, theme: 'dark'|'light', padding, labels: true, interactive: true }
   */
  constructor(el, world, opts = {}) {
    this.el = el;
    this.world = world;
    this.opts = { basemap: true, basemapOpacity: 0.85, basemapFilter: null, theme: 'dark', padding: 14, labels: true, interactive: true, fieldAlpha: 0.88, roomOutlines: true, objects: false, ...opts };
    this.canvas = document.createElement('canvas');
    this.canvas.className = 'fl-map-canvas';
    // a map you drag routers on keeps every touch; other maps let the page scroll under a finger
    const edit = this.opts.draggableAPs || this.opts.clickableDoors;
    this.canvas.style.cssText = `display:block;width:100%;height:100%;touch-action:${edit ? 'none' : 'manipulation'};`;
    this.canvas.setAttribute('role', 'img');
    this.canvas.setAttribute('aria-label', this.opts.ariaLabel ?? 'Floorplan with the WiFi field, the sources, the measurements and the robot');
    el.appendChild(this.canvas);
    // canvas fonts cannot use CSS variables: resolve the page's UI family once
    this.fontUI = cssVar(el, '--fl-font-ui', '"IBM Plex Sans", system-ui, sans-serif');
    this.ctx = this.canvas.getContext('2d');
    // a 2-D canvas can lose its GPU backing under memory pressure; redraw when it comes back
    this.canvas.addEventListener('contextrestored', () => { this._paintWalls(); if (this.field) this.draw(); this.draw(); });
    this.field = null; this.overlayField = null;
    this.readings = []; this.trail = []; this.robot = null; this.tokens = null; this.highlight = null;
    this.paths = [];
    this.aps = world.aps ? world.aps.map((a) => ({ ...a })) : [];
    this.doors = world.doors ? world.doors.map((d) => ({ ...d })) : [];
    this.markers = [];
    this.barriers = [];
    this.listeners = {};
    this.hover = null;
    this.t0 = performance.now();
    this._buildStatic();
    if (this.opts.basemap && world.meta?.ortho) {
      this.ortho = new Image();
      this.ortho.onload = () => this.draw();
      this.ortho.src = assetURL(world.meta.ortho.src);
    }
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(el);
    this.io = new IntersectionObserver((es) => { this.visible = es[0].isIntersecting; if (this.visible) this.draw(); }, { rootMargin: '100px' });
    this.io.observe(el);
    if (this.opts.interactive) this._bindPointer();
    this.resize();
  }

  on(evt, cb) { (this.listeners[evt] ||= []).push(cb); return this; }
  emit(evt, data) { for (const cb of this.listeners[evt] || []) cb(data); }

  _buildStatic() {
    const w = this.world, g = w.grid;
    // world bbox from the valid mask
    let i0 = g.ny, i1 = 0, j0 = g.nx, j1 = 0;
    for (let k = 0; k < g.n; k++) if (w.valid[k] || w.wall?.[k]) { const i = (k / g.nx) | 0, j = k - i * g.nx; if (i < i0) i0 = i; if (i > i1) i1 = i; if (j < j0) j0 = j; if (j > j1) j1 = j; }
    this.bbox = [g.x(j0) - g.res, g.y(i0) - g.res, g.x(j1) + g.res, g.y(i1) + g.res];
    // walls
    const wc = document.createElement('canvas'); wc.width = g.nx; wc.height = g.ny;
    this.wallCanvas = wc; this._paintWalls();
    // room outlines
    this.roomEdges = w.rooms.map((r) => ({ id: r.id, number: r.number, name: r.name, centroid: r.anchor ?? r.centroid, segs: maskEdges(r.mask, g.nx, g.ny) }));
  }

  _paintWalls() {
    const g = this.world.grid, wc = this.wallCanvas, c = wc.getContext('2d');
    const img = c.createImageData(g.nx, g.ny);
    const wall = typeof this.world.wallRaster === 'function' ? this.world.wallRaster() : this.world.wall;
    const col = this.opts.theme === 'light' ? [40, 44, 52] : [226, 232, 240];
    for (let i = 0; i < g.ny; i++) for (let j = 0; j < g.nx; j++) {
      const k = i * g.nx + j, p = ((g.ny - 1 - i) * g.nx + j) * 4;
      if (wall[k]) { img.data[p] = col[0]; img.data[p + 1] = col[1]; img.data[p + 2] = col[2]; img.data[p + 3] = 235; }
    }
    c.putImageData(img, 0, 0);
  }

  refreshWalls() { this._paintWalls(); this.draw(); }

  /** Plan-style walls: solid wall parts, closed door leaves and open-door swings, from the scene. */
  _drawVectorWalls(ctx, dark) {
    const sc = this.world.scene, s = this.scale;
    const line = (seg) => { const [a, b] = seg; const [ax, ay] = this.toScreen(a[0], a[1]), [bx, by] = this.toScreen(b[0], b[1]); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); };
    ctx.save();
    ctx.lineCap = 'square';
    ctx.strokeStyle = dark ? '#e2e8f0' : '#1f2329';
    ctx.lineWidth = Math.max(2.5, 0.12 * s);
    ctx.beginPath();
    for (const p of wallParts(sc)) line(p.seg);
    ctx.stroke();
    // door leaves: a closed door is a thin leaf across the opening; an open one shows its swing
    ctx.lineCap = 'butt';
    for (const d of sc.doors) {
      const [[x0, y0], [x1, y1]] = d.segment, w = Math.hypot(x1 - x0, y1 - y0);
      const [ax, ay] = this.toScreen(x0, y0), [bx, by] = this.toScreen(x1, y1);
      ctx.beginPath();
      if (!d.is_open) {
        ctx.strokeStyle = dark ? '#cbd5e1' : '#6b5a45'; ctx.lineWidth = Math.max(1.5, 0.05 * s);
        ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
      } else {
        const ang = Math.atan2(by - ay, bx - ax);
        ctx.strokeStyle = dark ? 'rgba(226,232,240,0.55)' : 'rgba(31,35,41,0.45)'; ctx.lineWidth = 1;
        ctx.moveTo(ax + Math.cos(ang - Math.PI / 2) * w * s, ay + Math.sin(ang - Math.PI / 2) * w * s);
        ctx.lineTo(ax, ay);
        ctx.arc(ax, ay, w * s, ang - Math.PI / 2, ang);
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  resize() {
    const r = this.el.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.W = Math.max(50, r.width); this.H = Math.max(50, r.height);
    this.canvas.width = Math.round(this.W * dpr); this.canvas.height = Math.round(this.H * dpr);
    this.dpr = dpr;
    // padTop / padBottom keep the plan clear of overlays (chips above, a hint below)
    const [x0, y0, x1, y1] = this.bbox, p = this.opts.padding, pt = this.opts.padTop ?? p, pb = this.opts.padBottom ?? p;
    // a canvas laid out at zero size (a hidden tab) must not produce a negative scale
    const s = Math.max(1e-3, Math.min((this.W - 2 * p) / (x1 - x0), (this.H - pt - pb) / (y1 - y0)));
    this.scale = s;
    this.ox = (this.W - s * (x1 - x0)) / 2 - s * x0;
    this.oy = pt + (this.H - pt - pb + s * (y1 - y0)) / 2 + s * y0;
    this.draw();
  }

  toScreen(x, y) { return [this.ox + this.scale * x, this.oy - this.scale * y]; }
  toWorld(px, py) { return [(px - this.ox) / this.scale, (this.oy - py) / this.scale]; }

  // ----------------------------------------------------------- data API ----
  /** Set a raster. grid: {x0,y0,res,nx,ny}; opts: {cmap, range:[lo,hi], alpha, mask, label, unit} */
  setField(F, grid, opts = {}) {
    if (!F) { this.field = null; this.draw(); return; }
    const o = { cmap: 'viridis', range: null, alpha: this.opts.fieldAlpha, unit: 'dBm', ...opts };
    let lo = o.range?.[0], hi = o.range?.[1];
    if (lo === undefined || hi === undefined) {
      const vals = []; for (let k = 0; k < F.length; k++) if (Number.isFinite(F[k])) vals.push(F[k]);
      vals.sort((a, b) => a - b);
      lo ??= vals[Math.floor(vals.length * 0.02)]; hi ??= vals[Math.floor(vals.length * 0.98)];
    }
    const L = lut(o.cmap), c = document.createElement('canvas');
    c.width = grid.nx; c.height = grid.ny;
    const cx = c.getContext('2d'), img = cx.createImageData(grid.nx, grid.ny);
    const valid = this.world.valid, fine = this.world.grid;
    const sameGrid = grid.nx === fine.nx && grid.ny === fine.ny;
    const own = o.valid ?? null;   // a floor mask on the field's own grid (refined display rasters)
    for (let i = 0; i < grid.ny; i++) for (let j = 0; j < grid.nx; j++) {
      const k = i * grid.nx + j, v = F[k];
      if (!Number.isFinite(v)) continue;
      if (o.mask && !o.mask[k]) continue;
      if (own ? !own[k] : sameGrid && !valid[k]) continue;
      const t = Math.max(0, Math.min(1, (v - lo) / (hi - lo)));
      const li = Math.round(t * 255) * 3, p = ((grid.ny - 1 - i) * grid.nx + j) * 4;
      img.data[p] = L[li]; img.data[p + 1] = L[li + 1]; img.data[p + 2] = L[li + 2]; img.data[p + 3] = 255;
    }
    cx.putImageData(img, 0, 0);
    // clip to the valid floor at full resolution when the raster is coarser
    let clip = null;
    if (!sameGrid && !own) {
      clip = document.createElement('canvas'); clip.width = fine.nx; clip.height = fine.ny;
      const cc = clip.getContext('2d'), im2 = cc.createImageData(fine.nx, fine.ny);
      for (let i = 0; i < fine.ny; i++) for (let j = 0; j < fine.nx; j++) if (valid[i * fine.nx + j]) im2.data[((fine.ny - 1 - i) * fine.nx + j) * 4 + 3] = 255;
      cc.putImageData(im2, 0, 0);
    }
    this.field = { canvas: c, grid, lo, hi, alpha: o.alpha, cmap: o.cmap, data: F, clip, unit: o.unit, label: o.label };
    this.draw();
    return { lo, hi };
  }

  setReadings(list) { this.readings = list || []; this.draw(); }
  setTrail(points) { this.trail = points || []; this.draw(); }
  setPaths(paths) { this.paths = paths || []; this.draw(); }
  setRobot(r) { this.robot = r; this.draw(); }
  setAPs(aps) { this.aps = aps.map((a) => ({ ...a })); this.draw(); }
  setDoors(doors) { this.doors = doors.map((d) => ({ ...d })); this.draw(); }
  setBarriers(b) { this.barriers = b || []; this.draw(); }
  setMarkers(m) { this.markers = m || []; this.draw(); }
  /** tokens: wire supports from the worker; grid: belief grid */
  setTokens(tokens, grid, opts = {}) { this.tokens = tokens ? { list: tokens, grid, kinds: opts.kinds ?? null } : null; this.draw(); }
  setHighlight(index) { this.highlight = index; this.draw(); }
  setOption(k, v) { this.opts[k] = v; if (k === 'theme') this._paintWalls(); this.draw(); }

  // ------------------------------------------------------------ drawing ----
  draw() {
    // a hidden map (the 3-D view is shown) is not drawn; it draws once when it comes into view
    if (this._raf || this.visible === false) return;
    this._raf = requestAnimationFrame(() => { this._raf = null; this._draw(); });
  }

  // The map is redrawn only when its state changes (no animation loop): this keeps it cheap
  // at rest and respects prefers-reduced-motion.

  _draw() {
    const ctx = this.ctx, { dpr } = this;
    const dark = this.opts.theme !== 'light';
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, this.W, this.H);
    const g = this.world.grid;
    const [sx0, sy0] = this.toScreen(g.x0 - g.res / 2, g.y(g.ny - 1) + g.res / 2);
    const sw = g.nx * g.res * this.scale, sh = g.ny * g.res * this.scale;

    // basemap
    if (this.ortho?.complete && this.ortho.naturalWidth && this.opts.basemap) {
      const o = this.world.meta.ortho;
      const [bx, by] = this.toScreen(o.x0, o.y1);
      ctx.save();
      ctx.globalAlpha = this.opts.basemapOpacity;
      if (this.opts.basemapFilter) ctx.filter = this.opts.basemapFilter;
      ctx.drawImage(this.ortho, bx, by, o.width * o.res * this.scale, o.height * o.res * this.scale);
      ctx.restore();
    }

    // field
    if (this.field) {
      const f = this.field, fg = f.grid;
      const [fx, fy] = this.toScreen(fg.x0 - fg.res / 2, fg.y0 + (fg.ny - 0.5) * fg.res);
      const fw = fg.nx * fg.res * this.scale, fh = fg.ny * fg.res * this.scale;
      ctx.save();
      ctx.globalAlpha = f.alpha;
      ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
      if (f.clip) {
        const tmp = this._tmp ||= document.createElement('canvas');
        if (tmp.width !== Math.ceil(this.W) || tmp.height !== Math.ceil(this.H)) { tmp.width = Math.ceil(this.W); tmp.height = Math.ceil(this.H); }
        const tc = tmp.getContext('2d');
        tc.clearRect(0, 0, tmp.width, tmp.height);
        tc.imageSmoothingEnabled = true;
        tc.drawImage(f.canvas, fx, fy, fw, fh);
        tc.globalCompositeOperation = 'destination-in';
        tc.imageSmoothingEnabled = false;
        tc.drawImage(f.clip, sx0, sy0, sw, sh);
        tc.globalCompositeOperation = 'source-over';
        ctx.drawImage(tmp, 0, 0, tmp.width, tmp.height);
      } else ctx.drawImage(f.canvas, fx, fy, fw, fh);
      ctx.restore();
    }

    // tokens
    if (this.tokens) this._drawTokens(ctx);

    // walls: vector strokes for FLaME-Sim homes (crisp at any zoom), the raster for scanned floors
    if (this.world.scene?.walls) this._drawVectorWalls(ctx, dark);
    else {
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.globalAlpha = dark ? 0.9 : 0.85;
      ctx.drawImage(this.wallCanvas, sx0, sy0, sw, sh);
      ctx.restore();
    }

    // room outlines + labels
    if (this.opts.roomOutlines && !this.world.scene?.walls) {
      ctx.save();
      ctx.strokeStyle = dark ? 'rgba(255,255,255,0.22)' : 'rgba(15,23,42,0.25)';
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      for (const r of this.roomEdges) for (const [a, b, c, d] of r.segs) {
        const [p0x, p0y] = this.toScreen(g.x0 + a * g.res, g.y0 + b * g.res), [p1x, p1y] = this.toScreen(g.x0 + c * g.res, g.y0 + d * g.res);
        ctx.moveTo(p0x, p0y); ctx.lineTo(p1x, p1y);
      }
      ctx.stroke();
      ctx.restore();
    }

    // barriers
    for (const b of this.barriers) {
      const [ax, ay] = this.toScreen(b.a[0], b.a[1]), [bx, by] = this.toScreen(b.b[0], b.b[1]);
      ctx.save(); ctx.strokeStyle = b.color ?? '#f97316'; ctx.lineWidth = 4; ctx.lineCap = 'round';
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke(); ctx.restore();
    }

    // doors
    for (const d of this.doors) {
      const [x, y] = d.center ?? [(d.segment[0][0] + d.segment[1][0]) / 2, (d.segment[0][1] + d.segment[1][1]) / 2];
      const [px, py] = this.toScreen(x, y);
      ctx.save();
      ctx.beginPath(); ctx.arc(px, py, d.hover ? 7 : 5, 0, Math.PI * 2);
      ctx.fillStyle = d.open ? (dark ? 'rgba(16,185,129,0.9)' : 'rgba(5,150,105,0.9)') : 'rgba(239,68,68,0.95)';
      ctx.strokeStyle = dark ? '#0b0f17' : '#fff'; ctx.lineWidth = 2;
      ctx.fill(); ctx.stroke(); ctx.restore();
    }

    // planned paths
    for (const p of this.paths) this._polyline(ctx, p.points, p.color ?? '#22d3ee', p.width ?? 2, p.dash);

    // trail
    if (this.trail.length > 1) this._polyline(ctx, this.trail, dark ? 'rgba(34,211,238,0.85)' : 'rgba(8,145,178,0.9)', 2.2);

    // readings
    if (this.readings.length) {
      const L = lut(this.field?.cmap ?? 'viridis');
      const lo = this.field?.lo ?? -80, hi = this.field?.hi ?? -30;
      const r = Math.max(1.6, Math.min(3.2, this.scale * 0.06));
      for (const [x, y, v] of this.readings) {
        const [px, py] = this.toScreen(x, y);
        const t = Math.max(0, Math.min(1, (v - lo) / (hi - lo))), li = Math.round(t * 255) * 3;
        ctx.beginPath(); ctx.arc(px, py, r, 0, Math.PI * 2);
        ctx.fillStyle = `rgb(${L[li]},${L[li + 1]},${L[li + 2]})`;
        ctx.strokeStyle = dark ? 'rgba(0,0,0,0.85)' : 'rgba(255,255,255,0.95)'; ctx.lineWidth = 1;
        ctx.fill(); ctx.stroke();
      }
    }

    // markers (goals, estimates)
    for (const m of this.markers) {
      const [px, py] = this.toScreen(m.x, m.y);
      ctx.save(); ctx.strokeStyle = m.color ?? '#facc15'; ctx.lineWidth = 2;
      if (m.kind === 'cross') { ctx.beginPath(); ctx.moveTo(px - 6, py - 6); ctx.lineTo(px + 6, py + 6); ctx.moveTo(px + 6, py - 6); ctx.lineTo(px - 6, py + 6); ctx.stroke(); }
      else { ctx.beginPath(); ctx.arc(px, py, m.r ?? 8, 0, Math.PI * 2); ctx.stroke(); }
      if (m.label) { ctx.font = `600 11px ${this.fontUI}`; ctx.fillStyle = m.color ?? '#facc15'; ctx.fillText(m.label, px + 10, py - 8); }
      ctx.restore();
    }

    // APs
    for (const a of this.aps) {
      if (a.on === false) continue;
      const [px, py] = this.toScreen(a.x, a.y);
      ctx.save();
      for (const [rad, al] of [[14, 0.55], [24, 0.3]]) {
        ctx.beginPath(); ctx.arc(px, py, rad, 0, Math.PI * 2);
        ctx.strokeStyle = dark ? `rgba(250,204,21,${al})` : `rgba(180,130,0,${al})`; ctx.lineWidth = 1.5; ctx.stroke();
      }
      ctx.translate(px, py);
      ctx.fillStyle = '#facc15'; ctx.strokeStyle = dark ? '#0b0f17' : '#1f2937'; ctx.lineWidth = 1.5;
      roundRect(ctx, -8, -5, 16, 10, 3); ctx.fill(); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(-5, -5); ctx.lineTo(-7, -12); ctx.moveTo(5, -5); ctx.lineTo(7, -12); ctx.stroke();
      ctx.restore();
    }

    // robot
    if (this.robot) {
      const [px, py] = this.toScreen(this.robot.x, this.robot.y);
      const rr = Math.max(6, 0.18 * this.scale);
      ctx.save(); ctx.translate(px, py); ctx.rotate(-(this.robot.theta ?? 0));
      ctx.beginPath(); ctx.arc(0, 0, rr + 5, 0, Math.PI * 2); ctx.fillStyle = 'rgba(34,211,238,0.18)'; ctx.fill();
      ctx.beginPath(); ctx.arc(0, 0, rr, 0, Math.PI * 2); ctx.fillStyle = '#0f172a'; ctx.fill();
      ctx.lineWidth = 2; ctx.strokeStyle = '#22d3ee'; ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(rr + 3, 0); ctx.stroke();
      ctx.restore();
    }

    // room labels
    if (this.opts.labels) {
      ctx.save();
      ctx.font = `600 ${Math.max(10, Math.min(13, this.scale * 0.28))}px ${this.fontUI}`;
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      for (const r of this.roomEdges) {
        const [px, py] = this.toScreen(r.centroid[0], r.centroid[1]);
        const text = `R${r.number}`;
        ctx.lineWidth = 3; ctx.strokeStyle = dark ? 'rgba(2,6,23,0.8)' : 'rgba(255,255,255,0.9)';
        ctx.strokeText(text, px, py); ctx.fillStyle = dark ? '#f8fafc' : '#0f172a'; ctx.fillText(text, px, py);
      }
      ctx.restore();
    }

    // hover readout
    if (this.hover && this.field) {
      const { px, py, value, room } = this.hover;
      const text = `${room ? `${String(room).replace(/^Room_(\d+)$/, 'R$1')}, ` : ''}${Number.isFinite(value) ? value.toFixed(1).replace('-', '−') : '—'} ${this.field.unit}`;
      ctx.save(); ctx.font = `600 12px ${this.fontUI}`;
      const w = ctx.measureText(text).width + 14;
      const bx = Math.min(px + 12, this.W - w - 4), by = Math.max(4, py - 30);
      ctx.fillStyle = dark ? 'rgba(2,6,23,0.88)' : 'rgba(255,255,255,0.95)';
      ctx.strokeStyle = dark ? 'rgba(148,163,184,0.4)' : 'rgba(15,23,42,0.2)';
      roundRect(ctx, bx, by, w, 22, 6); ctx.fill(); ctx.stroke();
      ctx.fillStyle = dark ? '#e2e8f0' : '#0f172a'; ctx.fillText(text, bx + 7, by + 15);
      ctx.restore();
    }
  }

  _drawTokens(ctx) {
    const { list, grid, kinds } = this.tokens;
    const dark = this.opts.theme !== 'light';
    for (const tk of list) {
      if (kinds && !kinds.includes(tk.kind)) continue;
      if (tk.kind === 'global') continue;
      const hl = this.highlight === tk.index;
      const col = TOKEN_COLORS[tk.kind];
      ctx.save();
      if (tk.cells && (tk.kind === 'epistemic' || tk.kind === 'boundary' || (tk.kind === 'room' && hl))) {
        ctx.fillStyle = col; ctx.globalAlpha = hl ? 0.55 : (tk.kind === 'epistemic' ? 0.32 : 0.22);
        const s = grid.res * this.scale;
        for (const c of tk.cells) {
          const i = Math.floor(c / grid.nx), j = c - i * grid.nx;
          const [px, py] = this.toScreen(grid.x0 + j * grid.res - grid.res / 2, grid.y0 + i * grid.res + grid.res / 2);
          ctx.fillRect(px, py, s + 0.5, s + 0.5);
        }
      } else if (tk.kind === 'patch' || tk.kind === 'object' || tk.kind === 'room') {
        const [x0, y0, x1, y1] = tk.rect;
        const [ax, ay] = this.toScreen(x0, y1), [bx, by] = this.toScreen(x1, y0);
        ctx.strokeStyle = col; ctx.globalAlpha = hl ? 1 : (tk.kind === 'room' ? 0 : 0.55);
        ctx.lineWidth = hl ? 2.5 : 1;
        if (tk.kind === 'object') ctx.setLineDash([2, 2]);
        ctx.strokeRect(ax, ay, bx - ax, by - ay);
        if (hl) { ctx.globalAlpha = 0.18; ctx.fillStyle = col; ctx.fillRect(ax, ay, bx - ax, by - ay); }
      }
      ctx.restore();
    }
    void dark;
  }

  _polyline(ctx, pts, color, width, dash) {
    if (!pts || pts.length < 2) return;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineJoin = 'round'; ctx.lineCap = 'round';
    if (dash) ctx.setLineDash(dash);
    ctx.beginPath();
    pts.forEach(([x, y], i) => { const [px, py] = this.toScreen(x, y); if (i) ctx.lineTo(px, py); else ctx.moveTo(px, py); });
    ctx.stroke(); ctx.restore();
  }

  // -------------------------------------------------------- interaction ----
  _bindPointer() {
    const c = this.canvas;
    let drag = null;
    const pos = (e) => { const r = c.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    const hitAP = (px, py) => this.aps.findIndex((a) => { if (a.on === false) return false; const [x, y] = this.toScreen(a.x, a.y); return Math.hypot(px - x, py - y) < 14; });
    const hitDoor = (px, py) => this.doors.findIndex((d) => { const ctr = d.center ?? [(d.segment[0][0] + d.segment[1][0]) / 2, (d.segment[0][1] + d.segment[1][1]) / 2]; const [x, y] = this.toScreen(ctr[0], ctr[1]); return Math.hypot(px - x, py - y) < 10; });
    c.addEventListener('pointerdown', (e) => {
      const [px, py] = pos(e);
      const ai = this.opts.draggableAPs ? hitAP(px, py) : -1;
      if (ai >= 0) { drag = ai; c.setPointerCapture(e.pointerId); this.emit('apdragstart', { index: ai }); return; }
      const di = this.opts.clickableDoors ? hitDoor(px, py) : -1;
      if (di >= 0) { this.emit('doorclick', { door: this.doors[di], index: di }); return; }
      const [x, y] = this.toWorld(px, py);
      this.emit('click', { x, y, px, py });
    });
    c.addEventListener('pointermove', (e) => {
      const [px, py] = pos(e);
      if (drag !== null) {
        const [x, y] = this.toWorld(px, py);
        const g = this.world.grid;
        if (g.inside(x, y) && this.world.valid[g.idx(x, y)]) { this.aps[drag].x = x; this.aps[drag].y = y; this.emit('apdrag', { index: drag, x, y, aps: this.aps }); this.draw(); }
        return;
      }
      const [x, y] = this.toWorld(px, py);
      const g = this.world.grid;
      let value = NaN, room = null;
      if (g.inside(x, y)) {
        const k = g.idx(x, y);
        if (this.world.valid[k]) {
          room = this.world.roomAt?.(x, y)?.id ?? null;
          if (this.field) { const fg = this.field.grid; const j = Math.round((x - fg.x0) / fg.res), i = Math.round((y - fg.y0) / fg.res); if (i >= 0 && j >= 0 && i < fg.ny && j < fg.nx) value = this.field.data[i * fg.nx + j]; }
        }
      }
      this.hover = room || Number.isFinite(value) ? { px, py, value, room, x, y } : null;
      c.style.cursor = (this.opts.draggableAPs && hitAP(px, py) >= 0) ? 'grab' : (this.opts.clickableDoors && hitDoor(px, py) >= 0) ? 'pointer' : (this.opts.clickCursor ?? 'crosshair');
      this.emit('hover', this.hover);
      this.draw();
    });
    const end = () => { if (drag !== null) { this.emit('apdragend', { index: drag, aps: this.aps }); drag = null; } };
    c.addEventListener('pointerup', end);
    c.addEventListener('pointercancel', end);
    c.addEventListener('pointerleave', () => { this.hover = null; this.draw(); });
  }

  destroy() { this.ro.disconnect(); this.io.disconnect(); this.canvas.remove(); }
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}

/** A small legend element for a colormap range. */
export function legend(cmapGradient, lo, hi, unit = 'dBm', label = '') {
  const el = document.createElement('div');
  el.className = 'fl-legend';
  el.innerHTML = `<span class="fl-legend-label">${label}</span><span class="fl-legend-lo">${lo.toFixed(0).replace(/^-/, '−')}</span><span class="fl-legend-bar" style="background:${cmapGradient}"></span><span class="fl-legend-hi">${hi.toFixed(0).replace(/^-/, '−')} ${unit}</span>`;
  return el;
}

export { cssVar };
