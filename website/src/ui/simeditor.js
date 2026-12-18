// FLaME-Sim intervention editor: pick one of nine FLaME-Sim test scenes and apply the paper's interventions
// (Table 2) freely. Move, add, switch off or remove sources; open and close doors; add barriers of any
// material and remove them; change the wall material; change power and the path loss exponent. The factual
// and the counterfactual field both come from the simulator's propagation model (paper Eq. 22–25):
// distance loss plus one material loss per wall, door leaf or object crossed. FLaME-Sim has no reflections.
import { h, icon, keepFocus } from './dom.js';
import { FieldMap, legend } from './fieldmap.js';
import { gradient } from '../shared/colormaps.js';
import { SimWorld } from '../engine/world.js';
import { loadJSON } from '../engine/assets.js';
import { MATERIAL_DB } from '../engine/propagation.js';
import { roomDeltas } from '../engine/interventions.js';
import { track } from '../shared/track.js';
import { webglAvailable } from '../shared/webgl.js';

const MAT_COLOR = { drywall: '#9ca3af', brick: '#b45309', tile: '#0e7490', wood: '#92400e', glass: '#38bdf8', metal: '#334155', plastic: '#a855f7', fabric: '#f472b6' };
const MATS = Object.keys(MATERIAL_DB).sort((a, b) => MATERIAL_DB[a] - MATERIAL_DB[b]);
const RANGE = [-90, -35];
const REFINE = 2;   // fields are drawn on a grid twice as fine as the simulator's once an edit is released
const webgl = webglAvailable;
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const num = (v, d = 1) => (Number.isFinite(v) ? v.toFixed(d).replace('-', '−') : '–');
const signed = (v, d = 1) => (!Number.isFinite(v) ? '–' : Math.abs(v) < 0.5 * 10 ** -d ? (0).toFixed(d) : `${v > 0 ? '+' : '−'}${Math.abs(v).toFixed(d)}`);

export class SimEditor {
  constructor(el, { theme = 'light' } = {}) {
    this.el = el; this.theme = theme;
    this.view = 'after'; this.mode = null; this.material = 'brick'; this.wallMat = '';
    this.gl = webgl();
    this.surface = this.gl ? '3d' : 'plan';
    el.classList.add('fl-simedit');
    // the 3-D home is built only once the editor is on screen (it costs a WebGL context and models)
    this.onScreen = false;
    this.io = new IntersectionObserver((es) => { this.onScreen = es.some((e) => e.isIntersecting); this.maybe3d(); }, { rootMargin: '150px' });
    this.io.observe(el);
    this.listEl = h('div', { class: 'fl-chips fl-sim-list' });
    this.mapEl = h('div', { class: 'fl-sim-map' });
    this.view3dEl = h('div', { class: 'fl-sim-map fl-sim-3d', hidden: true });
    this.overlayEl = h('div', { class: 'fl-sandbox-overlay' });
    this.hintEl = h('div', { class: 'fl-hint', 'aria-live': 'polite' }, '');
    this.sideEl = h('div', { class: 'fl-simedit-side' });
    this.tableEl = h('div', { class: 'fl-delta-table' });
    this.infoEl = h('p', { class: 'fl-note fl-simedit-info' });
    el.replaceChildren(this.listEl,
      h('div', { class: 'fl-simedit-body' },
        h('div', { class: 'fl-simedit-main' },
          h('div', { class: 'fl-sim-stage' }, this.mapEl, this.view3dEl, this.overlayEl, this.hintEl),
          this.tableEl),
        h('div', { class: 'fl-simedit-col' }, this.sideEl)),
      this.infoEl);
    this.init();
  }

  async init() {
    this.index = await loadJSON('data/sim-index.json');
    await this.select(this.index.find((s) => s.level === 'medium')?.id ?? this.index[0].id);
  }

  renderList() {
    keepFocus(this.listEl, () => this.listEl.replaceChildren(...this.index.map((s) => {
      const what = `${s.rooms} rooms, ${s.sources} ${s.sources > 1 ? 'sources' : 'source'}`;
      return h('button', { type: 'button', class: `fl-chip${s.id === this.id ? ' is-on' : ''}`, 'aria-pressed': String(s.id === this.id), 'data-k': s.id, onclick: () => { if (s.id !== this.id) this.select(s.id); }, title: what, 'aria-label': `${cap(s.level)} scene, ${what}, ${Math.round(s.area)} square metres` }, `${cap(s.level)}, ${Math.round(s.area)}\u00a0m²`);
    })));
  }

  async select(id) {
    this.id = id; this.renderList();
    const base = await SimWorld.load(id);
    if (this.disposed || id !== this.id) return;   // another scene was chosen, or the editor closed, while it loaded
    this.base = base;
    this.world = this.base.clone();
    this.F0 = this.base.truth(); this.F0f = null; this.F1f = null;
    this.twin?.dispose(); this.twin = null; this.view3dEl.replaceChildren();
    this.mode = null;
    this.map?.destroy(); this.mapEl.replaceChildren();
    this.map = new FieldMap(this.mapEl, this.world, { theme: this.theme, basemap: false, clickableDoors: true, draggableAPs: true, fieldAlpha: 0.95, padTop: 52, padBottom: 44, ariaLabel: 'Floorplan of the scene with the WiFi field. Drag a source, or tap a door to open or close it.' });
    this.map.on('apdrag', ({ index, x, y }) => { const s = this.activeSources()[index]; if (s) { s.position = [x, y]; this.changed(true); } });
    this.map.on('apdragend', () => this.changed());
    this.map.on('doorclick', ({ door }) => { const d = this.world.scene.doors.find((x) => x.door_id === door.id); if (d) { d.is_open = !d.is_open; this.changed(); } });
    this.map.on('click', ({ x, y }) => this.onMapClick(x, y));
    this.changed();
  }

  /** Routers drawn on the map: those switched on (the map drags only these). */
  /** Free the 3-D view and the map (the playground mounts one panel at a time). */
  dispose() {
    // a closed editor builds nothing more: its observer would otherwise build a 3-D view in the detached panel
    this.disposed = true; this.id = null;
    this.io.disconnect();
    if (this._raf) cancelAnimationFrame(this._raf);
    this.twin?.dispose(); this.twin = null;
    this.map?.destroy(); this.map = null;
    this.el.replaceChildren();
  }

  /** Back to the scene as generated, without loading it again. */
  resetScene() {
    this.wallMat = ''; this.mode = null;
    for (const [k, v] of Object.entries(this.base.clone().scene)) this.world.scene[k] = v;
    this.hint('The scene is back as generated.');
    this.changed();
  }

  /** Placing a source or a barrier needs a click on the plan: switch to it from the 3-D view. */
  toPlan() { if (this.surface === '3d') this.setSurface('plan'); }

  activeSources() { return this.world.scene.sources.filter((s) => s.on !== false); }

  onMapClick(x, y) {
    const sc = this.world.scene;
    if (this.mode === 'add-ap') {
      const s0 = sc.sources[0] ?? this.base.scene.sources[0];
      sc.sources.push({ ...s0, source_id: `ap_${sc.sources.length + 1}`, position: [x, y], on: true });
      this.mode = null; this.hint('Source added. Drag it to move it.'); this.changed();
    } else if (this.mode === 'barrier-a') { this._a = [x, y]; this.mode = 'barrier-b'; this.hint('Now the other end.'); }
    else if (this.mode === 'barrier-b') {
      sc.barriers.push({ id: `barrier_${Date.now().toString(36)}`, segment: [this._a, [x, y]], material: this.material });
      this.mode = null; this.hint(`${cap(this.material)} barrier added.`); this.changed();
    }
  }

  hint(t, sticky = true) { this.hintEl.textContent = t; if (sticky) this._hintUntil = performance.now() + 3500; }

  /** Re-render after an edit; `live` while dragging (no table, no tracking). */
  changed(live = false) {
    if (this.disposed) return;
    this.world._cache = new Map();
    if (this._raf) cancelAnimationFrame(this._raf);
    this._raf = requestAnimationFrame(() => {
      this._raf = null;
      if (this.disposed) return;
      this.F1 = this.world.truth();
      this.F1f = live ? null : this.world.truthFine(REFINE);
      this.paint();
      this.maybe3d();
      if (!live) { this.renderSide(); this.renderTable(); track('sim_edit', { home: this.id, routers: this.activeSources().length, barriers: this.world.scene.barriers.length, closed: this.world.scene.doors.filter((d) => !d.is_open).length }); }
    });
  }

  /** The field for the current view: on the fine display grid when the last edit is released. */
  viewField() {
    const fine = this.F1f ? (this.F0f ??= this.base.truthFine(REFINE)) : null;
    const g = fine ? this.F1f.grid : this.world.grid, grid = { x0: g.x0, y0: g.y0, res: g.res, nx: g.nx, ny: g.ny };
    const F0 = fine ? fine.field : this.F0, F1 = fine ? this.F1f.field : this.F1, valid = fine ? this.F1f.valid : undefined;
    if (this.view === 'change') {
      const D = new Float32Array(F0.length);
      for (let k = 0; k < D.length; k++) D[k] = F1[k] - F0[k];
      return { F: D, grid, valid, cmap: 'rdbu', range: [-20, 20], unit: 'dB' };
    }
    return { F: this.view === 'before' ? F0 : F1, grid, valid, cmap: 'viridis', range: RANGE, unit: 'dBm' };
  }

  /** Build the 3-D view when it is wanted, the editor is on screen and nothing is loading. */
  maybe3d() { if (!this.disposed && this.surface === '3d' && this.onScreen && this.world && !this.twin && !this._twinP) this.setSurface('3d'); }

  /** Plan (editable 2-D map) or 3-D (the realistic home with the field on its floor). The plan
   *  stays on screen while the 3-D home loads. */
  async setSurface(kind) {
    if (this.disposed) return;
    this.surface = kind;
    const show = () => { const three = this.surface === '3d' && !!this.twin; this.mapEl.hidden = three; this.view3dEl.hidden = !three; };
    if (kind === '3d' && !this.twin && !this._twinP && this.world && this.onScreen) {
      const seq = this.id;
      this.hint('Loading the 3-D scene…');
      this._twinP = import('./twin3d.js').then(({ Twin3D }) => Twin3D.create(this.view3dEl, this.world, { theme: 'light', background: '#ffffff', mode: 'model', fit: 0.98 }));
      try { const t = await this._twinP; if (this.disposed || seq !== this.id) { t.dispose(); return; } else { this.twin = t; this._key3d = undefined; this._walls3d = undefined; this._hintUntil = 0; } }
      catch { this.surface = 'plan'; this.hint('3-D is not available here. Showing the plan.'); }
      finally { this._twinP = null; }
    }
    if (this.disposed) return;
    show();
    this.paint();
  }

  paint3d(vf) {
    const t = this.twin; if (!t || this.surface !== '3d') return;
    const shown = this.view === 'before' ? this.base : this.world;
    const key = JSON.stringify([shown.scene.doors.map((d) => d.is_open), shown.scene.barriers, shown.scene.walls.map((x) => x.material)]);
    if (key !== this._key3d) {
      const walls = JSON.stringify(shown.scene.walls.map((x) => x.material)) !== this._walls3d;
      t.world = shown; t.refreshHome({ walls: walls && this._walls3d !== undefined });
      this._key3d = key; this._walls3d = JSON.stringify(shown.scene.walls.map((x) => x.material));
    }
    t.setAPs(shown.aps.filter((a) => a.on !== false));
    t.setField(vf.F, vf.grid, { cmap: vf.cmap, lo: vf.range[0], hi: vf.range[1], mask: vf.valid ?? null, opacity: 0.86 });
  }

  paint() {
    if (this.disposed || !this.map) return;
    const w = this.world;
    const vf = this.viewField();
    this.map.setField(vf.F, vf.grid, { cmap: vf.cmap, range: vf.range, unit: vf.unit, valid: vf.valid });
    this.paint3d(vf);
    if (!this.mode && !(performance.now() < (this._hintUntil ?? 0))) this.hint(this.surface === '3d' ? 'Drag to turn the view. Use Plan to move sources, open or close doors and add barriers.' : 'Drag a source. Tap or click a door to open or close it.', false);
    const shown = this.view === 'before' ? this.base : w;
    this.map.setDoors(shown.doors.map((d) => ({ ...d, center: [(d.segment[0][0] + d.segment[1][0]) / 2, (d.segment[0][1] + d.segment[1][1]) / 2] })));
    this.map.setAPs(this.view === 'before' ? this.base.aps.filter((a) => a.on) : this.activeSources().map((s) => ({ id: s.source_id, x: s.position[0], y: s.position[1], pTx: s.power_dbm, on: true })));
    this.map.setBarriers(this.view === 'before' ? [] : w.scene.barriers.map((b) => ({ id: b.id, a: b.segment[0], b: b.segment[1], color: MAT_COLOR[b.material] })));
    this.map.refreshWalls();
    const views = [['before', 'Factual'], ['after', 'Counterfactual'], ['change', 'Change']];   // the paper's factual and counterfactual fields
    const surfaces = this.gl ? [['3d', '3-D'], ['plan', 'Plan']] : [];
    keepFocus(this.overlayEl, () => this.overlayEl.replaceChildren(
      h('div', { class: 'fl-chip-row' },
        surfaces.length ? h('div', { class: 'fl-chips', role: 'group', 'aria-label': 'View' }, surfaces.map(([k, label]) => h('button', { type: 'button', class: `fl-chip${this.surface === k ? ' is-on' : ''}`, 'aria-pressed': String(this.surface === k), 'data-k': `surface-${k}`, onclick: () => { if (this.surface !== k) this.setSurface(k); } }, label))) : null,
        h('div', { class: 'fl-chips', role: 'group', 'aria-label': 'Field' }, views.map(([k, label]) => h('button', { type: 'button', class: `fl-chip${this.view === k ? ' is-on' : ''}`, 'aria-pressed': String(this.view === k), 'data-k': `view-${k}`, onclick: () => { this.view = k; this.paint(); } }, label)))),
      this.view === 'change' ? legend(gradient('rdbu'), -20, 20, 'dB', 'Change') : legend(gradient('viridis'), RANGE[0], RANGE[1], 'dBm', this.view === 'before' ? 'Factual field' : 'Counterfactual field')));
    const s = this.base.scene;
    this.infoEl.textContent = `A ${this.base.meta.level} FLaME-Sim scene from the test split (seed ${this.base.meta.seed}) with ${Object.keys(s.rooms).length} rooms, ${s.doors.length} doors and ${s.objects.length} objects. Each wall, door leaf, object or barrier crossed costs its material’s loss (${MATS.map((m) => `${m} ${MATERIAL_DB[m]} dB`).join(', ')}). FLaME-Sim models no reflections.`;
  }

  /** A clear spot near the middle of a room (away from objects), for a source placed from a list. */
  freeSpot(r) {
    const objs = this.world.scene.objects.filter((o) => o.room === r.id);
    const blocked = (x, y) => objs.some((o) => Math.abs(x - o.position[0]) < o.size[0] / 2 + 0.25 && Math.abs(y - o.position[1]) < o.size[1] / 2 + 0.25);
    const [x0, y0, x1, y1] = r.rect, [cx, cy] = r.centroid;
    let best = [cx, cy], bd = Infinity;
    for (let a = 0; a <= 8; a++) for (let b = 0; b <= 8; b++) {
      const x = x0 + 0.4 + ((x1 - x0 - 0.8) * a) / 8, y = y0 + 0.4 + ((y1 - y0 - 0.8) * b) / 8;
      const d = Math.hypot(x - cx, y - cy);
      if (!blocked(x, y) && d < bd) { bd = d; best = [x, y]; }
    }
    return best;
  }

  roomLabel(r) { return `R${r.number} ${cap(r.name ?? '')}`.trim(); }

  renderSide() {
    const w = this.world, sc = w.scene, srcs = sc.sources;
    const slider = (key, label, min, max, step, value, unit, on) => {
      const out = h('output', {}, `${value}${unit}`);
      const inp = h('input', { type: 'range', min, max, step, value, class: 'fl-range', 'aria-label': label, 'data-k': key, oninput: (e) => { out.textContent = `${e.target.value}${unit}`; on(+e.target.value, true); }, onchange: (e) => on(+e.target.value, false) });
      return h('label', { class: 'fl-slider' }, h('span', {}, label), inp, out);
    };
    const baseP = this.base.scene.sources[0].power_dbm, baseN = this.base.scene.sources[0].path_loss_exponent;
    const curP = (srcs[0]?.power_dbm ?? baseP) - baseP, curN = srcs[0]?.path_loss_exponent ?? baseN;
    // each source: the room it is in (choose another to move it there), switch off, remove
    const routerRows = srcs.map((s, i) => {
      const here = w.roomAt(s.position[0], s.position[1]);
      const room = h('select', { class: 'fl-select fl-select-sm', 'aria-label': `Room of source ${i + 1}`, 'data-k': `r${i}-room`, onchange: (e) => { const r = w.rooms.find((x) => x.id === e.target.value); if (r) { s.position = this.freeSpot(r); this.changed(); } } },
        w.rooms.map((r) => h('option', { value: r.id, selected: r === here }, this.roomLabel(r))));
      return h('div', { class: 'fl-router-row' },
        h('span', { class: 'fl-router-name' }, `Source ${i + 1}`), room,
        h('button', { type: 'button', class: 'fl-btn fl-btn-sm', 'data-k': `r${i}-on`, 'aria-pressed': String(s.on === false), onclick: () => { s.on = s.on === false; this.changed(); } }, s.on === false ? 'Switch on' : 'Switch off'),
        srcs.length > 1 ? h('button', { type: 'button', class: 'fl-btn fl-btn-sm fl-btn-ghost', 'aria-label': `Remove source ${i + 1}`, 'data-k': `r${i}-remove`, onclick: () => { srcs.splice(i, 1); this.changed(); } }, 'Remove') : null);
    });
    const barrierRows = sc.barriers.map((b, i) => h('div', { class: 'fl-router-row' },
      h('span', {}, h('i', { class: 'fl-swatch', style: { background: MAT_COLOR[b.material] } }), `${cap(b.material)} barrier`),
      h('button', { type: 'button', class: 'fl-btn fl-btn-sm fl-btn-ghost', 'aria-label': `Remove barrier ${i + 1}`, 'data-k': `b${i}-remove`, onclick: () => { sc.barriers.splice(i, 1); this.changed(); } }, 'Remove')));
    const allOpen = sc.doors.every((d) => d.is_open);
    // one chip per door, named by the rooms it joins (open = pressed)
    const doorName = (d) => (d.rooms ?? []).map((id) => id.replace('Room_', 'R')).join('–') || d.door_id.replace('door_', 'Door ');
    const doorChips = h('div', { class: 'fl-chips fl-door-chips', role: 'group', 'aria-label': 'Doors, pressed when open' },
      sc.doors.map((d) => h('button', { type: 'button', class: `fl-chip fl-chip-sm${d.is_open ? ' is-on' : ''}`, 'aria-pressed': String(!!d.is_open), 'data-k': `door-${d.door_id}`, title: `${d.rooms?.length ? `Door between ${d.rooms.map((id) => id.replace('Room_', 'R')).join(' and ')}` : doorName(d)}, ${d.is_open ? 'open' : 'closed'}`, onclick: () => { d.is_open = !d.is_open; this.changed(); } }, doorName(d))));
    const matSel = h('select', { class: 'fl-select', 'aria-label': 'Barrier material', 'data-k': 'barrier-mat', onchange: (e) => { this.material = e.target.value; } }, MATS.map((m) => h('option', { value: m, selected: m === this.material }, `${cap(m)}, ${MATERIAL_DB[m]} dB`)));
    const wallSel = h('select', { class: 'fl-select', 'aria-label': 'Wall material', 'data-k': 'wall-mat', onchange: (e) => { this.wallMat = e.target.value; for (const [i, wl] of sc.walls.entries()) wl.material = this.wallMat || this.base.scene.walls[i].material; this.changed(); } },
      [h('option', { value: '', selected: !this.wallMat }, 'As generated'), ...MATS.map((m) => h('option', { value: m, selected: m === this.wallMat }, `${cap(m)}, ${MATERIAL_DB[m]} dB`))]);
    // keyboard: "Add source" puts it straight into the room farthest from the others (move it with its room list)
    const addRouter = (e) => {
      if (e.detail !== 0) { this.mode = 'add-ap'; this.toPlan(); this.hint('Tap or click the plan to place a source.'); return; }
      const on = this.activeSources();
      const far = w.rooms.reduce((a, r) => { const d = Math.min(...on.map((s) => Math.hypot(s.position[0] - r.centroid[0], s.position[1] - r.centroid[1])), Infinity); return d > a.d ? { r, d } : a; }, { r: w.rooms[0], d: -1 }).r;
      const [x, y] = this.freeSpot(far);
      const s0 = sc.sources[0] ?? this.base.scene.sources[0];
      sc.sources.push({ ...s0, source_id: `ap_${sc.sources.length + 1}`, position: [x, y], on: true });
      this.hint(`Source added in ${this.roomLabel(far)}.`); this.changed();
    };
    keepFocus(this.sideEl, () => this.sideEl.replaceChildren(...[
      h('div', { class: 'fl-eyebrow' }, 'WiFi sources'),
      ...routerRows,
      h('div', { class: 'fl-btn-row' }, h('button', { type: 'button', class: 'fl-btn', 'data-k': 'add-router', onclick: addRouter }, 'Add source')),
      slider('power', 'Change power', -10, 10, 1, curP, ' dB', (v, live) => { for (const s of srcs) s.power_dbm = baseP + v; this.changed(live); }),
      slider('ple', 'Path loss exponent', 1.6, 4.0, 0.1, +curN.toFixed(2), '', (v, live) => { for (const s of srcs) s.path_loss_exponent = v; this.changed(live); }),
      h('div', { class: 'fl-eyebrow' }, 'Doors'),
      doorChips,
      h('div', { class: 'fl-btn-row' }, h('button', { type: 'button', class: 'fl-btn', 'data-k': 'doors-all', onclick: () => { for (const d of sc.doors) d.is_open = !allOpen; this.changed(); } }, allOpen ? 'Close all doors' : 'Open all doors')),
      h('div', { class: 'fl-eyebrow' }, 'Barriers'),
      h('div', { class: 'fl-btn-row' }, matSel, h('button', { type: 'button', class: 'fl-btn', 'data-k': 'add-barrier', onclick: () => { this.mode = 'barrier-a'; this.toPlan(); this.hint(`Tap or click the plan where the ${this.material} barrier starts.`); } }, 'Add barrier')),
      ...barrierRows,
      sc.barriers.length > 1 ? h('div', { class: 'fl-btn-row' }, h('button', { type: 'button', class: 'fl-btn fl-btn-ghost', 'data-k': 'barriers-clear', onclick: () => { sc.barriers.length = 0; this.changed(); } }, 'Remove all barriers')) : null,
      h('div', { class: 'fl-eyebrow' }, 'Walls'),
      h('label', { class: 'fl-slider' }, h('span', {}, 'Wall material'), wallSel),
      h('div', { class: 'fl-btn-row' }, h('button', { type: 'button', class: 'fl-btn fl-btn-ghost', 'data-k': 'reset', onclick: () => this.resetScene() }, icon('reset'), 'Reset the scene'))].filter(Boolean)));
  }

  renderTable() {
    const rows = roomDeltas(this.base, this.F0, this.F1, -55);
    const max = Math.max(5, ...rows.map((r) => Math.abs(r.delta)));
    this.tableEl.replaceChildren(
      h('div', { class: 'fl-eyebrow' }, 'Mean signal per room'),
      ...rows.map((r) => h('div', { class: 'fl-delta-row' },
        h('span', { class: 'fl-delta-room' }, `${r.id.replace('Room_', 'R')} ${cap(r.name ?? '')}`),
        h('span', { class: 'fl-delta-vals' }, `${num(r.before)} → ${num(r.after)}`),
        h('span', { class: 'fl-delta-bar' }, h('i', { class: r.delta >= 0 ? 'up' : 'down', style: { width: `${Math.min(50, 50 * Math.abs(r.delta) / max)}%`, [r.delta >= 0 ? 'left' : 'right']: '50%' } })),
        h('b', { class: r.delta >= 0.05 ? 'up' : r.delta <= -0.05 ? 'down' : '' }, `${signed(r.delta)}\u00a0dB`))));
  }
}

