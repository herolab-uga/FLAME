// FLaME-Sim editor: pick one of nine generated test homes and edit it freely. Move, add, switch
// off or remove routers; open and close doors; add barriers of any material and remove them;
// rebuild the walls in another material; change transmit power and the path-loss exponent.
// Both fields come from the simulator's propagation model (paper Eq. 22–25): distance loss plus
// one material loss per wall, door leaf or object crossed. FLaME-Sim has no reflections.
import { h, icon } from './dom.js';
import { FieldMap, legend } from './fieldmap.js';
import { gradient } from '../shared/colormaps.js';
import { SimWorld } from '../engine/world.js';
import { loadJSON } from '../engine/assets.js';
import { MATERIAL_DB } from '../engine/propagation.js';
import { roomDeltas } from '../engine/interventions.js';
import { track } from '../shared/track.js';

const MAT_COLOR = { drywall: '#9ca3af', brick: '#b45309', tile: '#0e7490', wood: '#92400e', glass: '#38bdf8', metal: '#334155', plastic: '#a855f7', fabric: '#f472b6' };
const MATS = Object.keys(MATERIAL_DB).sort((a, b) => MATERIAL_DB[a] - MATERIAL_DB[b]);
const RANGE = [-90, -35];
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const num = (v, d = 1) => (Number.isFinite(v) ? v.toFixed(d).replace('-', '−') : '–');
const signed = (v, d = 1) => (!Number.isFinite(v) ? '–' : Math.abs(v) < 0.5 * 10 ** -d ? (0).toFixed(d) : `${v > 0 ? '+' : '−'}${Math.abs(v).toFixed(d)}`);

export class SimEditor {
  constructor(el, { theme = 'light' } = {}) {
    this.el = el; this.theme = theme;
    this.view = 'after'; this.mode = null; this.material = 'brick'; this.wallMat = '';
    el.classList.add('fl-simedit');
    this.listEl = h('div', { class: 'fl-chips fl-sim-list' });
    this.mapEl = h('div', { class: 'fl-sim-map' });
    this.overlayEl = h('div', { class: 'fl-sandbox-overlay' });
    this.hintEl = h('div', { class: 'fl-hint' }, 'Drag a router. Tap or click a door to open or close it (green open, red closed).');
    this.sideEl = h('div', { class: 'fl-simedit-side' });
    this.tableEl = h('div', { class: 'fl-delta-table' });
    this.infoEl = h('p', { class: 'fl-note fl-simedit-info' });
    el.replaceChildren(this.listEl,
      h('div', { class: 'fl-simedit-body' },
        h('div', { class: 'fl-sim-stage' }, this.mapEl, this.overlayEl, this.hintEl),
        h('div', { class: 'fl-simedit-col' }, this.sideEl, this.tableEl)),
      this.infoEl);
    this.init();
  }

  async init() {
    this.index = await loadJSON('data/sim-index.json');
    await this.select(this.index.find((s) => s.level === 'medium')?.id ?? this.index[0].id);
  }

  renderList() {
    this.listEl.replaceChildren(...this.index.map((s) => h('button', { type: 'button', class: `fl-chip${s.id === this.id ? ' is-on' : ''}`, 'aria-pressed': String(s.id === this.id), onclick: () => this.select(s.id), title: `${s.rooms} rooms, ${s.sources} ${s.sources > 1 ? 'routers' : 'router'}` }, `${cap(s.level)}, ${Math.round(s.area)} m²`)));
  }

  async select(id) {
    this.id = id; this.renderList();
    this.base = await SimWorld.load(id);
    this.world = this.base.clone();
    this.F0 = this.base.truth();
    this.mode = null;
    this.map?.destroy(); this.mapEl.replaceChildren();
    this.map = new FieldMap(this.mapEl, this.world, { theme: this.theme, basemap: false, clickableDoors: true, draggableAPs: true, fieldAlpha: 0.95 });
    this.map.on('apdrag', ({ index, x, y }) => { const s = this.activeSources()[index]; if (s) { s.position = [x, y]; this.changed(true); } });
    this.map.on('apdragend', () => this.changed());
    this.map.on('doorclick', ({ door }) => { const d = this.world.scene.doors.find((x) => x.door_id === door.id); if (d) { d.is_open = !d.is_open; this.changed(); } });
    this.map.on('click', ({ x, y }) => this.onMapClick(x, y));
    this.changed();
  }

  /** Routers drawn on the map: those switched on (the map drags only these). */
  activeSources() { return this.world.scene.sources.filter((s) => s.on !== false); }

  onMapClick(x, y) {
    const sc = this.world.scene;
    if (this.mode === 'add-ap') {
      const s0 = sc.sources[0] ?? this.base.scene.sources[0];
      sc.sources.push({ ...s0, source_id: `ap_${sc.sources.length + 1}`, position: [x, y], on: true });
      this.mode = null; this.hint('Router added. Drag it to move it.'); this.changed();
    } else if (this.mode === 'barrier-a') { this._a = [x, y]; this.mode = 'barrier-b'; this.hint('Now the other end.'); }
    else if (this.mode === 'barrier-b') {
      sc.barriers.push({ id: `barrier_${Date.now().toString(36)}`, segment: [this._a, [x, y]], material: this.material });
      this.mode = null; this.hint(`${cap(this.material)} barrier added.`); this.changed();
    }
  }

  hint(t) { this.hintEl.textContent = t; }

  /** Re-render after an edit; `live` while dragging (no table, no tracking). */
  changed(live = false) {
    this.world._cache = new Map();
    if (this._raf) cancelAnimationFrame(this._raf);
    this._raf = requestAnimationFrame(() => {
      this._raf = null;
      this.F1 = this.world.truth();
      this.paint();
      if (!live) { this.renderSide(); this.renderTable(); track('sim_edit', { home: this.id, routers: this.activeSources().length, barriers: this.world.scene.barriers.length, closed: this.world.scene.doors.filter((d) => !d.is_open).length }); }
    });
  }

  paint() {
    const w = this.world, g = w.grid, full = { x0: g.x0, y0: g.y0, res: g.res, nx: g.nx, ny: g.ny };
    if (this.view === 'change') {
      const D = new Float32Array(this.F0.length);
      for (let k = 0; k < D.length; k++) D[k] = this.F1[k] - this.F0[k];
      this.map.setField(D, full, { cmap: 'rdbu', range: [-20, 20], unit: 'dB' });
    } else this.map.setField(this.view === 'before' ? this.F0 : this.F1, full, { cmap: 'viridis', range: RANGE, unit: 'dBm' });
    const shown = this.view === 'before' ? this.base : w;
    this.map.setDoors(shown.doors.map((d) => ({ ...d, center: [(d.segment[0][0] + d.segment[1][0]) / 2, (d.segment[0][1] + d.segment[1][1]) / 2] })));
    this.map.setAPs(this.view === 'before' ? this.base.aps.filter((a) => a.on) : this.activeSources().map((s) => ({ id: s.source_id, x: s.position[0], y: s.position[1], pTx: s.power_dbm, on: true })));
    this.map.setBarriers(this.view === 'before' ? [] : w.scene.barriers.map((b) => ({ id: b.id, a: b.segment[0], b: b.segment[1], color: MAT_COLOR[b.material] })));
    this.map.refreshWalls();
    const views = [['before', 'Before'], ['after', 'After the edits'], ['change', 'Change']];
    this.overlayEl.replaceChildren(
      h('div', { class: 'fl-chips' }, views.map(([k, label]) => h('button', { type: 'button', class: `fl-chip${this.view === k ? ' is-on' : ''}`, 'aria-pressed': String(this.view === k), onclick: () => { this.view = k; this.paint(); } }, label))),
      this.view === 'change' ? legend(gradient('rdbu'), -20, 20, 'dB', 'Change') : legend(gradient('viridis'), RANGE[0], RANGE[1], 'dBm', this.view === 'before' ? 'Before' : 'After'));
    const s = this.base.scene;
    this.infoEl.textContent = `${cap(this.base.meta.level)} home, seed ${this.base.meta.seed}, test split: ${Object.keys(s.rooms).length} rooms, ${s.doors.length} doors, ${s.objects.length} objects. Each wall, door leaf, object or barrier crossed costs its material’s loss (${MATS.map((m) => `${m} ${MATERIAL_DB[m]} dB`).join(', ')}). FLaME-Sim models no reflections.`;
  }

  renderSide() {
    const w = this.world, sc = w.scene, srcs = sc.sources;
    const slider = (label, min, max, step, value, unit, on) => {
      const out = h('output', {}, `${value}${unit}`);
      const inp = h('input', { type: 'range', min, max, step, value, class: 'fl-range', 'aria-label': label, oninput: (e) => { out.textContent = `${e.target.value}${unit}`; on(+e.target.value, true); }, onchange: (e) => on(+e.target.value, false) });
      return h('label', { class: 'fl-slider' }, h('span', {}, label), inp, out);
    };
    const baseP = this.base.scene.sources[0].power_dbm, baseN = this.base.scene.sources[0].path_loss_exponent;
    const curP = (srcs[0]?.power_dbm ?? baseP) - baseP, curN = srcs[0]?.path_loss_exponent ?? baseN;
    const routerRows = srcs.map((s, i) => h('div', { class: 'fl-router-row' },
      h('span', {}, `Router ${i + 1}`),
      h('button', { type: 'button', class: 'fl-btn fl-btn-sm', onclick: () => { s.on = s.on === false; this.changed(); } }, s.on === false ? 'Switch on' : 'Switch off'),
      srcs.length > 1 ? h('button', { type: 'button', class: 'fl-btn fl-btn-sm fl-btn-ghost', 'aria-label': `Remove router ${i + 1}`, onclick: () => { srcs.splice(i, 1); this.changed(); } }, 'Remove') : null));
    const barrierRows = sc.barriers.map((b, i) => h('div', { class: 'fl-router-row' },
      h('span', {}, h('i', { class: 'fl-swatch', style: { background: MAT_COLOR[b.material] } }), `${cap(b.material)} barrier`),
      h('button', { type: 'button', class: 'fl-btn fl-btn-sm fl-btn-ghost', 'aria-label': `Remove barrier ${i + 1}`, onclick: () => { sc.barriers.splice(i, 1); this.changed(); } }, 'Remove')));
    const allOpen = sc.doors.every((d) => d.is_open);
    const matSel = h('select', { class: 'fl-select', 'aria-label': 'Barrier material', onchange: (e) => { this.material = e.target.value; } }, MATS.map((m) => h('option', { value: m, selected: m === this.material }, `${cap(m)}, ${MATERIAL_DB[m]} dB`)));
    const wallSel = h('select', { class: 'fl-select', 'aria-label': 'Wall material', onchange: (e) => { this.wallMat = e.target.value; for (const [i, wl] of sc.walls.entries()) wl.material = this.wallMat || this.base.scene.walls[i].material; this.changed(); } },
      [h('option', { value: '', selected: !this.wallMat }, 'As generated'), ...MATS.map((m) => h('option', { value: m, selected: m === this.wallMat }, `${cap(m)}, ${MATERIAL_DB[m]} dB`))]);
    this.sideEl.replaceChildren(...[
      h('div', { class: 'fl-eyebrow' }, 'Routers'),
      ...routerRows,
      h('div', { class: 'fl-btn-row' }, h('button', { type: 'button', class: 'fl-btn', onclick: () => { this.mode = 'add-ap'; this.hint('Tap or click the floor to place a router.'); } }, 'Add router')),
      slider('Power change', -10, 10, 1, curP, ' dB', (v, live) => { for (const s of srcs) s.power_dbm = baseP + v; this.changed(live); }),
      slider('Path-loss exponent', 1.6, 4.0, 0.1, +curN.toFixed(2), '', (v, live) => { for (const s of srcs) s.path_loss_exponent = v; this.changed(live); }),
      h('div', { class: 'fl-eyebrow' }, 'Doors'),
      h('div', { class: 'fl-btn-row' }, h('button', { type: 'button', class: 'fl-btn', onclick: () => { for (const d of sc.doors) d.is_open = !allOpen; this.changed(); } }, allOpen ? 'Close all doors' : 'Open all doors')),
      h('div', { class: 'fl-eyebrow' }, 'Barriers'),
      h('div', { class: 'fl-btn-row' }, matSel, h('button', { type: 'button', class: 'fl-btn', onclick: () => { this.mode = 'barrier-a'; this.hint(`Tap or click the first end of the ${this.material} barrier.`); } }, 'Add barrier')),
      ...barrierRows,
      sc.barriers.length > 1 ? h('div', { class: 'fl-btn-row' }, h('button', { type: 'button', class: 'fl-btn fl-btn-ghost', onclick: () => { sc.barriers.length = 0; this.changed(); } }, 'Remove all barriers')) : null,
      h('div', { class: 'fl-eyebrow' }, 'Walls'),
      h('label', { class: 'fl-slider' }, h('span', {}, 'Wall material'), wallSel),
      h('div', { class: 'fl-btn-row' }, h('button', { type: 'button', class: 'fl-btn fl-btn-ghost', onclick: () => { this.wallMat = ''; this.select(this.id); } }, icon('reset'), 'Reset the home'))].filter(Boolean));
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
        h('b', { class: r.delta >= 0.05 ? 'up' : r.delta <= -0.05 ? 'down' : '' }, `${signed(r.delta)} dB`))));
  }
}

