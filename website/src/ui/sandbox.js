// CounterfactualSandbox — drag the router, add/remove access points, open/close doors,
// draw a barrier, change power / path-loss exponent / wall material, and watch the
// factual field, the counterfactual field and their difference, room by room.
// Both fields are recomputed in the worker with the same propagation model.
import { h, icon, fmt } from './dom.js';
import { track } from '../shared/track.js';
import { FieldMap, legend } from './fieldmap.js';
import { gradient } from '../shared/colormaps.js';
import { roomDeltas, LAB_BARRIER_DB_PER_M } from '../engine/interventions.js';

export class CounterfactualSandbox {
  constructor(el, { eng, world, theme = 'dark', compact = false, basemapFilter, onChange } = {}) {
    this.el = el; this.eng = eng; this.world = world; this.theme = theme; this.compact = compact; this.onChange = onChange;
    this.view = 'cf';
    this.base = this.initialState();
    this.state = this.initialState();
    this.pending = null; this.inflight = false;
    el.classList.add('fl-sandbox');
    this.mapEl = h('div', { class: 'fl-sandbox-map' });
    this.legendEl = h('div', { class: 'fl-sandbox-legend' });
    this.tableEl = h('div', { class: 'fl-delta-table' });
    this.hintEl = h('div', { class: 'fl-hint' }, 'Drag the router. Tap or click a door to open or close it. Use the controls to change the scene.');
    this.controlsEl = h('div', { class: 'fl-sandbox-controls' });
    el.replaceChildren(
      h('div', { class: 'fl-sandbox-stage' }, this.mapEl, h('div', { class: 'fl-sandbox-overlay' }, this.viewSwitch(), this.legendEl), this.hintEl),
      h('div', { class: 'fl-sandbox-side' }, this.controlsEl, this.tableEl),
    );
    this.map = new FieldMap(this.mapEl, world, { theme, draggableAPs: true, clickableDoors: true, basemapOpacity: theme === 'light' ? 0.55 : 0.5, basemapFilter: basemapFilter ?? (theme === 'light' ? 'grayscale(1) contrast(0.9) brightness(1.15)' : 'grayscale(1) brightness(0.55)'), fieldAlpha: 0.9 });
    this.map.on('apdrag', ({ aps }) => { this.state.aps = aps.map((a) => ({ id: a.id, x: a.x, y: a.y, pTx: a.pTx, on: a.on })); this.request(true); });
    this.map.on('apdragend', () => this.request(false));
    this.map.on('doorclick', ({ door }) => { this.state.doors[door.id] = !this.state.doors[door.id]; this.syncDoors(); this.request(false); });
    this.map.on('click', ({ x, y }) => this.onMapClick(x, y));
    this.renderControls();
    this.request(false);
  }

  initialState() {
    const w = this.world;
    return {
      aps: w.aps.map((a) => ({ id: a.id, x: a.x, y: a.y, pTx: a.pTx, on: a.on !== false })),
      doors: Object.fromEntries((w.doors || []).map((d) => [d.id, d.open !== false])),
      barriers: [], n: w.phys?.n ?? 2.7, wallDbPerM: w.phys?.wallDbPerM ?? 34, doorDbPerM: w.phys?.doorDbPerM ?? 20,
    };
  }

  viewSwitch() {
    const mk = (k, label) => h('button', { class: `fl-chip${this.view === k ? ' is-on' : ''}`, onclick: () => { this.view = k; this.el.querySelector('.fl-sandbox-overlay').replaceChildren(this.viewSwitch(), this.legendEl); this.paint(); } }, label);
    return h('div', { class: 'fl-chips' }, mk('factual', 'Before'), mk('cf', 'After the edit'), mk('delta', 'Change'));
  }

  renderControls() {
    const s = this.state, lab = this.world.kind === 'lab';
    const slider = (label, min, max, step, value, unit, on) => {
      const out = h('output', {}, `${value}${unit}`);
      const inp = h('input', { type: 'range', min, max, step, value, class: 'fl-range', 'aria-label': label, oninput: (e) => { out.textContent = `${e.target.value}${unit}`; on(+e.target.value, true); }, onchange: (e) => on(+e.target.value, false) });
      return h('label', { class: 'fl-slider' }, h('span', {}, label), inp, out);
    };
    const ap0 = s.aps[0];
    this.controlsEl.replaceChildren(
      h('div', { class: 'fl-eyebrow' }, 'Edits'),
      slider('Router power', -10, 10, 1, (ap0.pTx ?? 20) - (this.world.phys?.pTx ?? 20), ' dB', (v, live) => { for (const a of s.aps) a.pTx = (this.world.phys?.pTx ?? 20) + v; this.request(live); }),
      slider('Path-loss exponent n', 1.6, 4.0, 0.1, s.n, '', (v, live) => { s.n = v; this.request(live); }),
      lab ? slider('Wall loss', 10, 70, 2, s.wallDbPerM, ' dB/m', (v, live) => { s.wallDbPerM = v; this.request(live); }) : null,
      h('div', { class: 'fl-btn-row' },
        h('button', { class: 'fl-btn', onclick: () => { this.mode = 'add-ap'; this.hint('Tap or click the floor to place a second router.'); } }, 'Add router'),
        h('button', { class: 'fl-btn', onclick: () => { if (s.aps.length > 1) s.aps.pop(); else s.aps[0].on = !s.aps[0].on; this.syncAPs(); this.request(false); } }, s.aps.length > 1 ? 'Remove router' : (s.aps[0].on ? 'Switch router off' : 'Switch router on')),
        h('button', { class: 'fl-btn', onclick: () => { const all = Object.values(s.doors).every((v) => v); for (const k in s.doors) s.doors[k] = !all; this.syncDoors(); this.request(false); this.renderControls(); } }, Object.values(s.doors).every((v) => v) ? 'Close all doors' : 'Open all doors'),
        h('button', { class: 'fl-btn', onclick: () => { this.mode = 'barrier-a'; this.hint('Tap or click the first end of a brick barrier.'); } }, 'Add barrier'),
        h('button', { class: 'fl-btn fl-btn-ghost', onclick: () => this.resetAll() }, icon('reset'), 'Reset')),
      h('p', { class: 'fl-note' }, lab
        ? 'Both fields come from one multi-wall propagation model; in the paper’s lab tests each edit was made and measured. A closed door changes only paths through its doorway.'
        : 'Both fields come from the FLaME-Sim propagation model (paper Eq. 22–25): distance loss plus a material loss for each wall, door or object crossed.'),
    );
  }

  hint(t) { this.hintEl.textContent = t; }
  syncAPs() { this.map.setAPs(this.state.aps); this.renderControls(); }
  syncDoors() { this.map.setDoors((this.world.doors || []).map((d) => ({ ...d, open: this.state.doors[d.id] }))); }

  onMapClick(x, y) {
    const s = this.state;
    if (this.mode === 'add-ap') {
      s.aps.push({ id: `AP${s.aps.length + 1}`, x, y, pTx: s.aps[0].pTx, on: true });
      this.mode = null; this.hint('Drag either router to move it.'); this.syncAPs(); this.request(false);
    } else if (this.mode === 'barrier-a') { this._a = [x, y]; this.mode = 'barrier-b'; this.hint('Tap or click the other end.'); }
    else if (this.mode === 'barrier-b') {
      s.barriers.push({ id: `barrier_${s.barriers.length + 1}`, a: this._a, b: [x, y], dbPerM: LAB_BARRIER_DB_PER_M.brick, material: 'brick' });
      this.map.setBarriers(s.barriers); this.mode = null; this.hint('Barrier added (brick).'); this.request(false);
    }
  }

  resetAll() { this.state = this.initialState(); this.map.setAPs(this.state.aps); this.syncDoors(); this.map.setBarriers([]); this.renderControls(); this.request(false); }

  /** Throttled field recompute: coarse while dragging, full resolution on release. */
  request(live) {
    if (!live && this._tracked) track('sandbox_edit', { world: this.worldId || this.world?.id, aps: this.state.aps.length, doorsClosed: Object.values(this.state.doors || {}).filter((v) => !v).length, barriers: (this.state.barriers || []).length });
    this._tracked = true;
    this.pending = { live };
    if (!this.inflight) this.flush();
  }

  async flush() {
    if (!this.pending) return;
    const { live } = this.pending; this.pending = null; this.inflight = true;
    try {
      await this.eng.ready;
      const worldId = this.world.id.replace(/^lab-/, '');
      if (!this.F0) this.F0 = (await this.eng.call('field', { worldId, state: null, samples: 'fine' })).field;
      const r = await this.eng.call('field', { worldId, state: this.state, samples: live ? 48 : 'fine', coarse: live ? 2 : 1 });
      this.F1 = r.field; this.F1grid = r.grid; this.live = live;
      this.paint();
    } catch (e) { this.hint(`The field could not be recomputed: ${e.message}`); }
    this.inflight = false;
    if (this.pending) this.flush();
  }

  paint() {
    if (!this.F0 || !this.F1) return;
    const g = this.world.grid, fullGrid = { x0: g.x0, y0: g.y0, res: g.res, nx: g.nx, ny: g.ny };
    const range = [-80, -30];
    if (this.view === 'factual') { this.map.setField(this.F0, fullGrid, { cmap: 'viridis', range, unit: 'dBm' }); this.legendEl.replaceChildren(legend(gradient('viridis'), range[0], range[1], 'dBm', 'before')); }
    else if (this.view === 'cf') { this.map.setField(this.F1, this.F1grid, { cmap: 'viridis', range, unit: 'dBm' }); this.legendEl.replaceChildren(legend(gradient('viridis'), range[0], range[1], 'dBm', 'after the edit')); }
    else {
      const sameGrid = this.F1grid.nx === g.nx;
      let D;
      if (sameGrid) { D = new Float32Array(this.F0.length); for (let k = 0; k < D.length; k++) D[k] = this.F1[k] - this.F0[k]; this.map.setField(D, fullGrid, { cmap: 'rdbu', range: [-20, 20], unit: 'dB' }); }
      this.legendEl.replaceChildren(legend(gradient('rdbu'), -20, 20, 'dB', 'change'));
    }
    if (this.F1grid.nx === g.nx) {
      const rows = roomDeltas(this.world, this.F0, this.F1, -55);
      this.renderTable(rows);
      this.onChange?.({ rows, state: this.state });
    }
  }

  renderTable(rows) {
    const max = Math.max(5, ...rows.map((r) => Math.abs(r.delta)));
    this.tableEl.replaceChildren(
      h('div', { class: 'fl-eyebrow' }, 'Mean signal per room'),
      ...rows.map((r) => h('div', { class: 'fl-delta-row' },
        h('span', { class: 'fl-delta-room', title: r.name }, `${r.id.replace('Room_', 'R')} ${r.name ?? ''}`),
        h('span', { class: 'fl-delta-vals' }, `${num(r.before)} → ${num(r.after)}`),
        h('span', { class: 'fl-delta-bar' }, h('i', { class: r.delta >= 0 ? 'up' : 'down', style: { width: `${Math.min(50, 50 * Math.abs(r.delta) / max)}%`, [r.delta >= 0 ? 'left' : 'right']: '50%' } })),
        h('b', { class: r.delta >= 0.05 ? 'up' : r.delta <= -0.05 ? 'down' : '' }, `${signed(r.delta)} dB`))),
      h('div', { class: 'fl-note' }, `Share of each room at −55 dBm or better, averaged over rooms: ${fmt(100 * avg(rows, 'coverBefore'), 0)}% before, ${fmt(100 * avg(rows, 'coverAfter'), 0)}% after.`),
    );
  }
}

const avg = (rows, k) => rows.reduce((a, r) => a + r[k], 0) / rows.length;
/** Numbers with a true minus sign; changes under 0.05 dB read as 0.0 without a sign. */
const num = (v, d = 1) => (Number.isFinite(v) ? v.toFixed(d).replace('-', '−') : '–');
const signed = (v, d = 1) => { if (!Number.isFinite(v)) return '–'; if (Math.abs(v) < 0.5 * 10 ** -d) return (0).toFixed(d); return `${v > 0 ? '+' : '−'}${Math.abs(v).toFixed(d)}`; };
