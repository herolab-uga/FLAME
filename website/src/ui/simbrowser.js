// FLaME-Sim browser: nine procedurally generated test-split homes (three per complexity
// level) rendered live with the paper's Eq. 22–25, plus the supplement's Fig. 2
// "template → deterministic program → answer" walkthrough executed on the chosen home.
import { h, fmt } from './dom.js';
import { FieldMap, legend } from './fieldmap.js';
import { gradient } from '../shared/colormaps.js';
import { SimWorld } from '../engine/world.js';
import { loadJSON } from '../engine/assets.js';
import { applyIntervention } from '../engine/interventions.js';

export class SimBrowser {
  constructor(el, { theme = 'light' } = {}) {
    this.el = el; this.theme = theme;
    el.classList.add('fl-simbrowser');
    this.listEl = h('div', { class: 'fl-chips fl-sim-list' });
    this.mapEl = h('div', { class: 'fl-sim-map' });
    this.legendEl = h('div', { class: 'fl-sandbox-legend' });
    this.infoEl = h('div', { class: 'fl-sim-info' });
    this.qaEl = h('div', { class: 'fl-sim-qa' });
    el.replaceChildren(this.listEl,
      h('div', { class: 'fl-sim-body' },
        h('div', { class: 'fl-sim-stage' }, this.mapEl, h('div', { class: 'fl-sandbox-overlay' }, h('span'), this.legendEl), h('div', { class: 'fl-hint' }, 'Tap or click a door to open or close it.')),
        h('div', { class: 'fl-sim-side' }, this.infoEl, this.qaEl)));
    this.init();
  }

  async init() {
    this.index = await loadJSON('data/sim-index.json');
    this.select(this.index.find((s) => s.level === 'medium')?.id ?? this.index[0].id);
  }

  renderList() {
    this.listEl.replaceChildren(...this.index.map((s) => h('button', { class: `fl-chip${s.id === this.id ? ' is-on' : ''}`, onclick: () => this.select(s.id), title: `${s.rooms} rooms, ${s.sources} ${s.sources > 1 ? 'sources' : 'source'}, seed ${s.seed}` }, `${s.level[0].toUpperCase()}${s.level.slice(1)}, ${Math.round(s.area)} m²`)));
  }

  async select(id) {
    this.id = id; this.renderList();
    this.world = await SimWorld.load(id);
    this.map?.destroy();
    this.mapEl.replaceChildren();
    this.map = new FieldMap(this.mapEl, this.world, { theme: this.theme, basemap: false, clickableDoors: true, fieldAlpha: 0.95 });
    this.map.on('doorclick', ({ door }) => { const d = this.world.scene.doors.find((x) => x.door_id === door.id); d.is_open = !d.is_open; this.world._cache = new Map(); this.paint(); });
    this.paint();
  }

  paint() {
    const w = this.world, g = w.grid, F = w.truth();
    this.map.setField(F, { x0: g.x0, y0: g.y0, res: g.res, nx: g.nx, ny: g.ny }, { cmap: 'viridis', range: [-90, -35] });
    this.map.setDoors(w.doors.map((d) => ({ ...d, center: [(d.segment[0][0] + d.segment[1][0]) / 2, (d.segment[0][1] + d.segment[1][1]) / 2] })));
    this.map.setAPs(w.aps);
    this.map.refreshWalls();
    this.legendEl.replaceChildren(legend(gradient('viridis'), -90, -35, 'dBm', 'simulated field'));
    const s = w.scene, mats = {};
    for (const wl of s.walls) mats[wl.material] = (mats[wl.material] || 0) + 1;
    this.infoEl.replaceChildren(
      h('div', { class: 'fl-eyebrow' }, `${w.meta.level[0].toUpperCase()}${w.meta.level.slice(1)} home, seed ${w.meta.seed}, test split`),
      h('p', { class: 'fl-sim-facts' }, `${Object.keys(s.rooms).length} rooms, ${s.doors.length} doors, ${s.objects.length} objects and ${s.sources.length} ${s.sources.length > 1 ? 'sources' : 'source'}. Path-loss exponent ${s.sources.map((x) => x.path_loss_exponent.toFixed(2)).join(' and ')}, receiver noise ${fmt(s.noise_std_db, 1)} dB.`),
      h('div', { class: 'fl-note' }, `Walls: ${Object.entries(mats).map(([m, n]) => `${n} ${m}`).join(', ')}. Each wall, door leaf and object crossed costs its material’s loss, from 1 dB for fabric to 10 dB for metal.`));
    this.renderQA();
  }

  renderQA() {
    const w = this.world, s = w.scene;
    const ap = w.aps[0];
    const apRoom = (w.roomAt(ap.x, ap.y)?.id ?? '—').replace(/^Room_(\d+)$/, 'Room $1');
    const nSrc = s.sources.length;
    // centroid of the traversable floor area (as in supplement Fig. 2)
    const g = w.grid; let sx = 0, sy = 0, nv = 0;
    for (let k = 0; k < g.n; k++) if (w.valid[k]) { sx += g.x(k % g.nx); sy += g.y(Math.floor(k / g.nx)); nv++; }
    const cx = sx / nv, cy = sy / nv;
    const minOf = (F) => { let m = Infinity; for (let k = 0; k < F.length; k++) if (w.valid[k] && F[k] < m) m = F[k]; return m; };
    const before = minOf(w.truth());
    const cf = applyIntervention(w, { type: 'move_source', source: s.sources[0].source_id, xy: [cx, cy] }).world;
    const after = minOf(cf.truth());
    const ch = after - before;
    this.qaEl.replaceChildren(
      h('div', { class: 'fl-eyebrow' }, 'A question generated for this home, adapted from supplement Fig. 2'),
      h('div', { class: 'fl-qa-step' }, h('b', {}, 'Template'), h('p', {}, 'If we reposition the access point from {ap_room} to the geometric centroid of the floorplan, what happens to the global coverage minimum?')),
      h('div', { class: 'fl-qa-step' }, h('b', {}, 'Program'), h('ol', {}, h('li', {}, nSrc > 1 ? `Select the first of the ${nSrc} access points, in ${apRoom}.` : `Select the access point, in ${apRoom}.`), h('li', {}, `Compute the centroid of the traversable floor area: (${fmt(cx, 2)}, ${fmt(cy, 2)}) m.`), h('li', {}, 'Move the access point and re-render the complete counterfactual field.'), h('li', {}, 'Compute factual and edited minima and the signed change.'))),
      h('div', { class: 'fl-qa-step out' }, h('b', {}, 'Generated pair'), h('p', {}, h('i', {}, `Q: If we reposition the access point from ${apRoom} to the geometric centroid of the floorplan, what happens to the global coverage minimum?`)), h('p', {}, `A: The global minimum ${ch >= 0 ? 'rises' : 'falls'} from ${fmt(before).replace('-', '−')} to ${fmt(after).replace('-', '−')} dBm, ${ch >= 0 ? 'an improvement' : 'a loss'} of ${fmt(Math.abs(ch))} dB.`)),
      h('div', { class: 'fl-note' }, 'Computed in your browser with the same renderer for both states. The paper’s example also removes a metal shelf; this home may not have one, so only the access point moves. Close a door to update the answer.'));
  }
}
