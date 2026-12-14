// SensingExplorer — click the floor to take a reading (or let a sensing policy pick a
// region), watch the GP posterior mean and uncertainty update, and inspect the
// hierarchical memory tokens cut from the belief (hover a descriptor ↔ its support).
import { h, icon, fmt } from './dom.js';
import { FieldMap, legend, TOKEN_COLORS } from './fieldmap.js';
import { gradient } from '../shared/colormaps.js';
import { newSessionId } from '../engine/client.js';
import { bilinear } from '../engine/core.js';

export class SensingExplorer {
  constructor(el, { eng, world, theme = 'light', precollect = false, basemapFilter } = {}) {
    this.el = el; this.eng = eng; this.world = world; this.theme = theme; this.precollect = precollect;
    this.layer = 'mean'; this.showTokens = false; this.busy = false;
    el.classList.add('fl-explorer');
    this.mapEl = h('div', { class: 'fl-explorer-map' });
    this.legendEl = h('div', { class: 'fl-sandbox-legend' });
    this.statsEl = h('div', { class: 'fl-explorer-stats' });
    this.tokEl = h('div', { class: 'fl-explorer-tokens' });
    this.memEl = h('div', { class: 'fl-mem fl-explorer-mem' });
    const chip = (k, label) => h('button', { class: `fl-chip${this.layer === k ? ' is-on' : ''}`, 'data-k': k, onclick: () => { this.layer = k; this.syncChips(); this.paint(); } }, label);
    this.chips = h('div', { class: 'fl-chips' }, chip('mean', 'Belief'), chip('sigma', 'Uncertainty'), chip('truth', 'Computed field'));
    this.tokBtn = h('button', { class: 'fl-chip', onclick: () => { this.showTokens = !this.showTokens; this.tokBtn.classList.toggle('is-on', this.showTokens); this.paint(); } }, 'Memory tokens');
    el.replaceChildren(
      h('div', { class: 'fl-explorer-stage' }, this.mapEl, h('div', { class: 'fl-sandbox-overlay' }, h('div', { class: 'fl-chips' }, this.chips, this.tokBtn), this.legendEl), h('div', { class: 'fl-hint' }, 'Tap or click the floor to take a reading.')),
      h('div', { class: 'fl-explorer-side' },
        h('div', { class: 'fl-btn-row' },
          h('button', { class: 'fl-btn fl-btn-primary', onclick: () => this.policyStep('globalGreedy') }, icon('robot'), 'Measure the most uncertain region'),
          h('button', { class: 'fl-btn', onclick: () => this.scatter(10) }, 'Add 10 random readings'),
          h('button', { class: 'fl-btn fl-btn-ghost', onclick: () => this.reset() }, icon('reset'), 'Reset')),
        this.statsEl, this.tokEl,
        h('div', { class: 'fl-eyebrow' }, 'Memory descriptors: the text the language model reads'), this.memEl));
    this.map = new FieldMap(this.mapEl, world, { theme, basemapOpacity: theme === 'light' ? 0.5 : 0.55, basemapFilter: basemapFilter ?? (theme === 'light' ? 'grayscale(1) contrast(0.85) brightness(1.15)' : 'grayscale(1) brightness(0.5)'), clickCursor: 'copy' });
    this.map.on('click', ({ x, y }) => this.measure([[x, y]]));
    this.reset();
  }

  syncChips() { this.chips.querySelectorAll('.fl-chip').forEach((b) => b.classList.toggle('is-on', b.dataset.k === this.layer)); }

  async reset() {
    await this.eng.ready;
    if (this.sid) this.eng.call('sessionDispose', { sid: this.sid });
    this.sid = newSessionId('explore');
    this.snap = await this.eng.call('sessionCreate', { sid: this.sid, worldId: this.world.id, precollect: this.precollect, startAt: 'center' });
    if (!this.truth) this.truth = (await this.eng.call('field', { worldId: this.world.id })).field;
    this.map.setTrail([]);
    this.paint();
  }

  async measure(points) {
    if (this.busy) return; this.busy = true;
    const g = this.world.grid;
    const ok = points.filter(([x, y]) => g.inside(x, y) && this.world.valid[g.idx(x, y)]);
    if (ok.length) this.snap = await this.eng.call('sessionAddReadings', { sid: this.sid, points: ok });
    this.busy = false;
    this.paint();
  }

  async scatter(n) {
    const g = this.world.grid, pts = [];
    let guard = 0;
    while (pts.length < n && guard++ < 5000) {
      const k = Math.floor(Math.random() * g.n);
      if (this.world.valid[k]) pts.push([g.x(k % g.nx), g.y(Math.floor(k / g.nx))]);
    }
    await this.measure(pts);
  }

  async policyStep() {
    if (this.busy) return; this.busy = true;
    const ig = await this.eng.call('sessionIG', { sid: this.sid });
    const region = Object.entries(ig).sort((a, b) => b[1] - a[1])[0][0];
    const { result, snapshot } = await this.eng.call('sessionNavigate', { sid: this.sid, region });
    const trail = [];
    for (const seg of result.segments) trail.push(...seg.points);
    this.map.setPaths([{ points: trail, color: this.theme === 'light' ? '#0e7490' : '#22d3ee', width: 2 }]);
    this.snap = snapshot; this.busy = false;
    this.lastRegion = region;
    this.paint();
  }

  paint() {
    const s = this.snap; if (!s) return;
    const w = this.world, g = w.grid, full = { x0: g.x0, y0: g.y0, res: g.res, nx: g.nx, ny: g.ny };
    const range = w.kind === 'lab' ? [-78, -32] : [-90, -35];
    if (this.layer === 'truth' && this.truth) {
      this.map.setField(this.truth, full, { cmap: 'viridis', range });
      this.legendEl.replaceChildren(legend(gradient('viridis'), range[0], range[1], 'dBm', 'computed field'));
    } else {
      const F = new Float32Array(g.n).fill(NaN);
      const src = this.layer === 'sigma' ? s.variance : s.mean;
      for (let i = 0; i < g.ny; i++) for (let j = 0; j < g.nx; j++) { const k = i * g.nx + j; if (w.valid[k]) { const v = bilinear(src, s.grid, g.x(j), g.y(i)); F[k] = this.layer === 'sigma' ? Math.sqrt(Math.max(0, v)) : v; } }
      if (this.layer === 'sigma') { this.map.setField(F, full, { cmap: 'magma', range: [0, 12], unit: 'dB' }); this.legendEl.replaceChildren(legend(gradient('magma'), 0, 12, 'dB', 'uncertainty')); }
      else { this.map.setField(F, full, { cmap: 'viridis', range }); this.legendEl.replaceChildren(legend(gradient('viridis'), range[0], range[1], 'dBm', 'belief')); }
    }
    this.map.setReadings(s.readings);
    this.map.setRobot({ x: s.robot.x, y: s.robot.y, theta: s.robot.theta });
    this.map.setTokens(this.showTokens ? s.memory.supports : null, s.grid);
    // stats
    let mae = NaN;
    if (this.truth) { let a = 0, n = 0; for (let k = 0; k < g.n; k++) if (w.valid[k]) { const v = bilinear(s.mean, s.grid, g.x(k % g.nx), g.y(Math.floor(k / g.nx))); if (Number.isFinite(v) && Number.isFinite(this.truth[k])) { a += Math.abs(v - this.truth[k]); n++; } } mae = n ? a / n : NaN; }
    const nR = s.readings.length;
    this.statsEl.textContent = `${nR} ${nR === 1 ? 'reading' : 'readings'}. ${Number.isFinite(mae) ? `Mean error of the belief against the computed field: ${fmt(mae, 1)} dB.` : ''}`;
    const counts = s.memory.counts;
    this.tokEl.replaceChildren(h('div', { class: 'fl-eyebrow' }, `Memory: ${s.memory.lines.length} tokens by type`), h('div', { class: 'fl-tok-counts' }, Object.entries(counts).map(([k, n]) => h('span', {}, h('i', { style: { background: TOKEN_COLORS[k] } }), `${k} ${n}`))));
    this.memEl.replaceChildren(...s.memory.lines.map((l, i) => h('div', { class: 'fl-mem-line', onmouseenter: () => { if (!this.showTokens) { this.showTokens = true; this.tokBtn.classList.add('is-on'); this.map.setTokens(s.memory.supports, s.grid); } this.map.setHighlight(i); }, onmouseleave: () => this.map.setHighlight(null) }, h('span', { class: 'fl-mem-dot', style: { background: TOKEN_COLORS[(l.match(/type=(\w+)/) || [])[1]] } }), l)));
  }
}

