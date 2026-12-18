// Replay of a REAL LLM episode: Qwen2.5-7B-Instruct (local weights, greedy decoding) made every
// sensing decision while the robot looked for the WiFi source in a FLaME-Sim scene. Path,
// measurements, the model's raw JSON replies and reasons are replayed from the recorded episode;
// the GP belief is recomputed from the same measurements.
import { h, icon, jsonHTML, fmt } from './dom.js';
import { FieldMap, legend } from './fieldmap.js';
import { gradient } from '../shared/colormaps.js';
import { provTag } from './media.js';

export class QwenReplay {
  constructor(el, { eng, world, theme = 'dark' }) {
    this.el = el; this.eng = eng; this.w = world; this.theme = theme;
    this.t = world.trace;
    this.pose = 0; this.layer = 'belief'; this.playing = false;
    el.classList.add('fl-replay');
    this.mapEl = h('div', { class: 'fl-replay-map' });
    this.cardsEl = h('div', { class: 'fl-replay-cards' });
    this.legendEl = h('div', { class: 'fl-sandbox-legend' });
    this.statEl = h('div', { class: 'fl-replay-stats' });
    this.range = h('input', { type: 'range', class: 'fl-range', min: 0, max: world.path.length - 1, value: 0, 'aria-label': 'Episode time' });
    this.range.addEventListener('input', () => this.seek(+this.range.value));
    this.playBtn = h('button', { class: 'fl-btn fl-btn-primary', onclick: () => this.toggle() }, icon('play'), 'Replay');
    const chip = (k, label) => h('button', { type: 'button', class: `fl-chip${this.layer === k ? ' is-on' : ''}`, 'aria-pressed': String(this.layer === k), 'data-k': k, onclick: () => { this.layer = k; this.el.querySelectorAll('.fl-replay-layers .fl-chip').forEach((b) => { const on = b.dataset.k === k; b.classList.toggle('is-on', on); b.setAttribute('aria-pressed', String(on)); }); this.paintField(); } }, label);
    el.replaceChildren(
      h('div', { class: 'fl-replay-head' },
        h('div', {}, h('div', { class: 'fl-eyebrow' }, 'Recorded run of the base LLM in a FLaME-Sim scene'), h('div', { class: 'fl-replay-task' }, `“${this.t.task}”`)),
        provTag('llm')),
      h('div', { class: 'fl-replay-body' },
        h('div', { class: 'fl-replay-left' },
          h('div', { class: 'fl-replay-stage' }, this.mapEl, h('div', { class: 'fl-sandbox-overlay' }, h('div', { class: 'fl-chips fl-replay-layers' }, chip('belief', 'Belief'), chip('sigma', 'Uncertainty'), chip('truth', 'Ground truth')), this.legendEl)),
          h('div', { class: 'fl-replay-controls' }, this.playBtn, this.range), this.statEl),
        this.cardsEl),
      h('p', { class: 'fl-note' }, `The off-the-shelf ${this.t.modelLabel || 'Qwen2.5-7B-Instruct'} (greedy decoding), not fine-tuned and not the paper’s FLaME model, makes each sensing decision. The low-level planner then moves the robot with A* search. After a sense-region decision it gathers measurements greedily in that region, and after approach source it drives to the current source estimate. Press Replay, or click a decision.`));
    this.map = new FieldMap(this.mapEl, world, { theme, basemap: false, interactive: true, fieldAlpha: 0.95 });
    this.renderCards();
    this.seek(0);
  }

  roomOf(d) {
    const p = this.w.path[Math.min(d.pose_index ?? 0, this.w.path.length - 1)];
    const r = p && this.w.roomAt?.(p[0], p[1]);
    return r ? `, in R${String(r.id).replace('Room_', '')} ${r.name}` : '';
  }

  decisionAt(pose) {
    let k = -1;
    this.t.decisions.forEach((d, i) => { if (d.decision_pose_index <= pose) k = i; });
    return k;
  }

  renderCards() {
    const T = this.t;
    this.cards = T.decisions.map((d, i) => {
      const card = h('button', { type: 'button', class: 'fl-dec', onclick: () => this.seek(d.decision_pose_index) },
        h('span', { class: 'fl-dec-head' }, h('span', { class: 'fl-step' }, `Decision ${d.step + 1}`), h('span', { class: `fl-dec-act act-${d.action}` }, d.action === 'sense_region' ? `sense region ${d.target}${this.roomOf(d)}` : d.action.replace('_', ' '))),
        h('code', { class: 'fl-dec-raw', html: jsonHTML(d.raw) }),
        h('span', { class: 'fl-dec-meta' }, `${d.readings_before} to ${d.readings_after} measurements${d.est ? `, source estimate (${fmt(d.est[0])}, ${fmt(d.est[1])}) ±${fmt(d.spread_m)} m` : ''}, ${fmt(d.decide_s, 1)} s to decide`));
      return card;
    });
    const R = T.result, S = T.sweep;
    const final = h('div', { class: 'fl-dec fl-dec-final' },
      h('div', { class: 'fl-eyebrow' }, 'Outcome'),
      h('div', {}, `When the model chose to answer, the source estimate was (${fmt(T.answer.est_xy[0], 2)}, ${fmt(T.answer.est_xy[1], 2)}), in ${T.answer.room_name}. The source is at (${fmt(T.truth.ap_xy[0], 2)}, ${fmt(T.truth.ap_xy[1], 2)}), in ${T.truth.room_name}.`),
      h('div', { class: 'fl-dec-meta' }, `Error ${fmt(R.location_error_m, 2)} m, ${R.readings} measurements, ${fmt(R.metres_driven, 1)} m travelled, ${R.actions} decisions, ended by the LLM giving the final answer`),
      h('div', { class: 'fl-sweep' }, h('b', {}, `${S.successes} of ${S.n_runs} runs with different seeds found the source`), `, with a mean error of ${fmt(S.mean_location_error_m, 2)} m. The model ended ${S.ended_by_model} of ${S.n_runs} runs itself, and ${S.fallback_decisions} of ${S.decisions_total} decisions needed a fallback.`));
    this.cardsEl.replaceChildren(...this.cards, final);
  }

  async seek(pose) {
    this.pose = pose; this.range.value = pose;
    const w = this.w;
    const nRead = w.take.filter((i) => i <= pose).length;
    this.map.setTrail(w.path.slice(0, pose + 1));
    const p = w.path[pose], q = w.path[Math.min(pose + 1, w.path.length - 1)];
    this.map.setRobot({ x: p[0], y: p[1], theta: Math.atan2(q[1] - p[1], q[0] - p[0]) });
    this.map.setReadings(w.take.slice(0, nRead).map((i, k) => [w.path[i][0], w.path[i][1], w.readings[k]]));
    const k = this.decisionAt(pose);
    this.cards.forEach((c, i) => { c.classList.toggle('is-on', i === k); c.classList.toggle('is-past', i < k); });
    // scroll the card list (not the page) to the current decision, only when it changes
    if (k >= 0 && k !== this._shownCard) { this._shownCard = k; const c = this.cards[k], box = c.parentElement; if (box && box.scrollHeight > box.clientHeight + 1) { const top = c.offsetTop - box.offsetTop; if (top < box.scrollTop || top + c.offsetHeight > box.scrollTop + box.clientHeight) box.scrollTop = top - 8; } }
    const d = k >= 0 ? this.t.decisions[k] : null;
    const est = d?.est ? [{ x: d.est[0], y: d.est[1], kind: 'cross', color: '#f472b6', label: 'estimate' }] : [];
    const showTruth = pose >= w.path.length - 1;
    this.map.setMarkers([...est, ...(showTruth ? [{ x: this.t.truth.ap_xy[0], y: this.t.truth.ap_xy[1], r: 9, color: '#facc15', label: 'true source' }] : [])]);
    this.map.setAPs(this.layer === 'truth' || showTruth ? w.aps : []);
    this.statEl.textContent = `Position ${pose} of ${w.path.length - 1} on the route, ${nRead} ${nRead === 1 ? 'measurement' : 'measurements'}`;
    this.range.setAttribute('aria-valuetext', this.statEl.textContent);
    if (nRead !== this.nRead) { this.nRead = nRead; this.belief = await this.eng.call('traceBelief', { upto: nRead }); }
    this.paintField();
  }

  paintField() {
    const w = this.w, g = w.grid;
    if (this.layer === 'truth') {
      this.map.setField(w.gtStored, { x0: g.x0, y0: g.y0, res: g.res, nx: g.nx, ny: g.ny }, { cmap: 'viridis', range: [-75, -25] });
      this.legendEl.replaceChildren(legend(gradient('viridis'), -75, -25, 'dBm', 'Ground truth'));
      this.map.setAPs(w.aps);
    } else if (this.belief) {
      if (this.layer === 'belief') { this.map.setField(this.belief.mean, this.belief.grid, { cmap: 'viridis', range: [-75, -25] }); this.legendEl.replaceChildren(legend(gradient('viridis'), -75, -25, 'dBm', 'Belief')); }
      else { const s = this.belief.variance.map((v) => Math.sqrt(v)); this.map.setField(s, this.belief.grid, { cmap: 'magma', range: [0, 10], unit: 'dB' }); this.legendEl.replaceChildren(legend(gradient('magma'), 0, 10, 'dB', 'Uncertainty')); }
    }
  }

  toggle() {
    if (this.playing) { this.playing = false; this.playBtn.replaceChildren(icon('play'), 'Replay'); return; }
    this.playing = true; this.playBtn.replaceChildren(icon('pause'), 'Pause');
    if (this.pose >= this.w.path.length - 1) this.pose = 0;
    const step = async () => {
      if (!this.playing) return;
      const next = Math.min(this.w.path.length - 1, this.pose + 6);
      await this.seek(next);
      if (next >= this.w.path.length - 1) { this.playing = false; this.playBtn.replaceChildren(icon('play'), 'Replay'); return; }
      setTimeout(() => requestAnimationFrame(step), 30);
    };
    step();
  }
}
