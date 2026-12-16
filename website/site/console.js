// The lab demo: pick one of the three lab data sets (collected by the robot), view it in 3-D or as a
// map with a choice of layer, and ask a language model a question. The model reads FLaME's memory
// descriptors (in-context learning), chooses where the robot measures, and answers. Readings taken
// here are sampled from the lab's ground-truth field.
import { LabWorld, SimWorld } from '../src/engine/world.js';
import { bilinear } from '../src/engine/core.js';
import { THREE, webglAvailable } from '../src/three/stage.js';
import { Twin3D } from '../src/ui/twin3d.js';
import { FieldMap, legend, TOKEN_COLORS } from '../src/ui/fieldmap.js';
import { AgentConsole } from '../src/ui/agentconsole.js';
import { gradient } from '../src/shared/colormaps.js';
import { h, fmt, $, prefersReducedMotion, keepFocus, rovingKeys } from '../src/ui/dom.js';
import { SITE } from '../site.config.js';
import { track } from '../src/shared/track.js';

const RM = prefersReducedMotion();
const GL = webglAvailable();

// The lab build shows our lab's data; the open-source build (FLAME_PUBLIC=1, no lab data) runs the
// same demo on FLaME-Sim test homes. sim-complex-5216 is left out: the in-context examples use it.
export const LAB = typeof __FLAME_LAB__ === 'undefined' ? true : __FLAME_LAB__;
const REFINE = 2;   // FLaME-Sim fields are evaluated on a grid twice as fine as the simulator's for display
const SCENARIOS = LAB ? [
  { id: 'undersampled', label: 'Under-sampled lab', meta: '50 readings', kind: 'lab', mesh: true },
  { id: 'well-sampled', label: 'Well-sampled lab', meta: '150 readings', kind: 'lab', mesh: true },
  { id: 'empty', label: 'Empty lab', meta: 'No readings', kind: 'lab', mesh: false },
] : [
  { id: 'sim-simple-5011', label: 'Simple home', meta: '4 rooms, 1 router', kind: 'sim', mesh: false },
  { id: 'sim-medium-5107', label: 'Medium home', meta: '6 rooms, 2 routers', kind: 'sim', mesh: false },
  { id: 'sim-complex-5209', label: 'Complex home', meta: '9 rooms, 3 routers', kind: 'sim', mesh: false },
];
const BLURB = {
  undersampled: 'Under-sampled: rooms 1–6, with 50 pre-collected readings.',
  'well-sampled': 'Well-sampled: rooms 1–8, with 150 pre-collected readings.',
  empty: 'Empty: rooms 1, 2, 4 and 6 with no readings. In the paper’s run the robot also starts without a scene graph; here the final scan is shown from the start.',
  'sim-simple-5011': 'A FLaME-Sim test home with 4 rooms and 1 router.',
  'sim-medium-5107': 'A FLaME-Sim test home with 6 rooms and 2 routers.',
  'sim-complex-5209': 'A FLaME-Sim test home with 9 rooms and 3 routers.',
};
const VIEWS = { '3d-mesh': 'Scan', '3d-points': 'Point cloud', '3d-model': 'Model', '2d': 'Map' };
const LAYERS = [['belief', 'Belief'], ['sigma', 'Uncertainty'], ['truth', 'Ground truth'], ['tokens', 'Memory tokens'], ['off', 'None']];
const TOKEN_NAMES = { global: 'Whole map', room: 'Room', patch: 'Patch', boundary: 'Wall or door band', object: 'Object', epistemic: 'Uncertain region' };
const TOK = { ...TOKEN_COLORS, room: '#64748b' };
const RANGE = { lab: [-78, -32], sim: [-90, -35] };
const LIGHT_BASEMAP = { basemapOpacity: 0.45, basemapFilter: 'grayscale(1) contrast(0.9) brightness(1.1)' };
const SPEED = 3.2;   // drive speed on screen, metres per second

export function mountConsole({ eng }) {
  const state = { scenario: SCENARIOS[0].id, view: GL ? '3d-mesh' : '2d', layer: 'belief', world: null, twin: null, map: null, truth: null, snap: null, fine: null, readings: [], trail: [] };
  let loadSeq = 0;    // the latest scenario load; older loads stop when it changes
  let driveSeq = 0;   // the latest drive; a reset or a new scenario stops older drives

  const scenarioOf = (id) => SCENARIOS.find((s) => s.id === id);
  const viewsFor = (sc) => (GL ? [sc.mesh && '3d-mesh', sc.kind === 'lab' && '3d-points', '3d-model', '2d'].filter(Boolean) : ['2d']);
  const defaultView = (sc) => (!GL ? '2d' : sc.mesh ? '3d-mesh' : '3d-model');
  const segButton = (label, on, onclick, key) => h('button', { type: 'button', class: on ? 'is-on' : '', 'aria-pressed': String(on), 'data-k': key, onclick }, label);

  function renderScenarios() {
    keepFocus($('#scenarios'), () => $('#scenarios').replaceChildren(...SCENARIOS.map((s) => {
      const on = state.scenario === s.id;
      return h('button', { type: 'button', role: 'radio', 'aria-checked': String(on), tabindex: on ? '0' : '-1', 'data-k': s.id, class: `scen${on ? ' is-on' : ''}`, onclick: () => { if (state.scenario !== s.id) loadScenario(s.id).catch(fail); } },
        h('span', { class: 'scen-name' }, s.label), h('span', { class: 'scen-meta' }, s.meta));
    })));
    $('#scen-blurb').textContent = BLURB[state.scenario];
  }

  function renderControls() {
    const sc = scenarioOf(state.scenario);
    keepFocus($('#viewmode'), () => $('#viewmode').replaceChildren(...viewsFor(sc).map((k) => segButton(VIEWS[k], state.view === k, () => setView(k).catch(fail), k))));
    keepFocus($('#layers'), () => $('#layers').replaceChildren(...LAYERS.map(([k, label]) => segButton(label, state.layer === k, () => setLayer(k), k))));
  }

  function loading(on, text) {
    const el = $('#loading');
    el.classList.toggle('is-on', on); el.classList.remove('is-error');
    if (text) $('#loading-text').textContent = text;
  }
  function fail(e) {
    console.error(e);
    loading(true, `Could not load this scenario: ${e.message}. Reload the page to try again.`);
    $('#loading').classList.add('is-error');
  }

  function setLayer(k) {
    state.layer = k;
    if (k === 'tokens' && state.view !== '2d') { setView('2d').catch(fail); return; }   // tokens are drawn on the map
    renderControls(); paintFields();
  }

  async function setView(k) {
    if (k !== '2d' && !state.twin) return;
    if (k !== '2d' && state.layer === 'tokens') state.layer = 'belief';
    const seq = loadSeq, twin = state.twin;
    state.view = k;
    renderControls();
    $('#view3d').hidden = k === '2d';
    $('#view2d').hidden = k !== '2d';
    if (k === '2d') state.map?.resize();
    else {
      const slow = k === '3d-points' && !twin.points;
      if (slow) loading(true, 'Loading the point cloud…');
      try { await twin.setMode(k.slice(3)); } finally { if (slow && seq === loadSeq) loading(false); }
      if (seq !== loadSeq) return;
      paperModel(twin);
    }
    paintFields();
  }

  /** Display raster: FLaME-Sim homes are drawn on a 2x finer grid with its own floor mask. */
  function displayGrid() {
    const w = state.world;
    if (w.kind !== 'sim' || typeof w.validOn !== 'function') return { grid: w.grid, valid: w.valid, own: false };
    return (state.dgrid ??= (() => { const grid = w.grid.refine(REFINE); return { grid, valid: w.validOn(grid), own: true }; })());
  }

  function beliefFine() {
    const s = state.snap, { grid: g, valid } = displayGrid();
    const mean = new Float32Array(g.n).fill(NaN), sigma = new Float32Array(g.n).fill(NaN);
    for (let i = 0; i < g.ny; i++) for (let j = 0; j < g.nx; j++) {
      const k = i * g.nx + j; if (!valid[k]) continue;
      mean[k] = bilinear(s.mean, s.grid, g.x(j), g.y(i));
      sigma[k] = Math.sqrt(Math.max(0, bilinear(s.variance, s.grid, g.x(j), g.y(i))));
    }
    return { mean, sigma };
  }

  function paintFields() {
    const w = state.world; if (!w || !state.snap || !state.map) return;
    const D = displayGrid(), g = D.grid, full = { x0: g.x0, y0: g.y0, res: g.res, nx: g.nx, ny: g.ny };
    const [lo, hi] = RANGE[w.kind] ?? RANGE.lab;
    state.fine ??= beliefFine();
    const layer = state.layer === 'tokens' ? 'belief' : state.layer;
    let F = null, cmap = 'viridis', rlo = lo, rhi = hi, unit = 'dBm', label = '';
    if (layer === 'belief') { F = state.fine.mean; label = 'Belief'; }
    else if (layer === 'sigma') { F = state.fine.sigma; cmap = 'magma'; rlo = 0; rhi = 12; unit = 'dB'; label = 'Uncertainty'; }
    else if (layer === 'truth') { F = state.truth; label = 'Ground truth'; }
    state.map.setField(F, full, { cmap, range: [rlo, rhi], unit, valid: D.own ? D.valid : undefined });
    state.map.setTokens(state.layer === 'tokens' ? state.snap.memory.supports : null, state.snap.grid);
    state.twin?.setField(F, full, { cmap, lo: rlo, hi: rhi, opacity: 0.88, mask: D.own ? D.valid : null });
    const slot = $('#legend');
    slot.replaceChildren(...(F ? [legend(gradient(cmap), rlo, rhi, unit, label)] : []));
    if (state.layer === 'tokens') {
      slot.append(h('div', { class: 'tok-legend' }, Object.entries(state.snap.memory.counts).map(([k, n]) => h('span', {}, h('i', { style: { background: TOK[k] } }), `${TOKEN_NAMES[k] ?? k}: ${n}`))));
    }
  }

  function readout() {
    const s = state.snap, w = state.world; if (!s) return;
    const sig = s.roomStats.map((r) => r.sigma).filter(Number.isFinite);
    let err = NaN;
    if (state.truth && state.fine) {
      let a = 0, n = 0;
      const dv = displayGrid().valid;
      for (let k = 0; k < state.truth.length; k++) if (dv[k] && Number.isFinite(state.truth[k]) && Number.isFinite(state.fine.mean[k])) { a += Math.abs(state.truth[k] - state.fine.mean[k]); n++; }
      err = n ? a / n : NaN;
    }
    const tokens = Object.values(s.memory?.counts ?? {}).reduce((a, b) => a + b, 0);
    const item = (k, v, note) => h('div', { class: 'ro' }, h('dt', {}, k), h('dd', {}, v, note ? h('span', { class: 'ro-note' }, note) : null));
    $('#telemetry').replaceChildren(
      item('Steps (of 10)', String(s.steps)),
      item('Readings', String(s.readings.length), s.precollected ? ` (${s.precollected} at the start)` : null),
      item('Driven', `${fmt(s.robot.travelled, 1)}\u00a0m`),
      item('Mean uncertainty', `${fmt(sig.length ? sig.reduce((a, b) => a + b, 0) / sig.length : NaN, 2)}\u00a0dB`),
      item('Belief error against ground truth', `${fmt(err, 2)}\u00a0dB`),
      item('Memory', `${tokens}\u00a0tokens`));
  }

  function applySnapshot(snap) {
    state.snap = snap; state.fine = null; state.readings = snap.readings;
    const [lo, hi] = RANGE[state.world.kind] ?? RANGE.lab;
    state.twin?.setReadings(snap.readings, lo, hi);
    state.twin?.setRobot(snap.robot.x, snap.robot.y, snap.robot.theta);
    state.map.setReadings(snap.readings);
    state.map.setRobot({ x: snap.robot.x, y: snap.robot.y, theta: snap.robot.theta });
    paintFields(); readout();
  }

  /** Animate a drive on the 3-D view and the map together, by wall-clock time; reduced motion jumps to the end. */
  async function drive(result) {
    const seq = driveSeq, [lo, hi] = RANGE[state.world.kind] ?? RANGE.lab;
    const live = state.readings.slice();
    const pose = (x, y, theta) => { state.twin?.setRobot(x, y, theta); state.map?.setRobot({ x, y, theta }); };
    const flush = () => { state.twin?.setReadings(live, lo, hi); state.twin?.setTrail(state.trail); state.map?.setReadings(live); state.map?.setTrail(state.trail); };
    for (const seg of result.segments) {
      const pts = seg.points; if (!pts?.length) continue;
      let done = 0;
      const reach = (i) => { for (; done <= i; done++) { live.push([pts[done][0], pts[done][1], seg.values[done]]); state.trail.push(pts[done]); } };
      if (RM || pts.length < 2) {
        const a = pts[Math.max(0, pts.length - 2)], b = pts[pts.length - 1];
        reach(pts.length - 1); pose(b[0], b[1], Math.atan2(b[1] - a[1], b[0] - a[0])); flush();
        continue;
      }
      await new Promise((resolve) => {
        let i = 0, acc = 0, last = performance.now();
        const tick = (now) => {
          if (seq !== driveSeq || agent.abort?.signal.aborted) { resolve(); return; }
          acc += Math.min(1, Math.max(0, now - last) / 1000) * SPEED; last = now;
          while (i < pts.length - 1) {
            const d = Math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]);
            if (acc < d) break;
            acc -= d; i++;
          }
          const a = pts[i], b = pts[Math.min(i + 1, pts.length - 1)];
          const d = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, t = Math.min(1, acc / d);
          pose(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, Math.atan2(b[1] - a[1], b[0] - a[0]));
          if (i >= done) { reach(i); flush(); }
          if (i >= pts.length - 1) { resolve(); return; }
          requestAnimationFrame(tick);
        };
        requestAnimationFrame(tick);
      });
      if (seq !== driveSeq || agent.abort?.signal.aborted) return;
    }
  }

  const agent = new AgentConsole($('#console-left'), {
    eng, endpoint: SITE.defaultEndpoint, hosted: SITE.llm?.hosted, freeText: true, demoSet: 'site', backends: ['claude', 'hosted', 'puter', 'webllm', 'endpoint'],
    placeholder: LAB ? undefined : 'Ask about the WiFi field in this home, for example: which room is best for a video call?',
    hooks: {
      onSnapshot: (snap, { reset } = {}) => {
        if (!state.world || !state.map || agent.o.worldId !== state.scenario) return;   // a late reply from an older scenario
        if (reset) { driveSeq++; state.trail = []; state.twin?.setTrail([]); state.map.setTrail([]); }
        applySnapshot(snap);
      },
      // narrow screens: the view sits above a long console, so bring it into view when the robot drives
      onDrive: (result) => { const r = $('#viewport').getBoundingClientRect(); if (innerWidth <= 1080 && (r.top < 0 || r.bottom > innerHeight)) window.scrollTo({ top: scrollY + r.top - 64, behavior: 'auto' }); return drive(result); },
      onQuestion: (q) => { const n = state.world?.rooms.length ?? 0; state.twin?.highlightRooms(q?.relevant?.length && q.relevant.length < n ? q.relevant : []); },
      onTokenHover: (i) => state.map?.setHighlight(i),
    },
  });
  $('#console-model').append(agent.backendEl);
  $('#console-right').append(agent.logEl);

  /** On white, additive blending disappears: draw glow parts with normal blending. */
  function paperBlend(root) {
    root.traverse((o) => { for (const m of [].concat(o.material ?? [])) if (m.blending === THREE.AdditiveBlending) { m.blending = THREE.NormalBlending; m.needsUpdate = true; } });
  }
  /** The clean model has a floor plane; on this white page the walls stand on white. */
  function paperModel(twin) {
    const m = twin?.model;
    if (!m || m.userData.paper || m.name === 'flame-sim-home') return;   // the realistic home keeps its floors
    m.traverse((o) => { if (o.isMesh && o.geometry?.type === 'PlaneGeometry') o.visible = false; });
    m.userData.paper = true;
    twin.stage.invalidate();
  }

  async function loadScenario(id) {
    const seq = ++loadSeq; driveSeq++;
    if (agent.running) agent.abort?.abort();
    track('scenario', { id });
    const sc = scenarioOf(id);
    state.scenario = id;
    renderScenarios();
    loading(true, sc.kind === 'lab' ? 'Loading the lab scan…' : 'Loading the FLaME-Sim home…');
    state.twin?.dispose(); state.twin = null;
    state.map?.destroy(); state.map = null;
    $('#view3d').replaceChildren(); $('#view2d').replaceChildren();
    Object.assign(state, { world: null, snap: null, fine: null, truth: null, trail: [], dgrid: null });
    if (!viewsFor(sc).includes(state.view)) state.view = defaultView(sc);
    if (state.view !== '2d' && state.layer === 'tokens') state.layer = 'belief';
    renderControls();
    const world = sc.kind === 'lab' ? await LabWorld.load(id) : await SimWorld.load(id);
    if (seq !== loadSeq) return;
    if (GL) {
      const twin = await Twin3D.create($('#view3d'), world, { mode: state.view === '2d' ? defaultView(sc).slice(3) : state.view.slice(3), theme: 'light', background: '#ffffff' });
      if (seq !== loadSeq) { twin.dispose(); return; }
      paperBlend(twin.root); paperModel(twin);
      state.twin = twin;
    }
    state.world = world;
    state.map = new FieldMap($('#view2d'), world, { theme: 'light', ...LIGHT_BASEMAP });
    $('#view3d').hidden = state.view === '2d';
    $('#view2d').hidden = state.view !== '2d';
    await eng.ready;
    const truth = (await eng.call('field', { worldId: id, samples: 'fine', refine: sc.kind === 'lab' ? 1 : REFINE })).field;
    if (seq !== loadSeq) return;
    state.truth = truth;
    await agent.load(id, world);
    if (seq !== loadSeq) return;
    loading(false);
  }

  rovingKeys($('#scenarios'));
  renderScenarios();
  renderControls();
  return loadScenario(SCENARIOS[0].id).catch(fail);
}
