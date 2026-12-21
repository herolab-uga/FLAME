// The question console: one console for our laboratory and for FLaME-Sim scenes. Pick a scenario, see it as a
// 3-D view or a map, with the robot's belief or its uncertainty, and ask an LLM a question. The LLM reads FLaME's
// memory descriptors (in-context learning) and answers. Words follow the paper.
//   lab  our laboratory, from the reduced lab package: floorplan, scene graph, ground-truth field and the
//        measurements the robot collected there. Real data only, so this is the paper's fixed-evidence
//        reasoning: the robot does not move and no measurement is made up.
//   sim  FLaME-Sim test scenes, the paper's closed-loop embodied reasoning: the LLM makes the sensing decisions,
//        and the new measurements come from the scene's ground-truth field.
import { LabWorld, SimWorld } from '../src/engine/world.js';
import { bilinear } from '../src/engine/core.js';
import { THREE, webglAvailable } from '../src/three/stage.js';
import { fetchMesh } from '../src/three/lab.js';
import { loadJSON } from '../src/engine/assets.js';
import { SEM_GROUPS, semGroup } from '../src/shared/semantic.js';
import { Twin3D } from '../src/ui/twin3d.js';
import { FieldMap, legend } from '../src/ui/fieldmap.js';
import { AgentConsole } from '../src/ui/agentconsole.js';
import { gradient } from '../src/shared/colormaps.js';
import { h, fmt, prefersReducedMotion, keepFocus, rovingKeys } from '../src/ui/dom.js';
import { SITE } from '../site.config.js';
import { track } from '../src/shared/track.js';

const RM = prefersReducedMotion();
const GL = webglAvailable();

// Our lab's scan (the dense point cloud and the mesh) is shown in 3-D. The owner published the scans with the
// open-source build on 2026-12-18 (before that the public build showed the lab as a map only).
export const SCAN = typeof __FLAME_LAB__ === 'undefined' ? true : __FLAME_LAB__;
const REFINE = 2;   // FLaME-Sim fields are evaluated on a grid twice as fine as the simulator's for display

// the scenarios in the paper's order, our laboratory first; the console opens on the well-sampled one.
// sim-complex-5216 is left out: the in-context examples come from it
const GROUPS = [
  { kind: 'lab', title: 'Our laboratory · the robot does not move', scenarios: [
    { id: 'undersampled', label: 'Undersampled', meta: '50 measurements', blurb: 'Rooms 1 to 6 of our laboratory, with the 50 measurements the robot collected there. Some rooms are covered only in part.', scan: true },
    { id: 'well-sampled', label: 'Well-sampled', meta: '150 measurements', blurb: 'Rooms 1 to 8 of our laboratory, with the 150 measurements the robot collected there.', scan: true, start: true },
  ] },
  { kind: 'sim', title: 'FLaME-Sim scenes · the robot drives', scenarios: [
    { id: 'sim-simple-5011', label: 'Simple scene', meta: '4 rooms, 1 source', blurb: 'A simple FLaME-Sim test scene with 4 rooms and 1 WiFi source.' },
    { id: 'sim-medium-5107', label: 'Medium scene', meta: '6 rooms, 2 sources', blurb: 'A medium FLaME-Sim test scene with 6 rooms and 2 WiFi sources.' },
    { id: 'sim-complex-5209', label: 'Complex scene', meta: '9 rooms, 3 sources', blurb: 'A complex FLaME-Sim test scene with 9 rooms and 3 WiFi sources.' },
  ] },
];
const KIND = {
  lab: {
    loading: 'Loading the laboratory…',
    note: 'The floorplan, the scene graph, the ground-truth WiFi field and the measurements all come from our laboratory. The LLM answers from these measurements and does not collect new ones, as in the paper’s fixed-evidence reasoning.',
    noteScan: 'The point cloud, the mesh, the scene graph, the ground-truth WiFi field and the measurements all come from our laboratory, and the robot stands where it started mapping. The LLM answers from these measurements and does not collect new ones, as in the paper’s fixed-evidence reasoning.',
    placeholder: 'Ask about the WiFi, the rooms or the objects in our laboratory. The robot does not move here.',
    // shown under the scenario: why the robot stays where it is, and where to watch it drive
    still: 'The robot does not move here: new measurements would need the real robot in the lab, so the model answers from the recorded ones.',
  },
  sim: {
    loading: 'Loading the FLaME-Sim scene…',
    note: 'The floorplan, the objects, the ground-truth WiFi field and the measurements all come from FLaME-Sim. At each interaction step the LLM either sends the robot to collect measurements or gives the final answer. This is the paper’s closed-loop embodied reasoning.',
    placeholder: 'Ask about the WiFi, the rooms or the objects in this scene.',
  },
};
const VIEWS = { '3d-model': '3-D', '3d-points': 'Point cloud', '3d-mesh': 'Mesh', '3d-semantic': 'Semantic mesh', '2d': 'Map' };
const VIEW_LOADING = { '3d-points': 'Loading the point cloud…', '3d-mesh': 'Loading the mesh…', '3d-semantic': 'Loading the semantic mesh…' };
const MODE_KEY = { points: 'points', mesh: 'mesh', semantic: 'semMesh' };
// the robot's belief and its uncertainty (owner 2026-12-18), and in FLaME-Sim scenes the simulator's ground truth too
const LAYERS = [['belief', 'Belief'], ['sigma', 'Uncertainty']];
const layersFor = (sc) => (sc.kind === 'sim' ? [...LAYERS, ['truth', 'Ground truth']] : LAYERS);
const RANGE = { lab: [-78, -32], sim: [-90, -35] };
const LIGHT_BASEMAP = { basemapOpacity: 0.45, basemapFilter: 'grayscale(1) contrast(0.9) brightness(1.1)' };
/** FLaME-Sim's object relations: proximity between objects closer than 1 m (flame/perception/incremental_graph.py). */
function simRelations(world, radius = 1.0) {
  const c = world.objects.map((o) => [(o.rect[0] + o.rect[2]) / 2, (o.rect[1] + o.rect[3]) / 2]), out = [];
  for (let i = 0; i < c.length; i++) for (let j = i + 1; j < c.length; j++) if (Math.hypot(c[i][0] - c[j][0], c[i][1] - c[j][1]) < radius) out.push([world.objects[i].id, world.objects[j].id, 'proximity']);
  return out;
}
const SPEED = 3.2;   // drive speed on screen, metres per second
let uid = 0;

/**
 * Mount the question console in `root`.
 * @returns {{ ready: Promise<void>, dispose(): void }}
 */
export function mountConsole(root, { eng }) {
  const SC = GROUPS.flatMap((g) => g.scenarios.map((s) => ({ ...s, kind: g.kind }))), id = `pg${++uid}`;
  const start = SC.find((s) => s.start) ?? SC[0];
  const state = { scenario: start.id, kind: null, view: '2d', layer: 'belief', graph: true, world: null, twin: null, map: null, truth: null, snap: null, fine: null, readings: [], trail: [] };
  if (typeof location !== 'undefined' && /[?&]debug3d\b/.test(location.search)) window.__console = { state, grid: () => displayGrid() };   // inspection hook for tests
  let loadSeq = 0;    // the latest scenario load; older loads stop when it changes
  let driveSeq = 0;   // the latest drive; a reset or a new scenario stops older drives
  let gone = false;

  // ------------------------------------------------------------------ DOM ----
  const R = {};
  const ref = (k, el) => (R[k] = el);
  // one row of scenarios above three columns: the question and the model, the view, the agent log
  root.replaceChildren(h('div', { class: 'console' },
    h('div', { class: 'con-top' },
      h('h3', { class: 'fl-sr', id: `${id}-scen` }, 'Scenario'),   // the two groups name themselves on screen
      ref('scenarios', h('div', { class: 'scenarios', role: 'radiogroup', 'aria-labelledby': `${id}-scen` })),
      h('div', { class: 'con-about' },
        ref('blurb', h('p', { class: 'scen-blurb' })),
        h('details', { class: 'scen-more' }, h('summary', {}, 'Where these data come from'), ref('note', h('p', { class: 'scen-note' }))))),
    h('div', { class: 'col col-controls' },
      h('div', { class: 'block' },
        h('h3', { class: 'col-title', id: `${id}-q` }, 'Your question'),
        ref('left', h('div', { class: 'agent-host' }))),
      h('div', { class: 'block' }, h('h3', { class: 'col-title' }, 'Language model'), ref('model', h('div', {})))),
    h('div', { class: 'col col-stage' },
      h('div', { class: 'stage-bar' },
        ref('viewCtl', h('div', { class: 'ctl' }, h('span', { class: 'ctl-k', id: `${id}-view` }, 'View'), ref('views', h('div', { class: 'seg', role: 'group', 'aria-labelledby': `${id}-view` })))),
        h('div', { class: 'ctl' }, h('span', { class: 'ctl-k', id: `${id}-layer` }, 'Layer'), ref('layers', h('div', { class: 'seg', role: 'group', 'aria-labelledby': `${id}-layer` }))),
        ref('graphCtl', h('div', { class: 'ctl ctl-graph', hidden: true }, ref('graphBtn', h('button', { type: 'button', class: 'toggle', 'aria-pressed': 'false', onclick: () => setGraph(!state.graph).catch(viewFail) }, h('span', { class: 'toggle-box', 'aria-hidden': 'true' }), 'Scene graph'))))),
      ref('viewport', h('div', { class: 'viewport' },
        ref('view3d', h('div', { class: 'view3d' })),
        ref('view2d', h('div', { class: 'view2d', hidden: true })),
        ref('loading', h('div', { class: 'loading is-on', role: 'status' }, h('span', { 'aria-hidden': 'true' }), ref('loadingText', h('b', {}, 'Loading…')))))),
      h('div', { class: 'stage-foot' },
        ref('legend', h('div', { class: 'legend-slot' })),
        ref('telemetry', h('dl', { class: 'readout' })))),
    h('div', { class: 'col col-log' },
      h('div', { class: 'block grow' }, h('h3', { class: 'col-title' }, 'Agent log'), ref('right', h('div', { class: 'log-host' }))))));

  const scenarioOf = (k) => SC.find((s) => s.id === k);
  const fixedOf = (sc) => sc.kind === 'lab';   // our laboratory: real measurements only, the robot does not move
  const scanOf = (sc) => sc.kind === 'lab' && SCAN && !!sc.scan;
  // the scene graph is shown by default over our laboratory's scan and over a FLaME-Sim scene's model
  const graphOf = (sc) => scanOf(sc) || sc.kind === 'sim';
  // our lab in 3-D only from its scan (lab build): a model drawn with stock furniture would not be the lab
  const viewsFor = (sc) => (!GL ? ['2d'] : sc.kind === 'lab' ? [scanOf(sc) && '3d-points', scanOf(sc) && '3d-mesh', scanOf(sc) && '3d-semantic', '2d'].filter(Boolean) : ['3d-model', '2d']);
  // every width starts in 3-D (our laboratory on its point cloud), the map is one click away
  const defaultView = (sc) => viewsFor(sc)[0];
  const segButton = (label, on, onclick, key) => h('button', { type: 'button', class: on ? 'is-on' : '', 'aria-pressed': String(on), 'data-k': key, onclick }, label);

  function renderScenarios() {
    const button = (s) => {
      const on = state.scenario === s.id;
      return h('button', { type: 'button', role: 'radio', 'aria-checked': String(on), tabindex: on ? '0' : '-1', 'data-k': s.id, class: `scen${on ? ' is-on' : ''}`, onclick: () => { if (state.scenario !== s.id || failed === 'scenario') loadScenario(s.id).catch(fail); } },
        h('span', { class: 'scen-name' }, s.label), h('span', { class: 'scen-meta' }, s.meta));
    };
    // a group's heading names the radios under it for screen readers too (aria-describedby)
    keepFocus(R.scenarios, () => R.scenarios.replaceChildren(...GROUPS.map((g) => h('div', { class: 'scen-set' },
      h('div', { class: 'scen-group', id: `${id}-g-${g.kind}` }, g.title),
      h('div', { class: 'scen-row' }, ...SC.filter((s) => s.kind === g.kind).map((s) => { const b = button(s); b.setAttribute('aria-describedby', `${id}-g-${g.kind}`); return b; }))))));
    const sc = scenarioOf(state.scenario);
    // what the robot knows before the first question (the scene graph of a FLaME-Sim scene follows site.config.js simGraph)
    if (sc.kind !== 'sim') R.blurb.replaceChildren(`${sc.blurb} ${KIND.lab.still} `, driveButton());
    else R.blurb.textContent = `${sc.blurb} ${(SITE.simGraph ?? 'full') === 'explore'
      ? 'The robot knows the floor plan, but not what each room is or what is in it. Its camera adds rooms and objects to the scene graph as it explores. It has no WiFi measurements yet.'
      : 'The robot knows the floor plan and the furniture but has no WiFi measurements yet.'} It drives to the rooms the model chooses and measures on the way.`;
    R.note.textContent = sc.kind === 'lab' && SCAN ? KIND.lab.noteScan : KIND[sc.kind].note;
  }

  /** From our laboratory to the first FLaME-Sim scene, where the robot drives. */
  const firstSim = () => SC.find((s) => s.kind === 'sim');
  const driveButton = () => h('button', { type: 'button', class: 'fl-linkbtn scen-drive', 'data-k': 'to-sim', onclick: () => loadScenario(firstSim().id).catch(fail) }, 'Watch the robot drive in a FLaME-Sim scene');

  function renderControls() {
    const sc = scenarioOf(state.scenario), views = viewsFor(sc);
    R.viewCtl.hidden = views.length < 2;
    keepFocus(R.views, () => R.views.replaceChildren(...views.map((k) => segButton(VIEWS[k], state.view === k, () => setView(k).catch(viewFail), k))));
    keepFocus(R.layers, () => R.layers.replaceChildren(...layersFor(sc).map(([k, label]) => segButton(label, state.layer === k, () => setLayer(k), k))));
    // the scene graph is drawn above the scan of our laboratory and above a FLaME-Sim scene
    R.graphCtl.hidden = !(graphOf(sc) && state.view !== '2d');
    R.graphBtn.setAttribute('aria-pressed', String(state.graph));
    R.graphBtn.classList.toggle('is-on', state.graph);
  }

  /** Show or hide the 3-D scene graph (rooms, objects, their relations and the doors) above the scan. */
  async function setGraph(on) {
    clearViewError();
    state.graph = on;
    renderControls();
    const twin = state.twin, sid = state.scenario;
    if (!twin) return;
    const edges = !on ? null : twin.world.kind === 'sim' ? simRelations(twin.world) : (await loadJSON(`data/graph-${sid}.json`)).edges;
    if (twin !== state.twin || sid !== state.scenario || on !== state.graph) return;
    twin.setGraph(edges, { fly: RM ? 0 : 1.2, seen: state.snap?.perception ?? null });
    graphLegend();
    track('graph', { on });
  }

  // the loading veil stays up while anything is loading (the scenario, a view's scan); it names the latest
  const busy = new Map();
  let failed = null;   // 'scenario' or 'view' while the veil shows an error
  function loading(key, text) {
    if (text) { busy.delete(key); busy.set(key, text); } else busy.delete(key);
    if (failed) return;
    R.loading.classList.toggle('is-on', busy.size > 0);
    if (busy.size) R.loadingText.textContent = [...busy.values()].pop();
  }
  function showError(kind, text) {
    failed = kind;
    R.loading.classList.add('is-on', 'is-error');
    R.loadingText.textContent = text;
  }
  function fail(e) {
    if (gone) return;
    console.error(e);
    showError('scenario', 'Could not load this scenario. Check the connection and choose it again, or reload the page.');
  }
  /** A view, its scan or the scene graph failed: say so over the view until the next view or graph choice. */
  function viewFail(e) {
    if (gone) return;
    console.error(e);
    if (failed !== 'scenario') showError('view', 'Could not load this view. Check the connection and choose it again, or choose another view.');
  }
  function clearViewError() {
    if (failed !== 'view') return;
    failed = null;
    R.loading.classList.remove('is-error');
    loading('none', null);
  }

  function setLayer(k) {
    state.layer = k;
    renderControls(); paintFields();
  }

  /** The 3-D twin is built the first time a 3-D view is shown. */
  function ensureTwin(seq) {
    if (state.twin || !GL || !state.world) return Promise.resolve(state.twin);
    if (!state.twinP) { const p = makeTwin(seq).finally(() => { if (state.twinP === p) state.twinP = null; }); state.twinP = p; }
    return state.twinP;
  }
  async function makeTwin(seq) {
    const sc = scenarioOf(state.scenario);
    const mode = state.view === '2d' ? (scanOf(sc) ? 'points' : 'model') : state.view.slice(3);
    const twin = await Twin3D.create(R.view3d, state.world, { mode, theme: 'light', background: '#ffffff' });
    if (seq !== loadSeq || gone) { twin.dispose(); return null; }
    paperBlend(twin.root); paperModel(twin);
    state.twin = twin;
    if (state.snap) applySnapshot(state.snap);
    if (state.trail.length) twin.setTrail(state.trail);
    if (state.graph && graphOf(sc)) setGraph(true).catch(viewFail);
    // fetch the mesh while the visitor looks at the point cloud, so the Mesh view opens at once
    if (scanOf(sc)) (window.requestIdleCallback ?? ((f) => setTimeout(f, 1500)))(() => { if (!gone && state.twin === twin) fetchMesh(`mesh/lab-${sc.id}.glb`).catch(() => {}); });
    return twin;
  }

  async function setView(k) {
    const seq = loadSeq;
    clearViewError();
    state.view = k;
    renderControls();
    R.view3d.hidden = k === '2d';
    R.view2d.hidden = k !== '2d';
    if (k === '2d') state.map?.resize();
    else {
      const first = !state.twin;
      const slow = first || !state.twin[MODE_KEY[k.slice(3)]];
      if (slow) loading(`view:${k}`, VIEW_LOADING[k] ?? 'Loading the 3-D view…');
      try {
        const twin = await ensureTwin(seq);
        if (!twin || seq !== loadSeq) return;
        await twin.setMode(k.slice(3));
        if (first) twin.overview(0);
      } finally { if (slow && seq === loadSeq) loading(`view:${k}`, null); }
      if (seq !== loadSeq || state.view !== k) return;
      paperModel(state.twin);
    }
    paintFields(); semanticLegend().catch(viewFail); graphLegend();
  }

  /** What the scene graph's nodes and edges are, under the view while it is shown. */
  function graphLegend() {
    R.graphKey?.remove(); R.graphKey = null;
    const g = state.twin?.graph;
    if (!g || state.view === '2d') return;
    R.graphKey = h('ul', { class: 'sem-legend graph-legend', 'aria-label': 'Scene graph' },
      ...g.userData.legend.map(([kind, name, color]) => h('li', {}, h('i', { class: `k-${kind}${color ? '' : ' k-multi'}`, style: color ? `background:${color}` : '', 'aria-hidden': 'true' }), name)));
    R.legend.append(R.graphKey);
  }

  /** The semantic mesh's classes, largest first, under the view. */
  async function semanticLegend() {
    R.classes?.remove(); R.classes = null;
    if (state.view !== '3d-semantic') return;
    const sid = state.scenario, classes = (await loadJSON(`pc/semantic-${sid}.json`)).classes;
    if (sid !== state.scenario || state.view !== '3d-semantic') return;
    R.classes?.remove();
    // the groups the mesh's classes fold into, in a fixed order; each names the classes it holds
    const held = new Map();
    for (const c of classes) { const g = semGroup(c.name); if (!held.has(g.key)) held.set(g.key, []); held.get(g.key).push(c.name); }
    R.classes = h('ul', { class: 'sem-legend', 'aria-label': 'Colours of the semantic mesh' },
      ...SEM_GROUPS.filter((g) => held.has(g.key) && g.key !== 'floor').map((g) => h('li', { title: held.get(g.key).slice(0, 12).join(', ') }, h('i', { style: `background:${g.color}`, 'aria-hidden': 'true' }), g.name)));
    R.legend.append(R.classes);
  }

  /** Display raster: FLaME-Sim scenes are drawn on a 2x finer grid with its own floor mask. */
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
    let F = state.fine.mean, cmap = 'viridis', rlo = lo, rhi = hi, unit = 'dBm', label = 'Belief';
    if (state.layer === 'sigma') { F = state.fine.sigma; cmap = 'magma'; rlo = 0; rhi = 12; unit = 'dB'; label = 'Uncertainty'; }
    else if (state.layer === 'truth' && state.truth) { F = state.truth; label = 'Ground truth'; }
    state.map.setField(F, full, { cmap, range: [rlo, rhi], unit, valid: D.own ? D.valid : undefined });
    state.twin?.setField(F, full, { cmap, lo: rlo, hi: rhi, opacity: 0.88, mask: D.own ? D.valid : null });
    R.legend.replaceChildren(legend(gradient(cmap), rlo, rhi, unit, label), ...[R.classes, R.graphKey].filter(Boolean));
  }

  /** Four numbers in one row of fixed cells, so the view above never changes size. */
  function readout(live = null) {
    const s = state.snap; if (!s) return;
    let err = NaN;   // field RMSE of the belief against the ground truth, over the floor
    if (state.truth && state.fine) {
      let a = 0, n = 0;
      const dv = displayGrid().valid;
      for (let k = 0; k < state.truth.length; k++) if (dv[k] && Number.isFinite(state.truth[k]) && Number.isFinite(state.fine.mean[k])) { const d = state.truth[k] - state.fine.mean[k]; a += d * d; n++; }
      err = n ? Math.sqrt(a / n) : NaN;
    }
    const item = (k, v, title) => h('div', { class: 'ro', title }, h('dt', {}, k), h('dd', {}, v));
    if (fixedOf(scenarioOf(state.scenario))) {
      R.telemetry.replaceChildren(
        item('Robot', 'Does not move', 'Fixed-evidence reasoning, as in the paper: the LLM answers from the measurements the robot collected in our laboratory.'),
        item('Measurements', String(s.readings.length), 'WiFi measurements the robot collected in our laboratory'),
        item('Memory', `${s.memory?.lines?.length ?? 0} tokens`, 'Tokens of the hierarchical spatial memory built from these measurements. The log shows how many of them each prompt carries.'),
        item('Field RMSE', `${fmt(err, 1)} dB`, 'Root mean square error of the robot’s field estimate against the ground-truth field over the floor'));
      return;
    }
    R.telemetry.replaceChildren(
      item('Decisions', `${live?.steps ?? s.qSteps ?? s.steps} of 9`, 'Sensing decisions made for this question. The limit is 10 interaction steps, and the 10th is always the final answer.'),
      item('Measurements', String(live?.n ?? s.readings.length), s.precollected ? `${s.precollected} of them were collected before the question` : 'WiFi measurements collected so far'),
      item('Travel distance', `${fmt(live?.travelled ?? s.qTravelled ?? s.robot.travelled, 1)} m`, 'Distance the robot has travelled for this question'),
      item('Field RMSE', `${fmt(err, 1)} dB`, 'Root mean square error of the robot’s field estimate against the ground-truth field over the floor'));
  }

  /** FLaME-Sim: the robot's scene graph grows as it explores; redraw it when it has seen something new. */
  function growGraph(snap) {
    const p = snap.perception, twin = state.twin;
    if (!p || !state.graph || !twin?.graph) return;
    const key = `${p.rooms.length}:${p.objects.length}`;
    if (twin.graph.userData.seenKey === key) return;
    twin.setGraph(simRelations(twin.world), { seen: p, keep: true });
    twin.graph.userData.seenKey = key;
    graphLegend();
  }

  function applySnapshot(snap) {
    state.snap = snap; state.fine = null; state.readings = snap.readings;
    growGraph(snap);
    const [lo, hi] = RANGE[state.world.kind] ?? RANGE.lab;
    // the robot is always drawn: in our lab it stands where it started mapping and does not move (fixed evidence)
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
    let travelled = state.snap?.qTravelled ?? state.snap?.robot.travelled ?? 0, prev = null;
    const pose = (x, y, theta) => { state.twin?.setRobot(x, y, theta); state.map?.setRobot({ x, y, theta }); };
    const flush = () => { state.twin?.setReadings(live, lo, hi); state.twin?.setTrail(state.trail); state.map?.setReadings(live); state.map?.setTrail(state.trail); readout({ n: live.length, travelled, steps: (state.snap?.qSteps ?? state.snap?.steps ?? 0) + 1 }); };
    for (const seg of result.segments) {
      const pts = seg.points; if (!pts?.length) continue;
      let done = 0;
      const reach = (i) => {
        for (; done <= i; done++) {
          const p = pts[done];
          if (prev) travelled += Math.hypot(p[0] - prev[0], p[1] - prev[1]);
          prev = p;
          live.push([p[0], p[1], seg.values[done]]); state.trail.push(p);
        }
      };
      if (RM || pts.length < 2) {
        const a = pts[Math.max(0, pts.length - 2)], b = pts[pts.length - 1];
        reach(pts.length - 1); pose(b[0], b[1], Math.atan2(b[1] - a[1], b[0] - a[0])); flush();
        continue;
      }
      await new Promise((resolve) => {
        let i = 0, acc = 0, last = performance.now();
        const tick = (now) => {
          if (seq !== driveSeq || gone || agent.abort?.signal.aborted) { resolve(); return; }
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
      if (seq !== driveSeq || gone || agent.abort?.signal.aborted) return;
    }
  }

  const agent = new AgentConsole(R.left, {
    eng, endpoint: SITE.defaultEndpoint, hosted: SITE.llm?.hosted, flame: SITE.llm?.flame, freeText: true, demoSet: 'site',
    backends: ['claude', 'hosted', 'webllm', 'puter', 'openai', 'anthropic', 'endpoint'], placeholder: KIND[start.kind].placeholder, labelledBy: `${id}-q`,
    hooks: {
      onSnapshot: (snap, { reset } = {}) => {
        if (!state.world || !state.map || agent.o.worldId !== state.scenario) return;   // a late reply from an older data set
        if (reset) { driveSeq++; state.trail = []; state.twin?.setTrail([]); state.map.setTrail([]); }
        applySnapshot(snap);
      },
      // narrow screens: the view sits above a long console, so bring it into view when the robot drives
      onDrive: (result) => { const r = R.viewport.getBoundingClientRect(); if (innerWidth <= 1080 && (r.top < 0 || r.bottom > innerHeight)) window.scrollTo({ top: scrollY + r.top - 64, behavior: 'auto' }); return drive(result); },
      onQuestion: (q) => { const n = state.world?.rooms.length ?? 0; state.twin?.highlightRooms(q?.relevant?.length && q.relevant.length < n ? q.relevant : []); },
      onTokenHover: (i) => state.map?.setHighlight(i),
      // a command to drive, asked in our laboratory: say why the robot stays and where it can drive
      fixedMove: () => h('div', { class: 'fl-log-note' }, `${KIND.lab.still} `, driveButton()),
    },
  });
  R.model.append(agent.backendEl);
  R.right.append(agent.logEl);

  /** On white, additive blending disappears: draw glow parts with normal blending. */
  function paperBlend(r) {
    r.traverse((o) => { for (const m of [].concat(o.material ?? [])) if (m.blending === THREE.AdditiveBlending) { m.blending = THREE.NormalBlending; m.needsUpdate = true; } });
  }
  /** The plain model has a floor plane; on this white page its walls stand on white. */
  function paperModel(twin) {
    const m = twin?.model;
    if (!m || m.userData.paper || m.name === 'flame-sim-home' || m.name === 'lab-room') return;   // the furnished models keep their floors
    m.traverse((o) => { if (o.isMesh && o.geometry?.type === 'PlaneGeometry') o.visible = false; });
    m.userData.paper = true;
    twin.stage.invalidate();
  }

  async function loadScenario(sid) {
    const seq = ++loadSeq; driveSeq++;
    agent.pause(true);
    track('scenario', { id: sid });
    const sc = scenarioOf(sid);
    state.scenario = sid;
    renderScenarios();
    busy.clear(); failed = null; R.loading.classList.remove('is-error');
    loading('scenario', KIND[sc.kind].loading);
    state.twin?.dispose(); state.twin = null; state.twinP = null;
    state.map?.destroy(); state.map = null;
    R.view3d.replaceChildren(); R.view2d.replaceChildren();
    Object.assign(state, { world: null, snap: null, fine: null, truth: null, trail: [], dgrid: null });
    // a new kind of data set starts on its own default view (our lab has only the map in the open-source build)
    if (!viewsFor(sc).includes(state.view) || !state.started || state.kind !== sc.kind) state.view = defaultView(sc);
    if (!layersFor(sc).some(([k]) => k === state.layer)) state.layer = 'belief';
    R.classes?.remove(); R.classes = null; R.graphKey?.remove(); R.graphKey = null;
    state.started = true; state.kind = sc.kind;
    agent.freeInput.placeholder = KIND[sc.kind].placeholder;
    renderControls();
    const world = sc.id.startsWith('sim-') ? await SimWorld.load(sid) : await LabWorld.load(sid);
    if (seq !== loadSeq || gone) return;
    state.world = world;
    state.map = new FieldMap(R.view2d, world, { theme: 'light', ...LIGHT_BASEMAP });
    R.view3d.hidden = state.view === '2d';
    R.view2d.hidden = state.view !== '2d';
    if (state.view !== '2d') { await ensureTwin(seq); if (seq !== loadSeq || gone) return; }
    await eng.ready;
    const truth = (await eng.call('field', { worldId: sid, samples: 'fine', refine: world.kind === 'lab' ? 1 : REFINE })).field;
    if (seq !== loadSeq || gone) return;
    state.truth = truth;
    paintFields();
    await agent.load(sid, world, { fixed: fixedOf(sc), graph: sc.kind === 'sim' ? SITE.simGraph ?? 'full' : 'full' });
    if (seq !== loadSeq || gone) return;
    agent.pause(false);
    loading('scenario', null);
    semanticLegend().catch(viewFail);
  }

  rovingKeys(R.scenarios);
  renderScenarios();
  renderControls();
  const ready = loadScenario(start.id).catch(fail);
  return {
    ready,
    dispose() {
      gone = true; loadSeq++; driveSeq++;
      agent.dispose();
      state.twin?.dispose(); state.map?.destroy();
      root.replaceChildren();
    },
  };
}
