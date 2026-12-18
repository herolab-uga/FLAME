// FLaME project page, one column: the scene video, the paper's method figure (shown stage by stage),
// one section for the real world and FLaME-Sim (experiment videos, the question console, Fig. 2, the
// intervention editor, FLaME-Sim videos and a recorded Qwen run) and the paper's results. The wording follows
// the paper's terms.
import '../src/shared/components.css';
import './style.css';
import { engine } from '../src/engine/client.js';
import { TraceWorld } from '../src/engine/world.js';
import { QwenReplay } from '../src/ui/replay.js';
import { animatedFigure } from '../src/ui/animfig.js';
import { initLightbox } from '../src/ui/lightbox.js';
import { experimentPlayer } from '../src/ui/rwplayer.js';
import * as S from '../src/ui/sections.js';
import { h, $, $$, icon, prefersReducedMotion, rovingKeys } from '../src/ui/dom.js';
import { assetURL } from '../src/engine/assets.js';
import { initTracking } from '../src/shared/track.js';
import * as P from '../src/shared/paper.js';

initTracking('site');

const eng = engine();
const RM = prefersReducedMotion();
const failed = (el, e) => { console.error(e); el.append(h('p', { class: 'note', role: 'alert' }, `Could not load this part: ${e.message}. Reload the page to try again.`)); };
const lazy = (sel, fn, margin = '500px') => {
  const el = typeof sel === 'string' ? $(sel) : sel; if (!el) return;
  const io = new IntersectionObserver((es) => {
    if (!es[0].isIntersecting) return;
    io.disconnect();
    Promise.resolve().then(() => fn(el)).catch((e) => failed(el, e));
  }, { rootMargin: margin });
  io.observe(el);
};
/** A row of tabs that shows one panel at a time (arrow keys move between the tabs). */
function tabs(row, items, { idp, onOpen }) {
  let open = null;
  const mark = (k) => { for (const b of row.children) { const on = b.dataset.k === k; b.classList.toggle('is-on', on); b.setAttribute('aria-selected', String(on)); b.tabIndex = on ? 0 : -1; } };
  const pick = (k) => { mark(k); if (k !== open) { const was = open; open = k; onOpen(k, was); } };
  // a row that scrolls sideways on a phone brings the chosen tab into view
  const reveal = (b) => { if (row.scrollWidth > row.clientWidth + 1) row.scrollTo({ left: row.scrollLeft + b.getBoundingClientRect().left - row.getBoundingClientRect().left - (row.clientWidth - b.offsetWidth) / 2, behavior: prefersReducedMotion() ? 'auto' : 'smooth' }); };
  row.replaceChildren(...items.map(([k, label]) => h('button', { type: 'button', role: 'tab', id: `${idp}-${k}`, 'data-k': k, onclick: (e) => { pick(k); reveal(e.currentTarget); } }, label)));
  mark(items[0][0]);   // the first panel shows before anything is mounted
  rovingKeys(row);
  return pick;
}

// ----------------------------------------------------------------- static ----
$('#authors').append(S.authorsBlock());
$('#links').append(S.linkButtons());
$('#links .fl-links')?.append(h('a', { class: 'fl-linkbtn-pill is-go', href: './playground.html' }, icon('robot'), 'Playground'));
$('#links .fl-links')?.removeAttribute('hidden');
if (!$('#abstract-text').textContent.trim()) $('#abstract-text').textContent = P.ABSTRACT;
$('#t1-note').textContent = P.TABLE1_NOTE;
$('#bibtex').append(S.bibtexBlock());
if (!S.citationReady()) { $('#cite').hidden = true; $$('a[href="#cite"]').forEach((a) => a.remove()); }
const menu = $('.mast-menu');
menu.addEventListener('click', (e) => { if (e.target.closest('a')) menu.open = false; });
document.addEventListener('click', (e) => { if (menu.open && !menu.contains(e.target)) menu.open = false; });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && menu.open) { menu.open = false; menu.querySelector('summary').focus(); } });
// the section in view is marked in the masthead
const navLinks = $$('.mast-nav a');
const spy = new IntersectionObserver((es) => {
  for (const e of es) if (e.isIntersecting) navLinks.forEach((a) => { const on = a.getAttribute('href') === `#${e.target.id}`; a.classList.toggle('is-here', on); if (on) a.setAttribute('aria-current', 'true'); else a.removeAttribute('aria-current'); });
}, { rootMargin: '-45% 0px -50% 0px' });
navLinks.forEach((a) => { const t = $(a.getAttribute('href')); if (t) spy.observe(t); });

// phones show the abstract's first paragraph, and a button opens the rest
{
  const more = $('#abs-more'), rest = $('#abs-rest'), phone = matchMedia('(max-width: 720px)');
  let opened = false;
  const set = () => {
    const folded = phone.matches && !opened;
    rest.hidden = folded;
    more.hidden = !phone.matches;
    more.setAttribute('aria-expanded', String(!folded));
    more.textContent = folded ? 'Read the full abstract' : 'Show less';
  };
  more.addEventListener('click', () => { opened = !opened; set(); });
  phone.addEventListener('change', set);
  set();
}

// ------------------------------------------------------------------- hero ----
// One story from our lab, looping and muted (as browsers require for autoplay); it pauses off
// screen, and with reduced motion it waits for the visitor. The buttons turn on captions and sound.
const hero = $('#hero-video'), heroBtn = $('#hero-toggle'), heroSound = $('#hero-sound'), heroCC = $('#hero-cc');
hero.poster = assetURL('video/hero-lab.webp');
// the 1080p file only where the frame needs more than the 720p one: frame width x pixel ratio above 1,300
hero.src = assetURL(`video/hero-lab${(hero.clientWidth || Math.min(innerWidth, 1080)) * (devicePixelRatio || 1) > 1300 ? '' : '-720'}.mp4`);
let heroHeld = RM;   // the visitor (or reduced motion) wants it paused
const heroIcon = () => { const p = hero.paused; heroBtn.replaceChildren(icon(p ? 'play' : 'pause')); heroBtn.setAttribute('aria-label', p ? 'Play the video' : 'Pause the video'); };
hero.addEventListener('play', heroIcon); hero.addEventListener('pause', heroIcon);
heroBtn.addEventListener('click', () => { heroHeld = !hero.paused; if (heroHeld) hero.pause(); else hero.play().catch(() => {}); });
const soundIcon = () => {
  heroSound.replaceChildren(icon(hero.muted ? 'soundOff' : 'soundOn'));
  heroSound.setAttribute('aria-label', hero.muted ? 'Turn the sound on' : 'Turn the sound off');
  heroSound.setAttribute('aria-pressed', String(!hero.muted));
};
heroSound.addEventListener('click', () => {
  hero.muted = !hero.muted;
  if (!hero.muted && hero.paused) { heroHeld = false; hero.play().catch(() => {}); }
  soundIcon();
});
hero.addEventListener('volumechange', soundIcon);
// captions of the voice-over: the times and words of the person and the robot, from the story's
// plan (Real_World_Paper/.../story/plan_compare.json, "voice" and "narration"); off by default
const HERO_CUES = [
  [9.75, 12.42, 'Person: I have a two-hour video call coming up.'],
  [12.42, 16.94, 'Which room has better WiFi, the Experiments Room or Workstation 2?'],
  [17.53, 20.6, 'Robot: Let me check. I don’t have any readings in those two rooms yet.'],
  [20.85, 24.79, 'Robot: The colours on the floor are my WiFi map. Yellow means a strong signal.'],
  [25.04, 28.29, 'Robot: I’ll drive through both rooms and measure the signal as I go.'],
  [49.79, 55.44, 'Robot: Go with Workstation 2. Its WiFi is more than ten times stronger than the Experiments Room’s.'],
  [55.44, 61.32, 'Both rooms are close to the corridor router, but the Experiments Room has more walls in the way.'],
];
let heroTrack = null;
try {
  heroTrack = hero.addTextTrack('captions', 'English', 'en');
  for (const [a, b, t] of HERO_CUES) heroTrack.addCue(new VTTCue(a, b, t));
  heroTrack.mode = 'hidden';
} catch { heroTrack = null; }
const ccIcon = () => {
  const on = heroTrack?.mode === 'showing';
  heroCC.replaceChildren(icon('cc'));
  heroCC.setAttribute('aria-label', on ? 'Hide captions' : 'Show captions');
  heroCC.setAttribute('aria-pressed', String(on));
};
if (heroTrack) heroCC.addEventListener('click', () => { heroTrack.mode = heroTrack.mode === 'showing' ? 'hidden' : 'showing'; ccIcon(); });
else heroCC.hidden = true;
if (RM) hero.removeAttribute('autoplay');
new IntersectionObserver(([e]) => {
  if (!e.isIntersecting) hero.pause();
  else if (!heroHeld) hero.play().catch(() => { heroHeld = true; heroIcon(); });
}).observe(hero);
heroIcon(); soundIcon(); ccIcon();

// ----------------------------------------------------------------- figures ----
// "Full size" opens the figure over the page (src/ui/lightbox.js) instead of leaving it
initLightbox();
// Each step lights the figure's own boxes ([x0, y0, x1, y1] in image pixels, measured on the figure's
// dashed borders and checked on an overlay). zoom is where a phone moves in.
lazy('#fig1', (el) => animatedFigure(el, {
  src: assetURL('img/paper-fig1.webp'), w: 1687, h: 1169, alt: 'Paper Figure 1, an overview of FLaME',
  full: 'FLaME repeats this loop until it can answer.',
  steps: [
    { regions: [[386, 37, 1546, 105], [36, 40, 300, 80], [19, 23, 1644, 31], [19, 31, 27, 418], [1636, 31, 1644, 418], [27, 411, 452, 418], [490, 411, 1636, 418]],
      label: 'A person asks a question about the field.' },
    { regions: [[28, 188, 700, 411], [700, 240, 774, 411]], zoom: [28, 188, 774, 411],
      label: 'The robot’s 3-D perception builds a scene graph.' },
    { regions: [[84, 112, 1450, 188], [700, 188, 1180, 240], [774, 240, 1216, 411]], zoom: [690, 112, 1230, 411],
      label: 'The robot’s measurements are fitted with a Gaussian process, which estimates the field.' },
    { regions: [[1180, 188, 1636, 240], [1216, 240, 1636, 411]], zoom: [1180, 112, 1644, 411],
      label: 'The uncertainty of the estimate shows where the robot has not measured enough.' },
    { regions: [[19, 456, 867, 833], [452, 411, 490, 456]],
      label: 'The hierarchical spatial memory fuses the field, the scene and the language into tokens with cross-modal attention.' },
    { regions: [[928, 456, 1644, 833], [867, 624, 928, 666]],
      label: 'The counterfactual model predicts how the memory changes under an intervention, such as moving a WiFi source.' },
    { regions: [[19, 866, 867, 1020], [424, 833, 464, 866]],
      label: 'The LLM reads the memory through an adapter. It either makes a sensing decision or gives the final answer.' },
    { regions: [[928, 866, 1644, 1020], [867, 922, 928, 964], [1644, 200, 1687, 960]],
      label: 'A low-level planner drives the robot, and the new measurements update the beliefs.' },
    { regions: [[14, 1024, 1656, 1156]], label: 'FLaME answers the question.' },
  ],
}), '300px');
lazy('#fig2', (el) => animatedFigure(el, {
  src: assetURL('img/paper-fig2.webp'), w: 1694, h: 1022, alt: 'Paper Figure 2, an overview of FLaME-Sim', stepMs: 3000,
  full: 'Together these give diverse scenes with ground-truth spatial fields and Q&A pairs.',
  steps: [
    { regions: [[18, 80, 1672, 432], [428, 14, 1214, 72]], zoom: [18, 14, 1672, 432],
      label: 'A random seed and fixed rules generate a scene. A physics engine then turns its scene graph into a ground-truth spatial field.' },
    { regions: [[16, 514, 830, 1002], [106, 450, 654, 512]], zoom: [16, 450, 830, 1002],
      label: 'Deterministic algorithms fill the Q&A templates from the scene graph and the spatial field.' },
    { regions: [[855, 516, 1670, 1002], [911, 455, 1554, 514]], zoom: [855, 455, 1670, 1002],
      label: 'The robot explores the scene with a random exploration budget, collects measurements and fits Gaussian processes to them.' },
  ],
}), '300px');

// ----------------------------------------------------------------- real world ----
// panel sizes are the cropped videos' (tools/crop_deck.py); rows hold tile ids, an array is a stack.
// Below 720 px the player lays the panels out itself (src/ui/collage.js narrowRows), in `narrow` order if given
const R = (id, label, w = 960, h = 540) => ({ id: `rw/${id}`, label, w, h });
const EXPERIMENTS = [
  { id: 'dp', short: 'Data collection', title: 'Building the data plane',
    sub: 'The robot maps the laboratory and builds the scene graph. A greedy information-gathering algorithm collects the 150 measurements of the well-sampled scenario, and each WiFi source gets its own Gaussian process.',
    maxH: 440,
    panels: [
      R('dp-robot', 'Robot camera'),
      R('dp-map', 'Point cloud and scene graph', 1100, 566),
      R('dp-semantic', 'Semantic point cloud', 1100, 584),
      R('dp-ap1-mean', 'Source 1, GP mean', 922, 900), R('dp-ap1-sigma', 'Source 1, GP uncertainty', 922, 900),
      R('dp-ap2-mean', 'Source 2, GP mean', 922, 900), R('dp-ap2-sigma', 'Source 2, GP uncertainty', 922, 900),
      R('dp-ap3-mean', 'Source 3, GP mean', 922, 900), R('dp-ap3-sigma', 'Source 3, GP uncertainty', 922, 900),
    ],
    rows: [['rw/dp-robot', ['rw/dp-map', 'rw/dp-semantic']],
      ['rw/dp-ap1-mean', 'rw/dp-ap1-sigma', 'rw/dp-ap2-mean', 'rw/dp-ap2-sigma', 'rw/dp-ap3-mean', 'rw/dp-ap3-sigma']],
    // on a phone the three means share a row and the three uncertainty maps the next
    narrow: ['rw/dp-robot', 'rw/dp-map', 'rw/dp-semantic', 'rw/dp-ap1-mean', 'rw/dp-ap2-mean', 'rw/dp-ap3-mean', 'rw/dp-ap1-sigma', 'rw/dp-ap2-sigma', 'rw/dp-ap3-sigma'] },
  { id: 's1e1', short: 'Find the source', title: '“I need to set up my workstation closer to the WiFi source. Where is the source located?”',
    sub: 'Empty scenario. The robot starts with no WiFi measurements and has to find the source.',
    answer: 'Set up your workstation in Room 1 (Corridor & Meeting) near the meeting table, as the WiFi source is located at (3.9, 8.5).',
    did: 'The robot collected 40 measurements in Room 4 and Room 1 and travelled 22.7 m in 51 s.',
    panels: [
      R('s1e1-robot', 'Robot camera'),
      R('s1e1-agent', 'Question and actions', 1100, 772),
      R('s1e1-map', 'Point cloud and scene graph', 1100, 428),
      R('s1e1-mean', 'GP mean', 634, 900), R('s1e1-sigma', 'GP uncertainty', 634, 900),
      R('s1e1-decoded', 'Decoded field', 634, 900),
    ],
    rows: [['rw/s1e1-robot', 'rw/s1e1-agent'], ['rw/s1e1-map', 'rw/s1e1-mean', 'rw/s1e1-sigma', 'rw/s1e1-decoded']] },
  { id: 's1e2', short: 'Compare two rooms', title: '“Which room has higher signal strength, the room with the meeting table or the room with the 4 desks?”',
    sub: 'Empty scenario. The robot starts with no WiFi measurements and compares the two rooms.',
    answer: 'Room 1 (Corridor & Meeting), the room with the meeting table, has the stronger signal at −45.3 dBm on average, about 10.8 dB stronger than Room 2 (Workstation 1) at −56.0 dBm.',
    did: 'The robot collected 70 measurements in Room 2 and Room 1 and travelled 43.6 m in 97 s.',
    panels: [
      R('s1e2-agent', 'Question and actions', 1100, 772),
      R('s1e2-map', 'Point cloud and scene graph', 1100, 468),
      R('s1e2-semantic', 'Semantic point cloud', 1100, 500),
      R('s1e2-mean', 'GP mean', 660, 900), R('s1e2-sigma', 'GP uncertainty', 660, 900),
      R('s1e2-decoded', 'Decoded field', 660, 900), R('s1e2-decoded-sigma', 'Decoded uncertainty', 660, 900),
    ],
    rows: [['rw/s1e2-agent', 'rw/s1e2-map'], ['rw/s1e2-semantic', 'rw/s1e2-mean', 'rw/s1e2-sigma', 'rw/s1e2-decoded', 'rw/s1e2-decoded-sigma']] },
  { id: 's2e1', short: 'Room for a video call', title: '“I want to attend a video call, which needs at least −55 dBm. Which room is better among Room 3, Room 4, Room 5 and Room 6?”',
    sub: 'Undersampled scenario, with 50 pre-collected measurements that cover some rooms only partly. After the question the robot collects measurements in Room 3, and each move lowers its uncertainty.',
    answer: 'Of the four, Room 6 (Kitchen) is best at −50.7 dBm at its best working spot, followed by Room 3, Room 5 and Room 4. But none of the four holds −55 dBm room-wide, so take the call in Room 1 (Corridor & Meeting), where 88% of the floor clears the bar.',
    did: 'The robot collected 24 measurements in Room 3 and travelled 10.7 m in 24 s.',
    panels: [
      R('s2e1-robot', 'Robot camera, data collection (8×)'),
      R('s2e1-robot2', 'Robot camera, sampling Room 3', 1280, 720),
      R('s2e1-agent', 'Question and actions', 1100, 772),
      R('s2e1-mean', 'GP mean', 740, 900), R('s2e1-sigma', 'GP uncertainty', 740, 900),
    ],
    rows: [['rw/s2e1-robot', 'rw/s2e1-robot2'], ['rw/s2e1-agent', 'rw/s2e1-mean', 'rw/s2e1-sigma']] },
  { id: 's2e2', short: 'Move the source', title: '“If we move the source to the corridor between Room 3 and Room 6 in Room 1, what does the field become at Room 5?”',
    sub: 'Undersampled scenario, a counterfactual question. The robot first collects measurements in Room 1, and the counterfactual memory, rebuilt from the updated memory, then predicts the field after the intervention. This is a separate run from the one in the paper’s Figure 4.',
    answer: 'Room 5 improves from −61 dBm to −50 dBm, an 11 dB gain, because the new source location provides a much shorter and less obstructed signal path.',
    did: 'Before answering, the robot travelled 17.5 m in 39 s to collect measurements in Room 1.',
    maxH: 470,
    panels: [
      R('s2e2-robot', 'Robot camera', 1280, 720),
      R('s2e2-agent', 'Question and actions', 1100, 750),
      R('s2e2-mean', 'Spatial memory (GP mean)', 734, 900),
      R('s2e2-cf', 'Counterfactual memory', 734, 900),
    ],
    rows: [[['rw/s2e2-robot', 'rw/s2e2-agent'], 'rw/s2e2-mean', 'rw/s2e2-cf']] },
  { id: 'mem', short: 'Memory tokens', title: 'The six token supports of the spatial memory',
    sub: 'Global, room, patch, boundary, object and epistemic tokens over the laboratory in the undersampled scenario, as the measurements grow from 50 to 100.',
    maxH: 520,
    panels: [R('memory-tokens', 'Token supports', 1100, 854)] },
];

// ------------------------------------------------------------- FLaME-Sim ----
const SIM_VIDEOS = [
  { id: 'simqwen', short: 'Qwen finds the source', title: 'Source identification by a language model',
    sub: 'The base Qwen2.5-7B makes the sensing decisions in a FLaME-Sim scene. The low-level planner carries out each move with A* search and greedy information gathering. The answer shown at the end is written from the source estimate.',
    panels: [
      R('sim-agent', 'Question and actions', 1100, 788),
      R('sim-mean', 'GP mean on the 3-D map', 1030, 890),
      R('sim-sigma', 'GP uncertainty on the 3-D map', 1030, 890),
    ],
    rows: [['rw/sim-agent', 'rw/sim-mean', 'rw/sim-sigma']] },
  { id: 'simperc', short: 'Robot perception', title: 'Robot perception in a FLaME-Sim scene',
    sub: 'The scene graph and the semantic point cloud that the robot builds from its RGB-D observations as it drives (a separate run).',
    panels: [R('sim-map', 'Scene graph', 930, 794), R('sim-semantic', 'Semantic point cloud', 972, 834)],
    rows: [['rw/sim-map', 'rw/sim-semantic']] },
];
// ------------------------------------------------- real world and FLaME-Sim ----
// One real-world experiment at a time: the person's question, the panels as one collage sized so that the
// whole experiment fits on the screen, and FLaME's answer (read off the end of the experiment's own agent
// panel). The question experiments come first. The collage loads when it comes near the screen and plays
// only while it is on screen. The question console and the interventions are on the playground page.
const HUMAN = assetURL('img/human.webp'), ROBOT = assetURL('img/robot.webp');
const avatar = (src, alt) => h('img', { class: 'rw-avatar', src, alt, width: 44, height: 44, decoding: 'async' });
const ORDER = ['s1e1', 's1e2', 's2e1', 's2e2', 'dp', 'mem'];
const RW = ORDER.map((id) => EXPERIMENTS.find((x) => x.id === id));
const question = (x) => (x.answer
  ? h('div', { class: 'rw-q' }, avatar(HUMAN, 'A person asks'), h('div', { class: 'rw-bubble' }, h('h3', {}, x.title), h('p', {}, x.sub)))
  : h('div', { class: 'rw-head' }, h('h3', {}, x.title), h('p', {}, x.sub)));
const answer = (x) => (x.answer
  ? h('div', { class: 'rw-a' }, avatar(ROBOT, 'FLaME answers'), h('div', { class: 'rw-bubble' }, h('p', { class: 'rw-answer' }, x.answer), h('p', { class: 'rw-did' }, x.did)))
  : null);
const mastH = () => $('.masthead')?.getBoundingClientRect().height ?? 0;
lazy('#experiments', (el) => experimentPlayer(el, { experiments: RW, top: question, bottom: answer, fit: { reserve: mastH } }), '600px');
// FLaME-Sim: one panel at a time
const XPTABS = [
  ['how', 'How FLaME-Sim works', '#fig2', () => {}],   // Paper Figure 2, mounted by its own lazy() once the tab shows it
  ['simvid', 'FLaME-Sim videos', '#simvideos', (el) => experimentPlayer(el, { experiments: SIM_VIDEOS, fit: { reserve: mastH } })],
  ['qwen', 'Recorded Qwen run', '#replay', async (el) => { const w = await TraceWorld.load(); await eng.ready; new QwenReplay(el, { eng, world: w, theme: 'light' }); }],
];
const xpMounted = new Set();
const openXp = tabs($('#xp-tabs'), XPTABS, {
  idp: 'tab',
  onOpen(key) {
    for (const [k] of XPTABS) $(`#panel-${k}`).hidden = k !== key;
    if (xpMounted.has(key)) return;
    xpMounted.add(key);
    const t = XPTABS.find(([k]) => k === key), el = $(t[2]);
    Promise.resolve(t[3](el)).catch((e) => failed(el, e));
  },
});
for (const [k] of XPTABS) $(`#tab-${k}`).setAttribute('aria-controls', `panel-${k}`);
lazy('#xp-tabs', () => openXp('how'), '300px');

// --------------------------------------------------------------- results ----
let chartsModule = null;
const charts = () => (chartsModule ??= import('../src/ui/charts.js'));
// Table 1: one setting at a time, the overall score of each method and then each category
const T1 = [['sim', 'FLaME-Sim'], ['fixed', 'Fixed evidence'], ['real', 'Real world']];   // the chart titles carry the paper's full group names
const pickT1 = tabs($('#t1-tabs'), T1, {
  idp: 't1tab',
  async onOpen(g) {
    const C = await charts();
    $('#t1-panel').setAttribute('aria-labelledby', `t1tab-${g}`);
    C.methodBars($('#t1-bars'), { group: g });
    C.table1Dumbbell($('#t1'), { group: g });
  },
});
for (const [k] of T1) $(`#t1tab-${k}`).setAttribute('aria-controls', 't1-panel');
lazy('#t1-panel', () => pickT1('sim'));
// more results, one at a time; a chart is drawn the first time its tab opens (it needs its width)
const MORE = [
  ['realans', 'Real-world answers'],
  ['scaling', 'Scalability', 'scalingChart', '#c-scaling'],
  ['cfacc', 'Counterfactual model'],
  ['cf', 'Counterfactual RMSE', 'cfChart', '#c-cf'],
  ['decomp', 'Memory decomposition', 'decompositionChart', '#c-decomp'],
  ['sensing', 'Sensing policies', 'sensingChart', '#c-sensing'],
];
const drawn = new Set();
const pickMore = tabs($('#more-tabs'), MORE, {
  idp: 'moretab',
  onOpen(k) {
    for (const [id] of MORE) $(`#more-${id}`).hidden = id !== k;
    const [, , fn, sel] = MORE.find(([id]) => id === k);
    if (!fn || drawn.has(k)) return;
    drawn.add(k);
    charts().then((C) => C[fn]($(sel))).catch((e) => failed($(sel), e));
  },
});
for (const [k] of MORE) $(`#moretab-${k}`).setAttribute('aria-controls', `more-${k}`);
pickMore('realans');
