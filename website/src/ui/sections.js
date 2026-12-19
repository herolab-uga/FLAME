// Paper-content blocks shared by all three versions (each version styles them).
import { h, icon, copyText, countUp } from './dom.js';
import { SITE } from '../../site.config.js';
import * as P from '../shared/paper.js';
import { TOKEN_COLORS } from './fieldmap.js';
import { assetURL } from '../engine/assets.js';
import { VOCABULARY } from '../engine/interventions.js';

/** Authors and affiliations; renders nothing while site.config.js still holds placeholders. */
export function authorsBlock(cls = 'fl-authors') {
  if (!SITE.authors.length || SITE.authors.some((a) => a.placeholder)) return h('div', { class: cls, hidden: true });
  // one affiliation needs no superscript numbers
  const many = SITE.affiliations.length > 1, lab = SITE.lab;
  // the lab's logo stands beside the names and the affiliation, divided from them by a rule (on phones, above them)
  return h('div', { class: cls },
    lab?.logo ? h('a', { class: 'fl-lab', href: lab.url, target: '_blank', rel: 'noopener' },
      h('img', { src: assetURL(lab.logo), alt: lab.name, width: lab.w, height: lab.h, decoding: 'async' })) : '',
    h('div', { class: 'fl-credits' },
      h('div', { class: 'fl-author-list' }, SITE.authors.map((a, i) => h('span', { class: 'fl-author' }, a.url ? h('a', { href: a.url }, a.name) : a.name, many ? h('sup', {}, a.affil.join(',')) : '', i < SITE.authors.length - 1 ? ', ' : ''))),
      h('div', { class: 'fl-affils' }, SITE.affiliations.map((a, i) => h('span', {}, many ? h('sup', {}, i + 1) : '', a)))));
}

export function linkButtons(cls = 'fl-links') {
  const L = SITE.links;
  // every key present in SITE.links gets a button in a fixed order; one without an address stays in place, marked "soon"
  const items = [['paper', 'Paper', 'paper'], ['paper', 'arXiv', 'arxiv'], ['paper', 'Supplement', 'supplement'], ['code', 'Code', 'code'], ['video', 'Videos', 'video'], ['data', 'Data', 'data']]
    .filter(([, , key]) => key in L);
  return h('div', { class: cls, hidden: !items.length }, items.map(([ic, label, key]) => {
    const href = L[key];
    if (!href || href === '#') return h('span', { class: 'fl-linkbtn-pill is-soon', title: 'Available soon' }, icon(ic), label, h('small', {}, 'soon'));
    const ext = /^https?:/.test(href);
    return h('a', { class: 'fl-linkbtn-pill', href, ...(ext ? { target: '_blank', rel: 'noopener' } : {}) }, icon(ic), label);
  }));
}

/** True once site.config.js has the real author list (BibTeX and author block are shown only then). */
export const citationReady = () => SITE.authors.length > 0 && !SITE.authors.some((a) => a.placeholder);

export function bibtexBlock(cls = 'fl-bibtex') {
  if (!citationReady()) return h('div', { class: cls, hidden: true });
  const pre = h('pre', { class: 'fl-bib', translate: 'no' }, SITE.bibtex);
  const said = h('span', { class: 'fl-sr', role: 'status' });
  const btn = h('button', { type: 'button', class: 'fl-btn', onclick: async () => {
    const ok = await copyText(SITE.bibtex);
    btn.replaceChildren(icon(ok ? 'check' : 'x'), ok ? 'Copied' : 'Select the text to copy');
    said.textContent = ok ? 'BibTeX copied' : 'Could not copy. Select the BibTeX text and copy it.';
    setTimeout(() => { btn.replaceChildren(icon('copy'), 'Copy BibTeX'); said.textContent = ''; }, 2000);
  } }, icon('copy'), 'Copy BibTeX');
  return h('div', { class: cls }, h('div', { class: 'fl-bib-head' }, h('span', { class: 'fl-eyebrow' }, 'BibTeX'), btn, said), pre);
}

export function headlineStats(el, { items = P.HEADLINES } = {}) {
  el.classList.add('fl-stats');
  el.replaceChildren(...items.map((s) => {
    const v = h('span', { class: 'fl-stat-v' }, '0');
    countUp(v, s.value, { decimals: s.value % 1 ? 1 : 0, prefix: s.unit === 'pp' ? '+' : s.unit === '%' && s.label.includes('relative') ? '+' : '', suffix: s.unit === 'tokens' ? '' : s.unit === 'pp' ? '' : '%' });
    return h('div', { class: 'fl-stat' }, h('div', { class: 'fl-stat-num' }, v, s.unit === 'pp' ? h('span', { class: 'fl-stat-u' }, 'pp') : s.unit === 'tokens' ? h('span', { class: 'fl-stat-u' }, 'tokens') : null), h('div', { class: 'fl-stat-l' }, s.label));
  }));
}

/** Animated pipeline diagram (SVG) with hover/click details. */
export function pipelineDiagram(el, { onSelect } = {}) {
  el.classList.add('fl-pipeline');
  const steps = P.PIPELINE;
  const detail = h('div', { class: 'fl-pipe-detail' });
  const nodes = steps.map((s, i) => h('button', { class: `fl-pipe-node pn-${s.id}`, onclick: () => select(i), onmouseenter: () => select(i) },
    h('span', { class: 'fl-pipe-i' }, String(i + 1).padStart(2, '0')), h('span', { class: 'fl-pipe-t' }, s.title), h('span', { class: 'fl-pipe-s' }, s.sub)));
  const select = (i) => {
    nodes.forEach((n, k) => n.classList.toggle('is-on', k === i));
    detail.replaceChildren(h('div', { class: 'fl-pipe-dt' }, steps[i].title), h('p', {}, steps[i].text));
    onSelect?.(steps[i].id, i);
  };
  const track = h('div', { class: 'fl-pipe-track' }, nodes.flatMap((n, i) => (i < nodes.length - 1 ? [n, h('span', { class: 'fl-pipe-arrow', 'aria-hidden': 'true' }, h('i'))] : [n])));
  const loop = h('div', { class: 'fl-pipe-loop', 'aria-hidden': 'true' }, h('span', {}, 'New evidence updates the data plane, and the memory is rebuilt.'));
  el.replaceChildren(track, loop, detail);
  select(0);
}

/**
 * Architecture diagram, redrawn from the paper's Figure 1: data plane -> hierarchical spatial
 * memory <-> counterfactual model -> language model -> robot -> new readings -> data plane.
 * Static SVG themed with the --fl-* tokens (styles in components.css, .fl-arch).
 */
export function architectureDiagram(el) {
  el.classList.add('fl-arch');
  const V = ['#440154', '#3b528b', '#21918c', '#5ec962', '#fde725'];
  const M = ['#fcfdbf', '#fe9f6d', '#de4968', '#8c2981', '#3b0f70'];
  const stops = (c) => c.map((s, i) => `<stop offset="${(i / (c.length - 1)).toFixed(2)}" stop-color="${s}"/>`).join('');
  const box = (x, y, w, hh, cls = 'ad-box') => `<rect class="${cls}" x="${x}" y="${y}" width="${w}" height="${hh}" rx="6"/>`;
  const node = (x, y, w, label) => `${box(x, y, w, 34, 'ad-node')}<text class="ad-label" x="${x + w / 2}" y="${y + 22}" text-anchor="middle">${label}</text>`;
  const arrow = (d, cls = 'ad-arrow') => `<path class="${cls}" d="${d}" marker-end="url(#ad-head)"/>`;
  const tokens = Array.from({ length: 12 }, (_, i) => `<rect class="ad-token" x="${96 + i * 21}" y="318" width="15" height="15" rx="2"/>`).join('');
  const svg = `
<svg viewBox="0 0 1010 550" role="img" aria-labelledby="ad-t ad-d" xmlns="http://www.w3.org/2000/svg">
  <title id="ad-t">FLaME architecture</title>
  <desc id="ad-d">The data plane holds a scene graph and a Gaussian-process estimate and uncertainty of the field. Encoders turn them into a hierarchical spatial memory of tokens with text descriptors. A counterfactual model edits that memory for what-if questions. Through an adapter, the language model reads the memory and either answers or picks a region to measure. A planner drives the robot there, and the new readings update the data plane.</desc>
  <defs>
    <marker id="ad-head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" class="ad-head"/></marker>
    <marker id="ad-head-loop" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" class="ad-head-loop"/></marker>
    <linearGradient id="ad-vir" x1="0" x2="1">${stops(V)}</linearGradient>
    <linearGradient id="ad-mag" x1="0" x2="1">${stops(M)}</linearGradient>
  </defs>

  ${box(20, 20, 940, 152)}
  <text class="ad-title" x="38" y="48">Data plane</text>
  <g class="ad-graph">
    <path d="M140 92L190 76M190 76L240 96M190 76L196 116M140 92L196 116M240 96L196 116"/>
    <circle cx="140" cy="92" r="6"/><circle cx="190" cy="76" r="7"/><circle cx="240" cy="96" r="6"/><circle cx="196" cy="116" r="6"/>
  </g>
  <text class="ad-label" x="190" y="146" text-anchor="middle">Scene graph</text>
  <text class="ad-sub" x="190" y="163" text-anchor="middle">rooms, objects, walls, doors</text>
  <rect x="420" y="72" width="160" height="46" rx="4" fill="url(#ad-vir)"/>
  <path class="ad-reads" d="M436 108L462 92L490 100L520 84L556 90"/>
  <g class="ad-dots"><circle cx="436" cy="108" r="3"/><circle cx="462" cy="92" r="3"/><circle cx="490" cy="100" r="3"/><circle cx="520" cy="84" r="3"/><circle cx="556" cy="90" r="3"/></g>
  <text class="ad-label" x="500" y="146" text-anchor="middle">Field estimate (GP mean)</text>
  <text class="ad-sub" x="500" y="163" text-anchor="middle">from sparse signal readings</text>
  <rect x="730" y="72" width="160" height="46" rx="4" fill="url(#ad-mag)"/>
  <text class="ad-label" x="810" y="146" text-anchor="middle">Uncertainty (GP variance)</text>
  <text class="ad-sub" x="810" y="163" text-anchor="middle">where the belief is weak</text>

  ${arrow('M280 172V206')}

  ${box(20, 212, 528, 168)}
  <text class="ad-title" x="38" y="240">Hierarchical spatial memory</text>
  ${node(38, 254, 152, 'Scene encoder')}${node(200, 254, 152, 'Field encoder')}${node(362, 254, 168, 'Language encoder')}
  <path class="ad-merge" d="M114 288V298H446V288M276 288V298"/>
  <text class="ad-sub" x="276" y="312" text-anchor="middle">cross-modal attention</text>
  <text class="ad-sub" x="38" y="330">tokens</text>
  ${tokens}
  <text class="ad-sub" x="355" y="330">each with a text descriptor</text>
  <text class="ad-sub" x="38" y="362">One token per support: map, room, patch, wall or door band, object, uncertain region</text>

  ${box(588, 212, 372, 168)}
  <text class="ad-title" x="606" y="240">Counterfactual model</text>
  <text class="ad-quote" x="606" y="264">“What if the router moves to the bedroom?”</text>
  ${node(606, 278, 182, 'Intervention encoder')}
  <text class="ad-sub" x="802" y="292">20 types, such as</text>
  <text class="ad-sub" x="802" y="308">move source or add barrier</text>
  ${arrow('M697 312V326')}
  ${node(606, 330, 182, 'Transition network')}
  ${arrow('M788 347H806')}
  <text class="ad-label" x="812" y="352">Edited memory</text>
  <path class="ad-arrow" d="M554 296H582" marker-start="url(#ad-head)" marker-end="url(#ad-head)"/>

  ${arrow('M280 380V416')}
  <path class="ad-arrow" d="M700 380V398H462V416" marker-end="url(#ad-head)"/>

  ${box(20, 422, 528, 108)}
  <text class="ad-title" x="38" y="450">Language model</text>
  ${node(38, 470, 120, 'Adapter')}
  ${arrow('M158 487H190')}
  ${node(196, 470, 150, 'LLM')}
  ${arrow('M346 487H372')}
  <text class="ad-label" x="380" y="482">Answer, or</text>
  <text class="ad-label" x="380" y="500">measure a region</text>

  ${box(588, 422, 372, 108)}
  <text class="ad-title" x="606" y="450">Robot</text>
  ${node(606, 470, 140, 'A* planner')}
  <text class="ad-sub" x="760" y="482">drives to the region</text>
  <text class="ad-sub" x="760" y="500">and takes new readings</text>
  ${arrow('M548 487H584')}

  <path class="ad-loop" d="M960 476H986V96H966" marker-end="url(#ad-head-loop)"/>
  <text class="ad-loop-label" transform="translate(1003 286) rotate(-90)" text-anchor="middle">new readings update the belief</text>
</svg>`;
  // Portrait layout for narrow screens: the same parts stacked, the factual memory reaching the
  // language model along the left edge and the sensing loop along the right edge.
  const dots = [[60, 150], [84, 136], [108, 144], [132, 130]].map(([x, y]) => `<circle cx="${x}" cy="${y}" r="3"/>`).join('');
  const tall = `
<svg class="ad-tall" viewBox="0 0 424 932" role="img" aria-label="FLaME architecture" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <marker id="ad-head-t" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" class="ad-head"/></marker>
    <marker id="ad-head-loop-t" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" class="ad-head-loop"/></marker>
    <linearGradient id="ad-vir-t" x1="0" x2="1">${stops(V)}</linearGradient>
    <linearGradient id="ad-mag-t" x1="0" x2="1">${stops(M)}</linearGradient>
  </defs>
  ${box(26, 10, 372, 236)}
  <text class="ad-title" x="40" y="36">Data plane</text>
  <g class="ad-graph" transform="translate(-90 -18)">
    <path d="M140 92L190 76M190 76L240 96M190 76L196 116M140 92L196 116M240 96L196 116"/>
    <circle cx="140" cy="92" r="6"/><circle cx="190" cy="76" r="7"/><circle cx="240" cy="96" r="6"/><circle cx="196" cy="116" r="6"/>
  </g>
  <text class="ad-label" x="172" y="76">Scene graph</text>
  <text class="ad-sub" x="172" y="94">rooms, objects, walls, doors</text>
  <rect x="44" y="120" width="112" height="40" rx="4" fill="url(#ad-vir-t)"/>
  <g class="ad-dots">${dots}</g>
  <text class="ad-label" x="172" y="138">Field estimate (GP mean)</text>
  <text class="ad-sub" x="172" y="156">from sparse signal readings</text>
  <rect x="44" y="182" width="112" height="40" rx="4" fill="url(#ad-mag-t)"/>
  <text class="ad-label" x="172" y="200">Uncertainty (GP variance)</text>
  <text class="ad-sub" x="172" y="218">where the belief is weak</text>
  <path class="ad-arrow" d="M212 246V278" marker-end="url(#ad-head-t)"/>

  ${box(26, 282, 372, 200)}
  <text class="ad-title" x="40" y="308">Hierarchical spatial memory</text>
  ${box(40, 322, 110, 34, 'ad-node')}<text class="ad-label ad-s" x="95" y="344" text-anchor="middle">Scene encoder</text>
  ${box(156, 322, 110, 34, 'ad-node')}<text class="ad-label ad-s" x="211" y="344" text-anchor="middle">Field encoder</text>
  ${box(272, 322, 112, 34, 'ad-node')}<text class="ad-label ad-s" x="328" y="344" text-anchor="middle">Language encoder</text>
  <path class="ad-merge" d="M95 356V366H328V356M211 356V366"/>
  <text class="ad-sub" x="211" y="382" text-anchor="middle">cross-modal attention</text>
  <text class="ad-sub" x="40" y="406">tokens</text>
  ${Array.from({ length: 12 }, (_, i) => `<rect class="ad-token" x="${92 + i * 21}" y="394" width="15" height="15" rx="2"/>`).join('')}
  <text class="ad-sub" x="40" y="432">each with a text descriptor. One token per</text>
  <text class="ad-sub" x="40" y="450">support: map, room, patch, wall or door band,</text>
  <text class="ad-sub" x="40" y="468">object, uncertain region</text>
  <path class="ad-arrow" d="M300 486V508" marker-start="url(#ad-head-t)" marker-end="url(#ad-head-t)"/>

  ${box(26, 512, 372, 160)}
  <text class="ad-title" x="40" y="538">Counterfactual model</text>
  <text class="ad-quote" x="40" y="560">“What if the router moves to the bedroom?”</text>
  ${box(40, 574, 160, 34, 'ad-node')}<text class="ad-label ad-s" x="120" y="596" text-anchor="middle">Intervention encoder</text>
  <text class="ad-sub" x="212" y="588">20 types, such as</text>
  <text class="ad-sub" x="212" y="604">move source or add barrier</text>
  <path class="ad-arrow" d="M120 608V622" marker-end="url(#ad-head-t)"/>
  ${box(40, 626, 160, 34, 'ad-node')}<text class="ad-label ad-s" x="120" y="648" text-anchor="middle">Transition network</text>
  <path class="ad-arrow" d="M200 643H216" marker-end="url(#ad-head-t)"/>
  <text class="ad-label" x="222" y="648">Edited memory</text>

  <path class="ad-arrow" d="M212 672V698" marker-end="url(#ad-head-t)"/>
  <path class="ad-arrow" d="M60 482V494H12V752H22" marker-end="url(#ad-head-t)"/>

  ${box(26, 702, 372, 100)}
  <text class="ad-title" x="40" y="728">Language model</text>
  ${box(40, 742, 90, 34, 'ad-node')}<text class="ad-label ad-s" x="85" y="764" text-anchor="middle">Adapter</text>
  <path class="ad-arrow" d="M130 759H150" marker-end="url(#ad-head-t)"/>
  ${box(154, 742, 80, 34, 'ad-node')}<text class="ad-label ad-s" x="194" y="764" text-anchor="middle">LLM</text>
  <path class="ad-arrow" d="M234 759H254" marker-end="url(#ad-head-t)"/>
  <text class="ad-label" x="260" y="754">Answer, or</text>
  <text class="ad-label" x="260" y="772">measure a region</text>

  <path class="ad-arrow" d="M212 802V828" marker-end="url(#ad-head-t)"/>
  ${box(26, 832, 372, 92)}
  <text class="ad-title" x="40" y="858">Robot</text>
  ${box(40, 872, 120, 34, 'ad-node')}<text class="ad-label ad-s" x="100" y="894" text-anchor="middle">A* planner</text>
  <text class="ad-sub" x="176" y="886">drives to the region</text>
  <text class="ad-sub" x="176" y="904">and takes new readings</text>

  <path class="ad-loop" d="M398 878H410V128H402" marker-end="url(#ad-head-loop-t)"/>
  <text class="ad-loop-label" transform="translate(420 500) rotate(-90)" text-anchor="middle">new readings update the belief</text>
</svg>`;
  el.innerHTML = `<div class="ad-wide-wrap">${svg.replace('<svg viewBox', '<svg class="ad-wide" viewBox')}</div>${tall}`;
}

export function tokenTypes(el) {
  el.classList.add('fl-tokentypes');
  el.replaceChildren(...P.TOKEN_TYPES.map((t) => h('div', { class: 'fl-tt' }, h('i', { style: { background: TOKEN_COLORS[t.kind] } }), h('b', {}, t.label), h('span', {}, t.text))));
}

export function descriptorExample() {
  return h('pre', { class: 'fl-descriptor' }, '[token=37 type=room parent=0 label=Room_3\n center=(6.42,4.18) extent=(3.10,2.85)\n mean=-58.73 std=4.20 min=-69.11 max=-49.82\n uncertainty_mean=1.84 uncertainty_max=3.92]');
}

/** The paper's Fig. 4 answers as cards with a category filter. */
export function fig4Cards(el, { cls = 'fl-fig4' } = {}) {
  el.classList.add(cls);
  const cards = P.FIG4.map((f) => h('article', { class: 'fl-qa' },
    h('div', { class: 'fl-qa-cat' }, f.cat),
    h('div', { class: 'fl-qa-q' }, f.q),
    h('div', { class: 'fl-qa-a base' }, h('span', { class: 'fl-qa-who' }, 'Baseline'), h('p', {}, f.base), f.baseActions ? h('div', { class: 'fl-qa-acts' }, f.baseActions.map((a) => h('code', {}, a))) : null, f.baseFinal ? h('p', { class: 'fl-qa-final' }, f.baseFinal) : null),
    h('div', { class: 'fl-qa-a flame' }, h('span', { class: 'fl-qa-who' }, 'FLaME'), h('p', {}, f.flame), f.flameActions ? h('div', { class: 'fl-qa-acts' }, f.flameActions.map((a) => h('code', {}, a))) : null, f.flameFinal ? h('p', { class: 'fl-qa-final' }, f.flameFinal) : null)));
  el.replaceChildren(h('div', { class: 'fl-qa-grid' }, cards), h('p', { class: 'fl-note' }, P.FIG4_NOTE));
}

/** Supplement Table 22 browser: filter by category, compare GT / FLaME / baseline + judge scores. */

export function vocabularyChips(el) {
  el.classList.add('fl-vocab');
  const groups = ['Parametric', 'Geometric', 'Topological', 'Null'];
  el.replaceChildren(...groups.map((g) => h('div', { class: 'fl-vocab-g' }, h('span', { class: 'fl-eyebrow' }, g),
    h('div', { class: 'fl-vocab-list' }, VOCABULARY.filter((v) => v.group === g).map((v) => h('span', { class: `fl-vocab-item${v.live ? ' is-live' : ''}`, title: `${v.params}: ${v.op}` }, v.cls)))),
  ), h('p', { class: 'fl-note' }, 'Highlighted classes are live in this page’s sandbox; all twenty are in FLaME-Sim.'));
}

export function factsGrid(el, facts) {
  el.classList.add('fl-facts');
  el.replaceChildren(...facts.map((f) => h('div', { class: 'fl-fact' }, h('b', {}, f.k), h('span', {}, f.v))));
}

export function provenanceNote() {
  return h('p', { class: 'fl-provnote' },
    h('b', {}, 'Data. '),
    'The lab scan comes from the robot’s RGB-D capture (TurtleBot2e, RTAB-Map, SAM 3, ConceptGraphs). In the paper, the robot also collected the WiFi readings in the lab. The interactive demos compute the field in your browser with a multi-wall propagation model, so it can respond to your edits. The 3-D ray-traced fields come from Sionna RT on the Isaac Sim twin. Scores, tables and example answers are as reported in the paper.');
}
