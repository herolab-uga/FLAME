// Results charts (D3). Numbers come only from src/shared/paper.js (copied from the PDF).
// Conventions (dataviz skill): FLaME is the one emphasised series (--fl-c-flame), every
// baseline is the recessive gray (--fl-c-base); a second hue (--fl-c-alt) appears only
// for an oracle/reference. Thin marks, 4 px rounded data-ends, hairline solid grid, a
// hover tooltip on every mark, a legend whenever ≥ 2 series, and a table view.
// Import the modular d3 packages directly so the selection that d3-transition patches is
// the same selection the charts use (the prebundled d3.mjs + sideEffects:false loses it).
import { select } from 'd3-selection';
import 'd3-transition';
import { scaleLinear, scaleBand, scalePoint, scaleLog } from 'd3-scale';
import { line, area, curveMonotoneX } from 'd3-shape';
import { axisBottom, axisLeft } from 'd3-axis';
import { format } from 'd3-format';

const d3 = { select, scaleLinear, scaleBand, scalePoint, scaleLog, line, area, curveMonotoneX, axisBottom, axisLeft, format };
import { h, prefersReducedMotion } from './dom.js';
const RM = prefersReducedMotion();
let NOANIM = RM;   // true while a chart redraws after a resize (only the first draw animates)
import * as P from '../shared/paper.js';

const css = (el, v, f) => getComputedStyle(el).getPropertyValue(v).trim() || f;
function palette(el) {
  return {
    flame: css(el, '--fl-c-flame', '#27689f'), tint: css(el, '--fl-c-flame-tint', '#86abd0'), alt: css(el, '--fl-c-alt', '#d9711c'),
    base: css(el, '--fl-c-base', '#a4a9b1'), base2: css(el, '--fl-c-base-2', '#7d838c'),
    grid: css(el, '--fl-c-grid', 'rgba(148,163,184,0.18)'), axis: css(el, '--fl-c-axis', 'rgba(148,163,184,0.45)'),
    ink: css(el, '--fl-c-ink', '#e2e8f0'), ink2: css(el, '--fl-c-ink2', '#94a3b8'), surface: css(el, '--fl-c-surface', '#0b0f17'),
  };
}

/** Wrap a chart: title, legend, svg host, tooltip, optional table view; re-renders on resize. */
function frame(el, { title, sub, legend = [], table = null, draw, minH = 220, aspect = 0.5, maxH = 430, height = null }) {
  el.classList.add('fl-chart');
  const host = h('div', { class: 'fl-chart-host' });
  const tip = h('div', { class: 'fl-tip', 'aria-hidden': 'true' });   // the table view is the accessible form
  const leg = legend.length ? h('div', { class: 'fl-chart-legend' }, legend.map((l) => h('span', { class: 'fl-leg-item' }, h('i', { class: `fl-leg-key ${l.kind || 'dot'}`, style: { background: l.color } }), l.label))) : null;
  const tableWrap = h('div', { class: 'fl-chart-table', hidden: true });
  const tid = `fl-tbl-${Math.random().toString(36).slice(2, 8)}`;
  tableWrap.id = tid;
  const toggle = table ? h('button', { type: 'button', class: 'fl-linkbtn', 'aria-expanded': 'false', 'aria-controls': tid, onclick: () => { tableWrap.hidden = !tableWrap.hidden; host.hidden = !tableWrap.hidden; toggle.textContent = tableWrap.hidden ? 'Show as table' : 'Show as chart'; toggle.setAttribute('aria-expanded', String(!tableWrap.hidden)); } }, 'Show as table') : null;
  el.replaceChildren(...[
    h('div', { class: 'fl-chart-head' }, h('div', {}, title ? h('h3', { class: 'fl-chart-title' }, title) : null, sub ? h('div', { class: 'fl-chart-sub' }, sub) : null), toggle),
    leg, host, tableWrap, tip].filter(Boolean));
  if (table) tableWrap.append(table());
  let lastW = 0, drawn = false;
  const render = () => {
    const w = Math.max(260, host.clientWidth || el.clientWidth || 600);
    if (Math.abs(w - lastW) < 2) return; lastW = w;
    const H = height ? height(w) : Math.min(maxH, Math.max(minH, Math.round(w * aspect)));
    host.replaceChildren();
    const svg = d3.select(host).append('svg').attr('width', w).attr('height', H).attr('viewBox', `0 0 ${w} ${H}`).attr('role', 'img').attr('aria-label', title || 'chart');
    NOANIM = RM || drawn;
    draw({ svg, w, H, c: palette(el), tip: tooltip(tip, el) });
    NOANIM = RM; drawn = true;
  };
  el._flRO?.disconnect();             // re-rendering into the same element replaces its observer
  el._flRO = new ResizeObserver(render); el._flRO.observe(host);
  requestAnimationFrame(render);
  return { rerender: () => { lastW = 0; render(); } };
}

function tooltip(node, root) {
  return {
    show(evt, html) {
      node.innerHTML = html; node.classList.add('is-on');
      const r = root.getBoundingClientRect();
      const x = evt.clientX - r.left, y = evt.clientY - r.top;
      const tw = node.offsetWidth, th = node.offsetHeight;
      node.style.left = `${Math.min(r.width - tw - 6, Math.max(6, x + 14))}px`;
      node.style.top = `${Math.max(6, y - th - 10)}px`;
    },
    hide() { node.classList.remove('is-on'); },
  };
}

function simpleTable(head, rows) {
  return h('table', { class: 'fl-table' }, h('thead', {}, h('tr', {}, head.map((x) => h('th', {}, x)))), h('tbody', {}, rows.map((r) => h('tr', {}, r.map((x) => h('td', {}, x))))));
}

const pm = (v) => (v ? `${v[0].toFixed(1)} ± ${v[1].toFixed(1)}` : '–');

// ------------------------------------------------------------------ Table 1 ----
/** Dumbbell: the strongest baseline → FLaME per category, for one evaluation group. Every other
 *  baseline is a faint tick on the same row, and FLaME's lead is written next to its dot. */
export function table1Dumbbell(el, { group = 'sim', flameMethod = 'FLaME + Llama 70B' } = {}) {
  const rows = P.TABLE1.filter((r) => r.group === group);
  const flame = rows.find((r) => r.method === flameMethod) ?? rows.find((r) => r.family === 'flame');
  const bases = rows.filter((r) => r.family !== 'flame');
  const cols = P.TABLE1_COLUMNS.filter((c) => flame.values[c]);
  const data = cols.map((c) => {
    const ranked = bases.filter((b) => b.values[c]).sort((a, b) => b.values[c][0] - a.values[c][0]);
    const best = ranked[0];
    return { col: c, flame: flame.values[c][0], base: best.values[c][0], baseName: best.method, others: ranked.slice(1).map((b) => b.values[c][0]),
      all: rows.filter((r) => r.values[c]).map((r) => [r.method, r.values[c][0]]) };
  });
  const lo = Math.max(0, Math.floor((Math.min(...data.flatMap((d) => [d.flame, d.base, ...d.others])) - 4) / 10) * 10);
  const many = bases.length > 1;
  const legend = [{ label: flame.method, color: 'var(--fl-c-flame)', kind: 'circle' }, { label: many ? 'Strongest baseline in the category' : bases[0].method, color: 'var(--fl-c-base-2)', kind: 'circle' }];
  if (many) legend.push({ label: 'Other baselines', color: 'var(--fl-c-base)', kind: 'tick' });
  return frame(el, {
    title: `${P.TABLE1_GROUPS[group]}`,
    sub: `Paper, Table 1, score 0–100 per category. The number is FLaME’s lead over the ${many ? 'strongest baseline in that category' : 'baseline'}. Point at a row, or show the table, to see every method.`,
    legend,
    height: (w) => 30 + data.length * (w < 520 ? 30 : 32),
    table: () => simpleTable(['Method', ...cols], rows.map((r) => [r.method, ...cols.map((c) => pm(r.values[c]))])),
    draw: ({ svg, w, H, c, tip }) => {
      const narrow = w < 520;
      const m = { t: 4, r: narrow ? 44 : 56, b: 26, l: narrow ? 92 : 118 };
      const x = d3.scaleLinear().domain([lo, 100]).range([m.l, w - m.r]);
      const y = d3.scaleBand().domain(data.map((d) => d.col)).range([m.t, H - m.b]).paddingInner(0).paddingOuter(0.1);
      const ticks = x.ticks(narrow ? 4 : 6);
      svg.append('g').selectAll('line').data(ticks).join('line').attr('x1', (d) => x(d)).attr('x2', (d) => x(d)).attr('y1', m.t).attr('y2', H - m.b).attr('stroke', c.grid);
      svg.append('g').attr('transform', `translate(0,${H - m.b})`).call(d3.axisBottom(x).tickValues(ticks).tickSize(0)).call((g) => { g.select('.domain').attr('stroke', c.axis); g.selectAll('text').attr('fill', c.ink2).attr('dy', '1.1em'); });
      // the overall score first, set apart from the categories by a hairline
      svg.append('line').attr('x1', 0).attr('x2', w - m.r).attr('y1', y(data[1].col)).attr('y2', y(data[1].col)).attr('stroke', c.axis);
      const row = svg.append('g').selectAll('g').data(data).join('g').attr('transform', (d) => `translate(0,${y(d.col) + y.bandwidth() / 2})`);
      const hl = row.append('rect').attr('x', 0).attr('y', -y.bandwidth() / 2).attr('width', w).attr('height', y.bandwidth()).attr('rx', 4).attr('fill', c.grid).attr('opacity', 0);
      row.append('text').attr('x', m.l - 12).attr('dy', '0.35em').attr('text-anchor', 'end').attr('fill', c.ink).attr('font-size', narrow ? 12 : 12.5).attr('font-weight', (d, i) => (i ? 400 : 600)).text((d) => d.col);
      row.append('g').selectAll('line').data((d) => d.others).join('line').attr('x1', (v) => x(v)).attr('x2', (v) => x(v)).attr('y1', -5).attr('y2', 5).attr('stroke', c.base).attr('stroke-width', 2).attr('stroke-linecap', 'round');
      const dur = NOANIM ? 0 : 900, delay = NOANIM ? 0 : (d, i) => 70 * i;
      row.append('line').attr('x1', (d) => x(d.base)).attr('x2', (d) => x(d.base)).attr('stroke', c.flame).attr('stroke-width', 2.5).attr('stroke-linecap', 'round')
        .transition().duration(dur).delay(delay).attr('x2', (d) => x(d.flame));
      row.append('circle').attr('cx', (d) => x(d.base)).attr('r', 5.5).attr('fill', c.base2).attr('stroke', c.surface).attr('stroke-width', 2);
      row.append('circle').attr('cx', (d) => x(d.base)).attr('r', 6.5).attr('fill', c.flame).attr('stroke', c.surface).attr('stroke-width', 2)
        .transition().duration(dur).delay(delay).attr('cx', (d) => x(d.flame));
      const lead = (d) => d.flame - d.base;
      row.append('text').attr('x', (d) => x(Math.max(d.flame, d.base)) + 11).attr('dy', '0.35em').attr('fill', c.ink).attr('font-size', 12).attr('font-weight', 600).attr('opacity', NOANIM ? 1 : 0)
        .text((d) => `${lead(d) >= 0 ? '+' : '−'}${Math.abs(lead(d)).toFixed(1)}`)
        .transition().duration(NOANIM ? 0 : 300).delay(NOANIM ? 0 : (d, i) => 70 * i + 800).attr('opacity', 1);
      row.append('rect').attr('x', 0).attr('y', -y.bandwidth() / 2).attr('width', w).attr('height', y.bandwidth()).attr('fill', 'transparent')
        .on('mousemove', function (e, d) { hl.attr('opacity', (o) => (o === d ? 0.7 : 0)); tip.show(e, `<b>${d.col}</b><br>${d.all.slice().sort((a, b) => b[1] - a[1]).map(([n, v]) => `<span class="${n === flame.method ? 'hl' : ''}">${n}: ${v.toFixed(1)}</span>`).join('<br>')}`); })
        .on('mouseleave', () => { hl.attr('opacity', 0); tip.hide(); });
    },
  });
}

/** Overall score of every method (horizontal bars, FLaME emphasised). */
export function methodBars(el, { group = 'sim', column = 'Overall' } = {}) {
  const rows = P.TABLE1.filter((r) => r.group === group && r.values[column]).map((r) => ({ name: r.method, v: r.values[column][0], sd: r.values[column][1], flame: r.family === 'flame' })).sort((a, b) => a.v - b.v);
  return frame(el, {
    title: `${column} score, ${P.TABLE1_GROUPS[group].charAt(0).toLowerCase()}${P.TABLE1_GROUPS[group].slice(1)}`, sub: 'Paper, Table 1. Bars show the mean over five trials, whiskers ± one standard deviation.',
    height: () => 30 + rows.length * 30,
    legend: [{ label: 'FLaME', color: 'var(--fl-c-flame)' }, { label: 'Baselines', color: 'var(--fl-c-base)' }],
    table: () => simpleTable(['Method', column], rows.slice().reverse().map((r) => [r.name, `${r.v.toFixed(1)} ± ${r.sd.toFixed(1)}`])),
    draw: ({ svg, w, H, c, tip }) => {
      const m = { t: 6, r: 52, b: 24, l: Math.min(170, w * 0.36) };
      const x = d3.scaleLinear().domain([0, 100]).range([m.l, w - m.r]);
      const y = d3.scaleBand().domain(rows.map((d) => d.name)).range([H - m.b, m.t]).padding(0.38);
      const bh = Math.min(22, y.bandwidth());
      svg.append('g').selectAll('line').data(x.ticks(5)).join('line').attr('x1', (d) => x(d)).attr('x2', (d) => x(d)).attr('y1', m.t).attr('y2', H - m.b).attr('stroke', c.grid);
      svg.append('g').attr('transform', `translate(0,${H - m.b})`).call(d3.axisBottom(x).ticks(5).tickSize(0)).call((g) => { g.select('.domain').attr('stroke', c.axis); g.selectAll('text').attr('fill', c.ink2).attr('dy', '1.1em'); });
      const g = svg.append('g').selectAll('g').data(rows).join('g').attr('transform', (d) => `translate(0,${y(d.name) + (y.bandwidth() - bh) / 2})`);
      g.append('text').attr('x', m.l - 8).attr('y', bh / 2).attr('dy', '0.35em').attr('text-anchor', 'end').attr('fill', (d) => (d.flame ? c.ink : c.ink2)).attr('font-weight', (d) => (d.flame ? 600 : 400)).attr('font-size', 12).text((d) => d.name);
      g.append('path').attr('fill', (d) => (d.flame ? c.flame : c.base)).attr('d', (d) => barPath(x(0), 0, 0, bh)).transition().duration(NOANIM ? 0 : 900).delay(NOANIM ? 0 : (d, i) => i * 60).attrTween('d', (d) => (t) => barPath(x(0), 0, (x(d.v) - x(0)) * t, bh));
      g.append('path').attr('d', (d) => `M${x(d.v - d.sd)},${bh / 2 - 4}v8M${x(d.v - d.sd)},${bh / 2}H${x(d.v + d.sd)}M${x(d.v + d.sd)},${bh / 2 - 4}v8`).attr('stroke', c.ink).attr('stroke-width', 1).attr('fill', 'none').attr('opacity', 0.7);
      g.append('text').attr('x', (d) => x(d.v + d.sd) + 6).attr('y', bh / 2).attr('dy', '0.35em').attr('fill', c.ink).attr('font-size', 11.5).attr('font-weight', (d) => (d.flame ? 600 : 400)).text((d) => d.v.toFixed(1));
      g.append('rect').attr('x', m.l).attr('width', w - m.l - m.r).attr('height', bh).attr('fill', 'transparent').on('mousemove', (e, d) => tip.show(e, `<b>${d.name}</b><br>${column}: ${d.v.toFixed(1)} ± ${d.sd.toFixed(1)}`)).on('mouseleave', () => tip.hide());
    },
  });
}

/** Horizontal bar with a 4 px rounded data end, square at the baseline. */
function barPath(x0, y0, w, hgt) {
  const r = Math.min(4, Math.abs(w) / 2, hgt / 2);
  if (w <= 0.5) return `M${x0},${y0}h0v${hgt}h0z`;
  return `M${x0},${y0}h${w - r}a${r},${r} 0 0 1 ${r},${r}v${hgt - 2 * r}a${r},${r} 0 0 1 ${-r},${r}h${-(w - r)}z`;
}
/** Vertical column with a rounded cap. */
function colPath(x0, base, width, top) {
  const hgt = base - top, r = Math.min(4, width / 2, hgt / 2);
  if (hgt <= 0.5) return `M${x0},${base}h${width}v0h${-width}z`;
  return `M${x0},${base}v${-(hgt - r)}a${r},${r} 0 0 1 ${r},${-r}h${width - 2 * r}a${r},${r} 0 0 1 ${r},${r}v${hgt - r}z`;
}

// ------------------------------------------------------------ decomposition ----
export function decompositionChart(el) {
  const d = P.DECOMPOSITION;
  return frame(el, {
    title: 'Decomposition of the Llama 70B improvement', sub: 'Matched Llama 70B backbone at a fixed 118-token budget, overall score (supplement Fig. 4). Of the 20.4-point gain over the fine-tuned Llama 70B + PT, 11.1 points come from learned scene-field fusion and 9.3 from the hierarchical supports.',
    legend: [{ label: 'Uniform patch tokens', color: 'var(--fl-c-base)' }, { label: 'Learned tokens without the ordered hierarchy', color: 'var(--fl-c-flame-tint)' }, { label: 'Full FLaME memory', color: 'var(--fl-c-flame)' }],
    height: (w) => (w < 520 ? 290 : 320),
    table: () => simpleTable(['Representation', 'Overall'], d.map((x) => [x.label, x.value.toFixed(1)])),
    draw: ({ svg, w, H, c, tip }) => {
      const m = { t: 40, r: 12, b: 52, l: 34 };
      const x = d3.scaleBand().domain(d.map((v) => v.label)).range([m.l, w - m.r]).padding(0.45);
      const y = d3.scaleLinear().domain([0, 100]).range([H - m.b, m.t]);
      const bw = Math.min(64, x.bandwidth());
      svg.append('g').selectAll('line').data(y.ticks(4)).join('line').attr('x1', m.l).attr('x2', w - m.r).attr('y1', (v) => y(v)).attr('y2', (v) => y(v)).attr('stroke', c.grid);
      svg.append('g').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(4).tickSize(0)).call((g) => { g.select('.domain').remove(); g.selectAll('text').attr('fill', c.ink2).attr('dx', '-0.4em'); });
      const g = svg.append('g').selectAll('g').data(d).join('g').attr('transform', (v) => `translate(${x(v.label) + (x.bandwidth() - bw) / 2},0)`);
      g.append('path').attr('fill', (v) => (v.kind === 'flame' ? c.flame : v.kind === 'fusion' ? c.tint : c.base))
        .attr('d', () => colPath(0, y(0), bw, y(0))).transition().duration(NOANIM ? 0 : 900).delay(NOANIM ? 0 : (v, i) => i * 120).attrTween('d', (v) => (t) => colPath(0, y(0), bw, y(0) + (y(v.value) - y(0)) * t));
      g.append('text').attr('x', bw / 2).attr('y', (v) => y(v.value) - 7).attr('text-anchor', 'middle').attr('fill', c.ink).attr('font-size', 12).attr('font-weight', (v) => (v.kind === 'flame' ? 700 : 500)).text((v) => v.value.toFixed(1));
      const SHORT = { 'Patches, 54 tokens': '54 patches', 'Patches, 118 tokens': '118 patches', 'Flat learned': 'Flat', 'Unordered multiscale': 'Unordered', 'Full hierarchical': 'Full' };
      const lab = (v) => (w < 520 ? SHORT[v.label] || v.label : v.label);
      g.append('text').attr('y', H - m.b + 16).attr('text-anchor', 'middle').attr('fill', c.ink2).attr('font-size', 11.5).each(function (v) { const words = lab(v).split(' '); const cut = Math.ceil(words.length / 2); const lines = words.length > 1 ? [words.slice(0, cut).join(' '), words.slice(cut).join(' ')] : words; d3.select(this).selectAll('tspan').data(lines).join('tspan').attr('x', bw / 2).attr('dy', (l, i) => (i ? '1.2em' : 0)).text((l) => l); });
      const ann = (i0, i1, label, yy) => {
        const xa = x(d[i0].label) + x.bandwidth() / 2, xb = x(d[i1].label) + x.bandwidth() / 2;
        svg.append('path').attr('d', `M${xa},${yy + 6}v-6H${xb}v6`).attr('fill', 'none').attr('stroke', c.ink2).attr('stroke-width', 1);
        svg.append('text').attr('x', (xa + xb) / 2).attr('y', yy - 5).attr('text-anchor', 'middle').attr('fill', c.ink).attr('font-size', 11.5).attr('font-weight', 600).text(label);
      };
      ann(0, 2, '+11.1 learned fusion', y(86));
      ann(2, 4, '+9.3 hierarchy', y(98));
      g.append('rect').attr('width', bw).attr('y', m.t).attr('height', H - m.t - m.b).attr('fill', 'transparent').on('mousemove', (e, v) => tip.show(e, `<b>${v.label}</b><br>Overall ${v.value.toFixed(1)}`)).on('mouseleave', () => tip.hide());
    },
  });
}

// ------------------------------------------------------------------ density ----
export function densityChart(el) {
  const d = P.DENSITY;
  return frame(el, {
    title: 'Performance by initial sampling density', sub: 'Overall score by the number of initial samples t (supplement Fig. 6).',
    legend: [{ label: 'FLaME + Llama 70B', color: 'var(--fl-c-flame)', kind: 'line' }, { label: 'FT Llama 70B + PT', color: 'var(--fl-c-base)', kind: 'line' }],
    minH: 240, aspect: 0.5,
    table: () => simpleTable(['Initial samples', 'FLaME', 'FT + PT', 'Gap'], d.map((r) => [r.bin, r.flame.toFixed(1), r.pt.toFixed(1), (r.flame - r.pt).toFixed(1)])),
    draw: ({ svg, w, H, c, tip }) => {
      const m = { t: 14, r: 46, b: 34, l: 34 };
      const x = d3.scalePoint().domain(d.map((r) => r.bin)).range([m.l + 20, w - m.r - 10]);
      const y = d3.scaleLinear().domain([40, 90]).range([H - m.b, m.t]);
      svg.append('g').selectAll('line').data(y.ticks(5)).join('line').attr('x1', m.l).attr('x2', w - m.r).attr('y1', (v) => y(v)).attr('y2', (v) => y(v)).attr('stroke', c.grid);
      svg.append('g').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(0)).call((g) => { g.select('.domain').remove(); g.selectAll('text').attr('fill', c.ink2).attr('dx', '-0.4em'); });
      svg.append('g').attr('transform', `translate(0,${H - m.b})`).call(d3.axisBottom(x).tickSize(0)).call((g) => { g.select('.domain').attr('stroke', c.axis); g.selectAll('text').attr('fill', c.ink2).attr('dy', '1.2em'); });
      const area = d3.area().x((r) => x(r.bin)).y0((r) => y(r.pt)).y1((r) => y(r.flame)).curve(d3.curveMonotoneX);
      svg.append('path').datum(d).attr('d', area).attr('fill', c.flame).attr('opacity', 0.1);
      for (const [k, col] of [['pt', c.base], ['flame', c.flame]]) {
        const line = d3.line().x((r) => x(r.bin)).y((r) => y(r[k])).curve(d3.curveMonotoneX);
        const p = svg.append('path').datum(d).attr('d', line).attr('fill', 'none').attr('stroke', col).attr('stroke-width', 2).attr('stroke-linecap', 'round');
        const L = p.node().getTotalLength(); p.attr('stroke-dasharray', `${L} ${L}`).attr('stroke-dashoffset', L).transition().duration(NOANIM ? 0 : 1200).attr('stroke-dashoffset', 0);
        svg.append('g').selectAll('circle').data(d).join('circle').attr('cx', (r) => x(r.bin)).attr('cy', (r) => y(r[k])).attr('r', 4).attr('fill', col).attr('stroke', c.surface).attr('stroke-width', 2);
      }
      svg.append('g').selectAll('text').data(d).join('text').attr('x', (r) => x(r.bin) + 8).attr('y', (r) => (y(r.flame) + y(r.pt)) / 2).attr('dy', '0.35em').attr('fill', c.ink).attr('font-size', 11.5).attr('font-weight', 600).text((r) => `+${(r.flame - r.pt).toFixed(1)}`);
      svg.append('g').selectAll('rect').data(d).join('rect').attr('x', (r) => x(r.bin) - 30).attr('y', m.t).attr('width', 60).attr('height', H - m.t - m.b).attr('fill', 'transparent')
        .on('mousemove', (e, r) => tip.show(e, `<b>t ∈ ${r.bin}</b><br><span class="hl">FLaME ${r.flame.toFixed(1)}</span><br>FT + PT ${r.pt.toFixed(1)}<br>gap ${(r.flame - r.pt).toFixed(1)}`)).on('mouseleave', () => tip.hide());
    },
  });
}

// ------------------------------------------------------------ sensing policy ----
export function sensingChart(el) {
  const d = P.SENSING_POLICIES;
  const panels = [
    { k: 'e05', label: 'Embodied score (λ = 0.5)', short: 'Embodied score', better: 'higher is better', max: 80, fmt: (v) => v.toFixed(1) },
    { k: 'meas', label: 'Measurements', short: 'Measurements', better: 'fewer is better', max: 80, fmt: (v) => v.toFixed(0) },
    { k: 'dist', label: 'Travel distance (m)', short: 'Distance (m)', better: 'shorter is better', max: 45, fmt: (v) => v.toFixed(1) },
  ];
  const isNarrow = (w) => w < 640;
  return frame(el, {
    title: 'Sensing policies compared', sub: 'All policies share the planner, the local sampler and the budget L = 10. Only the choice of region differs. Embodied score at λ = 0.5 (supplement Table 17).',
    legend: [{ label: 'FLaME learned region selection', color: 'var(--fl-c-flame)' }, { label: 'Oracle relevance set', color: 'var(--fl-c-alt)' }, { label: 'Baselines', color: 'var(--fl-c-base)' }],
    height: (w) => (isNarrow(w) ? 44 + d.length * 46 : Math.min(430, Math.max(264, Math.round(w * 0.42)))),
    table: () => simpleTable(['Policy', 'Overall', 'Embodied λ=0.25', 'λ=0.5', 'λ=1.0', 'Meas.', 'Dist. (m)'], d.map((r) => [r.policy, r.overall, r.e025, r.e05, r.e1, r.meas, r.dist])),
    draw: ({ svg, w, H, c, tip }) => {
      const narrow = isNarrow(w);
      const lw = narrow ? 0 : Math.min(190, w * 0.27);
      const pw = (w - lw - 16) / panels.length;
      const m = { t: 40, b: 10 };
      const y = d3.scaleBand().domain(d.map((r) => r.policy)).range([m.t, H - m.b]).padding(narrow ? 0.1 : 0.34);
      const bh = Math.min(18, narrow ? y.bandwidth() - 20 : y.bandwidth());
      const off = narrow ? y.bandwidth() - bh - 2 : (y.bandwidth() - bh) / 2;
      const nameStyle = (sel) => sel.attr('fill', (r) => (r.flame ? c.ink : c.ink2)).attr('font-weight', (r) => (r.flame ? 600 : 400)).attr('font-size', 11.5).text((r) => r.policy);
      if (narrow) svg.append('g').selectAll('text').data(d).join('text').attr('x', 8).attr('y', (r) => y(r.policy) + 12).call(nameStyle);
      else svg.append('g').selectAll('text').data(d).join('text').attr('x', lw - 8).attr('y', (r) => y(r.policy) + y.bandwidth() / 2).attr('dy', '0.35em').attr('text-anchor', 'end').call(nameStyle);
      panels.forEach((p, pi) => {
        const x0 = lw + pi * pw + 8;
        const x = d3.scaleLinear().domain([0, p.max]).range([x0, x0 + pw - 44]);
        svg.append('text').attr('x', x0).attr('y', 12).attr('fill', c.ink).attr('font-size', 11.5).attr('font-weight', 500).text(narrow ? p.short : p.label);
        svg.append('text').attr('x', x0).attr('y', 27).attr('fill', c.ink2).attr('font-size', 11).text(p.better);
        const g = svg.append('g').selectAll('g').data(d).join('g').attr('transform', (r) => `translate(0,${y(r.policy) + off})`);
        g.append('path').attr('fill', (r) => (r.flame ? c.flame : r.oracle ? c.alt : c.base)).attr('d', () => barPath(x0, 0, 0, bh)).transition().duration(NOANIM ? 0 : 900).delay(NOANIM ? 0 : (r, i) => i * 70).attrTween('d', (r) => (t) => barPath(x0, 0, (x(r[p.k]) - x0) * t, bh));
        g.append('text').attr('x', (r) => x(r[p.k]) + 5).attr('y', bh / 2).attr('dy', '0.35em').attr('fill', c.ink).attr('font-size', 11).attr('font-weight', (r) => (r.flame ? 600 : 400)).text((r) => p.fmt(r[p.k]));
        g.append('rect').attr('x', x0).attr('width', pw - 10).attr('height', bh).attr('fill', 'transparent').on('mousemove', (e, r) => tip.show(e, `<b>${r.policy}</b><br>${p.label}: ${p.fmt(r[p.k])}`)).on('mouseleave', () => tip.hide());
      });
    },
  });
}

// ------------------------------------------------------------------ context ----
export function contextChart(el) {
  const d = P.CONTEXT;
  return frame(el, {
    title: 'Context length and score by descriptor format', sub: 'Measured prompt length vs. overall score (supplement Table 21). Log scale.',
    minH: 240, aspect: 0.46,
    table: () => simpleTable(['Representation', 'Mean context (tokens)', 'Overall'], d.map((r) => [r.rep, r.tokens.toLocaleString(), r.overall.toFixed(1)])),
    draw: ({ svg, w, H, c, tip }) => {
      const m = { t: 16, r: 20, b: 40, l: 36 };
      const x = d3.scaleLog().domain([1500, 16000]).range([m.l, w - m.r]);
      const y = d3.scaleLinear().domain([45, 80]).range([H - m.b, m.t]);
      svg.append('g').selectAll('line').data(y.ticks(4)).join('line').attr('x1', m.l).attr('x2', w - m.r).attr('y1', (v) => y(v)).attr('y2', (v) => y(v)).attr('stroke', c.grid);
      svg.append('g').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(4).tickSize(0)).call((g) => { g.select('.domain').remove(); g.selectAll('text').attr('fill', c.ink2).attr('dx', '-0.4em'); });
      svg.append('g').attr('transform', `translate(0,${H - m.b})`).call(d3.axisBottom(x).tickValues([2000, 4000, 8000, 16000]).tickFormat(d3.format(',')).tickSize(0)).call((g) => { g.select('.domain').attr('stroke', c.axis); g.selectAll('text').attr('fill', c.ink2).attr('dy', '1.2em'); });
      svg.append('text').attr('x', w - m.r).attr('y', H - 6).attr('text-anchor', 'end').attr('fill', c.ink2).attr('font-size', 11).text('prompt tokens');
      const fl = d.filter((r) => r.rep.startsWith('FLaME'));
      svg.append('path').datum(fl).attr('d', d3.line().x((r) => x(r.tokens)).y((r) => y(r.overall))).attr('fill', 'none').attr('stroke', c.flame).attr('stroke-width', 2);
      const g = svg.append('g').selectAll('g').data(d).join('g').attr('transform', (r) => `translate(${x(r.tokens)},${y(r.overall)})`);
      g.append('circle').attr('r', 5).attr('fill', (r) => (r.rep.startsWith('FLaME') ? c.flame : c.base)).attr('stroke', c.surface).attr('stroke-width', 2);
      g.append('text').attr('x', (r) => (r.tokens > 9000 ? -8 : 8)).attr('y', (r) => (r.rep.includes('full') ? -10 : r.rep.includes('compact') ? 16 : -10)).attr('text-anchor', (r) => (r.tokens > 9000 ? 'end' : 'start')).attr('fill', c.ink).attr('font-size', 11).text((r) => r.rep.replace('FLaME, ', '').replace(' descriptor', ''));
      g.append('circle').attr('r', 14).attr('fill', 'transparent').on('mousemove', (e, r) => tip.show(e, `<b>${r.rep}</b><br>${r.tokens.toLocaleString()} tokens, overall ${r.overall.toFixed(1)}`)).on('mouseleave', () => tip.hide());
    },
  });
}

// ------------------------------------------------------------ λ sweep (2 charts) ----
export function lambdaChart(el) {
  const d = P.LAMBDA_SWEEP;
  return frame(el, {
    title: 'Sensing-objective weight λn', sub: 'Answer quality peaks at 0.5; the step-discounted embodied score at 1.0 (supplement Fig. 5).',
    legend: [{ label: 'Overall score', color: 'var(--fl-c-flame)', kind: 'line' }, { label: 'Embodied score', color: 'var(--fl-c-alt)', kind: 'line' }],
    minH: 230, aspect: 0.44,
    table: () => simpleTable(['λn', 'Overall', 'Embodied', 'Steps', 'Measurements'], d.map((r) => [r.lambda, r.overall, r.embodied, r.steps, r.meas])),
    draw: ({ svg, w, H, c, tip }) => {
      const m = { t: 12, r: 44, b: 34, l: 34 };
      const x = d3.scalePoint().domain(d.map((r) => r.lambda)).range([m.l + 16, w - m.r - 10]);
      const y = d3.scaleLinear().domain([50, 80]).range([H - m.b, m.t]);
      svg.append('g').selectAll('line').data(y.ticks(3)).join('line').attr('x1', m.l).attr('x2', w - m.r).attr('y1', (v) => y(v)).attr('y2', (v) => y(v)).attr('stroke', c.grid);
      svg.append('g').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(3).tickSize(0)).call((g) => { g.select('.domain').remove(); g.selectAll('text').attr('fill', c.ink2).attr('dx', '-0.4em'); });
      svg.append('g').attr('transform', `translate(0,${H - m.b})`).call(d3.axisBottom(x).tickSize(0)).call((g) => { g.select('.domain').attr('stroke', c.axis); g.selectAll('text').attr('fill', c.ink2).attr('dy', '1.2em'); });
      for (const [k, col] of [['embodied', c.alt], ['overall', c.flame]]) {
        svg.append('path').datum(d).attr('d', d3.line().x((r) => x(r.lambda)).y((r) => y(r[k])).curve(d3.curveMonotoneX)).attr('fill', 'none').attr('stroke', col).attr('stroke-width', 2);
        svg.append('g').selectAll('circle').data(d).join('circle').attr('cx', (r) => x(r.lambda)).attr('cy', (r) => y(r[k])).attr('r', 4).attr('fill', col).attr('stroke', c.surface).attr('stroke-width', 2);
        const last = d[d.length - 1];
        svg.append('text').attr('x', x(last.lambda) + 8).attr('y', y(last[k])).attr('dy', '0.35em').attr('fill', c.ink).attr('font-size', 11).text(k === 'overall' ? 'overall' : 'embodied');
      }
      svg.append('g').selectAll('rect').data(d).join('rect').attr('x', (r) => x(r.lambda) - 22).attr('y', m.t).attr('width', 44).attr('height', H - m.t - m.b).attr('fill', 'transparent')
        .on('mousemove', (e, r) => tip.show(e, `<b>λn = ${r.lambda}</b><br>overall ${r.overall}<br>embodied ${r.embodied}<br>${r.steps} steps, ${r.meas} measurements`)).on('mouseleave', () => tip.hide());
    },
  });
}

// ------------------------------------------------------- counterfactual vs resim ----
export function cfChart(el) {
  const d = P.CF_VS_RESIM.filter((r) => r.simRmse);
  return frame(el, {
    title: 'Counterfactual prediction against explicit re-simulation', sub: 'Field RMSE after an intervention, over the 19 non-null intervention classes in FLaME-Sim (supplement Table 14). Lower is better.',
    legend: [{ label: 'FLaME transition network', color: 'var(--fl-c-flame)' }, { label: 'Re-simulation with the true geometry and materials', color: 'var(--fl-c-alt)' }, { label: 'Alternatives without the true geometry', color: 'var(--fl-c-base)' }],
    height: (w) => (w < 560 ? 62 + d.length * 44 : Math.min(400, Math.max(250, Math.round(w * 0.36)))),
    table: () => simpleTable(['Variant', 'Sim RMSE (dB)', 'Sim CF score', 'Real RMSE (dB)', 'Real CF score', 'Latency (ms)'], P.CF_VS_RESIM.map((r) => [r.variant, r.simRmse ?? '–', r.simScore, r.realRmse ?? '–', r.realScore, r.latency])),
    draw: ({ svg, w, H, c, tip }) => {
      const narrow = w < 560;
      const m = { t: 8, r: 54, b: 46, l: narrow ? 8 : Math.min(260, w * 0.42) };
      const x = d3.scaleLinear().domain([0, 3.5]).range([m.l, w - m.r]);
      const y = d3.scaleBand().domain(d.map((r) => r.variant)).range([m.t, H - m.b]).padding(narrow ? 0.1 : 0.4);
      const bh = Math.min(18, narrow ? y.bandwidth() - 20 : y.bandwidth());
      const off = narrow ? y.bandwidth() - bh - 2 : (y.bandwidth() - bh) / 2;
      svg.append('g').selectAll('line').data(x.ticks(4)).join('line').attr('x1', (v) => x(v)).attr('x2', (v) => x(v)).attr('y1', m.t).attr('y2', H - m.b).attr('stroke', c.grid);
      svg.append('g').attr('transform', `translate(0,${H - m.b})`).call(d3.axisBottom(x).ticks(4).tickSize(0).tickFormat((v) => `${v} dB`)).call((g) => { g.select('.domain').attr('stroke', c.axis); g.selectAll('text').attr('fill', c.ink2).attr('dy', '1.1em'); });
      svg.append('text').attr('x', m.l).attr('y', H - 4).attr('fill', c.ink2).attr('font-size', 11.5).text('Field RMSE, lower is better');
      const g = svg.append('g').selectAll('g').data(d).join('g').attr('transform', (r) => `translate(0,${y(r.variant) + off})`);
      (narrow ? g.append('text').attr('x', m.l).attr('y', -6) : g.append('text').attr('x', m.l - 8).attr('y', bh / 2).attr('dy', '0.35em').attr('text-anchor', 'end')).attr('fill', (r) => (r.kind === 'flame' ? c.ink : c.ink2)).attr('font-weight', (r) => (r.kind === 'flame' ? 600 : 400)).attr('font-size', 11.5).text((r) => r.variant);
      g.append('path').attr('fill', (r) => (r.kind === 'flame' ? c.flame : r.kind === 'oracle' ? c.alt : c.base)).attr('d', () => barPath(m.l, 0, 0, bh)).transition().duration(NOANIM ? 0 : 900).delay(NOANIM ? 0 : (r, i) => i * 70).attrTween('d', (r) => (t) => barPath(m.l, 0, (x(r.simRmse) - m.l) * t, bh));
      g.append('text').attr('x', (r) => x(r.simRmse) + 6).attr('y', bh / 2).attr('dy', '0.35em').attr('fill', c.ink).attr('font-size', 11).text((r) => r.simRmse.toFixed(2));
      g.append('rect').attr('x', m.l).attr('width', w - m.l - m.r).attr('height', bh).attr('fill', 'transparent').on('mousemove', (e, r) => tip.show(e, `<b>${r.variant}</b><br>sim RMSE ${r.simRmse} dB, CF score ${r.simScore}<br>real RMSE ${r.realRmse ?? '–'} dB, CF score ${r.realScore}<br>${r.latency} ms per field${r.materials ? ', needs material labels' : ''}`)).on('mouseleave', () => tip.hide());
    },
  });
}

// ---------------------------------------------------------- token ablation ----
export function tokenAblationChart(el) {
  const full = P.TOKEN_ABLATION[0];
  const d = P.TOKEN_ABLATION.slice(1).map((r) => ({ ...r, delta: r.overall - full.overall })).sort((a, b) => a.delta - b.delta);
  return frame(el, {
    title: 'Token-type ablation', sub: 'Change in overall score when a support type is removed at a matched 118-token budget (supplement Table 12).',
    minH: 220, aspect: 0.4,
    table: () => simpleTable(['Variant', 'Tokens', 'Overall', 'Spatial', 'Uncertainty', 'Counterfactual'], P.TOKEN_ABLATION.map((r) => [r.variant, r.tokens, r.overall, r.spatial, r.uncertainty, r.counterfactual])),
    draw: ({ svg, w, H, c, tip }) => {
      const m = { t: 8, r: 50, b: 28, l: Math.min(150, w * 0.3) };
      const x = d3.scaleLinear().domain([-15, 0]).range([m.l, w - m.r]);
      const y = d3.scaleBand().domain(d.map((r) => r.variant)).range([m.t, H - m.b]).padding(0.38);
      const bh = Math.min(18, y.bandwidth());
      svg.append('g').selectAll('line').data(x.ticks(4)).join('line').attr('x1', (v) => x(v)).attr('x2', (v) => x(v)).attr('y1', m.t).attr('y2', H - m.b).attr('stroke', c.grid);
      svg.append('g').attr('transform', `translate(0,${H - m.b})`).call(d3.axisBottom(x).ticks(4).tickSize(0)).call((g) => { g.select('.domain').attr('stroke', c.axis); g.selectAll('text').attr('fill', c.ink2).attr('dy', '1.1em'); });
      const g = svg.append('g').selectAll('g').data(d).join('g').attr('transform', (r) => `translate(0,${y(r.variant) + (y.bandwidth() - bh) / 2})`);
      g.append('text').attr('x', m.l - 8).attr('y', bh / 2).attr('dy', '0.35em').attr('text-anchor', 'end').attr('fill', c.ink2).attr('font-size', 11.5).text((r) => r.variant);
      g.append('path').attr('fill', c.flame).attr('opacity', 0.85).attr('d', () => `M${x(0)},0h0v${bh}h0z`).transition().duration(NOANIM ? 0 : 900).delay(NOANIM ? 0 : (r, i) => i * 70)
        .attr('d', (r) => { const w0 = x(0) - x(r.delta); const rr = Math.min(4, w0 / 2); return `M${x(0)},0h${-(w0 - rr)}a${rr},${rr} 0 0 0 ${-rr},${rr}v${bh - 2 * rr}a${rr},${rr} 0 0 0 ${rr},${rr}h${w0 - rr}z`; });
      g.append('text').attr('x', (r) => x(r.delta) - 6).attr('y', bh / 2).attr('dy', '0.35em').attr('text-anchor', 'end').attr('fill', c.ink).attr('font-size', 11).text((r) => r.delta.toFixed(1));
      svg.append('line').attr('x1', x(0)).attr('x2', x(0)).attr('y1', m.t).attr('y2', H - m.b).attr('stroke', c.axis);
      g.append('rect').attr('x', m.l).attr('width', w - m.l - m.r).attr('height', bh).attr('fill', 'transparent').on('mousemove', (e, r) => tip.show(e, `<b>${r.variant}</b> (${r.tokens} tokens)<br>overall ${r.overall} (${r.delta.toFixed(1)})<br>uncertainty ${r.uncertainty}, counterfactual ${r.counterfactual}`)).on('mouseleave', () => tip.hide());
    },
  });
}

// ------------------------------------------------------ real-world scalability ----
/** Slope chart: each method's overall score at four and at eight rooms, named at its right end. */
export function scalingChart(el) {
  const s = P.REAL_SCALING;
  const series = [{ name: 'FLaME + Llama 70B', v: s.flame, flame: true }, { name: 'FT Llama 70B + PT', v: s.baseline }]
    .map((r) => ({ ...r, pct: (100 * (r.v[1] - r.v[0])) / r.v[0] }));
  const K = ['4 rooms', '8 rooms'];
  return frame(el, {
    title: 'Scalability from four to eight rooms', sub: 'Overall score in our laboratory as the observed scene grows from four to eight rooms. The building is the same, and only the extent of the observed scene differs (paper, real-world experiments).',
    height: (w) => (w < 520 ? 250 : 280),
    table: () => simpleTable(['Method', '4 rooms', '8 rooms', 'Relative change'], series.map((r) => [r.name, r.v[0], r.v[1], `${r.pct.toFixed(1)}%`])),
    draw: ({ svg, w, H, c, tip }) => {
      const narrow = w < 520;
      const m = { t: 18, b: 30, l: narrow ? 44 : 64 };
      const labelW = narrow ? 138 : 190;
      const x0 = m.l, x1 = Math.min(w - labelW, m.l + 380);
      const y = d3.scaleLinear().domain([30, 80]).range([H - m.b, m.t]);
      for (const [i, k] of K.entries()) {
        const xx = i ? x1 : x0;
        svg.append('line').attr('x1', xx).attr('x2', xx).attr('y1', m.t - 6).attr('y2', H - m.b).attr('stroke', c.grid).attr('stroke-width', 1.5);
        svg.append('text').attr('x', xx).attr('y', H - 8).attr('text-anchor', 'middle').attr('fill', c.ink2).attr('font-size', 12).text(k);
      }
      for (const r of series) {
        const col = r.flame ? c.flame : c.base2;
        const ln = svg.append('line').attr('x1', x0).attr('x2', x0).attr('y1', y(r.v[0])).attr('y2', y(r.v[0])).attr('stroke', col).attr('stroke-width', 2.5).attr('stroke-linecap', 'round');
        ln.transition().duration(NOANIM ? 0 : 900).attr('x2', x1).attr('y2', y(r.v[1]));
        for (const [i, k] of K.entries()) {
          svg.append('circle').attr('cx', i ? x1 : x0).attr('cy', y(r.v[i])).attr('r', 6).attr('fill', col).attr('stroke', c.surface).attr('stroke-width', 2)
            .attr('opacity', i && !NOANIM ? 0 : 1).transition().delay(NOANIM ? 0 : 850).duration(NOANIM ? 0 : 150).attr('opacity', 1);
          svg.append('circle').attr('cx', i ? x1 : x0).attr('cy', y(r.v[i])).attr('r', 16).attr('fill', 'transparent')
            .on('mousemove', (e) => tip.show(e, `<b>${r.name}</b><br>${k}: ${r.v[i].toFixed(1)}${i ? `<br>${r.pct.toFixed(1)}% from four rooms` : ''}`)).on('mouseleave', () => tip.hide());
        }
        svg.append('text').attr('x', x0 - 12).attr('y', y(r.v[0])).attr('dy', '0.35em').attr('text-anchor', 'end').attr('fill', c.ink).attr('font-size', 12.5).attr('font-weight', r.flame ? 600 : 400).text(r.v[0].toFixed(1));
        const t = svg.append('text').attr('x', x1 + 14).attr('y', y(r.v[1])).attr('fill', c.ink).attr('font-size', narrow ? 12 : 12.5);
        t.append('tspan').attr('x', x1 + 14).attr('dy', '-0.25em').attr('font-weight', 600).text(`${r.v[1].toFixed(1)} (${r.pct.toFixed(1).replace('-', '−')}%)`);
        t.append('tspan').attr('x', x1 + 14).attr('dy', '1.25em').attr('fill', c.ink2).text(r.name);
      }
    },
  });
}

export const CHARTS = { table1Dumbbell, methodBars, decompositionChart, densityChart, sensingChart, contextChart, lambdaChart, cfChart, tokenAblationChart, scalingChart };
