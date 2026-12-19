// Video collage for the experiments. One tab per experiment; its panels (robot camera, agent,
// 3-D map, scene graph, GP mean and variance, decoded fields), each cut out of the source video,
// are laid out as justified rows and stacks that fill the width with no letterboxing. All panels
// run on one clock: the longest panel leads, shorter ones hold their last frame, and everything
// restarts together. Click a panel to see it large. Only the selected experiment loads, and
// nothing plays while the collage is off screen.
import { h, icon, prefersReducedMotion } from './dom.js';
import { assetURL } from '../engine/assets.js';
import { track } from '../shared/track.js';
import { layoutRows, repack, narrowRows, narrowFit, fitLayout, sideLayout } from './collage.js';

const NARROW = 720;
let players = 0;   // ids for the tabs and the stage, one set per player on the page

/**
 * @param top, bottom  (xp) → node shown above and below the collage for that experiment (default: its title)
 * @param fit          { reserve: () → px taken by the page's sticky header }: size the collage so that the
 *                     whole experiment fits on the screen (on a phone, the collage and its controls)
 * @param uniform      every experiment in one arrangement (collage.js sideLayout): the camera above the question and
 *                     actions on the left, the 3-D views above the maps on the right
 */
export function experimentPlayer(el, { experiments, autoplay = true, maxH = 470, showHead = true, top = null, bottom = null, fit = null, uniform = false }) {
  const RM = prefersReducedMotion();
  const pid = `xp${++players}`;
  const tabs = h('div', { class: 'tabs fl-collage-tabs', role: 'tablist', 'aria-label': 'Experiments' });
  const head = h('div', { class: 'fl-collage-head' });
  const foot = h('div', { class: 'fl-collage-foot' });
  const stage = h('div', { class: 'fl-collage', id: `${pid}-stage`, role: 'tabpanel' });
  const playBtn = h('button', { type: 'button', class: 'fl-collage-play' });
  const fill = h('i');
  const seek = h('input', { type: 'range', min: 0, max: 1000, value: 0, step: 10, class: 'fl-collage-seek', 'aria-label': 'Position in the experiment' });
  const dlgVideo = h('video', { muted: true, playsinline: true, loop: true, controls: true });
  const dlgCap = h('p', { class: 'fl-collage-dlg-cap' });
  const dlgClose = h('button', { type: 'button', class: 'fl-collage-dlg-close', 'aria-label': 'Close' }, icon('x'));
  const dlg = h('dialog', { class: 'fl-collage-dlg', 'aria-label': 'Enlarged panel' }, dlgClose, dlgVideo, dlgCap);
  let cur = null, tiles = [], playing = false, visible = false, lastW = 0;

  const lead = () => tiles.reduce((a, b) => ((b.v.duration || 0) > (a?.v.duration || 0) ? b : a), null);
  const playTile = (x) => { const p = x.v.play(); if (p) p.catch(() => {}); };
  const setPlaying = (p) => {
    playing = p;
    playBtn.replaceChildren(icon(p ? 'pause' : 'play'));
    playBtn.setAttribute('aria-label', p ? 'Pause all panels' : 'Play all panels');
    const m = lead();
    for (const x of tiles) {
      const done = m && x !== m && x.v.duration && m.v.currentTime >= x.v.duration - 0.05;
      if (p && visible && !done) playTile(x); else x.v.pause();
    }
    wake();
  };
  const restart = () => { for (const x of tiles) { x.v.currentTime = 0; x.v.playbackRate = 1; x.seekAt = performance.now(); if (playing && visible) playTile(x); } };
  // the clock runs only while the collage is on screen and playing
  let raf = 0;
  const wake = () => { if (!raf && visible && playing) raf = requestAnimationFrame(tick); };
  const tick = () => {
    raf = 0;
    if (!visible || !playing) return;
    raf = requestAnimationFrame(tick);
    const m = lead();
    if (!m || !m.v.duration) return;
    const f = m.v.currentTime / m.v.duration;
    fill.style.transform = `scaleX(${f.toFixed(4)})`;
    if (document.activeElement !== seek) seek.value = String(Math.round(1000 * f));
    if (!playing) return;
    // followers chase the leader by playback rate; only a large drift seeks, at most every 2 s,
    // so a slow device does not fall into a loop of seeks that never shows a frame
    const now = performance.now();
    for (const x of tiles) {
      if (x === m || !x.v.duration || x.v.seeking) continue;
      const end = Math.max(0, x.v.duration - 0.05), t = Math.min(m.v.currentTime, end), d = x.v.currentTime - t;
      if (Math.abs(d) > 1 && now - (x.seekAt || 0) > 2000) { x.seekAt = now; x.v.currentTime = t; x.v.playbackRate = 1; }
      else x.v.playbackRate = Math.abs(d) < 0.1 ? 1 : d > 0 ? 0.9 : 1.12;
      if (m.v.currentTime < end && x.v.paused) playTile(x);
    }
  };
  seek.addEventListener('input', () => {
    const m = lead(); if (!m || !m.v.duration) return;
    const t = (+seek.value / 1000) * m.v.duration;
    for (const x of tiles) if (x.v.duration) { x.v.currentTime = Math.min(t, Math.max(0, x.v.duration - 0.05)); x.seekAt = performance.now(); }
    fill.style.transform = `scaleX(${(+seek.value / 1000).toFixed(4)})`;
    seek.setAttribute('aria-valuetext', `${Math.round(t)} of ${Math.round(m.v.duration)} seconds`);
  });
  let held = false;   // the visitor paused: switching experiments keeps it paused
  playBtn.addEventListener('click', () => { held = playing; setPlaying(!playing); });

  // enlarged view of one panel, starting where the collage is
  const openTile = (t) => {
    dlgVideo.src = t.v.currentSrc || t.v.src;
    dlgVideo.poster = t.v.poster;
    dlgVideo.setAttribute('aria-label', t.label);
    dlgCap.textContent = t.label;
    dlgVideo.currentTime = t.v.currentTime || 0;
    dlgVideo.muted = true;
    if (!RM) { const p = dlgVideo.play(); if (p) p.catch(() => {}); }
    dlg.showModal();
  };
  const closeDlg = () => { dlg.close(); };
  dlg.addEventListener('close', () => { dlgVideo.pause(); dlgVideo.removeAttribute('src'); dlgVideo.load(); });
  dlg.addEventListener('click', (e) => { if (e.target === dlg) closeDlg(); });
  dlgClose.addEventListener('click', closeDlg);

  // the height the collage may take: the screen less the sticky header and the rest of this player
  const box = (width) => {
    const narrow = width < NARROW;
    const vh = window.innerHeight, top0 = fit.reserve?.() ?? 0;
    const others = el.getBoundingClientRect().height - stage.getBoundingClientRect().height;
    const all = vh - top0 - others - 20;                                        // question, collage and answer at once
    const alone = vh - top0 - controls.offsetHeight - (narrow ? 40 : 56);       // the collage and its controls
    return Math.round(Math.min(narrow ? 1000 : 860, all >= (narrow ? 460 : 400) ? all : Math.max(alone, narrow ? 340 : 320)));
  };
  const rowsFor = (width) => {
    const aspect = (id) => tiles.find((t) => t.id === id)?.aspect ?? 1;
    if (fit) {
      // a phone keeps each panel readable (wide panels at full width, maps in equal cells) and fits when it can;
      // a wider screen shows every panel at once, as large as the box allows
      if (width < NARROW) return narrowFit(cur.narrow ?? tiles.map((t) => t.id), aspect, width - 0.5, box(width), { fits, gap: 8, maxH: 420 });
      return fitLayout(cur.narrow ?? tiles.map((t) => t.id), aspect, width - 0.5, box(width), { fits, maxPer: 6, candidates: cur.rows ? [cur.rows] : [], gap: 10 });
    }
    if (width < NARROW) return narrowRows(cur.narrow ?? tiles.map((t) => t.id), aspect, width - 0.5, { maxH: Math.min(maxH, 380), fits });
    const rows = cur.rows ?? repack(tiles.map((t) => t.id), aspect, width, { target: 320, maxPer: 4 });
    return layoutRows(rows, aspect, width - 0.5, { maxH: cur.maxH ?? maxH });
  };
  // whether a caption fits on one line of a cell (the figcaption font, 11.5 to 12 px); widths are cached
  let pen = null;
  const textW = new Map();
  const fits = (id, w) => {
    if (!textW.has(id)) {
      pen ??= document.createElement('canvas').getContext('2d');
      if (pen) pen.font = `500 12px ${getComputedStyle(stage).getPropertyValue('--sans').trim() || 'sans-serif'}`;
      textW.set(id, pen ? pen.measureText(tiles.find((t) => t.id === id)?.label ?? '').width : 6.4 * (tiles.find((t) => t.id === id)?.label.length ?? 0));
    }
    return textW.get(id) <= w - 2;
  };
  const cellFor = (id, w, hgt) => {
    const t = tiles.find((x) => x.id === id);
    t.cell.style.width = `${w.toFixed(2)}px`;
    t.media.style.height = `${hgt.toFixed(2)}px`;
    return t.cell;
  };
  const rowEl = (r) => h('div', { class: `fl-collage-row${r.two ? ' is-two' : ''}`, style: { height: `${r.h.toFixed(2)}px` } },
    ...r.items.map((it) => (it.stack
      ? h('div', { class: 'fl-collage-stack', style: { width: `${it.w.toFixed(2)}px` } }, ...it.stack.map((s) => cellFor(s.id, s.w, s.h)))
      : cellFor(it.id, it.w, it.h))));
  const layout = () => {
    if (!cur) return;
    const width = stage.clientWidth;
    if (!width) return;
    lastW = width;
    const split = uniform && fit && width >= NARROW
      ? sideLayout(tiles.map((t) => t.id), (id) => tiles.find((t) => t.id === id)?.aspect ?? 1, width - 0.5, box(width), { fits })
      : null;
    if (split) {
      stage.replaceChildren(h('div', { class: 'fl-collage-row fl-collage-split', style: { height: `${split.h.toFixed(2)}px` } },
        h('div', { class: 'fl-collage-stack', style: { width: `${split.side.w.toFixed(2)}px` } }, ...split.side.items.map((s) => cellFor(s.id, s.w, s.h))),
        h('div', { class: 'fl-collage-block', style: { width: `${split.main.w.toFixed(2)}px` } }, ...split.main.rows.map(rowEl))));
      return;
    }
    stage.replaceChildren(...rowsFor(width).map((r) => h('div', { class: `fl-collage-row${r.two ? ' is-two' : ''}`, style: { height: `${r.h.toFixed(2)}px` } },
      ...r.items.map((it) => (it.stack
        ? h('div', { class: 'fl-collage-stack', style: { width: `${it.w.toFixed(2)}px` } }, ...it.stack.map((s) => cellFor(s.id, s.w, s.h)))
        : cellFor(it.id, it.w, it.h))))));
  };

  const show = (xp) => {
    cur = xp;
    for (const x of tiles) { x.v.pause(); x.v.removeAttribute('src'); x.v.load(); }
    for (const b of tabs.children) { const on = b.dataset.id === xp.id; b.classList.toggle('is-on', on); b.setAttribute('aria-selected', String(on)); b.tabIndex = on ? 0 : -1; if (on) stage.setAttribute('aria-labelledby', b.id); }
    if (experiments.length < 2) { stage.removeAttribute('role'); stage.removeAttribute('aria-labelledby'); if (xp.labelledBy) { stage.setAttribute('role', 'group'); stage.setAttribute('aria-labelledby', xp.labelledBy); } }
    head.replaceChildren(top ? top(xp) ?? '' : h('h3', {}, xp.title), !top && xp.sub ? h('p', {}, xp.sub) : '');
    foot.replaceChildren(bottom?.(xp) ?? '');
    textW.clear();
    tiles = xp.panels.map((p) => {
      const v = h('video', { muted: true, playsinline: true, preload: 'auto', poster: assetURL(`video/${p.id}.webp`), 'aria-hidden': 'true' });
      v.muted = true;
      v.src = assetURL(`video/${p.id}.mp4`);
      const media = h('button', { type: 'button', class: 'fl-collage-media', 'aria-label': `Enlarge the panel “${p.label}”` }, v, h('span', { class: 'fl-collage-zoom', 'aria-hidden': 'true' }, icon('expand')));
      const cell = h('figure', { class: 'fl-collage-tile' }, media, h('figcaption', { title: p.label }, p.label));
      const t = { id: p.id, label: p.label, v, media, cell, aspect: p.w / p.h };
      media.addEventListener('click', () => openTile(t));
      v.addEventListener('ended', () => { if (lead() === t) restart(); });
      return t;
    });
    layout();
    fill.style.transform = 'scaleX(0)'; seek.value = '0';
    setPlaying(autoplay && !RM && !held);
    track('xp', { id: xp.id });
  };

  tabs.replaceChildren(...experiments.map((xp) => h('button', { type: 'button', role: 'tab', id: `${pid}-tab-${xp.id}`, 'aria-controls': `${pid}-stage`, 'data-id': xp.id, onclick: (e) => { if (cur !== xp) show(xp); if (tabs.scrollWidth > tabs.clientWidth) e.currentTarget.scrollIntoView({ inline: 'center', block: 'nearest', behavior: RM ? 'auto' : 'smooth' }); } }, xp.short ?? xp.title)));
  tabs.addEventListener('keydown', (e) => {   // arrow keys move between tabs
    if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
    const bs = [...tabs.children], i = bs.indexOf(document.activeElement);
    if (i < 0) return;
    const j = (i + (e.key === 'ArrowRight' ? 1 : bs.length - 1)) % bs.length;
    bs[j].focus(); bs[j].click(); e.preventDefault();
  });
  el.classList.add('fl-collage-wrap');
  const controls = h('div', { class: 'fl-collage-controls' }, playBtn, h('div', { class: 'fl-collage-track' }, h('span', { class: 'fl-collage-bar' }, fill), seek));
  el.replaceChildren(experiments.length > 1 ? tabs : '', showHead || top ? head : '', stage, controls, bottom ? foot : '', dlg);
  new ResizeObserver(() => { if (Math.abs(stage.clientWidth - lastW) > 1) layout(); }).observe(stage);
  // a taller or shorter window changes the room for the collage (not the phone's address bar sliding away)
  let lastH = window.innerHeight;
  if (fit) window.addEventListener('resize', () => { if (Math.abs(window.innerHeight - lastH) > 90) { lastH = window.innerHeight; layout(); } }, { passive: true });
  new IntersectionObserver((es) => { visible = es[0].isIntersecting; setPlaying(playing); }, { threshold: 0.1 }).observe(stage);
  show(experiments[0]);
}
