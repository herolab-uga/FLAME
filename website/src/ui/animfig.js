// An exact paper figure, explained step by step. Each step lights up one stage of the figure: the
// regions are measured on the figure's own borders, so nothing is cut
// through. The current stage is in full colour, the earlier ones at about half, the rest faint; then
// the whole figure is held and the sequence restarts. On narrow screens the frame moves in on the
// current stage, so its text can be read. Reduced motion shows the whole figure with the step list.
import { h, prefersReducedMotion } from './dom.js';

/**
 * @param el      host element
 * @param o.src   image URL; o.w, o.h its pixel size
 * @param o.steps [{ regions: [[x0, y0, x1, y1], ...] in image pixels, label }]; the first region is the stage itself
 * @param o.full  label for the whole figure
 * @param o.alt   alternative text
 */
export function animatedFigure(el, { src, w, h: ih, steps, alt, full = '', stepMs = 2600, holdMs = 4200 }) {
  const RM = prefersReducedMotion();
  const n = steps.length, FULL = n;
  const at = (x, y) => `${(100 * x / w).toFixed(3)}% ${(100 * y / ih).toFixed(3)}%`;
  // one polygon over all regions; the bridges between them have no area, so they never show
  const shape = (regions) => {
    const home = at(regions[0][0], regions[0][1]);
    return `polygon(${regions.flatMap(([x0, y0, x1, y1]) => [at(x0, y0), at(x1, y0), at(x1, y1), at(x0, y1), at(x0, y0), home]).join(', ')})`;
  };
  const img = (cls, extra) => h('img', { class: cls, src, width: w, height: ih, decoding: 'async', draggable: 'false', ...extra });
  const base = img('fl-anim-base', { alt });
  const layers = steps.map((s) => img('fl-anim-layer', { alt: '', 'aria-hidden': 'true', style: { clipPath: shape(s.regions) } }));
  const cam = h('div', { class: 'fl-anim-cam' }, base, ...layers);
  const frame = h('div', { class: 'fl-anim-frame', style: { aspectRatio: `${w} / ${ih}` } }, cam);
  // every label sits in one grid cell, so the tallest one sets the height and nothing below jumps
  const texts = [...steps.map((s) => s.label), full].map((t) => h('p', { 'aria-hidden': 'true' }, t));
  const said = h('p', { class: 'fl-sr', 'aria-live': 'polite' });
  const label = h('div', { class: 'fl-anim-label' }, ...texts, said);
  const dots = h('div', { class: 'fl-anim-dots', role: 'group', 'aria-label': 'Figure steps' });
  const playBtn = h('button', { type: 'button', class: 'fl-anim-play' });
  let k = -1, timer = null, playing = !RM, visible = true;

  /** Narrow screens: fit the stage (its first regions) into the frame, at most 2.4 times larger. */
  const move = () => {
    const narrow = frame.clientWidth > 0 && frame.clientWidth < 600;
    if (!narrow || k < 0 || k >= FULL) { cam.style.transform = ''; return; }
    const rs = steps[k].zoom ? [steps[k].zoom] : [steps[k].regions[0]];
    const x0 = Math.min(...rs.map((r) => r[0])), y0 = Math.min(...rs.map((r) => r[1])), x1 = Math.max(...rs.map((r) => r[2])), y1 = Math.max(...rs.map((r) => r[3]));
    const s = Math.max(1, Math.min(2.4, 0.96 * w / (x1 - x0), 0.96 * ih / (y1 - y0)));
    const clamp = (v, lo) => Math.min(0, Math.max(lo, v));
    const tx = clamp(50 - s * 100 * (x0 + x1) / 2 / w, 100 - 100 * s), ty = clamp(50 - s * 100 * (y0 + y1) / 2 / ih, 100 - 100 * s);
    cam.style.transform = `translate(${tx.toFixed(2)}%, ${ty.toFixed(2)}%) scale(${s.toFixed(3)})`;
  };
  const show = (i) => {
    k = i;
    const whole = i >= FULL;
    base.classList.toggle('is-faint', !whole);
    layers.forEach((l, j) => { l.classList.toggle('is-on', !whole && j === i); l.classList.toggle('is-past', !whole && j < i); });
    [...dots.children].forEach((d, j) => { d.classList.toggle('is-on', j === i); d.setAttribute('aria-current', j === i ? 'step' : 'false'); });
    texts.forEach((t, j) => t.classList.toggle('is-on', j === Math.max(0, i)));
    said.textContent = !playing && i >= 0 && !whole ? steps[i].label : '';   // announce only steps the visitor picks
    move();
  };
  const tick = () => {
    clearTimeout(timer);
    if (!playing || !visible) return;
    if (k >= FULL) { timer = setTimeout(() => { show(-1); timer = setTimeout(() => { show(0); tick(); }, 600); }, holdMs); return; }
    timer = setTimeout(() => { show(k + 1); tick(); }, k < 0 ? 400 : stepMs);
  };
  const setPlaying = (p) => { playing = p; playBtn.textContent = p ? 'Pause' : 'Play'; if (p) tick(); else clearTimeout(timer); };
  const pick = (i) => { setPlaying(false); show(i); };
  steps.forEach((s, i) => dots.append(h('button', { type: 'button', class: 'fl-anim-dot', 'aria-label': `Step ${i + 1}: ${s.label}`, onclick: () => pick(i) })));
  playBtn.addEventListener('click', () => { if (!playing && k >= FULL) show(-1); setPlaying(!playing); });
  // a click on a stage of the figure picks it (the dots do the same for the keyboard)
  frame.addEventListener('click', (e) => {
    const r = cam.getBoundingClientRect(), x = w * (e.clientX - r.left) / r.width, y = ih * (e.clientY - r.top) / r.height;
    const i = steps.findIndex((s) => (s.zoom ? [s.zoom, ...s.regions] : s.regions).some(([x0, y0, x1, y1]) => x >= x0 && x < x1 && y >= y0 && y < y1));
    if (i < 0 || (i === k && !playing)) pick(FULL); else pick(i);
  });
  el.classList.add('fl-anim');
  el.replaceChildren(frame, h('div', { class: 'fl-anim-bar' }, playBtn, dots, h('a', { class: 'fl-anim-full', href: src, target: '_blank', rel: 'noopener', 'data-lightbox': '', 'data-caption': alt, 'data-w': w, 'data-h': ih }, 'Full size')), label);
  addEventListener('resize', move, { passive: true });
  if (RM) { show(FULL); setPlaying(false); return; }
  const io = new IntersectionObserver((es) => { visible = es[0].isIntersecting; if (visible && playing) tick(); else clearTimeout(timer); }, { threshold: 0.2 });
  io.observe(el);
  show(-1); setPlaying(true);
}
