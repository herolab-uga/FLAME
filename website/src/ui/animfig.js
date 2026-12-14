// An exact paper figure, animated: the figure image is shown faint, then its parts are revealed
// one by one in reading order with a short label, held complete, and the sequence restarts.
// Reduced motion shows the whole figure with the step list.
import { h, prefersReducedMotion } from './dom.js';

/**
 * @param el     host element
 * @param o.src  image URL; o.w, o.h its pixel size
 * @param o.steps [{ rect: [x0, y0, x1, y1] in image pixels, label }]
 * @param o.alt  alternative text
 */
export function animatedFigure(el, { src, w, h: ih, steps, alt, stepMs = 2000, holdMs = 3500 }) {
  const RM = prefersReducedMotion();
  const inset = ([x0, y0, x1, y1]) => `inset(${(100 * y0 / ih).toFixed(2)}% ${(100 * (1 - x1 / w)).toFixed(2)}% ${(100 * (1 - y1 / ih)).toFixed(2)}% ${(100 * x0 / w).toFixed(2)}%)`;
  const base = h('img', { class: 'fl-anim-base', src, alt, draggable: 'false' });
  const layers = steps.map((s) => h('img', { class: 'fl-anim-layer', src, alt: '', 'aria-hidden': 'true', draggable: 'false', style: { clipPath: inset(s.rect) } }));
  const frame = h('div', { class: 'fl-anim-frame', style: { aspectRatio: `${w} / ${ih}` } }, base, ...layers);
  const label = h('p', { class: 'fl-anim-label', 'aria-live': 'off' });
  const dots = h('div', { class: 'fl-anim-dots', role: 'group', 'aria-label': 'Figure steps' });
  const playBtn = h('button', { type: 'button', class: 'fl-anim-play' });
  let k = -1, timer = null, playing = !RM, visible = true;

  const show = (i) => {
    k = i;
    layers.forEach((l, j) => l.classList.toggle('is-on', j <= i));
    base.classList.toggle('is-faint', i < steps.length - 1 || i < 0);
    [...dots.children].forEach((d, j) => { d.classList.toggle('is-on', j === i); d.setAttribute('aria-current', j === i ? 'step' : 'false'); });
    label.textContent = i >= 0 ? steps[i].label : '';
    label.setAttribute('aria-live', playing ? 'off' : 'polite');   // announce only steps the visitor picks
  };
  const tick = () => {
    clearTimeout(timer);
    if (!playing || !visible) return;
    if (k >= steps.length - 1) { timer = setTimeout(() => { show(-1); timer = setTimeout(() => { show(0); tick(); }, 600); }, holdMs); return; }
    timer = setTimeout(() => { show(k + 1); tick(); }, k < 0 ? 400 : stepMs);
  };
  const setPlaying = (p) => { playing = p; playBtn.textContent = p ? 'Pause' : 'Play'; playBtn.setAttribute('aria-pressed', String(!p)); if (p) tick(); else clearTimeout(timer); };
  steps.forEach((s, i) => dots.append(h('button', { type: 'button', class: 'fl-anim-dot', 'aria-label': `Step ${i + 1}: ${s.label}`, onclick: () => { setPlaying(false); show(i); } })));
  playBtn.addEventListener('click', () => { if (!playing && k >= steps.length - 1) show(-1); setPlaying(!playing); });
  el.classList.add('fl-anim');
  el.replaceChildren(frame, h('div', { class: 'fl-anim-bar' }, playBtn, dots, h('a', { class: 'fl-anim-full', href: src, target: '_blank', rel: 'noopener' }, 'Full size')), label);
  if (RM) { show(steps.length - 1); setPlaying(false); return; }
  const io = new IntersectionObserver((es) => { visible = es[0].isIntersecting; if (visible && playing) tick(); else clearTimeout(timer); }, { threshold: 0.2 });
  io.observe(el);
  show(-1); setPlaying(true);
}
