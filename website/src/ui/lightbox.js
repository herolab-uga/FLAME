// Full-size view of a figure over the page. A link marked data-lightbox opens its image in a dialog
// above a see-through backdrop, so the visitor never leaves the page. Without JavaScript the link
// still opens the file, and a middle click or Ctrl/Cmd-click still opens it in a new tab. When the
// figure is larger than the screen, a click on it (or the zoom button) shows it at full resolution,
// and the visitor can scroll or drag around it. Escape, the close button or a click beside the
// figure closes the view.
import { h, icon } from './dom.js';

let dlg = null, img, cap, zoomBtn, scroller, opener = null, drag = null, dragged = false;

const zoomed = () => dlg.classList.contains('is-zoomed');

/** Whether the figure is shown smaller than its file (only then is there anything to zoom into). */
const refit = () => {
  if (!dlg?.open || zoomed()) return;
  dlg.classList.toggle('can-zoom', img.naturalWidth > img.clientWidth + 1);
};

/** Zoom in on the point (fx, fy) of the figure, as fractions of its size, or back out to fit the screen. */
const setZoom = (on, fx = 0.5, fy = 0.5) => {
  dlg.classList.toggle('is-zoomed', on);
  zoomBtn.textContent = on ? 'Fit to screen' : 'Zoom in';
  zoomBtn.setAttribute('aria-pressed', String(on));
  scroller.tabIndex = on ? 0 : -1;
  if (!on) { scroller.scrollTo(0, 0); refit(); return; }
  const r = img.getBoundingClientRect(), s = scroller.getBoundingClientRect();
  scroller.scrollLeft += r.left + fx * r.width - (s.left + s.width / 2);
  scroller.scrollTop += r.top + fy * r.height - (s.top + s.height / 2);
};

const build = () => {
  img = h('img', { class: 'fl-lb-img', alt: '', decoding: 'async', draggable: 'false' });
  scroller = h('div', { class: 'fl-lb-scroll', 'aria-label': 'Figure at full resolution' }, img);
  cap = h('p', { class: 'fl-lb-cap', id: 'fl-lb-cap' });
  zoomBtn = h('button', { type: 'button', class: 'fl-lb-btn fl-lb-zoom', 'aria-pressed': 'false' }, 'Zoom in');
  const close = h('button', { type: 'button', class: 'fl-lb-btn fl-lb-close', 'aria-label': 'Close', autofocus: true }, icon('x'));
  dlg = h('dialog', { class: 'fl-lb', 'aria-labelledby': 'fl-lb-cap' }, h('div', { class: 'fl-lb-bar' }, zoomBtn, close), scroller, cap);
  document.body.append(dlg);

  close.addEventListener('click', () => dlg.close());
  zoomBtn.addEventListener('click', () => setZoom(!zoomed()));
  // a click beside the figure closes the view, a click on the figure zooms in or out
  dlg.addEventListener('click', (e) => {
    if (e.target === dlg || e.target === scroller) { dlg.close(); return; }
    if (e.target !== img || dragged || !dlg.classList.contains('can-zoom')) return;
    const r = img.getBoundingClientRect();
    setZoom(!zoomed(), (e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height);
  });
  // with a mouse, drag the zoomed figure around (touch screens scroll it natively)
  img.addEventListener('pointerdown', (e) => {
    dragged = false;
    if (!zoomed() || e.pointerType !== 'mouse' || e.button !== 0) return;
    drag = { x: e.clientX, y: e.clientY, l: scroller.scrollLeft, t: scroller.scrollTop };
    img.setPointerCapture(e.pointerId);
  });
  img.addEventListener('pointermove', (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 4) { dragged = true; dlg.classList.add('is-dragging'); }
    scroller.scrollLeft = drag.l - dx; scroller.scrollTop = drag.t - dy;
  });
  const endDrag = () => { drag = null; dlg.classList.remove('is-dragging'); };
  img.addEventListener('pointerup', endDrag);
  img.addEventListener('pointercancel', endDrag);
  img.addEventListener('load', refit);
  addEventListener('resize', refit, { passive: true });
  dlg.addEventListener('close', () => {
    document.documentElement.classList.remove('fl-lb-open');
    opener?.focus({ preventScroll: true });
    opener = null;
  });
};

/** Caption for a link: its data-caption, else its figure's caption without the link text, else the image's alt. */
const captionFor = (a) => {
  if (a.dataset.caption) return a.dataset.caption;
  const fc = a.closest('figure')?.querySelector('figcaption');
  if (fc) { const c = fc.cloneNode(true); c.querySelectorAll('a').forEach((x) => x.remove()); const t = c.textContent.trim(); if (t) return t; }
  return a.querySelector('img')?.alt || '';
};

/** Show the image of link a over the page. */
export function openFigure(a) {
  if (!dlg) build();
  const src = a.href, inner = a.querySelector('img');
  const w = a.dataset.w || inner?.getAttribute('width'), ht = a.dataset.h || inner?.getAttribute('height');
  if (w && ht) { img.width = +w; img.height = +ht; } else { img.removeAttribute('width'); img.removeAttribute('height'); }
  if (img.src !== src) img.src = src;
  const text = captionFor(a);
  cap.textContent = text;
  img.alt = inner?.alt || text;
  opener = document.activeElement instanceof HTMLElement && document.activeElement !== document.body ? document.activeElement : a;
  dlg.classList.remove('can-zoom', 'is-dragging');
  setZoom(false);
  document.documentElement.classList.add('fl-lb-open');
  dlg.showModal();
  requestAnimationFrame(refit);
  if (img.complete) refit();
}

/** One listener for the whole page: plain clicks on a[data-lightbox] open the figure over the page. */
export function initLightbox(root = document) {
  root.addEventListener('click', (e) => {
    const a = e.target instanceof Element && e.target.closest('a[data-lightbox]');
    if (!a || e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    if (typeof HTMLDialogElement === 'undefined') return;   // very old browsers keep the plain link
    e.preventDefault();
    openFigure(a);
  });
}
