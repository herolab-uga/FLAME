// Usage tracking.
//
// Records how visitors use the site: page views, time on page, which sections are seen and for
// how long, clicks on controls, demo actions (agent runs and answers, sandbox edits, scenario
// changes, video plays) and JavaScript errors. It stores no names, e-mail addresses or typed text
// (for a typed question only its length is kept).
//
// Where events go:
//  - Development preview (claude.ai artifact): the version pages run inside a frame of the
//    overview page. Events are posted to that page (same origin only), which stores them with
//    the artifact's database. The overview page itself registers window.__flameTrackHost.
//  - The project page opened directly in the claude.ai artifact viewer: the page stores its own
//    events in the artifact's database (usage/<viewer id>/sessions/<session id>), the same
//    records the preview's notes page lists. Viewers who may not write are not recorded.
//  - Any other host (local preview, public site): nothing is sent, unless
//    SITE.analytics.endpoint is set; then batches are sent there with navigator.sendBeacon.
import { SITE } from '../../site.config.js';

const FLUSH_MS = 5000;
const MAX_EVENTS = 400;
const MAX_ERRORS = 10;

const state = {
  on: false,
  page: 'unknown',
  sid: Math.random().toString(36).slice(2, 10) + Date.now().toString(36).slice(-4),
  start: Date.now(),
  events: [],          // not yet sent
  sent: 0,
  dwell: {},           // section id -> visible ms
  visibleSince: null,  // for active time
  activeMs: 0,
  errors: 0,
  dirty: false,
  timer: null,
  context: {},
};

const clip = (v, n = 60) => (v == null ? v : String(v).replace(/\s+/g, ' ').trim().slice(0, n));

// claude.ai artifact viewer (top-level page): write to the artifact's database once it is granted
const artifactHost = { tried: false, ready: false, failed: false, write: null, session: null };
function artifactApi() {
  return typeof window !== 'undefined' && window.parent === window && window.claude && typeof window.claude.use === 'function' ? window.claude : null;
}
async function startArtifactHost() {
  artifactHost.tried = true;
  try {
    const api = artifactApi();
    const [db, user] = await Promise.all([api.use('db'), api.use('user')]);
    if (!db || !user) return;
    const uid = await user.id();
    if (!uid) return;
    if ((await user.can?.('data.write').catch(() => null)) === false) return;
    const ref = db.doc(`usage/${uid}`);
    const prev = await ref.get().catch(() => null);
    await ref.set({ firstSeen: prev?.exists ? prev.data().firstSeen || Date.now() : Date.now(), lastSeen: Date.now() });
    let busy = false, again = false;
    artifactHost.write = async () => {
      if (busy) { again = true; return; }
      busy = true;
      try { await db.doc(`usage/${uid}/sessions/${state.sid}`).set({ ...artifactHost.session, updated: Date.now() }); } catch { /* retried on the next flush */ }
      busy = false;
      if (again) { again = false; artifactHost.write(); }
    };
    artifactHost.ready = true;
    state.dirty = true; schedule();
  } catch { /* no database for this viewer: stay quiet */ } finally { artifactHost.failed = !artifactHost.ready; }
}
function artifactSink(payload) {
  const s = (artifactHost.session ??= { sid: payload.sid, page: payload.page, start: payload.start, last: 0, activeMs: 0, dwell: {}, context: payload.context, events: [] });
  s.last = payload.last; s.activeMs = payload.activeMs; s.dwell = payload.dwell;
  for (const ev of payload.events) { if (s.events.length >= MAX_EVENTS) break; s.events.push(ev); }
  artifactHost.write?.();
}

function sink() {
  if (typeof window === 'undefined') return null;
  if (typeof window.__flameTrackHost === 'function') return (payload) => window.__flameTrackHost(payload);
  if (window.parent && window.parent !== window) {
    return (payload) => { try { window.parent.postMessage({ type: 'flame-track', ...payload }, location.origin); } catch { /* cross-origin parent: drop */ } };
  }
  if (artifactApi()) {
    if (!artifactHost.tried) startArtifactHost();
    if (artifactHost.failed) return null;
    return artifactHost.ready ? artifactSink : 'pending';
  }
  const url = SITE.analytics?.endpoint;
  if (url) return (payload) => { try { navigator.sendBeacon(url, JSON.stringify(payload)); } catch { /* ignore */ } };
  return null;
}

/** Record one event. Props are shallow; strings are clipped. */
export function track(event, props = {}) {
  if (!state.on) return;
  if (state.sent + state.events.length >= MAX_EVENTS) return;
  const p = {};
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null) continue;
    p[k] = typeof v === 'number' ? Math.round(v * 100) / 100 : typeof v === 'boolean' ? v : clip(v, k === 'text' ? 200 : 60);
  }
  state.events.push([Date.now() - state.start, clip(event, 32), p]);
  state.dirty = true;
  schedule();
}

function activeNow() {
  return state.activeMs + (state.visibleSince ? Date.now() - state.visibleSince : 0);
}

function schedule() {
  if (state.timer) return;
  state.timer = setTimeout(() => { state.timer = null; flush(); }, FLUSH_MS);
}

function flush() {
  if (!state.on || !state.dirty) return;
  const send = sink();
  if (send === 'pending') { schedule(); return; }   // the database is still being granted: keep the events
  if (!send) { state.events = []; state.dirty = false; return; }
  const events = state.events.splice(0);
  state.sent += events.length;
  state.dirty = false;
  send({
    v: 1, sid: state.sid, page: state.page, start: state.start, last: Date.now(),
    activeMs: Math.round(activeNow()), dwell: roundDwell(), context: state.context, events,
  });
}

function roundDwell() {
  const out = {};
  for (const [k, v] of Object.entries(state.dwell)) out[k] = Math.round(v);
  for (const [k, t0] of visibleSections) out[k] = Math.round((out[k] || 0) + (Date.now() - t0));
  return out;
}

const visibleSections = new Map(); // id -> since

function watchSections(selector) {
  if (!('IntersectionObserver' in window)) return;
  const seen = new Set();
  const io = new IntersectionObserver((entries) => {
    for (const en of entries) {
      const id = en.target.id || en.target.dataset.trackSection;
      if (!id) continue;
      if (en.isIntersecting) {
        if (!visibleSections.has(id)) visibleSections.set(id, Date.now());
        if (!seen.has(id)) { seen.add(id); track('section', { id }); }
      } else if (visibleSections.has(id)) {
        state.dwell[id] = (state.dwell[id] || 0) + (Date.now() - visibleSections.get(id));
        visibleSections.delete(id);
        state.dirty = true; schedule();
      }
    }
  }, { threshold: 0.3 });
  document.querySelectorAll(selector).forEach((el) => io.observe(el));
}

const CLICKABLE = 'button, a[href], summary, [role="tab"], [role="radio"], [role="button"], .fl-mission, [data-track]';

function labelOf(el) {
  return clip(el.dataset.track || el.getAttribute('aria-label') || el.getAttribute('title') || el.textContent || el.getAttribute('href') || el.tagName, 48);
}
function sectionOf(el) {
  const s = el.closest('section[id], [data-track-section], figure[id], aside[id], header[id], nav, footer');
  return s ? (s.id || s.dataset.trackSection || s.tagName.toLowerCase()) : '';
}

function watchClicks() {
  document.addEventListener('click', (e) => {
    const el = e.target.closest?.(CLICKABLE);
    if (!el) return;
    const props = { label: labelOf(el), in: sectionOf(el) };
    if (el.tagName === 'A') {
      const href = el.getAttribute('href') || '';
      props.href = href.startsWith('#') ? href : href.replace(/^https?:\/\//, '').slice(0, 60);
    }
    track('click', props);
  }, { capture: true, passive: true });
  document.addEventListener('change', (e) => {
    const el = e.target;
    if (!el || !el.matches?.('select, input[type="range"], input[type="checkbox"], input[type="radio"]')) return;
    const name = clip(el.getAttribute('aria-label') || el.name || el.closest('label')?.textContent || el.id || el.type, 40);
    const value = el.type === 'checkbox' ? el.checked : el.tagName === 'SELECT' ? el.value : Number(el.value);
    track('control', { name, value, in: sectionOf(el) });
  }, { capture: true, passive: true });
}

function watchErrors() {
  const rec = (msg, src) => {
    if (state.errors >= MAX_ERRORS) return;
    state.errors += 1;
    track('error', { msg: clip(msg, 160), src: clip(src, 80) });
  };
  window.addEventListener('error', (e) => rec(e.message || 'error', e.filename ? `${e.filename.split('/').pop()}:${e.lineno}` : ''));
  window.addEventListener('unhandledrejection', (e) => rec(e.reason?.message || String(e.reason), 'promise'));
}

function watchVisibility() {
  const update = () => {
    if (document.visibilityState === 'visible') {
      if (!state.visibleSince) state.visibleSince = Date.now();
    } else {
      if (state.visibleSince) { state.activeMs += Date.now() - state.visibleSince; state.visibleSince = null; }
      for (const [k, t0] of visibleSections) { state.dwell[k] = (state.dwell[k] || 0) + (Date.now() - t0); visibleSections.set(k, Date.now()); }
      state.dirty = true;
      flush();
    }
  };
  document.addEventListener('visibilitychange', update);
  window.addEventListener('pagehide', () => { state.dirty = true; flush(); });
  update();
  // keep time-on-page current while the page stays open
  setInterval(() => { if (document.visibilityState === 'visible') { state.dirty = true; schedule(); } }, 30000);
}

function viewportClass() {
  const w = window.innerWidth;
  return w < 640 ? 'phone' : w < 1100 ? 'tablet' : w < 1700 ? 'laptop' : 'wide';
}

/**
 * Start tracking for this page. Call once from the page's main.js.
 * @param {string} page  short page key, e.g. 'v1', 'v2', 'v3', 'chooser'
 * @param {{sections?: string}} o  CSS selector of the sections to time
 */
export function initTracking(page, o = {}) {
  if (state.on || typeof window === 'undefined') return;
  if (!sink()) return; // nowhere to send: stay off (no listeners, no work)
  state.on = true;
  state.page = page;
  state.context = {
    viewport: viewportClass(),
    w: window.innerWidth, h: window.innerHeight,
    dpr: Math.round((window.devicePixelRatio || 1) * 100) / 100,
    touch: matchMedia('(pointer: coarse)').matches,
    webgpu: 'gpu' in navigator,
    reducedMotion: matchMedia('(prefers-reduced-motion: reduce)').matches,
    dark: matchMedia('(prefers-color-scheme: dark)').matches,
    lang: clip(navigator.language, 12),
  };
  track('view', { page });
  watchVisibility();
  watchClicks();
  watchErrors();
  const run = () => watchSections(o.sections || 'main section[id], article section[id], section.chapter[id], section.band[id], section.block[id]');
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', run); else run();
}
