// Video gallery + real-capture keyframe strip. Every clip carries a provenance tag
// so a viewer always knows where each clip comes from.
import { h, icon, prefersReducedMotion } from './dom.js';
import { track } from '../shared/track.js';
import { assetURL, loadJSON } from '../engine/assets.js';

export const PROVENANCE = {
  real: { label: 'Real capture', cls: 'prov-real' },
  lab: { label: 'Our laboratory', cls: 'prov-real' },
  isaac: { label: 'Isaac Sim with Sionna RT', cls: 'prov-isaac' },
  sim: { label: 'FLaME-Sim', cls: 'prov-sim' },
  llm: { label: 'Base Qwen2.5-7B, not fine-tuned', cls: 'prov-llm' },
};

// Only clips whose content matches their caption are listed (review round 2 removed clips with
// scripted routes or panels that contradict the paper).
export const VIDEOS = [
  { id: 'lab-story', title: 'Question answering on the lab scan', short: 'Question answering', caption: 'An animation on the lab scan. A person asks whether the meeting room’s signal is strong enough for an interview call, and the robot drives while its WiFi belief and uncertainty update on the floor. The answer is a fixed sentence filled in from the belief, not language-model output; its percentage uses the 0–100 signal-quality scale of WiFi survey tools.', prov: 'lab', group: 'lab' },
  { id: 'lab-precollection-us', title: 'Pre-collection run', short: 'Pre-collection', caption: 'The under-sampled scenario. The robot’s SLAM trajectory is replayed while the camera map, the semantic map and the GP belief fill in, with a budget of 50 readings. The error in the panel is for this run only.', prov: 'lab', group: 'lab', crop: { w: 1600, h: 906, top: 123 } },
];

export function provTag(key) {
  const p = PROVENANCE[key];
  return h('span', { class: `fl-prov ${p.cls}` }, p.label);
}

/** Lazy video card: poster first, the source attaches near the viewport, plays muted on view. */
export function videoCard(v, { autoplay = true, controls = false, cls = '' } = {}) {
  const video = h('video', { class: 'fl-video', muted: true, playsinline: true, loop: true, preload: 'none', poster: assetURL(`video/${v.id}.webp`), 'aria-label': v.title });
  video.addEventListener('play', () => track('video', { id: v.id }), { once: true });
  video.muted = true;
  if (controls) video.controls = true;
  const io = new IntersectionObserver((es) => {
    const e = es[0];
    if (e.isIntersecting) {
      if (!video.src) video.src = assetURL(`video/${v.id}.mp4`);
      if (autoplay && !prefersReducedMotion()) video.play().catch(() => {});
    } else if (!video.paused) video.pause();
  }, { rootMargin: '120px', threshold: 0.25 });
  io.observe(video);
  const card = h('figure', { class: `fl-media ${cls}` },
    h('div', { class: 'fl-media-frame' }, video, provTag(v.prov)),
    h('figcaption', {}, h('b', {}, v.title), h('span', {}, v.caption)));
  card.addEventListener('click', () => { if (!controls) { video.controls = true; } });
  return card;
}

export function gallery(el, { ids = null, group = null, autoplay = true, cls = '' } = {}) {
  const list = VIDEOS.filter((v) => (!ids || ids.includes(v.id)) && (!group || v.group === group));
  const ordered = ids ? ids.map((id) => list.find((v) => v.id === id)).filter(Boolean) : list;
  el.classList.add('fl-gallery');
  el.replaceChildren(...ordered.map((v) => videoCard(v, { autoplay, cls })));
}

/** One large player with a tab per clip. Only the selected clip is attached; nothing autoplays.
 *  Clips with `crop` hide a strip at the top of the frame (a title bar burnt into the video). */
export function videoPlayer(el, { ids }) {
  const list = ids.map((id) => VIDEOS.find((v) => v.id === id)).filter(Boolean);
  const tabs = h('div', { class: 'tabs', role: 'tablist', 'aria-label': 'Videos' });
  const frame = h('div', { class: 'fl-player-frame' });
  const prov = h('div', { class: 'fl-player-prov' });
  const cap = h('figcaption', {});
  let cur = null;
  const show = (v) => {
    cur = v;
    tabs.querySelectorAll('button').forEach((b) => { const on = b.dataset.id === v.id; b.classList.toggle('is-on', on); b.setAttribute('aria-selected', String(on)); });
    const video = h('video', { class: 'fl-player-video', controls: true, muted: true, playsinline: true, preload: 'none', poster: assetURL(`video/${v.id}.webp`), src: assetURL(`video/${v.id}.mp4`), 'aria-label': v.title });
    video.muted = true;
    video.addEventListener('play', () => track('video', { id: v.id }), { once: true });
    const c = v.crop;
    if (c) {
      frame.style.aspectRatio = `${c.w} / ${c.h - c.top}`;
      video.style.top = `${(-100 * c.top) / (c.h - c.top)}%`;
      video.style.height = `${(100 * c.h) / (c.h - c.top)}%`;
    } else frame.style.aspectRatio = '16 / 9';
    frame.replaceChildren(video);
    prov.replaceChildren(provTag(v.prov));
    cap.replaceChildren(h('b', {}, v.title), ' ', v.caption);
  };
  tabs.replaceChildren(...list.map((v) => h('button', { role: 'tab', 'data-id': v.id, onclick: () => { if (cur !== v) show(v); } }, v.short || v.title)));
  el.classList.add('fl-player');
  el.replaceChildren(tabs, h('div', { class: 'fl-player-stage' }, frame, prov), cap);
  show(list[0]);
}

/** Real RGB keyframes with SAM 3 masks, scrubbable; reports the camera pose. */
export async function captureStrip(el, { scenario = 'undersampled', onFrame } = {}) {
  const data = await loadJSON(`data/keyframes-${scenario}.json`);
  const frames = data.frames;
  let i = 0, seg = false, timer = null;
  const img = h('img', { class: 'fl-kf-img', alt: 'Real RGB keyframe from the robot camera' });
  const segImg = h('img', { class: 'fl-kf-img fl-kf-seg', alt: 'SAM 3 instance masks' });
  const labels = h('div', { class: 'fl-kf-labels' });
  const counter = h('span', { class: 'fl-kf-count' });
  const range = h('input', { type: 'range', min: 0, max: frames.length - 1, value: 0, class: 'fl-range', 'aria-label': 'Keyframe' });
  const segBtn = h('button', { class: 'fl-chip', onclick: () => { seg = !seg; segBtn.classList.toggle('is-on', seg); show(i); } }, 'SAM 3 masks');
  const playBtn = h('button', { class: 'fl-chip', onclick: () => toggle() }, icon('play'), 'Play');
  const show = (k) => {
    i = k; const f = frames[k];
    img.src = assetURL(f.src);
    if (f.seg) segImg.src = assetURL(f.seg);
    segImg.style.opacity = seg && f.seg ? 1 : 0;
    labels.replaceChildren(...(seg ? f.labels : []).map((l) => h('span', { class: 'fl-kf-label', style: { left: `${l.x * 100}%`, top: `${l.y * 100}%` } }, l.label)));
    counter.textContent = `keyframe ${f.view}, (${f.xy[0].toFixed(1).replace('-', '−')}, ${f.xy[1].toFixed(1).replace('-', '−')}) m`;
    range.value = k;
    onFrame?.(f, k);
  };
  const toggle = () => {
    if (timer) { clearInterval(timer); timer = null; playBtn.replaceChildren(icon('play'), 'Play'); return; }
    timer = setInterval(() => show((i + 1) % frames.length), 900);
    playBtn.replaceChildren(icon('pause'), 'Pause');
  };
  range.addEventListener('input', () => show(+range.value));
  el.classList.add('fl-capture');
  el.replaceChildren(
    h('div', { class: 'fl-kf-stage' }, img, segImg, labels, provTag('real')),
    h('div', { class: 'fl-kf-controls' }, playBtn, segBtn, range, counter));
  // preload
  for (const f of frames) { const p = new Image(); p.src = assetURL(f.src); }
  show(0);
  return { show, frames };
}
