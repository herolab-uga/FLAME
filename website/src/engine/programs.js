// Deterministic question programs (supplement Table 5) and tolerance checks
// (supplement Table 3), instantiated on a world. Each question carries:
//   truth(world)           the exact answer computed from the world's field
//   grounded(ctx)          the answer a belief-grounded agent gives from its memory
//                          (GP posterior + counterfactual re-simulation; no truth)
//   grade(text, truth)     the Table 3 tolerance verdict for any free-form answer
// These programs grade answers automatically; they are NOT the paper's LLM judge.
import { applyIntervention, roomDeltas } from './interventions.js';
import { bilinear } from './core.js';

export const CATEGORIES = ['Descriptive', 'Spatial', 'Quantitative', 'Uncertainty', 'Explanatory', 'Physics', 'Counterfactual'];

// --------------------------------------------------------------- helpers ----
function roomMeans(world, F) {
  return world.rooms.map((r) => {
    let n = 0, s = 0;
    for (let k = 0; k < r.mask.length; k++) if (r.mask[k] && Number.isFinite(F[k])) { n++; s += F[k]; }
    return { id: r.id, name: r.name, mean: s / n, n };
  });
}
function coverage(world, F, thr) {
  let n = 0, c = 0;
  for (let k = 0; k < F.length; k++) if (world.valid[k] && Number.isFinite(F[k])) { n++; if (F[k] >= thr) c++; }
  return c / n;
}
function roomCoverage(world, room, F, thr) {
  let n = 0, c = 0;
  for (let k = 0; k < room.mask.length; k++) if (room.mask[k] && Number.isFinite(F[k])) { n++; if (F[k] >= thr) c++; }
  return n ? c / n : 0;
}
/** Belief mean resampled onto the fine world grid (bilinear). */
export function beliefOnFine(world, belief) {
  const r = belief.raster(), g = world.grid, out = new Float32Array(g.n).fill(NaN);
  for (let i = 0; i < g.ny; i++) for (let j = 0; j < g.nx; j++) {
    const k = i * g.nx + j;
    if (world.valid[k]) out[k] = bilinear(r.mean, r.grid, g.x(j), g.y(i));
  }
  return out;
}
export function sigmaOnFine(world, belief) {
  const r = belief.raster(), g = world.grid, out = new Float32Array(g.n).fill(NaN);
  for (let i = 0; i < g.ny; i++) for (let j = 0; j < g.nx; j++) {
    const k = i * g.nx + j;
    if (world.valid[k]) out[k] = Math.sqrt(Math.max(0, bilinear(r.variance, r.grid, g.x(j), g.y(i))));
  }
  return out;
}
const fmt = (v, d = 1) => (Number.isFinite(v) ? v.toFixed(d).replace(/^-/, '−') : '—');
const sgn = (v) => String(v).replace(/^-/, '−');
/** Room ids as people write them: Room_2 -> Room 2 (the prompt's region list keeps the ids). */
const rn = (id) => String(id).replace(/^Room_(\d+)$/, 'Room $1');
const nm = (world, id) => { const r = world.rooms.find((x) => x.id === id); return r?.name ? `${rn(id)} (${r.name})` : rn(id); };

// ------------------------------------------------------------- parsing ----
/**
 * Rooms a text names, by id ("Room_3", "room 3") or by name, in the order the text names them. A name counts as a
 * whole word and the longest name wins its words, so "Workstation 3" is not also "Workstation" and "hallway" is not
 * "hall". Rooms that share a name are all named where it appears.
 */
export function mentionedRooms(text, world) {
  const hits = [], taken = [];
  const free = (a, b) => taken.every(([s, e]) => b <= s || a >= e);
  const re = /room[\s_-]*(\d+)/gi;
  let m;
  while ((m = re.exec(text))) {
    const id = `Room_${m[1]}`;
    if (world.rooms.some((r) => r.id === id)) { hits.push([m.index, id]); taken.push([m.index, m.index + m[0].length]); }
  }
  const low = text.toLowerCase(), word = (c) => c !== undefined && /[\p{L}\p{N}]/u.test(c);
  const names = [...new Set(world.rooms.filter((r) => r.name).map((r) => r.name.toLowerCase()))].sort((a, b) => b.length - a.length);
  for (const n of names) {
    for (let i = low.indexOf(n); i >= 0; i = low.indexOf(n, i + 1)) {
      if (word(low[i - 1]) || word(low[i + n.length]) || !free(i, i + n.length)) continue;
      taken.push([i, i + n.length]);
      for (const r of world.rooms) if (r.name?.toLowerCase() === n) hits.push([i, r.id]);
    }
  }
  const out = [];
  for (const [, id] of hits.sort((a, b) => a[0] - b[0])) if (!out.includes(id)) out.push(id);
  return out;
}
const numbers = (text, unitRe) => { const out = []; const re = new RegExp(`([-−]?\\d+(?:\\.\\d+)?)\\s*${unitRe}`, 'gi'); let m; while ((m = re.exec(text))) out.push(parseFloat(m[1].replace('−', '-'))); return out; };

const TOL = { rssi: 3, fraction: 0.05, relative: 0.1 };

function gradeRoom(text, truthRoom, world) {
  const rooms = mentionedRooms(text, world);
  const pass = rooms[0] === truthRoom;
  return { pass, checks: [{ rule: 'room identity (exact)', expected: truthRoom, got: rooms[0] ?? '—', pass }] };
}
function gradeRssi(text, value) {
  const v = numbers(text, 'dBm')[0];
  const pass = v !== undefined && Math.abs(v - value) <= TOL.rssi;
  return { pass, checks: [{ rule: 'RSSI within ±3 dB', expected: `${fmt(value)} dBm`, got: v !== undefined ? `${sgn(v)} dBm` : '—', pass }] };
}
function gradeFraction(text, frac) {
  const v = numbers(text, '%')[0];
  const pass = v !== undefined && Math.abs(v / 100 - frac) <= TOL.fraction;
  return { pass, checks: [{ rule: 'area fraction within ±5 pp', expected: `${fmt(frac * 100, 0)}%`, got: v !== undefined ? `${sgn(v)}%` : '—', pass }] };
}
function gradeDelta(text, delta) {
  const nums = numbers(text, 'dB(?!m)');
  let v = nums.length ? nums[0] : undefined;
  if (v !== undefined) {
    const neg = /\b(drop|lose|loses|lost|decrease|weaker|fall|falls|down|lower|worse|loss)\b/i.test(text);
    const pos = /\b(gain|gains|improve|improves|increase|stronger|rise|rises|up|higher|better|lift|lifts)\b/i.test(text);
    if (v > 0 && neg && !pos) v = -v;
  }
  const signOk = v !== undefined && Math.sign(v) === Math.sign(delta);
  const pass = signOk && Math.abs(v - delta) <= Math.max(1.0, TOL.relative * Math.abs(delta));
  return { pass, checks: [{ rule: 'correct sign, and within 10% of the true change (paper) or 1 dB, whichever is larger', expected: `${delta >= 0 ? '+' : ''}${fmt(delta)} dB`, got: v !== undefined ? `${v >= 0 ? '+' : ''}${sgn(v)} dB` : '—', pass }] };
}

// ------------------------------------------------------------ questions ----
/** Build the question set for a world (rooms chosen deterministically from its geometry). */
export function questionsFor(world) {
  const T0 = world.truth();
  const means = roomMeans(world, T0).sort((a, b) => b.mean - a.mean);
  const strongest = means[0], weakest = means[means.length - 1];
  const ap = world.aps.find((a) => a.on !== false);
  const apRoom = world.roomAt(ap.x, ap.y) ?? world.nearestRoom(ap.x, ap.y);
  // a comparison pair with a clear but not trivial margin
  let pair = [means[1], means[Math.min(means.length - 1, 3)]];
  for (let i = 1; i < means.length; i++) for (let j = i + 1; j < means.length; j++) {
    const d = means[i].mean - means[j].mean;
    if (d > 3 && d < 9) { pair = [means[i], means[j]]; i = j = 99; }
  }
  const far = means.filter((m) => m.id !== apRoom?.id);
  const target = far[Math.floor(far.length / 2)] ?? weakest;
  const candidates = means.filter((m) => m.id !== apRoom?.id).slice(-4).map((m) => m.id).sort();
  const moveTo = means[Math.floor(means.length / 2)]?.id === apRoom?.id ? means[1].id : means[Math.floor(means.length / 2)].id;
  const cfMove = { type: 'move_source', room: weakest.id === moveTo ? means[1].id : moveTo };
  const cfDoors = { type: 'close_door', door: '*' };

  const Q = [];
  Q.push({
    id: 'desc-source', category: 'Descriptive', text: 'Which room is the WiFi access point in?',
    relevant: world.rooms.map((r) => r.id), kind: 'room',
    truth: (w) => { const a = w.aps.find((x) => x.on !== false); const r = w.roomAt(a.x, a.y) ?? w.nearestRoom(a.x, a.y); return { room: r.id, text: `The access point is in ${nm(w, r.id)}, at (${a.x.toFixed(1)}, ${a.y.toFixed(1)}) m.` }; },
    grounded: ({ world: w, belief }) => {
      const B = beliefOnFine(w, belief); let best = -1, bv = -Infinity;
      for (let k = 0; k < B.length; k++) if (w.valid[k] && B[k] > bv) { bv = B[k]; best = k; }
      const x = w.grid.x(best % w.grid.nx), y = w.grid.y(Math.floor(best / w.grid.nx));
      const r = w.nearestRoom(x, y);
      return `The source is most likely in ${nm(w, r.id)}: the belief peaks at ${fmt(bv)} dBm near (${x.toFixed(1)}, ${y.toFixed(1)}) m.`;
    },
    grade: (text, t, w) => gradeRoom(text, t.room, w),
  });
  Q.push({
    id: 'desc-weakest', category: 'Descriptive', text: 'Which room has the weakest coverage?',
    relevant: world.rooms.map((r) => r.id), kind: 'room',
    truth: (w) => { const m = roomMeans(w, w.truth()).sort((a, b) => a.mean - b.mean)[0]; return { room: m.id, value: m.mean, text: `${nm(w, m.id)} is weakest, averaging ${fmt(m.mean)} dBm.` }; },
    grounded: ({ world: w, belief }) => { const m = roomMeans(w, beliefOnFine(w, belief)).sort((a, b) => a.mean - b.mean)[0]; return `${nm(w, m.id)} is weakest in the belief, averaging ${fmt(m.mean)} dBm.`; },
    grade: (text, t, w) => gradeRoom(text, t.room, w),
  });
  Q.push({
    id: 'spatial-compare', category: 'Spatial', text: `Is the signal stronger in ${rn(pair[0].id)} or ${rn(pair[1].id)}?`,
    relevant: [pair[0].id, pair[1].id], kind: 'room',
    truth: (w) => { const ms = roomMeans(w, w.truth()); const a = ms.find((m) => m.id === pair[0].id), b = ms.find((m) => m.id === pair[1].id); const s = a.mean >= b.mean ? a : b, o = s === a ? b : a; return { room: s.id, text: `${rn(s.id)} is stronger: ${fmt(s.mean)} vs ${fmt(o.mean)} dBm (${fmt(s.mean - o.mean)} dB).` }; },
    grounded: ({ world: w, belief }) => { const ms = roomMeans(w, beliefOnFine(w, belief)); const a = ms.find((m) => m.id === pair[0].id), b = ms.find((m) => m.id === pair[1].id); const s = a.mean >= b.mean ? a : b, o = s === a ? b : a; return `${rn(s.id)} is stronger, averaging ${fmt(s.mean)} dBm against ${fmt(o.mean)} dBm in ${rn(o.id)}, a difference of ${fmt(s.mean - o.mean)} dB.`; },
    grade: (text, t, w) => gradeRoom(text, t.room, w),
  });
  Q.push({
    id: 'quant-room-mean', category: 'Quantitative', text: `What is the average signal strength in ${rn(target.id)}?`,
    relevant: [target.id], kind: 'rssi',
    truth: (w) => { const m = roomMeans(w, w.truth()).find((x) => x.id === target.id); return { value: m.mean, text: `${rn(target.id)} averages ${fmt(m.mean)} dBm.` }; },
    grounded: ({ world: w, belief }) => { const m = roomMeans(w, beliefOnFine(w, belief)).find((x) => x.id === target.id); return `${rn(target.id)} averages ${fmt(m.mean)} dBm in the current belief.`; },
    grade: (text, t) => gradeRssi(text, t.value),
  });
  Q.push({
    id: 'quant-coverage', category: 'Quantitative', text: 'What fraction of the floor is above −55 dBm?',
    relevant: world.rooms.map((r) => r.id), kind: 'fraction',
    truth: (w) => { const f = coverage(w, w.truth(), -55); return { value: f, text: `${fmt(f * 100, 0)}% of the floor is above −55 dBm.` }; },
    grounded: ({ world: w, belief }) => `${fmt(coverage(w, beliefOnFine(w, belief), -55) * 100, 0)}% of the mapped floor is above −55 dBm in the belief.`,
    grade: (text, t) => gradeFraction(text, t.value),
  });
  Q.push({
    id: 'unc-least', category: 'Uncertainty', text: 'Which room is the belief least certain about?',
    relevant: world.rooms.map((r) => r.id), kind: 'room', beliefTruth: true,
    truth: (w, belief) => { const s = belief.roomStats().sort((a, b) => b.sigma - a.sigma)[0]; return { room: s.id, value: s.sigma, text: `${nm(w, s.id)} is least certain (posterior σ ≈ ${fmt(s.sigma)} dB).` }; },
    grounded: ({ world: w, belief }) => { const st = belief.roomStats().sort((a, b) => b.sigma - a.sigma); return `${nm(w, st[0].id)} is the least certain, with a posterior standard deviation of ${fmt(st[0].sigma)} dB against ${fmt(st[st.length - 1].sigma)} dB in the best-sampled room.`; },
    grade: (text, t, w) => gradeRoom(text, t.room, w),
  });
  Q.push({
    id: 'expl-weak', category: 'Explanatory', text: `Why is ${rn(weakest.id)} weaker than ${rn(strongest.id)}? Is it distance or walls?`,
    relevant: [weakest.id, strongest.id], kind: 'explanation', autoGrade: false,
    truth: (w) => {
      const r = w.rooms.find((x) => x.id === weakest.id); const b = w.breakdown(r.centroid[0], r.centroid[1]);
      return { text: `At the center of ${rn(weakest.id)}, distance accounts for ${fmt(b.distanceLoss)} dB (${fmt(b.distanceFraction * 100, 0)}%) and structure for ${fmt(b.structureLoss)} dB (${fmt(b.structureFraction * 100, 0)}%).`, distanceFraction: b.distanceFraction };
    },
    grounded: ({ world: w }) => { const r = w.rooms.find((x) => x.id === weakest.id); const b = w.breakdown(r.centroid[0], r.centroid[1]); return `Distance causes about ${fmt(b.distanceFraction * 100, 0)}% of the loss to ${rn(weakest.id)} (${fmt(b.distanceLoss)} dB over ${fmt(b.distance)} m); the walls and furniture on the mapped path add ${fmt(b.structureLoss)} dB.`; },
    grade: () => ({ pass: null, checks: [{ rule: 'explanatory answers are not graded automatically (as in supplement Table 19)', pass: null }] }),
  });
  Q.push({
    id: 'phys-exponent', category: 'Physics', text: 'What effective path-loss exponent best describes this floor?',
    relevant: world.rooms.map((r) => r.id), kind: 'number', autoGrade: false,
    truth: (w) => { const n = fitExponent(w, w.truth()); return { value: n, text: `Regressing the field on 10·log10(distance) gives n ≈ ${fmt(n, 2)} (free space is 2.0).` }; },
    grounded: ({ world: w, belief }) => `Fitting the belief against 10·log10(distance) gives an effective exponent of about ${fmt(fitExponent(w, beliefOnFine(w, belief)), 2)}, above the free-space value of 2.0 because walls add loss.`,
    grade: (text, t) => { const v = (text.match(/n\s*[≈=~]\s*(\d+(?:\.\d+)?)/i) || text.match(/exponent[^\d]*(\d+(?:\.\d+)?)/i) || [])[1]; const g = v !== undefined ? parseFloat(v) : undefined; const pass = g !== undefined && Math.abs(g - t.value) <= 0.1 * t.value; return { pass, checks: [{ rule: 'exponent within 10%', expected: fmt(t.value, 2), got: g ?? '—', pass }] }; },
  });
  Q.push({
    id: 'call-candidates', category: 'Spatial', text: `I want to attend a video call, which needs at least −55 dBm. Which room is better among ${candidates.map(rn).join(', ')}?`,
    relevant: candidates, kind: 'room',
    truth: (w) => { const T = w.truth(); const best = candidates.map((id) => ({ id, f: roomCoverage(w, w.rooms.find((r) => r.id === id), T, -55), m: roomMeans(w, T).find((x) => x.id === id).mean })).sort((a, b) => b.f - a.f || b.m - a.m)[0]; return { room: best.id, text: `${nm(w, best.id)} is best: ${fmt(best.f * 100, 0)}% of it is above −55 dBm (mean ${fmt(best.m)} dBm).` }; },
    grounded: ({ world: w, belief }) => { const B = beliefOnFine(w, belief); const best = candidates.map((id) => ({ id, f: roomCoverage(w, w.rooms.find((r) => r.id === id), B, -55), m: roomMeans(w, B).find((x) => x.id === id).mean })).sort((a, b) => b.f - a.f || b.m - a.m)[0]; return `${nm(w, best.id)} is the best of the candidates: ${fmt(best.f * 100, 0)}% of it is predicted above −55 dBm (mean ${fmt(best.m)} dBm).`; },
    grade: (text, t, w) => gradeRoom(text, t.room, w),
  });
  Q.push({
    id: 'cf-move', category: 'Counterfactual', text: `If we move the router to ${rn(cfMove.room)}, how does the signal in ${rn(weakest.id)} change?`,
    relevant: [weakest.id, cfMove.room], kind: 'delta', cf: cfMove,
    truth: (w) => { const cf = applyIntervention(w, cfMove).world; const d = roomDeltas(w, w.truth(), cf.truth()).find((x) => x.id === weakest.id); return { value: d.delta, text: `${rn(weakest.id)} goes from ${fmt(d.before)} to ${fmt(d.after)} dBm (${d.delta >= 0 ? '+' : ''}${fmt(d.delta)} dB).` }; },
    grounded: ({ world: w, belief }) => { const d = predictedDelta(w, belief, cfMove, weakest.id); return `Predicted, not measured: ${rn(weakest.id)} would go from ${fmt(d.before)} to ${fmt(d.after)} dBm, a ${d.delta >= 0 ? 'gain' : 'drop'} of ${fmt(Math.abs(d.delta))} dB.`; },
    grade: (text, t) => gradeDelta(text, t.value),
  });
  if (world.doors?.length) {
    const tgt = means[Math.max(1, means.length - 2)].id;
    Q.push({
      id: 'cf-doors', category: 'Counterfactual', text: `If every door is closed, how much signal does ${rn(tgt)} lose?`,
      relevant: [tgt], kind: 'delta', cf: cfDoors,
      truth: (w) => { const cf = applyIntervention(w, cfDoors).world; const d = roomDeltas(w, w.truth(), cf.truth()).find((x) => x.id === tgt); return { value: d.delta, text: `${rn(tgt)} changes by ${d.delta >= 0 ? '+' : ''}${fmt(d.delta)} dB (from ${fmt(d.before)} to ${fmt(d.after)} dBm).` }; },
      grounded: ({ world: w, belief }) => { const d = predictedDelta(w, belief, cfDoors, tgt); return `Predicted, not measured: closing the doors costs ${rn(tgt)} about ${fmt(Math.abs(d.delta))} dB (${fmt(d.before)} → ${fmt(d.after)} dBm).`; },
      grade: (text, t) => gradeDelta(text, t.value),
    });
  }
  return Q;
}

/** Effective exponent: least squares of field vs 10·log10(d) over valid cells (d ≥ 1 m). */
export function fitExponent(world, F) {
  const ap = world.aps.find((a) => a.on !== false), g = world.grid;
  let n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (let i = 0; i < g.ny; i++) for (let j = 0; j < g.nx; j++) {
    const k = i * g.nx + j;
    if (!world.valid[k] || !Number.isFinite(F[k])) continue;
    const d = Math.hypot(g.x(j) - ap.x, g.y(i) - ap.y);
    if (d < 1) continue;
    const x = 10 * Math.log10(d), y = F[k];
    n++; sx += x; sy += y; sxx += x * x; sxy += x * y;
  }
  const slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
  return -slope;
}

/**
 * Counterfactual prediction WITHOUT ground truth: re-simulate the edit with the
 * propagation model on the mapped geometry and add the predicted change to the belief
 * (analytic prior + residual) — the role the counterfactual model plays in FLaME.
 */
export const PROPAGATION_PRIOR = { n: 2.5, wallDbPerM: 30 };   // generic prior, NOT the simulator's 2.7 / 34

export function predictedDelta(world, belief, e, roomId) {
  const B = beliefOnFine(world, belief);
  // the agent knows the mapped geometry, not the simulator's propagation constants
  const prior = world.clone();
  if (prior.kind === 'lab') Object.assign(prior.phys, PROPAGATION_PRIOR);
  const cf = applyIntervention(prior, e).world;
  const F0 = prior.truth({ samples: 48 }), F1 = cf.truth({ samples: 48 });
  const r = world.rooms.find((x) => x.id === roomId);
  let n = 0, b = 0, d = 0;
  for (let k = 0; k < r.mask.length; k++) if (r.mask[k] && Number.isFinite(B[k]) && Number.isFinite(F0[k])) { n++; b += B[k]; d += F1[k] - F0[k]; }
  return { before: b / n, after: (b + d) / n, delta: d / n };
}

export function gradeAnswer(q, text, truth, world) {
  if (q.autoGrade === false) return q.grade(text, truth, world);
  return q.grade(text, truth, world);
}
