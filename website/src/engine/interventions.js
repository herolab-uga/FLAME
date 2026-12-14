// Structured interventions e = (u, θ) — the renderable subset of the paper's
// 20-class vocabulary (supplement Table 2), applied to a CLONE of a world so the
// factual and counterfactual fields differ only by the edit.
import { nearestFree } from './planner.js';

/** The full 20-class vocabulary (for display) — supplement Table 2. */
export const VOCABULARY = [
  { id: 1, cls: 'change_power', group: 'Parametric', params: 'source identity, signed power change', op: 'modify the transmitted power', live: true },
  { id: 2, cls: 'change_carrier_band', group: 'Parametric', params: 'source identity, target band', op: 'modify band dependent propagation' },
  { id: 3, cls: 'change_path_loss', group: 'Parametric', params: 'propagation exponent', op: 'modify global distance attenuation', live: true },
  { id: 4, cls: 'change_noise_floor', group: 'Parametric', params: 'region identity, signed offset', op: 'modify regional background conditions' },
  { id: 5, cls: 'change_material', group: 'Parametric', params: 'entity identity, target material', op: 'modify local propagation properties', live: true },
  { id: 6, cls: 'move_source', group: 'Geometric', params: 'source identity, target position', op: 'relocate an existing source', live: true },
  { id: 7, cls: 'move_barrier', group: 'Geometric', params: 'barrier identity, rigid transform', op: 'change barrier position or orientation' },
  { id: 8, cls: 'move_object', group: 'Geometric', params: 'object identity, target pose', op: 'relocate an existing object' },
  { id: 9, cls: 'resize_object', group: 'Geometric', params: 'object identity, scale or dimensions', op: 'modify the object extent' },
  { id: 10, cls: 'add_source', group: 'Topological', params: 'position, power, carrier band', op: 'insert a new source', live: true },
  { id: 11, cls: 'remove_source', group: 'Topological', params: 'source identity', op: 'remove an existing source', live: true },
  { id: 12, cls: 'open_door', group: 'Topological', params: 'door identity', op: 'apply the open door state', live: true },
  { id: 13, cls: 'close_door', group: 'Topological', params: 'door identity, material state', op: 'apply the closed door state', live: true },
  { id: 14, cls: 'add_door', group: 'Topological', params: 'wall identity, segment, material', op: 'create a door opening' },
  { id: 15, cls: 'remove_door', group: 'Topological', params: 'door identity', op: 'convert the door segment into wall' },
  { id: 16, cls: 'add_barrier', group: 'Topological', params: 'endpoints, material, thickness', op: 'insert an attenuating structure', live: true },
  { id: 17, cls: 'remove_barrier', group: 'Topological', params: 'barrier identity', op: 'remove an existing structure' },
  { id: 18, cls: 'add_object', group: 'Topological', params: 'category, position, footprint, material', op: 'insert an object into the scene' },
  { id: 19, cls: 'remove_object', group: 'Topological', params: 'object identity', op: 'remove an existing object' },
  { id: 20, cls: 'null', group: 'Null', params: 'none', op: 'retain the factual memory and bypass the transition', live: true },
];

/** Barrier materials for the lab model (dB per metre over a 0.12 m thick strip ≈ per-crossing loss). */
export const LAB_BARRIER_DB_PER_M = { drywall: 25, glass: 17, wood: 33, brick: 67, metal: 83 };

function freePointIn(world, room) {
  const nav = world.nav();
  const [cx, cy] = room.anchor ?? room.centroid;
  const c = nearestFree(nav, world.grid, cx, cy);
  return [world.grid.x(c % world.grid.nx), world.grid.y(Math.floor(c / world.grid.nx))];
}

/**
 * Apply e = { type, ...params } to a clone of `world`. Returns { world, label }.
 * Supported types: move_source, add_source, remove_source, change_power, change_path_loss,
 * open_door, close_door, change_material (walls), add_barrier, null.
 */
export function applyIntervention(world, e) {
  const w = world.clone();
  const t = e.type;
  const resolveXY = () => {
    if (e.xy) return e.xy;
    const room = w.rooms.find((r) => r.id === e.room);
    if (!room) throw new Error(`unknown room ${e.room}`);
    return freePointIn(w, room);
  };
  if (w.kind === 'lab') {
    const ap = () => w.aps.find((a) => a.id === (e.source ?? w.aps[0].id)) ?? w.aps[0];
    if (t === 'move_source') { const [x, y] = resolveXY(); Object.assign(ap(), { x, y }); }
    else if (t === 'add_source') { const [x, y] = resolveXY(); w.aps.push({ id: e.id ?? `AP${w.aps.length + 1}`, x, y, pTx: e.power ?? w.phys.pTx, on: true }); }
    else if (t === 'remove_source') { ap().on = false; }
    else if (t === 'change_power') { const a = ap(); a.pTx = (a.pTx ?? w.phys.pTx) + (e.deltaDb ?? 0); }
    else if (t === 'change_path_loss') { w.phys.n = e.n; }
    else if (t === 'open_door' || t === 'close_door') {
      const ids = e.door === '*' ? w.doors.map((d) => d.id) : [e.door];
      for (const d of w.doors) if (ids.includes(d.id)) d.open = t === 'open_door';
    } else if (t === 'change_material') { w.phys.wallDbPerM = e.dbPerM; }
    else if (t === 'add_barrier') { w.barriers.push({ id: `barrier_${w.barriers.length + 1}`, a: e.a, b: e.b, dbPerM: e.dbPerM ?? LAB_BARRIER_DB_PER_M[e.material ?? 'drywall'], material: e.material ?? 'drywall' }); }
    else if (t !== 'null') throw new Error(`unsupported intervention ${t}`);
  } else if (w.kind === 'sim') {
    const src = () => w.scene.sources.find((s) => s.source_id === (e.source ?? w.scene.sources[0].source_id)) ?? w.scene.sources[0];
    if (t === 'move_source') { src().position = resolveXY(); }
    else if (t === 'add_source') { const s0 = w.scene.sources[0]; w.scene.sources.push({ ...s0, source_id: e.id ?? `ap_${w.scene.sources.length + 1}`, position: resolveXY(), power_dbm: e.power ?? s0.power_dbm, on: true }); }
    else if (t === 'remove_source') { src().on = false; }
    else if (t === 'change_power') { src().power_dbm += e.deltaDb ?? 0; }
    else if (t === 'change_path_loss') { for (const s of w.scene.sources) s.path_loss_exponent = e.n; }
    else if (t === 'open_door' || t === 'close_door') { for (const d of w.scene.doors) if (e.door === '*' || d.door_id === e.door) d.is_open = t === 'open_door'; }
    else if (t === 'change_material') { for (const wl of w.scene.walls) if (!e.wall || wl.wall_id === e.wall) wl.material = e.material; }
    else if (t === 'add_barrier') { w.scene.barriers.push({ id: `barrier_${w.scene.barriers.length + 1}`, segment: [e.a, e.b], material: e.material ?? 'drywall' }); }
    else if (t !== 'null') throw new Error(`unsupported intervention ${t}`);
    w._cache = new Map();
  }
  return { world: w, label: describeIntervention(e, world) };
}

/**
 * Map a typed what-if question to one of the structured edits the counterfactual memory supports,
 * or null. Rule-based stand-in for FLaME's learned intervention encoder; rooms must exist in the world.
 */
export function parseWhatIf(text, world) {
  const t = String(text).toLowerCase();
  const room = (s) => { const m = /room[\s_-]*(\d+)/.exec(s); const id = m ? `Room_${m[1]}` : null; return id && world.rooms.some((r) => r.id === id) ? id : null; };
  const dev = '(?:router|access point|ap|wi-?fi|source)';
  let m;
  if ((m = new RegExp(`(?:move|moved|moving|relocate|put|place|placed)\\b[^.?!]*\\b${dev}\\b[^.?!]*\\b(?:to|into|in)\\b([^.?!]*)`).exec(t)) && room(m[1])) return { type: 'move_source', room: room(m[1]) };
  if ((m = new RegExp(`\\b${dev}\\b[^.?!]*\\b(?:were|was|is|moved)\\b[^.?!]*\\b(?:to|in|into)\\b([^.?!]*)`).exec(t)) && room(m[1]) && /\bif\b|\bsuppose|\bwould\b/.test(t)) return { type: 'move_source', room: room(m[1]) };
  if ((m = new RegExp(`(?:add|install|put|place)\\s+(?:a\\s+|an\\s+)?(?:second|another|new|extra)?\\s*${dev}\\b([^.?!]*)`).exec(t)) && room(m[1])) return { type: 'add_source', room: room(m[1]) };
  if (/\b(close|shut)\b[^.?!]*\b(all|every)\b[^.?!]*\bdoors?\b/.test(t) || /\b(all|every)\b[^.?!]*\bdoors?\b[^.?!]*\b(closed|shut)\b/.test(t)) return { type: 'close_door', door: '*' };
  if (/\bopen\b[^.?!]*\b(all|every)\b[^.?!]*\bdoors?\b/.test(t) || /\b(all|every)\b[^.?!]*\bdoors?\b[^.?!]*\bopen(ed)?\b/.test(t)) return { type: 'open_door', door: '*' };
  if (new RegExp(`\\b(?:switch|turn|power)\\s*(?:ed)?\\s*off\\b[^.?!]*${dev}|${dev}[^.?!]*\\b(?:switched|turned|powered)\\s+off|\\b(?:remove|unplug)\\b[^.?!]*${dev}`).test(t)) return { type: 'remove_source' };
  if ((m = /\b(increase|raise|boost|double|decrease|lower|reduce|cut)\b[^.?!]*\bpower\b[^.?!]*?(\d+(?:\.\d+)?)\s*db/.exec(t))) { const up = /increase|raise|boost|double/.test(m[1]); return { type: 'change_power', deltaDb: (up ? 1 : -1) * parseFloat(m[2]) }; }
  return null;
}

/** True when a question asks about a hypothetical change. */
export const isWhatIf = (text) => /\bwhat if\b|\bwhat would\b|\bif (?:we|i|you|the)\b|\bsuppose\b|\bwould (?:it|the|this)\b/.test(String(text).toLowerCase());

export function describeIntervention(e, world) {
  const roomName = (id) => { const r = world.rooms.find((x) => x.id === id); return r ? `${r.id}${r.name ? ` (${r.name})` : ''}` : id; };
  switch (e.type) {
    case 'move_source': return e.room ? `move ${e.source ?? 'the router'} to ${roomName(e.room)}` : `move ${e.source ?? 'the router'} to (${e.xy[0].toFixed(1)}, ${e.xy[1].toFixed(1)})`;
    case 'add_source': return e.room ? `add a second router in ${roomName(e.room)}` : `add a router at (${e.xy[0].toFixed(1)}, ${e.xy[1].toFixed(1)})`;
    case 'remove_source': return `switch off ${e.source ?? 'the router'}`;
    case 'change_power': return `${e.deltaDb >= 0 ? 'raise' : 'lower'} transmit power by ${Math.abs(e.deltaDb)} dB`;
    case 'change_path_loss': return `set the path-loss exponent to ${e.n}`;
    case 'close_door': return e.door === '*' ? 'close every door' : `close ${e.door}`;
    case 'open_door': return e.door === '*' ? 'open every door' : `open ${e.door}`;
    case 'change_material': return world.kind === 'lab' ? `rebuild the walls at ${e.dbPerM} dB/m` : `rebuild walls as ${e.material}`;
    case 'add_barrier': return `add a ${e.material ?? 'drywall'} barrier`;
    default: return 'no change';
  }
}

/** Per-room comparison of two fields over the same world geometry. */
export function roomDeltas(world, F0, F1, thresholdDbm = -55) {
  return world.rooms.map((r) => {
    let n = 0, a = 0, b = 0, ca = 0, cb = 0;
    for (let k = 0; k < r.mask.length; k++) {
      if (!r.mask[k] || !Number.isFinite(F0[k]) || !Number.isFinite(F1[k])) continue;
      n++; a += F0[k]; b += F1[k];
      if (F0[k] >= thresholdDbm) ca++; if (F1[k] >= thresholdDbm) cb++;
    }
    return { id: r.id, name: r.name, before: a / n, after: b / n, delta: (b - a) / n, coverBefore: ca / n, coverAfter: cb / n };
  });
}
