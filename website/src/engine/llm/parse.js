// Constrained action parser. As in the paper's implementation, invalid region
// identifiers are rejected (the caller re-prompts once with the valid set); the
// same parser is applied to every backend.

/** First balanced {...} object in `text`, honouring JSON strings. */
export function extractJSON(text) {
  if (!text) return null;
  const s = String(text);
  for (let start = s.indexOf('{'); start >= 0; start = s.indexOf('{', start + 1)) {
    let depth = 0, inStr = false, esc = false;
    for (let i = start; i < s.length; i++) {
      const c = s[i];
      if (inStr) { if (esc) esc = false; else if (c === '\\') esc = true; else if (c === '"') inStr = false; continue; }
      if (c === '"') inStr = true;
      else if (c === '{') depth++;
      else if (c === '}') { depth--; if (depth === 0) return s.slice(start, i + 1); }
    }
  }
  return null;
}

function tryParse(raw) {
  try { return JSON.parse(raw); } catch { /* fall through */ }
  try { return JSON.parse(raw.replace(/'/g, '"').replace(/,\s*}/g, '}')); } catch { return null; }
}

const norm = (s) => String(s ?? '').toLowerCase().replace(/[^a-z0-9]/g, '');

/** Map a model-written region to a valid identifier (exact, spacing/case variants, aliases). */
export function matchRegion(region, valid, aliases = {}) {
  if (region == null) return null;
  if (valid.includes(region)) return region;
  // models that read the scene graph's labels write "Room_2 (kitchen)": the id is the part before the label
  const bare = String(region).replace(/\s*\([^)]*\)\s*$/, '').trim();
  if (bare && bare !== region) { const v = matchRegion(bare, valid, aliases); if (v) return v; }
  const n = norm(region);
  for (const v of valid) if (norm(v) === n) return v;
  for (const [alias, v] of Object.entries(aliases)) if (norm(alias) === n && valid.includes(v)) return v;
  const m = n.match(/^r(?:oom)?(\d+)$/);
  if (m) { const v = valid.find((x) => norm(x) === `room${m[1]}`); if (v) return v; }
  return null;
}

/**
 * @param opts.tools  tool names the agent may call (FLaME web agent). When omitted, only the
 *                    paper's two actions are accepted, exactly as before.
 * @param opts.goTo   go_to targets the agent may drive to (region ids, object ids, "router"). When omitted,
 *                    "go" and "move" keep meaning navigate, as before.
 * @returns {{ok:boolean, action?:'navigate'|'answer'|'tool'|'go_to', region?:string, target?:string,
 *            answer?:string, name?:string, args?:object, error?:string, raw:string}}
 */
export function parseAction(text, validRegions, aliases = {}, { tools = null, goTo = null } = {}) {
  const raw = extractJSON(text);
  if (!raw) return { ok: false, error: 'no JSON object found', raw: String(text ?? '') };
  const obj = tryParse(raw);
  if (!obj || typeof obj !== 'object') return { ok: false, error: 'invalid JSON', raw };
  let action = String(obj.action ?? obj.type ?? '').toLowerCase().trim();
  if (goTo && ['go_to', 'goto', 'go-to', 'go to', 'go', 'move', 'move_to', 'drive', 'drive_to'].includes(action)) {
    const want = obj.target ?? obj.region_id ?? obj.object_id ?? obj.object ?? obj.region;
    const w = String(want ?? '').trim();
    const target = matchRegion(w, validRegions, aliases) ?? goTo.find((t) => t.toLowerCase() === w.toLowerCase())
      ?? (/^(the\s+)?(wifi\s+)?(router|access\s*point|ap|source)$/i.test(w) && goTo.includes('router') ? 'router' : null);
    if (!target || !goTo.includes(target)) return { ok: false, error: `invalid go_to target ${JSON.stringify(want)}`, raw };
    return { ok: true, action: 'go_to', target, raw };
  }
  if (['sense_region', 'navigate_to', 'go', 'move', 'explore', 'sense'].includes(action)) action = 'navigate';
  if (['final', 'final_answer', 'respond', 'reply'].includes(action)) action = 'answer';
  if (tools && (['tool', 'call_tool', 'use_tool', 'tool_call', 'call'].includes(action) || (!action && (obj.tool || obj.name)))) {
    const name = String(obj.name ?? obj.tool ?? obj.tool_name ?? '').trim();
    if (!tools.includes(name)) return { ok: false, error: `unknown tool ${JSON.stringify(name)} (tools: ${tools.join(', ')})`, raw };
    let args = obj.args ?? obj.arguments ?? obj.parameters ?? obj.input ?? {};
    if (typeof args === 'string') args = tryParse(args) ?? (args.trim() ? null : {});   // arguments sent as a JSON string
    if (!args || typeof args !== 'object' || Array.isArray(args)) return { ok: false, error: 'tool args must be a JSON object', raw };
    return { ok: true, action: 'tool', name, args, raw };
  }
  if (action === 'navigate') {
    const want = obj.region_id ?? obj.region ?? obj.target ?? obj.room;
    const region = matchRegion(want, validRegions, aliases);
    if (!region) return { ok: false, error: `invalid region ${JSON.stringify(want)}`, raw };
    return { ok: true, action, region, raw };
  }
  if (action === 'answer') {
    let answer = obj.answer ?? obj.response ?? obj.text;
    // an answer written as an object or a number ({"answer":{"text":...}}) is still an answer
    if (answer && typeof answer === 'object') answer = answer.text ?? answer.answer ?? answer.content ?? Object.values(answer).filter((v) => typeof v === 'string' || typeof v === 'number').join(' ');
    if (typeof answer === 'number') answer = String(answer);
    if (typeof answer !== 'string' || !answer.trim()) return { ok: false, error: 'empty answer', raw };
    return { ok: true, action, answer: answer.trim(), raw };
  }
  return { ok: false, error: `unknown action ${JSON.stringify(obj.action)}`, raw };
}
