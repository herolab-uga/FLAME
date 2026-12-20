// Closed-loop embodied reasoning (paper Algorithm 2), run on the main thread:
// memory → prompt → language model → constrained action → planner/sensing in the
// worker → updated belief → … until the model answers or L = 10 steps are spent.
import { parseAction } from './llm/parse.js';
import { TOOL_NAMES, actionSchema, MEASURE_FIRST_NOTE, FIXED_EVIDENCE_NOTE, DBM_NOTE } from './prompt.js';

export const L_MAX = 10;

/**
 * The re-prompt after a rejected reply teaches in context: it says what was wrong and shows each action that is
 * allowed at this point once, as a complete JSON example with a real region id, so a model that wrote prose, a
 * label instead of an id or a forbidden action sees exactly what to write.
 * @param allow { tool, navigate, goTo, answer } the actions allowed now
 */
export function retryNote(error, valid, allow = {}, tools = []) {
  const r = valid[0] ?? 'Room_1', ex = [];
  if (allow.tool) ex.push(`{"action":"tool","name":"${tools.includes('room_stats') ? 'room_stats' : tools[0]}","args":{"room":"${r}"}}`);
  if (allow.navigate) ex.push(`{"action":"navigate","region_id":"${r}"}`);
  if (allow.goTo) ex.push(`{"action":"go_to","target":"${r}"}`);
  if (allow.answer) ex.push('{"action":"answer","answer":"<the answer in one or two sentences>"}');
  const why = /region|target/.test(error) ? ` Region ids are written exactly as in VALID_REGIONS (${r}), without the room's name.`
    : /unknown tool/.test(error) ? ` The tools are ${tools.join(', ')}.`
    : /JSON/.test(error) ? ' Write only the JSON object, with no text before or after it.' : '';
  // the region list only where an allowed action takes a region (an answer-only retry must not invite a move)
  const regions = allow.tool || allow.navigate || allow.goTo ? `\nVALID_REGIONS: ${valid.join(', ')}` : '';
  return `Your previous reply was rejected (${error}).${why} Reply with exactly one JSON object in one of these ${ex.length > 1 ? 'forms' : 'form'}:\n${ex.join('\n')}${regions}`;
}
export const embodiedScore = (A, steps, L = L_MAX, lambda = 0.5) => A / (1 + lambda * steps / L);

/**
 * @param o.eng       EngineClient
 * @param o.sid       session id (already created)
 * @param o.question  { id?, text, cf? }  (id → deterministic program for grading)
 * @param o.backend   { name, complete({system,user}) }
 * @param o.onEvent   (event) => void | Promise<void>   (awaited: the UI animates the robot)
 * @param o.measureFirst  while the robot has no readings at all, the model may only navigate (it still picks
 *                    where): the schema drops the answer branch, the question carries MEASURE_FIRST_NOTE and an
 *                    answer is rejected like an invalid action. Off by default (the paper's loop).
 * @param o.navigate  false: the paper's fixed-evidence setting. The robot does not move: one step, the schema
 *                    has only the answer branch, the question carries FIXED_EVIDENCE_NOTE and a navigate
 *                    reply is rejected like an invalid action.
 * @param o.dbmNote   adds DBM_NOTE (dBm values closer to zero are stronger) to the question at every step.
 *                    Off by default (the paper's prompt).
 */
export async function runEpisode({ eng, sid, question, backend, fmt = 'full', cap = 160, cfCap = 60, demos = 5, demoSet = 'paper', budget = null, measureFirst = false, navigate = true, dbmNote = false, L = L_MAX, onEvent = () => {}, signal }) {
  // a new question starts its own step limit and travel distance (engines without sessionBegin keep one count)
  const snap0 = await eng.call('sessionBegin', { sid }).catch(() => eng.call('sessionSnapshot', { sid, withMemory: false }));
  const valid = snap0.roomStats.map((r) => r.id);
  const fixed = !navigate;
  if (fixed) L = 1;
  const schema = actionSchema(valid, { navigate: !fixed });   // constrained decoding where the backend supports it
  const navOnly = actionSchema(valid, { answer: false });
  let readings = snap0.nReadings ?? Infinity;   // an engine that does not report it never triggers measureFirst
  let steps = 0, invalid = 0;
  const emit = async (e) => { await onEvent(e); if (signal?.aborted) throw new DOMException('aborted', 'AbortError'); };

  for (let t = 0; t < L; t++) {
    const force = t === L - 1;
    const must = measureFirst && !force && !fixed && readings === 0;
    const note = fixed ? FIXED_EVIDENCE_NOTE : force ? '(The interaction limit is reached: you must answer now with the current evidence.)' : must ? MEASURE_FIRST_NOTE : '';
    const notes = [note, dbmNote ? DBM_NOTE : ''].filter(Boolean).join('\n');
    const q = notes ? `${question.text}\n${notes}` : question.text;
    const sch = must ? navOnly : schema;
    const parse = (text) => {
      const a = parseAction(text, valid);
      if (fixed && a.ok && a.action === 'navigate') return { ok: false, error: 'the robot cannot move in this setting', raw: a.raw };
      return must && a.ok && a.action === 'answer' ? { ok: false, error: 'it answered before taking any measurement', raw: a.raw } : a;
    };
    const prompt = await eng.call('sessionPrompt', { sid, question: q, cf: question.cf ?? null, fmt, cap, cfCap, demos, demoSet, budget });
    await emit({ type: 'prompt', step: t, prompt });
    let reply = await backend.complete({ ...prompt, schema: sch });
    await emit({ type: 'reply', step: t, raw: reply });
    let act = parse(reply);
    if (!act.ok) {
      invalid++;
      await emit({ type: 'invalid', step: t, error: act.error });
      const retry = { system: prompt.system, user: `${prompt.user}\n${retryNote(act.error, valid, { navigate: !fixed && !force, answer: !must })}`, schema: sch };
      reply = await backend.complete(retry);
      await emit({ type: 'reply', step: t, raw: reply, retry: true });
      act = parse(reply);
    }
    if (!act.ok) { await emit({ type: 'give-up', step: t, error: act.error }); continue; }
    if (act.action === 'navigate' && !force) {
      steps++;
      const { result, snapshot } = await eng.call('sessionNavigate', { sid, region: act.region, fmt, cap });
      if (snapshot?.nReadings != null) readings = snapshot.nReadings;
      await emit({ type: 'navigate', step: t, region: act.region, result, snapshot });
      continue;
    }
    const answer = act.action === 'answer' ? act.answer : '(no answer)';
    let grade = null;
    if (question.id) grade = await eng.call('sessionGrade', { sid, qid: question.id, text: answer });
    await emit({ type: 'answer', step: t, answer, grade, steps, invalid });
    return { answer, grade, steps, invalid };
  }
  await emit({ type: 'limit', steps, invalid });
  return { answer: null, grade: null, steps, invalid };
}

// ---------------------------------------------------------------------------
// FLaME web agent (fine-tuned backend): the same loop with two more actions, a call
// to a deterministic belief or scene tool ({"action":"tool","name":...,"args":{...}})
// and go_to ({"action":"go_to","target":...}), which drives to a region, an object or
// the estimated router and stops, without navigate's sensing sweep.
// Tool calls are executed in the worker, never move the robot and do not count
// as interaction steps; at most `toolCap` per question. A go_to counts as a step.
// Earlier tool results are recomputed after every move and shown in TOOL_RESULTS.

/**
 * Events (onEvent): prompt {step, prompt} · reply {step, raw, retry?} · invalid {step, error}
 *   · give-up {step, error} · tool {step, name, args, result, calls} · navigate {step, region,
 *   result, snapshot, toolResults, goTo?, target?} (a go_to has goTo true; region = where the robot
 *   stopped) · answer {step, answer, grade, steps, invalid, tools} · limit {steps, invalid, tools}
 * demos: worked examples (rendered strings, src/engine/demos.js) put before the question in every prompt, for a
 *   model that was not fine-tuned in this loop. The fine-tuned model runs without them, as it was trained.
 */
export async function runToolEpisode({ eng, sid, question, backend, L = L_MAX, toolCap = 4, navigate = true, onEvent = () => {}, signal, fmt = 'compact', cap = 24, demos = null }) {
  // a new question starts its own step limit and travel distance (engines without sessionBegin keep one count)
  const snap0 = await eng.call('sessionBegin', { sid }).catch(() => eng.call('sessionSnapshot', { sid, withMemory: false }));
  const valid = snap0.roomStats.map((r) => r.id);
  await eng.call('sessionToolReset', { sid });       // TOOL_RESULTS and the sensing budgets start with the question
  // fixed evidence (navigate false): the robot does not move, the model may call tools and then answers
  const fixed = !navigate;
  const goTo = [...valid, ...(snap0.objectIds ?? []), 'router'];
  const schema = actionSchema(valid, { tools: TOOL_NAMES, navigate: !fixed, goTo });
  const text = fixed ? `${question.text}\n${FIXED_EVIDENCE_NOTE}` : question.text;
  const opts = { tools: TOOL_NAMES, goTo: fixed ? null : goTo };
  let steps = 0, invalid = 0, tools = 0;
  const emit = async (e) => { await onEvent(e); if (signal?.aborted) throw new DOMException('aborted', 'AbortError'); };
  const check = (act) => (act.ok && act.action === 'tool' && tools >= toolCap
    ? { ok: false, error: `tool budget used (${tools}/${toolCap}): ${fixed ? 'answer now' : 'navigate or answer'}`, raw: act.raw }
    : fixed && act.ok && (act.action === 'navigate' || act.action === 'go_to') ? { ok: false, error: 'the robot cannot move in this setting', raw: act.raw } : act);

  for (let turn = 0; turn < L + toolCap + 2; turn++) {
    const mustAnswer = fixed ? tools >= toolCap : steps >= L - 1;
    const prompt = await eng.call('sessionAgentPrompt', { sid, question: text, mustAnswer, demos });
    await emit({ type: 'prompt', step: steps, prompt });
    let reply = await backend.complete({ ...prompt, schema });
    await emit({ type: 'reply', step: steps, raw: reply });
    let act = check(parseAction(reply, valid, {}, opts));
    if (!act.ok) {
      invalid++;
      await emit({ type: 'invalid', step: steps, error: act.error });
      const allow = { tool: !mustAnswer && tools < toolCap, navigate: !fixed && !mustAnswer, goTo: !fixed && !mustAnswer, answer: true };
      const retry = { system: prompt.system, user: `${prompt.user}\n${retryNote(act.error, valid, allow, TOOL_NAMES)}`, schema };
      reply = await backend.complete(retry);
      await emit({ type: 'reply', step: steps, raw: reply, retry: true });
      act = check(parseAction(reply, valid, {}, opts));
    }
    if (!act.ok) { await emit({ type: 'give-up', step: steps, error: act.error }); if (mustAnswer) break; continue; }
    if (act.action === 'tool' && !mustAnswer) {
      tools++;
      const r = await eng.call('sessionTool', { sid, name: act.name, args: act.args });
      await emit({ type: 'tool', step: steps, name: r.name, args: r.args, result: r.result, calls: tools });
      continue;
    }
    if (act.action === 'navigate' && !mustAnswer) {
      steps++;
      const { result, snapshot, toolResults } = await eng.call('sessionAgentNavigate', { sid, region: act.region, fmt, cap });
      await emit({ type: 'navigate', step: steps - 1, region: act.region, result, snapshot, toolResults });
      continue;
    }
    if (act.action === 'go_to' && !mustAnswer) {
      steps++;
      const { result, snapshot, toolResults } = await eng.call('sessionAgentGoTo', { sid, target: act.target, fmt, cap });
      await emit({ type: 'navigate', goTo: true, target: act.target, step: steps - 1, region: result.region, result, snapshot, toolResults });
      continue;
    }
    const answer = act.action === 'answer' ? act.answer : '(no answer)';
    let grade = null;
    if (question.id) grade = await eng.call('sessionGrade', { sid, qid: question.id, text: answer });
    await emit({ type: 'answer', step: steps, answer, grade, steps, invalid, tools });
    return { answer, grade, steps, invalid, tools };
  }
  await emit({ type: 'limit', steps, invalid, tools });
  return { answer: null, grade: null, steps, invalid, tools };
}
