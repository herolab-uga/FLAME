// Closed-loop embodied reasoning (paper Algorithm 2), run on the main thread:
// memory → prompt → language model → constrained action → planner/sensing in the
// worker → updated belief → … until the model answers or L = 10 steps are spent.
import { parseAction } from './llm/parse.js';
import { TOOL_NAMES } from './prompt.js';

export const L_MAX = 10;
export const embodiedScore = (A, steps, L = L_MAX, lambda = 0.5) => A / (1 + lambda * steps / L);

/**
 * @param o.eng       EngineClient
 * @param o.sid       session id (already created)
 * @param o.question  { id?, text, cf? }  (id → deterministic program for grading)
 * @param o.backend   { name, complete({system,user}) }
 * @param o.onEvent   (event) => void | Promise<void>   (awaited: the UI animates the robot)
 */
export async function runEpisode({ eng, sid, question, backend, fmt = 'full', cap = 160, cfCap = 60, demos = 5, demoSet = 'paper', L = L_MAX, onEvent = () => {}, signal }) {
  const valid = (await eng.call('sessionSnapshot', { sid, withMemory: false })).roomStats.map((r) => r.id);
  let steps = 0, invalid = 0;
  const emit = async (e) => { await onEvent(e); if (signal?.aborted) throw new DOMException('aborted', 'AbortError'); };

  for (let t = 0; t < L; t++) {
    const force = t === L - 1;
    const q = force ? `${question.text}\n(The interaction limit is reached: you must answer now with the current evidence.)` : question.text;
    const prompt = await eng.call('sessionPrompt', { sid, question: q, cf: question.cf ?? null, fmt, cap, cfCap, demos, demoSet });
    await emit({ type: 'prompt', step: t, prompt });
    let reply = await backend.complete(prompt);
    await emit({ type: 'reply', step: t, raw: reply });
    let act = parseAction(reply, valid);
    if (!act.ok) {
      invalid++;
      await emit({ type: 'invalid', step: t, error: act.error });
      const retry = { system: prompt.system, user: `${prompt.user}\nYour previous reply was rejected (${act.error}). VALID_REGIONS: ${valid.join(', ')}. Return exactly one valid JSON action.` };
      reply = await backend.complete(retry);
      await emit({ type: 'reply', step: t, raw: reply, retry: true });
      act = parseAction(reply, valid);
    }
    if (!act.ok) { await emit({ type: 'give-up', step: t, error: act.error }); continue; }
    if (act.action === 'navigate' && !force) {
      steps++;
      const { result, snapshot } = await eng.call('sessionNavigate', { sid, region: act.region, fmt, cap });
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
// FLaME web agent (fine-tuned backend): the same loop with a third action, a call
// to a deterministic belief tool ({"action":"tool","name":...,"args":{...}}).
// Tool calls are executed in the worker, never move the robot and do not count
// as interaction steps; at most `toolCap` per question. Earlier tool results are
// recomputed after every navigation and shown in TOOL_RESULTS.

/**
 * Events (onEvent): prompt {step, prompt} · reply {step, raw, retry?} · invalid {step, error}
 *   · give-up {step, error} · tool {step, name, args, result, calls} · navigate {step, region,
 *   result, snapshot, toolResults} · answer {step, answer, grade, steps, invalid, tools} · limit {steps, invalid, tools}
 */
export async function runToolEpisode({ eng, sid, question, backend, L = L_MAX, toolCap = 4, onEvent = () => {}, signal, fmt = 'compact', cap = 24 }) {
  const valid = (await eng.call('sessionSnapshot', { sid, withMemory: false })).roomStats.map((r) => r.id);
  await eng.call('sessionToolReset', { sid });       // TOOL_RESULTS and the sensing budgets start with the question
  let steps = 0, invalid = 0, tools = 0;
  const emit = async (e) => { await onEvent(e); if (signal?.aborted) throw new DOMException('aborted', 'AbortError'); };
  const check = (act) => (act.ok && act.action === 'tool' && tools >= toolCap
    ? { ok: false, error: `tool budget used (${tools}/${toolCap}): navigate or answer`, raw: act.raw } : act);

  for (let turn = 0; turn < L + toolCap + 2; turn++) {
    const mustAnswer = steps >= L - 1;
    const prompt = await eng.call('sessionAgentPrompt', { sid, question: question.text, mustAnswer });
    await emit({ type: 'prompt', step: steps, prompt });
    let reply = await backend.complete(prompt);
    await emit({ type: 'reply', step: steps, raw: reply });
    let act = check(parseAction(reply, valid, {}, { tools: TOOL_NAMES }));
    if (!act.ok) {
      invalid++;
      await emit({ type: 'invalid', step: steps, error: act.error });
      const retry = { system: prompt.system, user: `${prompt.user}\nYour previous reply was rejected (${act.error}). VALID_REGIONS: ${valid.join(', ')}. Return exactly one valid JSON action.` };
      reply = await backend.complete(retry);
      await emit({ type: 'reply', step: steps, raw: reply, retry: true });
      act = check(parseAction(reply, valid, {}, { tools: TOOL_NAMES }));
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
    const answer = act.action === 'answer' ? act.answer : '(no answer)';
    let grade = null;
    if (question.id) grade = await eng.call('sessionGrade', { sid, qid: question.id, text: answer });
    await emit({ type: 'answer', step: steps, answer, grade, steps, invalid, tools });
    return { answer, grade, steps, invalid, tools };
  }
  await emit({ type: 'limit', steps, invalid, tools });
  return { answer: null, grade: null, steps, invalid, tools };
}
