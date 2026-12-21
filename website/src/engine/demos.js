// Worked examples for language models that were not fine-tuned in the tool loop (in-context learning).
//
// The bank (public/assets/data/agent-demos.json, built by tools/sft/demo_bank.mjs) holds expert runs of the
// site's own tool loop in FLaME-Sim TRAINING homes only: our laboratory and every test home stay out, as for
// the fine-tuned model. Each run is short: the question, then every action with the tool results it produced,
// then the answer. For a new question the examples whose question kind reads most like it are chosen (BM25
// over the training phrasings of each kind), so the model sees how a question of that kind is solved: which
// tool to call, when to navigate, how the answer names the room and the number.

// function words only: question words (where, how many, which, why, if, here, than) tell the kinds apart
const STOP = new Set(('a an the of in on at to for from by with and or is are was be been am do does did it its this that these '
  + 'those i me my we our you your what can could would should will please tell show give any some just only very also so as '
  + 'about into robot').split(' '));

/** Words of a question: lower case, a numbered room as one word (roomid, unlike "this room"), numbers as #, short stems, no stop words. */
export function words(text) {
  return String(text).toLowerCase().replace(/\broom[ _]?\d+\b/g, ' roomid ').replace(/[−–-]?\d+([.,]\d+)?/g, ' # ').split(/[^a-z#]+/)
    .filter((w) => w && !STOP.has(w))
    .map((w) => (w.length > 5 && w.endsWith('ing') ? w.slice(0, -3) : w.length > 4 && w.endsWith('ed') ? w.slice(0, -2) : w.length > 3 && w.endsWith('s') && !w.endsWith('ss') ? w.slice(0, -1) : w));
}

/** BM25 index over every phrasing of every question kind in the bank. */
function index(bank) {
  if (bank._ix) return bank._ix;
  const docs = [];
  for (const [key, list] of Object.entries(bank.keys)) for (const t of list) docs.push({ key, w: words(t) });
  const df = new Map();
  for (const d of docs) for (const w of new Set(d.w)) df.set(w, (df.get(w) ?? 0) + 1);
  const N = docs.length, avg = docs.reduce((a, d) => a + d.w.length, 0) / Math.max(1, N);
  const idf = (w) => Math.log(1 + (N - (df.get(w) ?? 0) + 0.5) / ((df.get(w) ?? 0) + 0.5));
  return (bank._ix = { docs, idf, avg });
}

/** Question kinds ranked by how closely their phrasings read like `question`: [{ key, score }]. */
export function rankKinds(question, bank) {
  const { docs, idf, avg } = index(bank), q = [...new Set(words(question))], best = new Map();
  for (const d of docs) {
    const tf = new Map(); for (const w of d.w) tf.set(w, (tf.get(w) ?? 0) + 1);
    let s = 0;
    for (const w of q) { const f = tf.get(w); if (f) s += idf(w) * (f * 2.2) / (f + 1.2 * (0.25 + 0.75 * d.w.length / avg)); }
    if (s > (best.get(d.key) ?? 0)) best.set(d.key, s);
  }
  return [...best].map(([key, score]) => ({ key, score })).sort((a, b) => b.score - a.score);
}

const MOVES = /"action":"(navigate|go_to)"/;

/** One worked example as prompt text. */
export const renderDemo = (d) => d.trace.join('\n');

/**
 * Up to k worked examples for `question`, from the k question kinds that read most like it, each in the
 * setting of the question (fixed evidence or not) when the bank has one. Returns rendered strings.
 * only: a list of question kinds; a question gets examples only when the kind that reads most like it is one of
 *   them, and only examples of those kinds (the fine-tuned model is shown only the skills it was not trained on).
 */
export function selectDemos(question, bank, { k = 2, fixed = false, minScore = 1, only = null } = {}) {
  if (!bank?.demos?.length || !question) return [];
  const ranked = rankKinds(question, bank);
  if (only && !only.includes(ranked[0]?.key)) return [];
  const out = [];
  for (const { key, score } of ranked) {
    if (out.length >= k || score < minScore) break;
    if (only && !only.includes(key)) continue;
    const of = bank.demos.filter((d) => d.key === key);
    // with fixed evidence, an example of the other setting is used only when it never moves the robot
    const d = of.find((x) => x.fixed === !!fixed) ?? (fixed ? of.find((x) => !MOVES.test(renderDemo(x))) : of[0]);
    if (d) out.push(renderDemo(d));
  }
  return out;
}
