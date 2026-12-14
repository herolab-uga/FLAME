// Language-model backends for the closed loop. All return raw text that goes
// through the same constrained-action parser.
//
//   standin   deterministic stand-in (NO language model): question-restricted
//             greedy information gain, then the belief-grounded answer program.
//   webllm    a base Qwen running in the visitor's browser on WebGPU (MLC WebLLM).
//             It reads FLaME's textual memory descriptors; it is NOT the paper's
//             fine-tuned model with a learned memory adapter.
//   claude    Claude through the claude.ai artifact viewer's `sample` capability (only when the
//             page is opened there): in-context learning with FLaME's prompt, not fine-tuned.
//   endpoint  any OpenAI-compatible chat endpoint (e.g. a vLLM server hosting a
//             FLaME checkpoint). The key, if any, stays in this tab's sessionStorage.

export const WEBLLM_MODELS = [
  { id: 'Qwen2.5-3B-Instruct-q4f16_1-MLC', label: 'Qwen2.5-3B-Instruct', size: '≈2.0 GB', f16: true, default: true },
  { id: 'Qwen2.5-1.5B-Instruct-q4f16_1-MLC', label: 'Qwen2.5-1.5B-Instruct', size: '≈1.1 GB', f16: true },
  { id: 'Qwen2.5-7B-Instruct-q4f16_1-MLC', label: 'Qwen2.5-7B-Instruct (paper backbone family)', size: '≈5.1 GB', f16: true },
  { id: 'Qwen2.5-3B-Instruct-q4f32_1-MLC', label: 'Qwen2.5-3B-Instruct (no shader-f16)', size: '≈2.5 GB', f16: false },
];

export function standinBackend(eng, sid, qid) {
  return {
    name: 'Deterministic stand-in (no LLM)',
    kind: 'standin',
    async complete() { return eng.call('sessionStandin', { sid, qid }); },
  };
}

/** WebGPU capability probe: { ok, f16, reason }. */
export async function probeWebGPU() {
  if (typeof navigator === 'undefined' || !navigator.gpu) return { ok: false, reason: 'This browser has no WebGPU (use a recent Chrome or Edge on a machine with a GPU).' };
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return { ok: false, reason: 'No WebGPU adapter available.' };
    return { ok: true, f16: adapter.features.has('shader-f16'), info: adapter.info?.description || adapter.info?.vendor || '' };
  } catch (e) { return { ok: false, reason: String(e) }; }
}

let webllmEngine = null, webllmModel = null;

/** Load (or reuse) an in-browser model. onProgress({progress, text}). */
export async function loadWebLLM(modelId, onProgress = () => {}) {
  if (webllmEngine && webllmModel === modelId) return webllmEngine;
  const webllm = await import('@mlc-ai/web-llm');
  if (webllmEngine) { try { await webllmEngine.unload(); } catch { /* ignore */ } }
  webllmEngine = await webllm.CreateMLCEngine(modelId, { initProgressCallback: onProgress }, { context_window_size: 8192 });
  webllmModel = modelId;
  return webllmEngine;
}

export function webllmBackend(engineInstance, modelId) {
  return {
    name: `${modelId.replace(/-q4f(16|32)_1-MLC/, '')}, in your browser`,
    kind: 'webllm',
    async complete({ system, user }) {
      const r = await engineInstance.chat.completions.create({
        messages: [{ role: 'system', content: system }, { role: 'user', content: user }],
        temperature: 0, max_tokens: 320, response_format: { type: 'json_object' },
      });
      return r.choices[0].message.content;
    },
  };
}

/** The viewer's Claude, or null outside the claude.ai artifact viewer (or if the viewer says no). */
export async function claudeSample() {
  const api = typeof window !== 'undefined' && window.claude && typeof window.claude.use === 'function' ? window.claude : null;
  if (!api) return null;
  try { return await api.use('sample'); } catch { return null; }
}
export const claudeAvailable = () => typeof window !== 'undefined' && !!window.claude && typeof window.claude.use === 'function';

export function claudeBackend(sample) {
  return {
    name: 'Claude, in-context',
    kind: 'claude',
    async complete({ system, user }) {
      const r = await sample([{ role: 'user', content: `${system}\n\n${user}` }], { cache: false });
      return r.text;
    },
  };
}

export function endpointBackend({ url, model, apiKey }) {
  const base = url.replace(/\/+$/, '');
  return {
    name: `${model}, ${new URL(base).host}`,
    kind: 'endpoint',
    async complete({ system, user }) {
      const res = await fetch(`${base}/chat/completions`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}) },
        body: JSON.stringify({ model, temperature: 0, max_tokens: 320, messages: [{ role: 'system', content: system }, { role: 'user', content: user }] }),
      });
      if (!res.ok) throw new Error(`endpoint returned ${res.status}`);
      const j = await res.json();
      return j.choices?.[0]?.message?.content ?? '';
    },
  };
}
