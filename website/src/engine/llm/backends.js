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
//   hosted    the project's own OpenAI-compatible endpoint (SITE.llm.hosted, e.g. the
//             Cloudflare Worker in tools/llm-proxy running Qwen on Workers AI). No key in the page.
//   puter     a hosted Qwen through Puter.js (user-pays: each visitor's free Puter allowance,
//             a temporary guest account is created on the first run). No key, no download.

export const WEBLLM_MODELS = [
  { id: 'Qwen2.5-3B-Instruct-q4f16_1-MLC', label: 'Qwen2.5 3B', size: '2.0 GB', f16: true, default: true },
  { id: 'Qwen2.5-1.5B-Instruct-q4f16_1-MLC', label: 'Qwen2.5 1.5B', size: '1.1 GB', f16: true },
  { id: 'Qwen2.5-7B-Instruct-q4f16_1-MLC', label: 'Qwen2.5 7B', size: '5.1 GB', f16: true },
  { id: 'Qwen2.5-3B-Instruct-q4f32_1-MLC', label: 'Qwen2.5 3B, no f16', size: '2.5 GB', f16: false },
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
  if (typeof navigator === 'undefined' || !navigator.gpu) return { ok: false, reason: 'This browser has no WebGPU, so the in-browser model cannot run here. Use a recent Chrome or Edge on a computer with a GPU, or choose another model.' };
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return { ok: false, reason: 'This browser found no WebGPU adapter, so the in-browser model cannot run here. Choose another model.' };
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
    async complete({ system, user, schema }) {
      // WebLLM compiles `json_object` with XGrammar's JSON-schema compiler, which takes the schema as a JSON
      // STRING: without one (or with an object) it throws "Cannot pass non-string to std::string" before the
      // first token. The action schema also limits the reply to valid regions.
      let r;
      try {
        r = await engineInstance.chat.completions.create({
          messages: [{ role: 'system', content: system }, { role: 'user', content: user }],
          temperature: 0, max_tokens: 320,
          response_format: { type: 'json_object', schema: JSON.stringify(schema ?? { type: 'object' }) },
        });
      } catch (e) {
        if (/device.*lost|out of memory|\boom\b|allocation/i.test(errorText(e))) throw new Error('The GPU stopped the model, often because it ran out of memory. A smaller model or Qwen online may work');
        throw e;
      }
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
      let res;
      try {
        res = await fetch(`${base}/chat/completions`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}) },
          body: JSON.stringify({ model, temperature: 0, max_tokens: 320, messages: [{ role: 'system', content: system }, { role: 'user', content: user }] }),
        });
      } catch (e) {
        if (fetchFailed(e)) throw new Error('Could not reach the endpoint. Check the URL, and check that the server accepts requests from this page (CORS)');
        throw e;
      }
      if (!res.ok) {
        const why = await res.json().then((j) => errorText(j?.error ?? j), () => '');
        throw new Error(`The endpoint returned ${res.status}${why && why !== 'Unknown error' ? ` (${why.slice(0, 160).replace(/[.\s]*$/, '')})` : ''}${res.status === 401 || res.status === 403 ? '. Check the API key' : res.status === 404 ? '. Check the URL and the model name' : ''}`);
      }
      const j = await res.json();
      return j.choices?.[0]?.message?.content ?? '';
    },
  };
}


/** Text of a chat reply in the shapes the hosted backends return. */
export function replyText(r) {
  if (r == null) return '';
  if (typeof r === 'string') return r;
  const c = r.message?.content ?? r.choices?.[0]?.message?.content ?? r.text ?? r.response;
  if (Array.isArray(c)) return c.map((b) => (typeof b === 'string' ? b : b?.text ?? '')).join('');
  return typeof c === 'string' ? c : String(c ?? '');
}

/** Qwen3 models may wrap a reasoning trace in <think> tags; the action parser needs the rest. */
export const stripThink = (t) => String(t).replace(/<think>[\s\S]*?<\/think>/g, '').replace(/^[\s\S]*<\/think>/, '').trim();

/**
 * Hosted models offered through Puter. Puter renames and drops models, so these canonical ids were checked
 * against https://api.puter.com/puterai/chat/models/details on 2026-12-17 (two older ids had gone).
 * Check them again before a release. Llama 3.3 70B has the size of the paper's Llama 70B baseline.
 */
export const PUTER_MODELS = [
  { id: 'openrouter:qwen/qwen3-30b-a3b-instruct-2507', label: 'Qwen3 30B A3B Instruct', default: true },
  { id: 'openrouter:meta-llama/llama-3.3-70b-instruct', label: 'Llama 3.3 70B Instruct' },
  { id: 'openrouter:qwen/qwen3-235b-a22b-2507', label: 'Qwen3 235B A22B Instruct' },
];

/** Any thrown value (an Error, a string, or Puter's { error: { message } } object) as readable text. */
export function errorText(e) {
  if (e == null) return 'Unknown error';
  if (typeof e === 'string') return e;
  const m = e.message ?? e.error?.message ?? (typeof e.error === 'string' ? e.error : null) ?? e.statusText;
  if (m) return String(m);
  try { return JSON.stringify(e).slice(0, 200); } catch { return String(e); }
}

/** A Puter failure in words a visitor can act on (the console adds how to try again). */
export function puterErrorText(e) {
  const raw = errorText(e), t = `${raw} ${e?.error?.code ?? e?.code ?? ''}`.toLowerCase();
  if (/insufficient|funds|quota|usage limit|rate limit|credit|allowance/.test(t)) return 'Your free Puter allowance is used up for now. Choose another model, or come back later';
  if (/model/.test(t) && /not found|unknown|unavailable|invalid|not supported|no such|does not exist/.test(t)) return 'Puter does not offer this model at the moment. Choose another model in the list';
  if (/unauthori[sz]ed|forbidden|not signed|sign in|auth|401|403/.test(t)) return 'Puter asked you to sign in again. Allow its pop-up window and try again';
  return `Puter returned an error (${raw.replace(/[.\s]*$/, '')})`;
}

/** fetch() rejects with a TypeError when the server is down, the URL is wrong or CORS blocks the page. */
const fetchFailed = (e) => e?.name === 'TypeError' || /failed to fetch|networkerror|load failed/i.test(errorText(e));

let puterP = null;
/** Load Puter.js on demand (never on page load: it contacts puter.com). */
export function loadPuter() {
  if (typeof window === 'undefined') return Promise.reject(new Error('Puter.js needs a browser.'));
  if (window.puter?.ai) return Promise.resolve(window.puter);
  puterP ??= new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = 'https://js.puter.com/v2/'; s.async = true;
    s.onload = () => (window.puter?.ai ? resolve(window.puter) : reject(new Error('Puter.js loaded without its AI module.')));
    s.onerror = () => { puterP = null; s.remove(); reject(new Error('Could not load Puter.js. A content blocker or the network may block js.puter.com.')); };
    document.head.append(s);
  });
  return puterP;
}

export function puterBackend(puter, model) {
  const label = PUTER_MODELS.find((m) => m.id === model)?.label.replace(/ \(.*\)$/, '') ?? model;
  return {
    name: `${label}, hosted`,
    kind: 'puter',
    signal: null,
    async complete({ system, user }) {
      let r;
      try {
        r = await puter.ai.chat([{ role: 'system', content: system }, { role: 'user', content: user }],
          { model, temperature: 0, max_tokens: 320, ...(this.signal ? { signal: this.signal } : {}) });
      } catch (e) {
        if (e?.name === 'AbortError') throw e;
        throw new Error(puterErrorText(e));
      }
      if (r && r.success === false) throw new Error(puterErrorText(r));
      return stripThink(replyText(r));
    },
  };
}

const wait = (ms, signal) => new Promise((resolve, reject) => {
  const t = setTimeout(resolve, ms);
  signal?.addEventListener('abort', () => { clearTimeout(t); reject(new DOMException('aborted', 'AbortError')); }, { once: true });
});

/** The project's hosted endpoint: OpenAI-compatible, no key in the page, retries briefly when busy. */
export function hostedBackend({ url, model, label }, onWait = () => {}) {
  const base = url.replace(/\/+$/, '');
  return {
    name: `${label || model}, hosted`,
    kind: 'hosted',
    signal: null,
    async complete({ system, user }) {
      for (let attempt = 0; ; attempt++) {
        let res;
        try {
          res = await fetch(`${base}/chat/completions`, {
            method: 'POST', signal: this.signal ?? undefined,
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ model, temperature: 0, max_tokens: 320, messages: [{ role: 'system', content: system }, { role: 'user', content: user }] }),
          });
        } catch (e) {
          if (e?.name !== 'AbortError' && fetchFailed(e)) throw new Error('Could not reach the hosted model. Check your connection, or choose another model');
          throw e;
        }
        if (res.ok) return stripThink(replyText(await res.json()));
        if ((res.status === 429 || res.status === 503) && attempt < 2) {
          const s = Math.min(30, +res.headers.get('retry-after') || 8 * (attempt + 1));
          onWait(s); await wait(s * 1000, this.signal);
          continue;
        }
        const msg = res.status === 429 ? 'The hosted model is busy or its free daily quota is used up. Try again later, or choose another model.' : `The hosted model returned ${res.status}.`;
        throw new Error(msg);
      }
    },
  };
}
