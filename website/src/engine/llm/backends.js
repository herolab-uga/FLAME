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
//   puter     a hosted model (Qwen3 or Llama 3.3 at OpenRouter) through Puter.js (user-pays: each visitor's free Puter allowance,
//             a temporary guest account is created on the first run). No key, no download.
//   openai    OpenAI's API with the visitor's own key (sent only to api.openai.com, kept in this tab).
//   anthropic Claude through the Anthropic API with the visitor's own key (the @anthropic-ai/sdk client,
//             loaded on demand; the key is sent only to api.anthropic.com and kept in this tab).

// gpu: GPU memory the model needs with the 8,192-token context this page asks for (WebLLM's vram_required_MB for
// 4,096 tokens plus the key-value cache of 4,096 more)
export const GPU_NEED = { '1.5': '1.8 GB', '3': '2.7 GB', '7': '5.4 GB' };
// about: what to expect from the model, in one line under the picker (the base models get the paper's baseline prompt)
export const WEBLLM_MODELS = [
  { id: 'Qwen2.5-3B-Instruct-q4f16_1-MLC', label: 'Qwen2.5 3B', size: '1.7 GB', gpu: GPU_NEED['3'], f16: true, default: true,
    about: 'Not fine-tuned. It gets the paper’s baseline prompt and answers many questions wrongly.' },
  { id: 'Qwen2.5-1.5B-Instruct-q4f16_1-MLC', label: 'Qwen2.5 1.5B', size: '0.9 GB', gpu: GPU_NEED['1.5'], f16: true,
    about: 'Not fine-tuned. The smallest download, for computers with little GPU memory. It answers most questions wrongly.' },
  { id: 'Qwen2.5-7B-Instruct-q4f16_1-MLC', label: 'Qwen2.5 7B', size: '4.3 GB', gpu: GPU_NEED['7'], f16: true,
    about: 'Not fine-tuned. The paper’s Qwen 7B baseline, with the paper’s baseline prompt. It often misreads the memory.' },
  { id: 'Qwen2.5-3B-Instruct-q4f32_1-MLC', label: 'Qwen2.5 3B, no f16', size: '1.7 GB', gpu: '3.5 GB', f16: false,
    about: 'Qwen2.5 3B for GPUs without 16-bit number support. It needs more GPU memory.' },
];

// The authors' rating of each model for this demo, out of 10: a rough guide for choosing a model, not a measured
// score. FLAME_RATING is the paper's FLaME model, for comparison; it does not run on this site. Owner's numbers
// (2026-12-20): FLaME 9, fine-tuned 7B 6, fine-tuned 3B 4, base Qwen2.5 7B 4, every other model 3 to 1.
export const FLAME_RATING = 9;
export const RATINGS = {
  'FLaME-Qwen2.5-7B-Instruct-q4f16_1-MLC': 6,
  'FLaME-Qwen2.5-3B-Instruct-q4f16_1-MLC': 4,
  'Qwen2.5-7B-Instruct-q4f16_1-MLC': 4,
  'Qwen2.5-3B-Instruct-q4f16_1-MLC': 3,
  'Qwen2.5-3B-Instruct-q4f32_1-MLC': 3,
  'Qwen2.5-1.5B-Instruct-q4f16_1-MLC': 2,
  'openrouter:qwen/qwen3-235b-a22b-2507': 3,
  'openrouter:meta-llama/llama-3.3-70b-instruct': 3,
  'openrouter:qwen/qwen3-30b-a3b-instruct-2507': 3,
  '@cf/qwen/qwen3-30b-a3b-fp8': 3,
};
/** A model's rating out of 10 (RATINGS), or null when it has none (your own key or endpoint: any model). */
export const ratingOf = (id) => RATINGS[id] ?? null;
const FLAME_ABOUT = {
  7: 'Fine-tuned on FLaME-Sim. It usually calls the right tool and answers most questions correctly. It needs a strong GPU.',
  3: 'Fine-tuned on FLaME-Sim like the 7B, at a third of the download, so it runs on more computers.',
};

/**
 * Our fine-tuned model (SITE.llm.flame: {url, label, size}): Qwen2.5 fine-tuned on FLaME-Sim expert runs of the
 * tool loop (tools/sft), served as an MLC build that WebLLM's prebuilt Qwen2.5 library runs. It drives the tool
 * loop (runToolEpisode), the one it was trained in. null while no build is published.
 */
export function flameModel(cfg) {
  if (!cfg?.url) return null;
  // the base model and the id follow the size in the build's name (…-3B-…, …-7B-…); 7B when the name has none
  const size = /qwen2\.5-(\d+(?:\.\d+)?)b/i.exec(cfg.url)?.[1] ?? '7';
  return { id: cfg.id ?? `FLaME-Qwen2.5-${size}B-Instruct-q4f16_1-MLC`, label: cfg.label ?? `Qwen2.5 ${size}B fine-tuned on FLaME-Sim`,
    size: cfg.size ?? (size === '7' ? '4.3 GB' : ''), gpu: cfg.gpu ?? GPU_NEED[size] ?? null, f16: true, loop: 'tool', url: cfg.url, base: cfg.base ?? `Qwen2.5-${size}B-Instruct-q4f16_1-MLC`,
    about: cfg.about ?? FLAME_ABOUT[size] ?? null };
}

/** Every published fine-tuned build (SITE.llm.flame: one {url, ...} or a list, first = default), unpublished ones left out. */
export function flameModels(cfg) {
  return (Array.isArray(cfg) ? cfg : [cfg]).map(flameModel).filter(Boolean);
}

export function standinBackend(eng, sid, qid) {
  return {
    name: 'Deterministic stand-in (no LLM)',
    kind: 'standin',
    async complete() { return eng.call('sessionStandin', { sid, qid }); },
  };
}

/** WebGPU capability probe: { ok, f16, reason }. */
export async function probeWebGPU() {
  // reason: why, in a few words the console puts after "This browser cannot run language models on this computer"
  if (typeof navigator === 'undefined' || !navigator.gpu) return { ok: false, reason: 'it has no WebGPU' };
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return { ok: false, reason: 'it found no GPU it can use' };
    return { ok: true, f16: adapter.features.has('shader-f16'), info: adapter.info?.description || adapter.info?.vendor || '' };
  } catch (e) { return { ok: false, reason: `the GPU did not answer: ${String(e?.message ?? e)}` }; }
}

let webllmEngine = null, webllmModel = null;

/** WebLLM's app config with our fine-tuned builds added, each on the prebuilt library of the model it was fine-tuned from. */
function appConfigWith(webllm, records) {
  const pre = webllm.prebuiltAppConfig;
  const extra = records.filter((r) => r?.url).map((r) => {
    const base = pre.model_list.find((m) => m.model_id === r.base);
    if (!base) throw new Error(`This WebLLM version has no library for ${r.base}`);
    return { ...base, model: r.url, model_id: r.id, overrides: { ...(base.overrides ?? {}), context_window_size: 8192 } };
  });
  const ids = new Set(extra.map((m) => m.model_id));
  return { ...pre, model_list: [...pre.model_list.filter((m) => !ids.has(m.model_id)), ...extra] };
}

/** Load (or reuse) an in-browser model. onProgress({progress, text}). */
export async function loadWebLLM(modelId, onProgress = () => {}, record = null) {
  if (webllmEngine && webllmModel === modelId) return webllmEngine;
  const webllm = await import('@mlc-ai/web-llm');
  // the old engine goes first, and is forgotten even if the new one fails to load
  const old = webllmEngine;
  webllmEngine = null; webllmModel = null;
  if (old) { try { await old.unload(); } catch { /* ignore */ } }
  // a model of our own (record.url) runs on the prebuilt WebGPU library of the model it was fine-tuned from
  const appConfig = record?.url ? appConfigWith(webllm, [record]) : null;
  const engine = new webllm.MLCEngine({ initProgressCallback: onProgress, ...(appConfig ? { appConfig } : {}) });
  try { await engine.reload(modelId, { context_window_size: 8192 }); } catch (e) {
    // give the GPU memory of a half-loaded model back before anything else is tried
    try { await engine.unload(); } catch { /* nothing loaded */ }
    throw e;
  }
  webllmEngine = engine; webllmModel = modelId;
  return engine;
}

/**
 * The in-browser models this browser has stored (records: our fine-tuned builds, so their files can be found).
 * drop removes a model's files so the next load downloads it again; dropWeights keeps its small config and library.
 */
export async function webllmStorage(records = []) {
  const webllm = await import('@mlc-ai/web-llm');
  const cfg = appConfigWith(webllm, records);
  const known = (id) => cfg.model_list.some((m) => m.model_id === id);
  return {
    has: async (id) => known(id) && !!(await webllm.hasModelInCache(id, cfg).catch(() => false)),
    drop: async (id) => { if (known(id)) await webllm.deleteModelAllInfoInCache(id, cfg).catch(() => {}); },
    dropWeights: async (id) => { if (known(id)) await webllm.deleteModelInCache(id, cfg).catch(() => {}); },
  };
}

/** Drop the cached engine so the next loadWebLLM builds a fresh one (weights come from the browser's storage). */
export function forgetWebLLM(engineInstance) {
  if (engineInstance && engineInstance !== webllmEngine) return;
  const old = webllmEngine;
  webllmEngine = null; webllmModel = null;
  try { old?.unload?.()?.catch?.(() => {}); } catch { /* already gone */ }
}

// When the GPU device is lost (out of memory, a driver reset, the GPU process restarting), WebLLM unloads the model
// in the middle of the running request. The request then fails on objects that unload deleted, most visibly
// "Cannot pass deleted object as a pointer of type GrammarMatcher", and every later request on that engine fails
// too. These messages all mean: the engine is gone, load it again.
export const ENGINE_LOST = /deleted object|device (was )?lost|device.*lost|device.?removed|device.?hung|model not loaded|not loaded before|has been disposed|already deleted/i;
// the graphics driver reset (Windows: DXGI_ERROR_DEVICE_REMOVED / _HUNG / _RESET, 0x887A0005-7): until the browser has
// restarted its GPU process, requestDevice fails as well
export const GPU_RESET = /device.?removed|device.?hung|device.?reset|0x887A000[5-7]|requestDevice/i;
/** Any sign that the GPU could not run the model: a reset, a lost device or no memory left. */
export const GPU_FAIL = /device.?removed|device.?hung|device.?reset|0x887A000[5-7]|requestDevice|device.*lost|GPU dropped|GPU stopped|out of memory|\boom\b|allocation|max.*buffer/i;
const OUT_OF_MEMORY = /out of memory|\boom\b|allocation|max.*buffer/i;

/**
 * `reload` (optional): async () => a freshly loaded engine. If the GPU drops the model mid-request, the backend
 * reloads it once and repeats the same request, so one GPU reset does not end the visitor's run.
 */
export function webllmBackend(engineInstance, modelId, reload = null) {
  let engine = engineInstance, reloaded = false;
  return {
    name: `${modelId.replace(/-q4f(16|32)_1-MLC/, '')}, in your browser`,
    kind: 'webllm',
    signal: null,   // set by the console: Stop interrupts the generation on the GPU
    async complete(req) {
      for (;;) {
        try { return await this.completeOnce(engine, req); } catch (e) {
          if (e?.name === 'AbortError' || !e?.engineLost) throw e;
          forgetWebLLM(engine);
          if (!reload || reloaded) throw Object.assign(new Error(e.oom
            ? 'The GPU stopped the model, often because it ran out of memory. A smaller model or a hosted model through Puter may work'
            : 'The GPU dropped the model. Press Ask the robot to load it again, or choose a smaller model'), { gpuLost: true });
          reloaded = true;
          engine = await reload();
        }
      }
    },
    async completeOnce(engineInstance, { system, user, schema }) {
      // WebLLM compiles `json_object` with XGrammar's JSON-schema compiler, which takes the schema as a JSON
      // STRING: without one (or with an object) it throws "Cannot pass non-string to std::string" before the
      // first token. The action schema also limits the reply to valid regions.
      const sig = this.signal;
      if (sig?.aborted) throw new DOMException('aborted', 'AbortError');
      const stop = () => { try { engineInstance.interruptGenerate?.(); } catch { /* nothing to stop */ } };
      sig?.addEventListener('abort', stop, { once: true });
      let r;
      try {
        r = await engineInstance.chat.completions.create({
          messages: [{ role: 'system', content: system }, { role: 'user', content: user }],
          temperature: 0, max_tokens: 320,
          response_format: { type: 'json_object', schema: JSON.stringify(schema ?? { type: 'object' }) },
        });
      } catch (e) {
        if (sig?.aborted) throw new DOMException('aborted', 'AbortError');
        const raw = errorText(e);
        if (ENGINE_LOST.test(raw) || OUT_OF_MEMORY.test(raw)) throw Object.assign(new Error(raw), { engineLost: true, oom: OUT_OF_MEMORY.test(raw) });
        throw e;
      } finally { sig?.removeEventListener('abort', stop); }
      if (sig?.aborted) throw new DOMException('aborted', 'AbortError');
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
  { id: 'openrouter:qwen/qwen3-30b-a3b-instruct-2507', label: 'Qwen3 30B A3B Instruct', default: true,
    about: 'Not fine-tuned. It gets the paper’s baseline prompt. It runs online, so it works on any computer.' },
  { id: 'openrouter:meta-llama/llama-3.3-70b-instruct', label: 'Llama 3.3 70B Instruct',
    about: 'Not fine-tuned. The size of the paper’s Llama 70B baseline, with the paper’s baseline prompt.' },
  { id: 'openrouter:qwen/qwen3-235b-a22b-2507', label: 'Qwen3 235B A22B Instruct',
    about: 'Not fine-tuned. The largest model offered here, with the paper’s baseline prompt.' },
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
    name: `${label}, through Puter`,
    kind: 'puter',
    signal: null,
    async complete({ system, user }) {
      let r;
      const sig = this.signal;
      if (sig?.aborted) throw new DOMException('aborted', 'AbortError');
      try {
        const call = puter.ai.chat([{ role: 'system', content: system }, { role: 'user', content: user }],
          { model, temperature: 0, max_tokens: 320, ...(sig ? { signal: sig } : {}) });
        // Puter.js does not stop on the signal: stop waiting for it instead, so Stop ends the run at once
        if (sig) call.catch(() => {});
        r = sig ? await Promise.race([call, new Promise((_, reject) => sig.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')), { once: true }))]) : await call;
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


// ------------------------------------------------------------------ the visitor's own API keys ----

/**
 * Claude models for a visitor's own Anthropic key (current models, claude-api reference of 2026-11).
 * Opus 5.5 first. fallbacks: the model takes the server-side refusal fallback (beta), which re-runs a
 * declined request on a fallback model inside the same call. Haiku 5.5 has none.
 */
export const CLAUDE_MODELS = [
  { id: 'claude-opus-5-5', label: 'Claude Opus 5.5', default: true, fallbacks: true },
  { id: 'claude-sonnet-5-5', label: 'Claude Sonnet 5.5', fallbacks: true },
  { id: 'claude-haiku-5-5', label: 'Claude Haiku 5.5' },
  { id: 'claude-fable-5-2', label: 'Claude Fable 5.2', fallbacks: true },
];

/** Structured outputs need every object closed: an action schema with an open object (tool args) goes without. */
const closedSchema = (s) => (s && !JSON.stringify(s).includes('"additionalProperties":true') ? s : null);

/** An Anthropic API failure in words a visitor can act on. A is the SDK's default export (its error classes). */
export function anthropicErrorText(e, A, label = 'Claude') {
  const raw = errorText(e).replace(/^\d{3}\s+/, '');
  if (A && e instanceof A.AuthenticationError) return 'Anthropic did not accept this API key. Check the key and try again';
  if (A && e instanceof A.PermissionDeniedError) return `This API key may not use ${label}. Choose another Claude model, or check the key`;
  if (A && e instanceof A.NotFoundError) return `${label} is not available to this API key. Choose another Claude model`;
  if (A && e instanceof A.RateLimitError) return 'This API key reached its rate limit. Wait a minute and try again';
  if (A && e instanceof A.BadRequestError) {
    if (/credit balance|billing/i.test(raw)) return 'This API key has no credit left. Add credit in the Claude Console, or choose another model';
    return `Anthropic returned an error (${raw.slice(0, 200).replace(/[.\s]*$/, '')})`;
  }
  if (A && e instanceof A.APIConnectionError) return 'Could not reach api.anthropic.com. Check the connection and try again';
  if (A && e instanceof A.InternalServerError) return 'Claude is busy at the moment. Try again in a minute, or choose another model';
  return `Anthropic returned an error (${raw.slice(0, 200).replace(/[.\s]*$/, '')})`;
}

/**
 * Claude with the visitor's own key, through the official SDK in the browser (dangerouslyAllowBrowser: the key
 * is the visitor's own and goes only to api.anthropic.com). The paper's prompt is the cached system block. The
 * reply is constrained to the action schema with structured outputs. sdk: the SDK module, for tests.
 */
export function anthropicBackend({ apiKey, model }, { sdk = null } = {}) {
  const meta = CLAUDE_MODELS.find((m) => m.id === model);
  const label = meta?.label ?? model;
  let client = null, A = null, plain = false;   // plain: the API turned the schema down once, so send none
  return {
    name: label,
    kind: 'anthropic',
    signal: null,
    async complete({ system, user, schema }) {
      A ??= (sdk ?? await import('@anthropic-ai/sdk')).default;
      client ??= new A({ apiKey, dangerouslyAllowBrowser: true, maxRetries: 2 });
      const send = (format) => client.beta.messages.create({
        model, max_tokens: 16000,
        ...(meta?.fallbacks ? { betas: ['server-side-fallback-2026-07-01'], fallbacks: 'default' } : {}),
        system: [{ type: 'text', text: system, cache_control: { type: 'ephemeral' } }],
        messages: [{ role: 'user', content: user }],
        output_config: { effort: 'medium', ...(format ? { format: { type: 'json_schema', schema: format } } : {}) },
      }, this.signal ? { signal: this.signal } : undefined);
      const format = plain ? null : closedSchema(schema);
      let r;
      try {
        try {
          r = await send(format);
        } catch (e) {
          // a schema the API does not take: the prompt already asks for one JSON action, so go on without it
          if (!(format && e instanceof A.BadRequestError && /schema|output_config|format/i.test(errorText(e)))) throw e;
          plain = true;
          r = await send(null);
        }
      } catch (e) {
        if (e?.name === 'AbortError' || (A.APIUserAbortError && e instanceof A.APIUserAbortError)) throw new DOMException('aborted', 'AbortError');
        throw new Error(anthropicErrorText(e, A, label));
      }
      if (r.stop_reason === 'refusal') throw new Error(`${label} declined this question. Ask it in other words, or choose another model`);
      return (r.content ?? []).filter((b) => b.type === 'text').map((b) => b.text).join('');
    },
  };
}

/** OpenAI models the picker offers first, when the visitor's key lists them. */
export const OPENAI_PREFER = ['gpt-5.5', 'gpt-5.5-mini', 'gpt-5.2', 'gpt-5.1', 'gpt-5', 'gpt-5-mini'];

/** The chat models a visitor's OpenAI key may use, preferred ones first (GET /v1/models). */
export async function listOpenAIModels(apiKey, { fetchFn = fetch } = {}) {
  const res = await fetchFn('https://api.openai.com/v1/models', { headers: { Authorization: `Bearer ${apiKey}` } });
  if (!res.ok) throw new Error(res.status === 401 ? 'OpenAI did not accept this API key' : `OpenAI returned ${res.status}`);
  const j = await res.json();
  const ids = (j.data ?? []).map((m) => m.id).filter((id) => /^(gpt-[5-9]|o[1-9])/.test(id) && !/audio|realtime|transcribe|tts|image|search|embed|codex|instruct|research|computer|chat-latest/.test(id));
  const rank = (id) => { const i = OPENAI_PREFER.indexOf(id); return i < 0 ? OPENAI_PREFER.length : i; };
  return ids.sort((a, b) => rank(a) - rank(b) || b.localeCompare(a));
}

/** An OpenAI API failure in words a visitor can act on. */
export function openaiErrorText(status, body, model) {
  const err = body?.error ?? {}, raw = String(err.message ?? '').replace(/[.\s]*$/, '');
  if (status === 401) return 'OpenAI did not accept this API key. Check the key and try again';
  if (status === 404 || err.code === 'model_not_found') return `This API key cannot use ${model}. Choose another model in the list`;
  if (status === 429 && /quota|billing/i.test(`${err.code} ${raw}`)) return 'This OpenAI key has no credit left. Add credit in the OpenAI dashboard, or choose another model';
  if (status === 429) return 'This API key reached its rate limit. Wait a minute and try again';
  if (status >= 500) return 'OpenAI is busy at the moment. Try again in a minute, or choose another model';
  return `OpenAI returned ${status}${raw ? ` (${raw.slice(0, 200)})` : ''}`;
}

/**
 * OpenAI's chat completions with the visitor's own key, straight from the browser to api.openai.com. JSON mode
 * keeps the reply to one JSON action. Reasoning models count their thinking in max_completion_tokens and take
 * only the default temperature, so neither max_tokens nor temperature is sent.
 */
export function openaiBackend({ apiKey, model }, { fetchFn = fetch } = {}) {
  return {
    name: model,
    kind: 'openai',
    signal: null,
    async complete({ system, user }) {
      let res;
      try {
        res = await fetchFn('https://api.openai.com/v1/chat/completions', {
          method: 'POST', signal: this.signal ?? undefined,
          headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${apiKey}` },
          body: JSON.stringify({ model, messages: [{ role: 'system', content: system }, { role: 'user', content: user }], response_format: { type: 'json_object' }, max_completion_tokens: 8000 }),
        });
      } catch (e) {
        if (e?.name !== 'AbortError' && fetchFailed(e)) throw new Error('Could not reach api.openai.com. Check the connection and try again');
        throw e;
      }
      if (!res.ok) throw new Error(openaiErrorText(res.status, await res.json().catch(() => null), model));
      const j = await res.json();
      return j.choices?.[0]?.message?.content ?? '';
    },
  };
}
