// AgentConsole: question input, LLM backend picker and the live log of interaction steps.
// Visualisation is delegated to the host page through callbacks, so the same console
// drives the 3-D twin in V3, the inline demo in V1 and the explorable in V2.
import { h, icon, esc, jsonHTML, fmt, sleep, keepFocus, rovingKeys } from './dom.js';
import { runEpisode, runToolEpisode, embodiedScore } from '../engine/agent.js';
import { standinBackend, webllmBackend, endpointBackend, claudeBackend, claudeSample, claudeAvailable, loadWebLLM, probeWebGPU, WEBLLM_MODELS, flameModels, hostedBackend, puterBackend, loadPuter, PUTER_MODELS, errorText, GPU_RESET, GPU_FAIL, openaiBackend, listOpenAIModels, anthropicBackend, CLAUDE_MODELS } from '../engine/llm/backends.js';
import { newSessionId } from '../engine/client.js';
import { parseWhatIf, isWhatIf } from '../engine/interventions.js';
import { CATEGORY_TEXT } from '../shared/paper.js';
import { TOKEN_COLORS } from './fieldmap.js';
import { track } from '../shared/track.js';
import { loadJSON } from '../engine/assets.js';
import { selectDemos } from '../engine/demos.js';

/** Worked examples for the models that were not fine-tuned (src/engine/demos.js), fetched once. */
let demoBankP = null;
const demoBank = () => (demoBankP ??= loadJSON('data/agent-demos.json').catch(() => { demoBankP = null; return null; }));

const CAT_ORDER = ['Descriptive', 'Spatial', 'Quantitative', 'Uncertainty', 'Explanatory', 'Physics', 'Counterfactual'];

/** Room ids as people write them (Room_2 -> Room 2); other values pass through. */
const roomName = (v) => String(v).replace(/\bRoom_(\d+)\b/g, 'Room $1');

/**
 * An intervention for the log, with the verbs of the paper's intervention classes (Table 2: move source, add
 * source, remove source, change power, change path loss, open door, close door, change material, add barrier).
 * The engine's describeIntervention keeps its own wording, which the prompts and tools use.
 */
export function interventionText(e, world) {
  const room = (id) => { const r = world?.rooms?.find((x) => x.id === id); return r ? `${roomName(r.id)}${r.name && r.name !== r.id ? ` (${r.name.charAt(0).toUpperCase()}${r.name.slice(1)})` : ''}` : roomName(id); };
  const at = (xy) => `(${xy[0].toFixed(1)}, ${xy[1].toFixed(1)})`;
  // the page's interventions act on the first source (src/engine/interventions.js), so say which one when there are several
  const src = (world?.aps?.length ?? world?.scene?.sources?.length ?? 1) > 1 ? 'source 1' : 'the source';
  switch (e.type) {
    case 'move_source': return `moving ${src} to ${e.room ? room(e.room) : at(e.xy)}`;
    case 'add_source': return `adding a source in ${e.room ? room(e.room) : at(e.xy)}`;
    case 'remove_source': return `removing ${src}`;
    case 'change_power': return `${e.deltaDb >= 0 ? 'raising' : 'lowering'} the transmit power${src === 'the source' ? '' : ` of ${src}`} by ${Math.abs(e.deltaDb)}\u00a0dB`;
    case 'change_path_loss': return `changing the path loss exponent to ${e.n}`;
    case 'close_door': return e.door === '*' ? 'closing every door' : `closing ${e.door}`;
    case 'open_door': return e.door === '*' ? 'opening every door' : `opening ${e.door}`;
    case 'change_material': return world?.kind === 'lab' ? `changing the wall material to ${e.dbPerM}\u00a0dB/m` : `changing the wall material to ${e.material}`;
    case 'add_barrier': return `adding a ${e.material ?? 'drywall'} barrier`;
    default: return 'no change';
  }
}

/**
 * Prompt settings per backend: which worked examples, how many memory tokens, in which format. The small
 * in-browser models keep the two held-out-scene examples and the compact memory format: in the closed-loop
 * evaluation of the base Qwen2.5 models the exploration examples cost Qwen2.5-3B half its accuracy.
 * budget: WebLLM runs with an 8,192-token context and up to 320 reply tokens, so longer prompts are shortened.
 * measureFirst: while the robot has no measurements, the model may only choose where to drive (src/engine/agent.js).
 * Without it every base model answered the questions of the empty laboratory and the FLaME-Sim scenes without measuring.
 */
export const PROMPTS = {
  webllm: { demoSet: 'site', demos: 2, fmt: 'compact', cap: 70, budget: 7800, measureFirst: true },
  default: { demoSet: 'site', demos: 5, fmt: 'full', cap: 160, measureFirst: true },
};

export class AgentConsole {
  /**
   * @param el
   * @param o { eng, worldId, world, hooks: { onSnapshot, onDrive, onQuestion, onTokenHover, onReset, onCF }, compact, fmt }
   */
  constructor(el, o) {
    this.el = el; this.o = { fmt: 'full', compact: false, ...o };
    this.eng = o.eng; this.hooks = o.hooks || {};
    // the in-browser models: ours first when its build is published (o.flame, SITE.llm.flame), then base Qwen2.5
    const own = flameModels(o.flame), ours = own.length > 0;
    this.models = ours ? [...own.map((m, i) => ({ ...m, default: i === 0 })), ...WEBLLM_MODELS.map((m) => ({ ...m, default: false }))] : WEBLLM_MODELS;
    // which backends to offer; the deterministic stand-in only when a page asks for it
    // inside the claude.ai viewer the page's content policy blocks other model hosts: Claude only there
    const viewer = claudeAvailable();
    this.kinds = (o.backends ?? ['standin', 'webllm', 'endpoint']).filter((k) => (viewer ? k === 'claude' || k === 'standin' : k !== 'claude') && (k !== 'hosted' || !!o.hosted?.url));
    if (!this.kinds.length) this.kinds = ['endpoint'];
    // the first backend that can run here without a sign-in: the in-browser model needs WebGPU. On a phone a
    // download of 1 to 5 GB is a poor first step, so a hosted model comes first there when the page offers one
    const nav = typeof navigator !== 'undefined' ? navigator : {};
    const gpu = !!nav.gpu;
    this.phone = !!(nav.userAgentData?.mobile ?? /Android|iPhone|Mobile/i.test(nav.userAgent || ''));
    this.noGPU = this.kinds.includes('webllm') && !gpu;
    // with our fine-tuned model published, a desktop browser with WebGPU starts on it
    const oursFirst = ours && gpu && !this.phone && this.kinds.includes('webllm') ? 'webllm' : null;
    this.backendKind = oursFirst || (this.phone && this.kinds.find((k) => k === 'hosted' || k === 'puter')) || (this.kinds.find((k) => k !== 'webllm' || gpu) ?? this.kinds[0]);
    this.running = false;
    el.classList.add('fl-console');
    this.render();
    // navigator.gpu can exist without a usable adapter (no GPU, a blocked driver): ask once, and if there is
    // none, start on the next backend and say why under the in-browser option
    if (this.kinds.includes('webllm') && gpu) {
      probeWebGPU().then((p) => {
        if (p.ok || !this.el.isConnected) return;
        this.noGPU = true;
        if (this.backendKind === 'webllm' && !this.running) this.backendKind = this.kinds.find((k) => k !== 'webllm') ?? 'webllm';
        this.renderBackends();
      });
    }
  }

  render() {
    const c = this.o.compact;
    this.missionsEl = h('div', { class: 'fl-missions' });
    this.freeInput = this.o.freeText
      ? h('textarea', { class: 'fl-input fl-question', rows: 3, placeholder: this.o.placeholder ?? 'Ask about the WiFi, the rooms or the objects.', 'aria-label': 'Your question' })
      : h('input', { class: 'fl-input', type: 'text', placeholder: 'Or type your own question about this floor', 'aria-label': 'Custom question' });
    this.backendEl = h('div', { class: 'fl-backends' });
    this.freeInput.setAttribute('name', 'question'); this.freeInput.setAttribute('autocomplete', 'off');
    this.freeInput.addEventListener('focus', () => this.warmUp());
    this.freeInput.addEventListener('input', () => this.freeInput.removeAttribute('aria-invalid'));
    if (this.o.labelledBy) { this.freeInput.removeAttribute('aria-label'); this.freeInput.setAttribute('aria-labelledby', this.o.labelledBy); }
    rovingKeys(this.backendEl);
    // the log is visual; screen readers hear the status line and the answer (this.sayEl)
    this.logEl = h('div', { class: 'fl-log' });
    this.sayEl = h('div', { class: 'fl-sr', role: 'status' });
    this.runBtn = h('button', { class: 'fl-btn fl-btn-primary', onclick: () => this.run(), onpointerenter: () => this.warmUp(), onfocus: () => this.warmUp() }, icon('play'), h('span', {}, this.o.freeText ? 'Ask the robot' : 'Run the agent'));
    this.resetBtn = h('button', { class: 'fl-btn fl-btn-ghost', onclick: () => this.reset(), title: 'Reset the robot and belief' }, icon('reset'), h('span', {}, 'Reset'));
    this.statusEl = h('div', { class: 'fl-status', role: 'status' });
    this.el.replaceChildren(...[
      h('div', { class: 'fl-console-head' },
        h('div', { class: 'fl-eyebrow' }, 'Agent'),
        this.subEl = h('div', { class: 'fl-console-sub' }, this.subText())),
      this.o.freeText ? null : this.missionsEl,
      c && !this.o.freeText ? null : this.freeInput,
      this.o.backendsInline === false ? null : this.backendEl,
      h('div', { class: 'fl-console-actions' }, this.runBtn, this.resetBtn, this.statusEl),
      this.logEl, this.sayEl,
    ].filter(Boolean));
    this.renderBackends();
  }

  /** One line under the console's title. With fixed evidence (our laboratory) the robot does not move. */
  subText() {
    const ask = this.o.freeText ? 'Ask a question' : 'Choose a question';
    return this.o.fixed ? `${ask}. The LLM reads the spatial memory built from the measurements and gives the final answer. The robot does not move.`
      : `${ask}. At each interaction step the LLM reads the spatial memory and either sends the robot to collect measurements or gives the final answer.`;
  }

  renderBackends() {
    const opts = [
      { k: 'claude', name: 'Claude', note: 'In-context, in this viewer' },
      { k: 'standin', name: 'Stand-in policy', note: 'No LLM, instant' },
      { k: 'hosted', name: 'Qwen, hosted', note: 'Free, nothing to install' },
      { k: 'webllm', name: 'Qwen in your browser', note: this.noGPU ? 'No WebGPU in this browser' : this.webllm ? 'Loaded, private' : `Downloads ${this.model(this.webllmPick ?? this.defaultPick())?.size ?? '2 GB'}, private` },
      { k: 'puter', name: 'Hosted through Puter', note: 'Qwen3 or Llama 3.3, sign-in needed' },
      { k: 'openai', name: 'OpenAI', note: 'Your own API key' },
      { k: 'anthropic', name: 'Claude', note: 'Your own API key' },
      { k: 'endpoint', name: 'Your endpoint', note: 'Any OpenAI-compatible server' },
    ].filter((o) => this.kinds.includes(o.k));
    // every live model here is an off-the-shelf LLM that learns in context, like the paper's baselines (main text,
    // Experiments): say so, and say briefly how those baselines work
    const ft = () => (this.backendKind === 'webllm' && this.model(this.webllmPick ?? this.defaultPick())?.loop === 'tool' ? ours() : base());
    // our fine-tuned model: what it learned from and how it answers (never the paper's FLaME, which has a learned adapter)
    const ours = () => h('details', { class: 'fl-more' },
      h('summary', {}, `This model is ${this.modelLabel(this.webllmPick ?? this.defaultPick())}. It is not the paper’s FLaME model.`),
      h('p', {}, 'Like FLaME, it was fine-tuned on FLaME-Sim scenes only. Our laboratory and the test scenes were held out. At each step it reads the scene graph and the robot’s memory as text, then calls a tool that queries the robot’s belief, sends the robot to sense a region or drive somewhere, or gives the final answer. The tools read only the belief, never the ground truth.'),
      h('p', {}, 'FLaME itself reads the memory tokens through a learned adapter and predicts counterfactual fields with its learned counterfactual model. This model answers what-if questions with a propagation model fitted to the measurements instead. To train either, see the ',
        h('a', { href: 'https://github.com/herolab-uga/FLAME', target: '_blank', rel: 'noopener' }, 'code'), '.'));
    // a base model in the tool loop (PROMPTS loop: 'tool') learns the tools from worked examples
    const baseTool = () => h('details', { class: 'fl-more' },
      h('summary', {}, 'This LLM is not FLaME. It is not fine-tuned and learns the task from its prompt.'),
      h('p', {}, 'It works like our fine-tuned model. At each step it reads the scene graph and the robot’s memory as text, then calls a tool that queries the robot’s belief, sends the robot to sense a room, or answers. Its prompt also shows two solved questions like yours, from FLaME-Sim training scenes. If a reply cannot be used, the next prompt says why and shows a correct one.'),
      h('p', {}, 'The paper compares FLaME with off-the-shelf LLMs such as Qwen 7B, Llama 70B, GPT-5.5 and Claude Opus 4.6, each given the same prompt as FLaME. FLaME itself reads the memory through a learned adapter and is fine-tuned, so expect more mistakes here than in the paper’s results. To train FLaME, see the ',
        h('a', { href: 'https://github.com/herolab-uga/FLAME', target: '_blank', rel: 'noopener' }, 'code'), '.'));
    const base = () => ((PROMPTS[this.backendKind] ?? PROMPTS.default).loop === 'tool' ? baseTool() : basePaper());
    const basePaper = () => h('details', { class: 'fl-more' },
      h('summary', {}, 'This LLM is not FLaME. It reads FLaME’s memory as text and learns only from its prompt.'),
      h('p', {}, 'The paper compares FLaME with off-the-shelf LLMs such as Qwen 7B, Llama 70B, GPT-5.5 and Claude Opus 4.6. Every model gets the same prompt as FLaME. It holds the task, a description of the data plane, the scene graph as JSON, one example scene with five questions and answers, and the action instructions. A baseline reads the GP posterior maps either as flattened numbers (FP) or as uniform patches, one token each (PT). The fine-tuned baselines (FT) learn from the same questions and answers as FLaME, without the hierarchical and counterfactual memory.'),
      h('p', {}, 'The model here is not fine-tuned and learns only from the worked examples in its prompt. It reads FLaME’s memory tokens as plain text. FLaME itself reads them through a learned adapter and is fine-tuned, so expect more mistakes here than in the paper’s results. To train FLaME, see the ',
        h('a', { href: 'https://github.com/herolab-uga/FLAME', target: '_blank', rel: 'noopener' }, 'code'), '.'));
    const seg = h('div', { class: 'fl-seg', role: 'radiogroup', 'aria-label': 'Language model backend' },
      opts.map((o) => h('button', { type: 'button', class: `fl-seg-btn${this.backendKind === o.k ? ' is-on' : ''}`, role: 'radio', 'aria-checked': this.backendKind === o.k ? 'true' : 'false', tabindex: this.backendKind === o.k ? '0' : '-1', 'data-k': o.k, onclick: () => { if (this.backendKind !== o.k) { this.backendKind = o.k; this.renderBackends(); } } },
        h('span', { class: 'fl-seg-name' }, o.name), h('span', { class: 'fl-seg-note' }, o.note))));
    const detail = h('div', { class: 'fl-backend-detail' });
    if (this.backendKind === 'claude') {
      detail.append(h('p', { class: 'fl-note' }, 'Runs on the Claude model of the claude.ai viewer. The first question asks for your permission.'), ft());
    } else if (this.backendKind === 'hosted') {
      detail.append(h('p', { class: 'fl-note' }, `${this.o.hosted.label || this.o.hosted.model} runs on Cloudflare Workers AI through the project’s proxy, so there is nothing to download. Your question and the memory text are sent to Cloudflare.`), ft());
    } else if (this.backendKind === 'puter') {
      this.puterModel ??= PUTER_MODELS.find((m) => m.default).id;
      const sel = h('select', { class: 'fl-select', 'aria-label': 'Hosted model', onchange: (ev) => { this.puterModel = ev.target.value; } },
        PUTER_MODELS.map((m) => h('option', { value: m.id, selected: m.id === this.puterModel }, m.label)));
      detail.append(sel,
        h('p', { class: 'fl-note' }, 'Runs the model you choose above at OpenRouter, reached through Puter, with no download and no key. It is not FLaME and not the in-browser Qwen2.5. The first question opens a Puter sign-in window. A free or guest Puter account works until its allowance is used up. Your question and the memory text go to Puter (', h('a', { href: 'https://puter.com', target: '_blank', rel: 'noopener' }, 'puter.com'), '), to OpenRouter and to the company that serves the model.'),
        ft());
    } else if (this.backendKind === 'openai' || this.backendKind === 'anthropic') {
      this.keyUI(detail, this.backendKind);
      detail.append(ft());
    } else if (this.backendKind === 'standin') {
      detail.append(h('p', { class: 'fl-note' }, 'Deterministic stand-in, not a language model. While a room relevant to the question has fewer than 6 measurements or an uncertainty above 2.5 dB, it senses the most informative room. It then answers with the grounded program on its own belief. Use it to see the loop. Choose a live model to see an LLM drive it.'));
    } else if (this.backendKind === 'webllm') {
      this.webllmPick ??= this.defaultPick();
      const sel = h('select', { class: 'fl-select', 'aria-label': 'In-browser model', 'data-k': 'webllm-model', onchange: (e) => { this.webllmPick = e.target.value; this.renderBackends(); } },
        this.models.map((m) => h('option', { value: m.id, selected: m.id === this.webllmPick }, `${m.label}, ${m.size}`)));
      // a download in progress keeps its place when the picker is drawn again (another model kind, then back)
      const prog = this.webllm ? 1 : this._webllmProg?.v ?? 0;
      const bar = h('div', { class: 'fl-progress', role: 'progressbar', 'aria-label': 'Model download', 'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-valuenow': String(Math.round(prog * 100)) }, h('div', { class: 'fl-progress-bar' }));
      bar.firstChild.style.transform = `scaleX(${prog})`;
      const msg = h('div', { class: 'fl-note', role: 'status' }, this.webllm ? `${this.modelLabel(this.webllmModel)} is loaded.`
        : this._webllmP && this._webllmProg ? this._webllmProg.text
        : this.noGPU ? `This browser has no WebGPU, so the in-browser model cannot run here.${this.kinds.length > 1 ? ' Choose another model above.' : ''}`
          : `Runs on your own GPU with WebLLM, with no server and no key. The first question downloads the model, and the browser keeps it for later visits. It needs a browser with WebGPU, such as a recent Chrome or Edge.${this.model(this.webllmPick)?.gpu ? ` ${this.modelLabel(this.webllmPick)} needs about ${this.model(this.webllmPick).gpu} of free GPU memory.` : ''}`);
      const load = h('button', { type: 'button', class: 'fl-btn', 'data-k': 'webllm-load', disabled: this.noGPU || this._webllmP ? true : null, onclick: () => this.loadInBrowser().catch(() => {}) }, 'Load model');
      const next = h('div', { class: 'fl-row fl-next' });
      this.webllmUI = { bar, msg, load, next };
      detail.append(h('div', { class: 'fl-row' }, sel, load), bar, msg, next, ft());
    } else {
      const saved = JSON.parse(sessionStorage.getItem('flame-endpoint') || '{}');
      const field = (label, input) => h('label', { class: 'fl-field' }, h('span', { class: 'fl-field-k' }, label), input);
      const url = h('input', { class: 'fl-input', type: 'url', name: 'endpoint-url', inputmode: 'url', autocomplete: 'off', spellcheck: 'false', placeholder: 'https://host:8000/v1…', value: saved.url || this.o.endpoint?.url || '' });
      const model = h('input', { class: 'fl-input', type: 'text', name: 'endpoint-model', autocomplete: 'off', spellcheck: 'false', placeholder: 'Qwen2.5-7B-Instruct…', value: saved.model || this.o.endpoint?.model || '' });
      const key = h('input', { class: 'fl-input', type: 'password', name: 'endpoint-key', autocomplete: 'off', spellcheck: 'false', placeholder: 'Optional, kept in this tab only…', value: saved.key || '' });
      const save = () => sessionStorage.setItem('flame-endpoint', JSON.stringify({ url: url.value, model: model.value, key: key.value }));
      [url, model, key].forEach((i) => i.addEventListener('change', save));
      [url, model].forEach((i) => i.addEventListener('input', () => i.removeAttribute('aria-invalid')));
      detail.append(h('div', { class: 'fl-col' }, field('Endpoint URL', url), field('Model', model), field('API key', key)), h('p', { class: 'fl-note' }, 'Any OpenAI-compatible /chat/completions endpoint, for example vLLM serving a model you fine-tuned with FLaME. Requests go directly from your browser to that server.'));
      this.endpointInputs = { url, model, key };
    }
    keepFocus(this.backendEl, () => this.backendEl.replaceChildren(seg, detail));
  }

  /**
   * The visitor's own API key for OpenAI or Anthropic, and the model. The key stays in this tab (sessionStorage)
   * and goes only to the provider. With an OpenAI key the list of models comes from the key itself.
   */
  keyUI(detail, kind) {
    const oa = kind === 'openai', store = `flame-${kind}`;
    const saved = JSON.parse(sessionStorage.getItem(store) || '{}');
    const field = (label, input) => h('label', { class: 'fl-field' }, h('span', { class: 'fl-field-k' }, label), input);
    const key = h('input', { class: 'fl-input', type: 'password', name: `${kind}-key`, autocomplete: 'off', spellcheck: 'false', placeholder: oa ? 'sk-…' : 'sk-ant-…', value: saved.key || '' });
    const msg = h('p', { class: 'fl-note', role: 'status' });
    let model = null;
    const save = () => sessionStorage.setItem(store, JSON.stringify({ key: key.value, model: model?.value ?? '' }));
    if (oa) {
      const list = h('datalist', { id: 'fl-openai-models' });
      model = h('input', { class: 'fl-input', type: 'text', name: 'openai-model', list: 'fl-openai-models', autocomplete: 'off', spellcheck: 'false', placeholder: 'Listed once the key is in…', value: saved.model || '' });
      const fill = () => {
        const k = key.value.trim(); if (!k) return;
        msg.textContent = 'Listing the models this key can use…';
        listOpenAIModels(k).then((ids) => {
          list.replaceChildren(...ids.map((id) => h('option', { value: id })));
          if (!model.value || !ids.includes(model.value)) model.value = ids[0] ?? '';
          msg.textContent = ids.length ? `This key can use ${ids.length} chat model${ids.length === 1 ? '' : 's'}. Pick one in the Model field.` : 'This key lists no chat models. Type a model name.';
          save();
        }).catch((e) => { msg.textContent = `${errorText(e).replace(/[.\s]*$/, '')}. You can still type a model name.`; });
      };
      key.addEventListener('change', fill);
      if (key.value) fill();
      detail.append(list);
    } else {
      this.claudeModel = CLAUDE_MODELS.some((m) => m.id === saved.model) ? saved.model : (this.claudeModel ?? CLAUDE_MODELS.find((m) => m.default).id);
      model = h('select', { class: 'fl-select', name: 'claude-model', onchange: (e) => { this.claudeModel = e.target.value; save(); } },
        CLAUDE_MODELS.map((m) => h('option', { value: m.id, selected: m.id === this.claudeModel }, m.label)));
    }
    key.addEventListener('change', save); model.addEventListener('change', save);
    [key, model].forEach((i) => i.addEventListener('input', () => i.removeAttribute('aria-invalid')));
    this.keyInputs = { ...this.keyInputs, [kind]: { key, model } };
    detail.append(h('div', { class: 'fl-col' }, field('API key', key), field('Model', model)), msg,
      h('p', { class: 'fl-note' }, oa
        ? 'The key stays in this browser tab and goes only to api.openai.com, which bills your account. Each interaction step sends between about 6,000 and 16,000 tokens, depending on the scene.'
        : 'The page calls Claude with the official Anthropic SDK. The key stays in this browser tab and goes only to api.anthropic.com, which bills your account. Each interaction step sends between about 6,000 and 16,000 tokens, depending on the scene.'));
  }

  /**
   * Start a new session on a data set. fixed: the paper's fixed-evidence setting, in which the model answers
   * from the measurements already collected and the robot does not move (the site asks about our laboratory this way).
   */
  async load(worldId, world, { fixed, graph } = {}) {
    this.o.worldId = worldId ?? this.o.worldId; this.o.world = world ?? this.o.world;
    if (fixed !== undefined) { this.o.fixed = !!fixed; if (this.subEl) this.subEl.textContent = this.subText(); }
    if (graph !== undefined) this.o.graph = graph;   // 'explore': the robot builds the FLaME-Sim scene graph as it goes
    await this.eng.ready;
    if (this.sid) this.eng.call('sessionDispose', { sid: this.sid });
    this.sid = newSessionId('agent');
    this.status('Loading the belief…');
    const snap = await this.eng.call('sessionCreate', { sid: this.sid, worldId: this.o.worldId, precollect: true, graph: this.o.graph ?? 'full' });
    this.snapshot = snap;
    this.hooks.onSnapshot?.(snap, { reset: true });
    this.questions = await this.eng.call('sessionQuestions', { sid: this.sid });
    if (!this.o.freeText) this.renderMissions();
    const go = this.o.freeText ? 'Type a question and press Ask the robot.' : 'Choose a question and press Run the agent.';
    const hint = this.o.fixed ? `The LLM answers from the ${snap.precollected} measurements the robot collected in our laboratory, without collecting more. The spatial memory has ${snap.memory.lines.length} tokens. ${go}`
      : snap.precollected ? `${snap.precollected} measurements were collected before the question. The spatial memory has ${snap.memory.lines.length} tokens. ${go}`
        : `There are no measurements yet, so the robot has to collect some before the LLM can answer. ${go}`;
    const seenHint = snap.perception ? ` The scene graph holds only what the robot’s camera has seen (${snap.perception.rooms.length} of ${this.o.world?.rooms?.length ?? '?'} rooms so far). It grows as the robot explores.` : '';
    this.logEl.replaceChildren(h('div', { class: 'fl-log-empty' }, hint + seenHint));
    this.status('');
  }

  /** Stop the run, free the session in the worker and drop the model handles. */
  dispose() {
    this.gone = true;
    this.abort?.abort();
    if (this.sid) this.eng.call('sessionDispose', { sid: this.sid }).catch(() => {});
    this.el.replaceChildren(); this.backendEl.remove(); this.logEl.remove();
  }

  renderMissions() {
    const byCat = {};
    for (const q of this.questions) (byCat[q.category] ||= []).push(q);
    if (!this.current) this.current = this.questions.find((q) => q.id === (this.o.defaultQuestion ?? 'call-candidates')) ?? this.questions[0];
    const items = [];
    for (const cat of CAT_ORDER) for (const q of byCat[cat] || []) {
      items.push(h('button', { class: `fl-mission${this.current?.id === q.id ? ' is-on' : ''}`, onclick: () => { this.current = q; this.freeInput.value = ''; this.renderMissions(); this.hooks.onQuestion?.(q); }, title: CATEGORY_TEXT[cat] },
        h('span', { class: `fl-tag fl-tag-${cat.toLowerCase()}` }, cat), h('span', { class: 'fl-mission-q' }, q.text)));
    }
    this.missionsEl.replaceChildren(...items);
    this.hooks.onQuestion?.(this.current);
  }

  status(t) { this.statusEl.textContent = t; }

  /** Fetch Puter.js before the first click, so the sign-in window opens within the click. */
  warmUp() { if (this.backendKind === 'puter') loadPuter().catch(() => {}); }

  /** The in-browser model to offer first: the 1.5B where the browser reports 4 GB of memory or less. */
  defaultPick() {
    let kept = null;
    try { kept = sessionStorage.getItem('flame-webllm-pick'); } catch { /* private mode */ }
    if (kept && this.models.some((m) => m.id === kept)) return kept;
    const mem = typeof navigator !== 'undefined' ? navigator.deviceMemory : undefined;
    return (mem && mem <= 4 ? this.models.find((m) => m.id.startsWith('Qwen2.5-1.5B')) : null)?.id ?? this.models.find((m) => m.default).id;
  }

  /**
   * The next model to try after `rec` failed: a smaller model of the same kind (our fine-tuned builds, else the base
   * Qwen2.5 models), else the smallest base model.
   */
  smallerModel(rec) {
    const b = (m) => Number(/qwen2\.5[- ](\d+(?:\.\d+)?)b/i.exec(`${m?.id} ${m?.label}`)?.[1] ?? Infinity);
    const same = this.models.filter((m) => !!m.url === !!rec?.url && m.f16 && b(m) < b(rec)).sort((x, y) => b(y) - b(x));
    return same[0] ?? this.models.find((m) => m.id.startsWith('Qwen2.5-1.5B'));
  }

  /**
   * What to do when this computer's GPU cannot run `rec` (raw: the GPU's message). The first failure names the next
   * smaller model. A second driver reset in this page means the GPU has not recovered yet: only a reload helps.
   * @returns {{text, next: model id or null, reload: boolean}}
   */
  gpuAdvice(rec, raw = '') {
    const label = rec?.label ?? this.modelLabel(rec?.id ?? '');
    const reset = GPU_RESET.test(raw);
    if (reset && this._gpuReset) return { text: `The GPU on this computer is still recovering from a reset. Reload the page, then ask again with ${label}.`, next: null, reload: true };
    if (reset) this._gpuReset = true;
    const next = this.smallerModel(rec), need = rec?.gpu ? `, which needs about ${rec.gpu} of GPU memory` : '';
    return next ? { text: `This computer’s GPU cannot run ${label}${need}. Switch to ${next.label}${next.gpu ? `, which needs about ${next.gpu}` : ''}, and ask again.`, next: next.id, reload: false }
      : { text: `This computer’s GPU cannot run ${label}${need}. Use a hosted model instead.`, next: null, reload: false };
  }

  /**
   * When the in-browser model failed because of the GPU, the log says what to do instead of what broke, with one
   * click to a smaller model and the same question (or to a fresh page). Returns false for any other failure.
   */
  gpuNote(e) {
    if (this.backendKind !== 'webllm' || !(e?.gpu || GPU_FAIL.test(errorText(e)))) return false;
    const pick = this.webllmPick ?? this.defaultPick();
    const adv = e.gpu ?? this.gpuAdvice(this.model(pick), errorText(e)), nxt = this.model(adv.next);
    const go = nxt ? h('button', { type: 'button', class: 'fl-btn fl-btn-ghost', onclick: () => { this.webllmPick = nxt.id; this.renderBackends(); this.run(); } }, `Switch to ${nxt.label} and ask again`)
      : adv.reload ? this.reloadButton(pick) : null;
    this.add('advice', h('div', { class: 'fl-log-advice', role: 'status' }, h('span', {}, adv.text), go ? h('div', { class: 'fl-row fl-next' }, go) : null));
    return true;
  }

  /** Reload the page with `pick` chosen (the GPU recovers when the page starts again). */
  reloadButton(pick) {
    return h('button', { type: 'button', class: 'fl-btn fl-btn-ghost', onclick: () => { try { sessionStorage.setItem('flame-webllm-pick', pick); } catch { /* private mode */ } location.reload(); } }, 'Reload the page');
  }

  /** An in-browser model's record (an f32 build is the f16 one's), and its name as the picker shows it. */
  model(id) { return this.models.find((m) => m.id === id) ?? this.models.find((m) => m.id === String(id).replace('q4f32', 'q4f16')); }
  modelLabel(id) { return this.model(id)?.label ?? String(id).replace(/-q4f(16|32)_1-MLC$/, ''); }

  /**
   * Check WebGPU, then download (or reuse) the chosen in-browser model. Progress shows under the picker, and in
   * the status line while a question waits. A failure says why in plain words and offers the next step.
   */
  loadInBrowser() {
    return (this._webllmP ??= (async () => {
      // always the picker on screen now: it may be drawn again while the model downloads
      const ui = () => this.webllmUI ?? {}, pick = this.webllmPick ?? this.defaultPick();
      const rec = this.model(pick), label = rec?.label ?? pick;
      const say = (t) => { const m = ui().msg; if (m?.isConnected) m.textContent = t; };
      ui().next?.replaceChildren();
      let id = pick;
      try {
        const probe = await probeWebGPU();
        if (!probe.ok) throw Object.assign(new Error(probe.reason), { probe: true });
        if (!probe.f16 && rec?.url) throw Object.assign(new Error(`This GPU does not support shader-f16, which ${label} needs. Choose a base Qwen2.5 model above.`), { probe: true });
        if (!probe.f16 && id.includes('q4f16')) { id = id.replace('q4f16', 'q4f32'); say('This GPU does not support shader-f16. Using the f32 build.'); }
        if (ui().load) ui().load.disabled = true;
        let shown = 0;
        this.webllm = await loadWebLLM(id, (p) => {
          // WebLLM reports each file; the bar never runs backwards and the words stay short
          const v = Math.max(shown, Math.min(1, p.progress || 0)); shown = v;
          const pct = `${Math.round(v * 100)}%`, raw = String(p.text || '');
          const text = /cache/i.test(raw) && !/fetch/i.test(raw) ? `Reading ${label} from the browser’s storage, ${pct}`
            : /shader|gpu|compil/i.test(raw) ? `Preparing ${label} on the GPU, ${pct}`
              : `Downloading ${label}, ${pct}`;
          this._webllmProg = { v, text };
          const { bar } = ui();
          if (bar) { bar.firstChild.style.transform = `scaleX(${v})`; bar.setAttribute('aria-valuenow', String(Math.round(v * 100))); }
          say(text);
          if (this._runWaits) this.status(`${text}…`);
        }, rec?.url ? rec : null);
        this.webllmModel = id; this.webllmFor = pick; say(`${this.modelLabel(id)} is loaded.`);
        const note = this.backendEl?.querySelector('[data-k="webllm"] .fl-seg-note');
        if (note) note.textContent = 'Loaded, private';
        track('model_load', { model: id, ok: true });
        return this.webllm;
      } catch (e) {
        const raw = errorText(e);
        if (!e?.probe) track('model_load', { model: id, ok: false, err: raw });
        // a GPU that cannot run the model (out of memory, a driver reset): say what to do instead, not what broke
        const gpu = !e?.probe && GPU_FAIL.test(raw) ? this.gpuAdvice(rec, raw) : null;
        const why = e?.probe ? raw
          : gpu ? gpu.text
          : /quota|storage|disk space/i.test(raw) ? `The browser has no room to store ${label}. Free some disk space, or leave private browsing.`
            : /fetch|network|load failed|connection/i.test(raw) ? `The download of ${label} stopped. Check the connection and try again.`
              : `Could not load ${label} (${raw.replace(/[.\s]*$/, '')}).`;
        say(why);
        // one click to the next thing that may work: a smaller model, a fresh page, or a hosted model
        const small = gpu ? this.model(gpu.next) : this.smallerModel(rec);
        const alt = this.kinds.find((k) => k === 'hosted' || k === 'puter');
        ui().next?.replaceChildren(...[
          gpu?.reload ? this.reloadButton(pick) : null,
          !e?.probe && !gpu?.reload && small && pick !== small.id ? h('button', { type: 'button', class: 'fl-btn fl-btn-ghost', onclick: () => { this.webllmPick = small.id; this.renderBackends(); this.loadInBrowser().catch(() => {}); } }, `Switch to ${small.label}`) : null,
          alt ? h('button', { type: 'button', class: 'fl-btn fl-btn-ghost', onclick: () => { this.backendKind = alt; this.renderBackends(); } }, alt === 'puter' ? 'Use a hosted model through Puter' : 'Use the hosted Qwen') : null,
        ].filter(Boolean));
        throw Object.assign(new Error(why), gpu ? { gpu } : {});
      } finally { if (ui().load) ui().load.disabled = false; this._webllmProg = null; }
    })().finally(() => { this._webllmP = null; }));
  }

  async backend(qid) {
    if (this.backendKind === 'hosted') return hostedBackend(this.o.hosted, (sec) => this.status(`The hosted model is busy. Retrying in ${sec} s…`));
    if (this.backendKind === 'puter') {
      const puter = await loadPuter();
      if (!(await puter.auth.isSignedIn())) {
        this.status('Opening the Puter sign-in window…');
        try { await puter.auth.signIn({ attempt_temp_user_creation: true }); }
        catch (e) { throw new Error(`Puter sign-in was closed or blocked. Allow pop-ups for this page and press ${this.o.freeText ? 'Ask the robot' : 'Run the agent'} again.`); }
        this.status('');
      }
      return puterBackend(puter, this.puterModel ?? PUTER_MODELS.find((m) => m.default).id);
    }
    if (this.backendKind === 'claude') {
      this.claude ??= await claudeSample();
      if (!this.claude) throw new Error('Claude is not available in this viewer. Open the project page outside claude.ai to choose another model.');
      return claudeBackend(this.claude);
    }
    if (this.backendKind === 'openai' || this.backendKind === 'anthropic') {
      const oa = this.backendKind === 'openai', { key, model } = this.keyInputs?.[this.backendKind] ?? {};
      const k = key?.value.trim(), m = model?.value.trim();
      if (!k) { key?.setAttribute('aria-invalid', 'true'); key?.focus(); throw new Error(`Enter your ${oa ? 'OpenAI' : 'Anthropic'} API key.`); }
      if (!m) { model?.setAttribute('aria-invalid', 'true'); model?.focus(); throw new Error('Choose a model.'); }
      return oa ? openaiBackend({ apiKey: k, model: m }) : anthropicBackend({ apiKey: k, model: m });
    }
    if (this.backendKind === 'standin') return standinBackend(this.eng, this.sid, qid);
    if (this.backendKind === 'webllm') {
      if (!this.webllm || this.webllmFor !== (this.webllmPick ?? this.defaultPick())) {
        this._runWaits = true; this.status('Loading the in-browser model…');
        try { await this.loadInBrowser(); } finally { this._runWaits = false; }
        this.status('');
      }
      // if the GPU drops the model mid-run, load it again (from the browser's storage) and repeat the step once
      return webllmBackend(this.webllm, this.webllmModel, async () => {
        this.webllm = null; this.webllmFor = null;
        this._runWaits = true; this.status('The GPU dropped the model. Loading it again…');
        try { await this.loadInBrowser(); } finally { this._runWaits = false; }
        this.status('');
        return this.webllm;
      });
    }
    const { url, model, key } = this.endpointInputs || {};
    if (!url?.value || !model?.value) {
      const miss = !url?.value ? url : model;
      miss?.setAttribute('aria-invalid', 'true'); miss?.focus();
      throw new Error('Enter the endpoint URL and model name.');
    }
    let web = false;
    try { web = /^https?:$/.test(new URL(url.value).protocol); } catch { web = false; }
    if (!web) { url.setAttribute('aria-invalid', 'true'); url.focus(); throw new Error('Enter the full endpoint URL, starting with https://'); }
    return endpointBackend({ url: url.value, model: model.value, apiKey: key.value });
  }

  async reset() {
    if (this.running) { this.abort?.abort(); }
    await this.load();
    this.used = false;
    this.hooks.onReset?.();
  }

  /** While the page loads another data set the question waits (the session still belongs to the old one). */
  pause(on) {
    this.paused = !!on;
    this.runBtn.disabled = this.paused;
    this.resetBtn.disabled = this.paused;
    if (on && this.running) this.abort?.abort();
  }

  /** The run is over (answered, stopped or failed): the button asks again. */
  endRun() {
    this.running = false;
    this.runBtn.replaceChildren(icon('play'), h('span', {}, this.o.freeText ? 'Ask the robot' : 'Run the agent'));
    this.status('');
  }

  async run() {
    if (this.running) { this.abort?.abort(); return; }
    if (this.paused) return;
    const free = this.freeInput.value.trim();
    // a typed question that matches one of the data set's graded questions word for word is graded
    const known = free && this.o.freeText ? this.questions?.find((x) => x.text === free) : null;
    const cfFree = free && !known && this.o.world ? parseWhatIf(free, this.o.world) : null;
    const q = known ?? (free ? { text: free, id: null, cf: cfFree, relevant: [] } : this.o.freeText ? null : this.current);
    if (!q) { if (this.o.freeText) { this.status('Type a question first.'); this.freeInput.setAttribute('aria-invalid', 'true'); this.freeInput.focus(); } return; }
    // the run starts now, before the model is ready (a sign-in window or a download can take a while), so a
    // second press stops it instead of starting another run on the same session
    this.running = true;
    const abort = this.abort = new AbortController();
    this.runBtn.replaceChildren(icon('pause'), h('span', {}, 'Stop'));
    // every question starts afresh, as if Reset had been pressed: the robot back where it started, the belief from
    // the measurements collected before the first question
    if (this.used) {
      try { await this.load(); this.hooks.onReset?.(); } catch (e) { console.error(e); }
      if (abort.signal.aborted) { this.endRun(); return; }
      this.used = false;
    }
    const sid = this.sid;
    let backend;
    try { backend = await this.backend(q.id); } catch (e) {
      if (abort.signal.aborted) { this.endRun(); return; }
      const why = errorText(e).replace(/[.\s]*$/, '.');
      this.endRun();
      this.logEl.replaceChildren();
      if (!this.gpuNote(e)) this.add('err', h('div', { class: 'fl-log-err', role: 'alert' }, why));
      return;
    }
    if (abort.signal.aborted || sid !== this.sid) { this.endRun(); return; }
    if ('signal' in backend) backend.signal = abort.signal;
    this.t0 = Date.now(); this.runQ = q.id || 'custom';
    track('agent_run', { q: q.id || 'custom', typed: !!free && !known, chars: free.length, cf: q.cf?.type ?? null, backend: this.backendKind, world: this.o.worldId });
    this.used = true;
    this.logEl.replaceChildren();
    this.add('q', h('div', { class: 'fl-log-q' }, h('span', { class: 'fl-eyebrow' }, q.category ?? 'Your question'), h('div', {}, q.text)));
    if (q.cf) this.hooks.onCF?.(q.cf);
    // our fine-tuned model runs the tool loop it was trained in (its counterfactual tool, no counterfactual memory);
    // every other model the paper's loop
    const P = PROMPTS[this.backendKind] ?? PROMPTS.default;
    const ours = this.backendKind === 'webllm' && this.model(this.webllmModel)?.loop === 'tool';
    const toolLoop = ours || P.loop === 'tool';
    if (q.cf && !toolLoop) this.add('cf', h('div', { class: 'fl-log-note' }, `The prompt adds a counterfactual memory for this intervention, ${interventionText(q.cf, this.o.world)}. This page builds it from the robot’s belief and the change that ${this.o.world?.kind === 'lab' ? 'a generic propagation model predicts on the mapped floorplan' : 'the FLaME-Sim propagation model predicts'}, not with FLaME’s learned counterfactual model. Its numbers are predictions.`));
    else if (free && isWhatIf(free) && !toolLoop) this.add('cf', h('div', { class: 'fl-log-note' }, 'This counterfactual question does not match an intervention this page supports (move source, add source, remove source, open or close every door, change power), so the prompt has no counterfactual memory.'));
    try {
      // a model that was not fine-tuned in the tool loop learns it from worked examples of questions like this one
      const demos = toolLoop && !ours && P.icl ? selectDemos(q.text, await demoBank(), { k: P.icl, fixed: !!this.o.fixed }) : null;
      const res = toolLoop ? await runToolEpisode({
        eng: this.eng, sid: this.sid, question: q, backend, navigate: !this.o.fixed, signal: this.abort.signal, demos,
        onEvent: (e) => this.onEvent(e, backend, abort.signal),
      }) : await runEpisode({
        eng: this.eng, sid: this.sid, question: q, backend, fmt: P.fmt, cap: P.cap, demos: P.demos, demoSet: P.demoSet, budget: P.budget ?? null, measureFirst: !!P.measureFirst, navigate: !this.o.fixed, dbmNote: !!P.dbmNote, signal: this.abort.signal,
        onEvent: (e) => this.onEvent(e, backend, abort.signal),
      });
      this.lastResult = res;
    } catch (e) {
      if (e.name !== 'AbortError' && !abort.signal.aborted) {
        // the backends' messages may already name the next step; otherwise say how to go on. An engine failure
        // carries a stack trace: the console gets it, the visitor gets plain words
        if (e.engine) console.error(e);
        if (this.gpuNote(e)) { track('agent_error', { q: q.id || 'custom', backend: this.backendKind, err: errorText(e) }); return; }
        const why = e.engine ? 'The page’s engine failed on this question.' : errorText(e).replace(/[.\s]*$/, '.');
        const more = /\bchoose\b|\btry again\b/i.test(why) ? '' : ` Press ${this.o.freeText ? 'Ask the robot' : 'Run the agent'} to try again, or choose another model.`;
        this.add('err', h('div', { class: 'fl-log-err', role: 'alert' }, `The run stopped. ${why}${more}`)); track('agent_error', { q: q.id || 'custom', backend: this.backendKind, err: errorText(e) });
      } else track('agent_stop', { q: q.id || 'custom', backend: this.backendKind });
    } finally {
      // a run stopped by Reset or by another data set must not take the button from the next one
      if (this.abort === abort) this.endRun();
    }
  }

  add(kind, node) {
    node.classList.add('fl-log-item', `fl-log-${kind}`); this.logEl.append(node);
    // scroll to the newest item once per frame, not once per item
    this._scroll ??= requestAnimationFrame(() => { this._scroll = null; this.logEl.scrollTop = this.logEl.scrollHeight; });
    return node;
  }

  async onEvent(e, backend, signal = null) {
    if (signal?.aborted) return;
    if (e.type === 'prompt') {
      const p = e.prompt, cf = p.counterfactual ?? [];      // the tool loop's prompt has no counterfactual memory
      const lines = p.factual.map((l, i) => h('div', { class: 'fl-mem-line', onmouseenter: () => this.hooks.onTokenHover?.(i), onmouseleave: () => this.hooks.onTokenHover?.(null) }, h('span', { class: 'fl-mem-dot', style: { background: TOKEN_COLORS[(l.match(/type=(\w+)/) || [])[1]] || '#94a3b8' } }), l));
      const det = h('details', { class: 'fl-prompt' },
        h('summary', {}, h('span', { class: 'fl-step' }, `Step ${e.step + 1}`), ` prompt, ${p.factual.length} memory tokens${cf.length ? ` + ${cf.length} counterfactual` : ''}${p.toolCalls ? `, ${p.toolCalls} tool result${p.toolCalls === 1 ? '' : 's'}` : ''}, ~${Math.round(p.text.length / 2.4).toLocaleString()} tokens`),
        h('div', { class: 'fl-mem' }, lines),
        cf.length ? h('div', { class: 'fl-mem fl-mem-cf' }, cf.slice(0, 40).map((l) => h('div', { class: 'fl-mem-line' }, l))) : null,
        h('pre', { class: 'fl-prompt-text' }, p.text));
      this.add('prompt', det);
      this.status(`${backend.name} is generating…`);
    } else if (e.type === 'reply') {
      this.add('reply', h('div', { class: 'fl-reply' }, h('span', { class: 'fl-reply-who' }, e.retry ? `${backend.name}, retry` : backend.name), h('code', { html: jsonHTML(String(e.raw).slice(0, 600)) })));
    } else if (e.type === 'invalid') {
      this.add('warn', h('div', { class: 'fl-log-warn' }, `The action parser rejected the reply (${String(e.error).replace(/[.\s]*$/, '')}). ${this.o.fixed ? 'Asking once more for a final answer.' : 'Asking once more with the list of valid regions.'}`));
    } else if (e.type === 'navigate') {
      const r = e.result;
      const where = String(e.region).replace(/^Room_(\d+)$/, 'Room $1');
      // a sensing decision sweeps the region for measurements; a go-to action (the tool loop) only drives there
      const node = this.add('nav', h('div', { class: 'fl-nav' }, icon('robot'), e.goTo
        ? h('span', {}, `Drove to ${where} (${fmt(r.distance)}\u00a0m) and collected `, h('b', {}, `${r.measurements} measurements`), ' on the way.')
        : h('span', {}, `Sensed ${where}. The robot drove ${fmt(r.distance)}\u00a0m into and around it and collected `, h('b', {}, `${r.measurements} measurements`), '.')));
      if (!r.ok) node.append(h('span', { class: 'fl-log-warn' }, ` (${r.reason})`));
      this.status(e.goTo ? `Driving to ${where}…` : `Sensing ${where}…`);
      await this.hooks.onDrive?.(r, e.snapshot);
      if (signal?.aborted) return;
      this.hooks.onSnapshot?.(e.snapshot, {});
    } else if (e.type === 'answer') {
      const g = e.grade;
      const verdict = g ? (g.pass === null ? 'Not graded automatically' : g.pass ? 'Within the tolerance' : 'Outside the tolerance') : 'Free-form question, no answer program';
      const A = g?.pass ? 100 : g?.pass === false ? 40 : null;
      const card = h('div', { class: `fl-answer${g?.pass ? ' is-pass' : g?.pass === false ? ' is-fail' : ''}` },
        h('div', { class: 'fl-eyebrow' }, this.o.fixed ? 'Final answer from the measurements already collected' : `Final answer after ${e.steps} sensing decision${e.steps === 1 ? '' : 's'}`),
        h('div', { class: 'fl-answer-text' }, e.answer),
        g ? h('div', { class: 'fl-truth' },
          h('div', {}, h('span', { class: 'fl-eyebrow' }, 'Reference answer'), h('div', {}, g.truth.text)),
          h('div', { class: 'fl-checks' }, (g.checks || []).map((c) => h('div', { class: `fl-check ${c.pass === true ? 'ok' : c.pass === false ? 'no' : ''}` }, c.pass === true ? icon('check') : c.pass === false ? icon('x') : h('span', { class: 'fl-check-none' }), h('span', {}, `${c.rule}${c.expected !== undefined ? ` (expected ${roomName(c.expected)}, got ${roomName(c.got)})` : ''}`)))),
          h('div', { class: 'fl-verdict' }, `${verdict} (tolerances from supplement Table 3, with a 1 dB floor added by this site).${A !== null && !this.o.fixed ? ` With ${e.steps} sensing decision${e.steps === 1 ? '' : 's'}, the embodied score keeps ${fmt(embodiedScore(1, e.steps) * 100, 0)}% of this answer’s score.` : ''}`)) : null);
      this.add('answer', card);
      this.sayEl.textContent = `Final answer. ${String(e.answer).replace(/[.\s]*$/, '.')} ${verdict}.`;
      track('agent_answer', { q: this.runQ, backend: this.backendKind, world: this.o.worldId, pass: g ? g.pass : null, steps: e.steps, ms: Date.now() - (this.t0 || Date.now()) });
      this.hooks.onAnswer?.(e);
    } else if (e.type === 'tool') {
      const args = e.args && Object.keys(e.args).length ? JSON.stringify(e.args) : '';
      this.add('tool', h('details', { class: 'fl-tool' },
        h('summary', {}, icon('data'), h('span', {}, ` ${e.name}(${args.slice(1, -1)})`), h('span', { class: 'fl-tool-note' }, ', belief tool, no ground truth')),
        h('code', { html: jsonHTML(JSON.stringify(e.result ?? null).slice(0, 900)) })));
      this.status(`${backend.name} is generating…`);
    } else if (e.type === 'give-up') {
      this.add('warn', h('div', { class: 'fl-log-warn' }, `No valid action after one retry (${String(e.error).replace(/[.\s]*$/, '')}). The interaction step is skipped.`));
    } else if (e.type === 'limit') {
      this.add('warn', h('div', { class: 'fl-log-warn' }, 'The interaction step limit was reached without a final answer.'));
    }
    await sleep(0);
  }
}

export { esc };
