// AgentConsole: question input, LLM backend picker and the live log of interaction steps.
// Visualisation is delegated to the host page through callbacks, so the same console
// drives the 3-D twin in V3, the inline demo in V1 and the explorable in V2.
import { h, icon, esc, jsonHTML, fmt, sleep, keepFocus, rovingKeys } from './dom.js';
import { runEpisode, runToolEpisode, embodiedScore } from '../engine/agent.js';
import { standinBackend, webllmBackend, endpointBackend, claudeBackend, claudeSample, claudeAvailable, loadWebLLM, forgetWebLLM, webllmStorage, probeWebGPU, WEBLLM_MODELS, flameModels, ratingOf, FLAME_RATING, hostedBackend, puterBackend, loadPuter, PUTER_MODELS, errorText, GPU_RESET, GPU_FAIL, openaiBackend, listOpenAIModels, anthropicBackend, CLAUDE_MODELS } from '../engine/llm/backends.js';
import { newSessionId } from '../engine/client.js';
import { parseWhatIf, isWhatIf } from '../engine/interventions.js';

/** A command to drive somewhere or look around ("go to the kitchen", "explore", "take me to the router"). */
const MOVE = /\b(go|goes|going|drive|navigate|move|head|walk|explore|scout|wander|travel|come)\b|\btake me\b/i;
import { CATEGORY_TEXT } from '../shared/paper.js';
import { TOKEN_COLORS } from './fieldmap.js';
import { track } from '../shared/track.js';
import { loadJSON } from '../engine/assets.js';
import { selectDemos } from '../engine/demos.js';

/** Worked examples for the models that were not fine-tuned (src/engine/demos.js), fetched once. */
let demoBankP = null;
const demoBank = () => (demoBankP ??= loadJSON('data/agent-demos.json').catch(() => { demoBankP = null; return null; }));

const CAT_ORDER = ['Descriptive', 'Spatial', 'Quantitative', 'Uncertainty', 'Explanatory', 'Physics', 'Counterfactual'];

/** Five stars filled to `r` out of 10 (half stars included). Decorative: the score is always written next to them. */
const stars = (r) => h('span', { class: 'fl-stars', 'aria-hidden': 'true' },
  h('span', { class: 'fl-stars-on', style: { width: `${r * 10}%` } }, '★★★★★'), '★★★★★');
/** ", 4/10" after a model's name in the list, or nothing when it has no rating. */
const rated = (id) => (ratingOf(id) == null ? '' : `, ${ratingOf(id)}/10`);

// Loading an in-browser model can fail for reasons the page can fix itself, so the console tries once more before it
// asks the visitor to do anything: the GPU reset (wait and ask for it again), the browser's storage is full (remove the
// other downloaded models), the download stopped (go on from the files already stored), or the stored copy cannot be
// read (download it again).
const NO_ROOM = /quota|no space|disk space|storage (is )?full|not enough (storage|space)/i;
const NETWORK = /failed to fetch|networkerror|load failed|network|connection|ERR_INTERNET/i;
const DAMAGED = /integrity|corrupt|JSON|unexpected (token|end)|tokenizer|NDArray|byteLength|shard|out of range|invalid typed array/i;
const pause = (ms) => new Promise((r) => setTimeout(r, ms));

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
    if (this.kinds.includes('webllm')) this.refreshStored();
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

  /** The picker's value for the current choice: kind, or kind:model for the kinds with a model list. */
  choiceValue() {
    const k = this.backendKind;
    return k === 'webllm' ? `webllm:${this.webllmPick ?? this.defaultPick()}` : k === 'puter' ? `puter:${this.puterModel}` : k;
  }

  /** Choose a model from the picker (value from choiceValue). */
  choose(v) {
    const [k, id] = String(v).split(/:(.*)/s);
    this.backendKind = k;
    if (k === 'webllm' && id) this.webllmPick = id;
    if (k === 'puter' && id) this.puterModel = id;
    this.renderBackends();
    this.warmUp();
  }

  /**
   * The language model picker, kept short so the column fits the window: one list of every model, grouped by where it
   * runs, best rated first; one line with the rating and what the model needs; the controls the chosen kind needs
   * (load, API key, endpoint); and the longer text folded under "About this model".
   */
  renderBackends() {
    this.webllmPick ??= this.defaultPick();
    this.puterModel ??= PUTER_MODELS.find((m) => m.default).id;
    const k = this.backendKind, cur = this.choiceValue();
    const byRating = (a, b) => (ratingOf(b.id) ?? -1) - (ratingOf(a.id) ?? -1);
    const opt = (value, text, disabled = false) => h('option', { value, selected: value === cur ? true : null, disabled: disabled ? true : null }, text);
    const groups = [];
    if (this.kinds.includes('claude')) groups.push(h('optgroup', { label: 'In this viewer' }, opt('claude', 'Claude, in context')));
    if (this.kinds.includes('standin')) groups.push(h('optgroup', { label: 'No language model' }, opt('standin', 'Stand-in policy')));
    if (this.kinds.includes('webllm')) {
      groups.push(h('optgroup', { label: this.noGPU ? 'In your browser: cannot run on this computer' : 'In your browser: free, private' },
        // the group already says where the models run; the list names a fine-tuned build without " on FLaME-Sim" to fit
        ...this.models.filter((m) => m.f16).sort(byRating).map((m) => opt(`webllm:${m.id}`, `${m.label.replace(/ on FLaME-Sim$/, '')}${rated(m.id)}`, this.noGPU))));
    }
    if (this.kinds.includes('hosted')) groups.push(h('optgroup', { label: 'Hosted by the project' }, opt('hosted', `${this.o.hosted.label || this.o.hosted.model}${rated(this.o.hosted.model)}`)));
    if (this.kinds.includes('puter')) {
      groups.push(h('optgroup', { label: 'Online through Puter: free sign-in' },
        ...[...PUTER_MODELS].sort(byRating).map((m) => opt(`puter:${m.id}`, `${m.label.replace(/ Instruct$/, '')}${rated(m.id)}`))));
    }
    const own = [['openai', 'OpenAI, with your API key'], ['anthropic', 'Claude, with your API key'], ['endpoint', 'Your own server']].filter(([x]) => this.kinds.includes(x));
    if (own.length) groups.push(h('optgroup', { label: 'Your own key or server' }, ...own.map(([x, t]) => opt(x, t))));
    const sel = h('select', { class: 'fl-select fl-model-select', 'aria-label': 'Language model', 'data-k': 'model', onchange: (e) => this.choose(e.target.value) }, ...groups);

    // one line under the list: the rating, whether the model was fine-tuned, and what it needs
    const m = k === 'webllm' ? this.model(this.webllmPick) : null;
    const id = k === 'webllm' ? m?.id : k === 'puter' ? this.puterModel : k === 'hosted' ? this.o.hosted?.model : null;
    const r = ratingOf(id);
    const loaded = k === 'webllm' && this.webllm && this.webllmFor === this.webllmPick;
    // the list's name already says whether a model is fine-tuned: the line adds only what the name does not
    const what = k === 'standin' ? 'Not a language model' : r == null ? 'Not rated' : null;
    const needs = {
      webllm: this.noGPU ? 'Cannot run on this computer' : loaded ? 'Loaded, runs on your GPU' : m ? `${m.size} download, needs ${m.gpu ?? 'a GPU'} of GPU memory` : '',
      puter: 'Runs online. The first question opens a Puter sign-in.',
      hosted: 'Runs online, nothing to install',
      openai: 'Billed to your OpenAI account', anthropic: 'Billed to your Anthropic account',
      endpoint: 'Any OpenAI-compatible server', claude: 'The first question asks for your permission',
    }[k];
    const compare = this.ratingRows().length ? h('button', { type: 'button', class: 'fl-linkbtn fl-compare', 'data-k': 'compare', onclick: () => this.openCompare() }, 'Compare') : null;
    const card = h('div', { class: 'fl-model-card' },
      h('div', { class: 'fl-model-line' }, r == null ? null : stars(r), r == null ? null : h('b', {}, `${r}/10`), what ? h('span', {}, what) : null, compare),
      needs ? h('div', { class: 'fl-model-needs' }, needs) : null);

    const detail = h('div', { class: 'fl-backend-detail' });
    const add = (...c) => detail.append(...c.filter((x) => x != null));
    add(sel, card);
    if (k === 'webllm') {
      // a download in progress keeps its place when the picker is drawn again
      const busy = !!this._webllmP, prog = this._webllmProg?.v ?? 0;
      const bar = h('div', { class: 'fl-progress', role: 'progressbar', hidden: busy ? null : true, 'aria-label': 'Model download', 'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-valuenow': String(Math.round(prog * 100)) }, h('div', { class: 'fl-progress-bar' }));
      bar.firstChild.style.transform = `scaleX(${prog})`;
      const msg = h('div', { class: 'fl-note fl-model-msg', role: 'status' }, busy && this._webllmProg ? this._webllmProg.text
        : this.noGPU ? `This browser cannot run language models on this computer. ${this.useHosted}` : '');
      const load = h('button', { type: 'button', class: 'fl-btn', 'data-k': 'webllm-load', disabled: this.noGPU || busy || loaded ? true : null, onclick: () => this.loadInBrowser().catch(() => {}) }, loaded ? 'Loaded' : 'Load model');
      const remove = this.storedButton();
      const next = h('div', { class: 'fl-row fl-next' }, this.noGPU && !this.webllm ? this.hostedButton() : null);
      this.webllmUI = { bar, msg, load, next, remove };
      add(this.noGPU ? null : h('div', { class: 'fl-row fl-load-row' }, load, remove), bar, msg, next);
    } else if (k === 'openai' || k === 'anthropic') {
      this.keyUI(detail, k);
    } else if (k === 'endpoint') {
      const saved = JSON.parse(sessionStorage.getItem('flame-endpoint') || '{}');
      const field = (label, input) => h('label', { class: 'fl-field' }, h('span', { class: 'fl-field-k' }, label), input);
      const url = h('input', { class: 'fl-input', type: 'url', name: 'endpoint-url', inputmode: 'url', autocomplete: 'off', spellcheck: 'false', placeholder: 'https://host:8000/v1…', value: saved.url || this.o.endpoint?.url || '' });
      const model = h('input', { class: 'fl-input', type: 'text', name: 'endpoint-model', autocomplete: 'off', spellcheck: 'false', placeholder: 'Qwen2.5-7B-Instruct…', value: saved.model || this.o.endpoint?.model || '' });
      const key = h('input', { class: 'fl-input', type: 'password', name: 'endpoint-key', autocomplete: 'off', spellcheck: 'false', placeholder: 'Optional, kept in this tab only…', value: saved.key || '' });
      const save = () => sessionStorage.setItem('flame-endpoint', JSON.stringify({ url: url.value, model: model.value, key: key.value }));
      [url, model, key].forEach((i) => i.addEventListener('change', save));
      [url, model].forEach((i) => i.addEventListener('input', () => i.removeAttribute('aria-invalid')));
      add(h('div', { class: 'fl-col' }, field('Endpoint URL', url), field('Model', model), field('API key', key)));
      this.endpointInputs = { url, model, key };
    }
    add(this.aboutModel());
    keepFocus(this.backendEl, () => this.backendEl.replaceChildren(detail));
  }

  /** "About this model": where the question goes, and how the chosen model differs from the paper's FLaME. Folded. */
  aboutModel() {
    const k = this.backendKind, code = () => h('a', { href: 'https://github.com/herolab-uga/FLAME', target: '_blank', rel: 'noopener' }, 'code');
    const where = {
      webllm: 'It runs on your own GPU with WebLLM, so nothing you type leaves this browser. The model downloads once and the browser keeps it for later visits. It needs a browser with WebGPU, such as a recent Chrome or Edge.',
      puter: ['It runs at OpenRouter, reached through Puter, with no download and no key. A free or guest Puter account works until its allowance is used up. Your question and the memory text go to Puter (', h('a', { href: 'https://puter.com', target: '_blank', rel: 'noopener' }, 'puter.com'), '), to OpenRouter and to the company that serves the model.'],
      hosted: `${this.o.hosted?.label || this.o.hosted?.model} runs on Cloudflare Workers AI through the project’s proxy. Your question and the memory text are sent to Cloudflare.`,
      openai: 'The key stays in this browser tab and goes only to api.openai.com, which bills your account. Each interaction step sends between about 6,000 and 16,000 tokens, depending on the scene.',
      anthropic: 'The page calls Claude with the official Anthropic SDK. The key stays in this browser tab and goes only to api.anthropic.com, which bills your account. Each interaction step sends between about 6,000 and 16,000 tokens, depending on the scene.',
      endpoint: 'Any OpenAI-compatible /chat/completions endpoint, for example vLLM serving a model you fine-tuned with FLaME. Requests go directly from your browser to that server.',
      claude: 'It runs on the Claude model of the claude.ai viewer. The first question asks for your permission.',
      standin: 'A deterministic stand-in, not a language model. While a room relevant to the question has fewer than 6 measurements or an uncertainty above 2.5 dB, it senses the most informative room. It then answers with the grounded program on its own belief. Use it to see the loop, and choose a live model to see an LLM drive it.',
    }[k];
    const ours = k === 'webllm' && this.model(this.webllmPick)?.loop === 'tool';
    const tool = (PROMPTS[k] ?? PROMPTS.default).loop === 'tool';
    const how = k === 'standin' ? [] : ours ? [
      `${this.modelLabel(this.webllmPick)} is not the paper’s FLaME model. Like FLaME, it was fine-tuned on FLaME-Sim scenes only, and our laboratory and the test scenes were held out. At each step it reads the scene graph and the robot’s memory as text, then calls a tool that queries the robot’s belief, sends the robot to sense a region or drive somewhere, or gives the final answer. The tools read only the belief, never the ground truth.`,
      ['FLaME itself reads the memory tokens through a learned adapter and predicts counterfactual fields with its learned counterfactual model. This model answers what-if questions with a propagation model fitted to the measurements instead. To train either, see the ', code(), '.'],
    ] : tool ? [
      'This LLM is not FLaME. It is not fine-tuned and learns the task from its prompt. At each step it reads the scene graph and the robot’s memory as text, then calls a tool that queries the robot’s belief, sends the robot to sense a room, or answers. Its prompt also shows two solved questions like yours, from FLaME-Sim training scenes.',
      ['The paper compares FLaME with off-the-shelf LLMs such as Qwen 7B, Llama 70B, GPT-5.5 and Claude Opus 4.6. FLaME itself reads the memory through a learned adapter and is fine-tuned, so expect more mistakes here than in the paper’s results. To train FLaME, see the ', code(), '.'],
    ] : [
      'This LLM is not FLaME. It is not fine-tuned, reads FLaME’s memory tokens as plain text and learns only from its prompt, the same prompt the paper gives its baselines: the task, the data plane, the scene graph as JSON, one example scene with five questions and answers, and the action instructions.',
      ['The paper compares FLaME with off-the-shelf LLMs such as Qwen 7B, Llama 70B, GPT-5.5 and Claude Opus 4.6. FLaME itself reads the memory through a learned adapter and is fine-tuned, so expect more mistakes here than in the paper’s results. To train FLaME, see the ', code(), '.'],
    ];
    return h('details', { class: 'fl-more fl-about', open: this._aboutOpen ? true : null, ontoggle: (e) => { this._aboutOpen = e.currentTarget.open; } },
      h('summary', {}, 'About this model'),
      ...[where, ...how].filter(Boolean).map((t) => h('p', {}, ...[].concat(t))));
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
    detail.append(h('div', { class: 'fl-col' }, field('API key', key), field('Model', model)), msg);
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
   * The next model to try after `rec` failed: the next smaller model of the same kind (our fine-tuned builds, or
   * the base Qwen2.5 models), or null when it is the smallest of its kind.
   */
  smallerModel(rec) {
    const b = (m) => Number(/qwen2\.5[- ](\d+(?:\.\d+)?)b/i.exec(`${m?.id} ${m?.label}`)?.[1] ?? Infinity);
    return this.models.filter((m) => !!m.url === !!rec?.url && m.f16 && b(m) < b(rec)).sort((x, y) => b(y) - b(x))[0] ?? null;
  }

  /**
   * What to do when this computer's GPU cannot run `rec` (raw: the GPU's message); the console has already tried
   * once more by itself. The first failure names the next smaller model of the same kind, or, for the smallest, a
   * hosted model and the smallest base model. A GPU that resets again in this page gets the hosted model first.
   * @returns {{text, next: model id or null, reload: boolean, hosted: boolean}}
   */
  gpuAdvice(rec, raw = '') {
    const label = rec?.label ?? this.modelLabel(rec?.id ?? '');
    const reset = GPU_RESET.test(raw), k = this.hostedKind;
    const hosted = k === 'puter' ? 'a hosted model through Puter' : 'the hosted model';
    if (reset && this._gpuReset) {
      return { text: k ? `The GPU on this computer stopped responding again. Use ${hosted}, or reload the page and ask again.` : 'The GPU on this computer stopped responding again. Reload the page and ask again.', next: null, reload: true, hosted: !!k };
    }
    if (reset) this._gpuReset = true;
    const need = rec?.gpu ? `, which needs about ${rec.gpu} of GPU memory` : '';
    const gb = (m) => (m.gpu ? `, which needs about ${m.gpu}` : '');
    const next = this.smallerModel(rec);
    if (next) return { text: `This computer’s GPU cannot run ${label}${need}. Switch to ${next.label}${gb(next)}, and ask again.`, next: next.id, reload: false, hosted: false };
    const tiny = this.models.find((m) => !m.url && m.id.startsWith('Qwen2.5-1.5B') && m.id !== rec?.id);
    if (!k) return tiny ? { text: `This computer’s GPU cannot run ${label}${need}. Switch to ${tiny.label}${gb(tiny)}, and ask again.`, next: tiny.id, reload: false, hosted: false }
      : { text: `This computer’s GPU cannot run ${label}${need}. ${this.useHosted}`, next: null, reload: false, hosted: false };
    return { text: `This computer’s GPU cannot run ${label}${need}. Use ${hosted} instead${tiny ? `, or switch to ${tiny.label}${gb(tiny)}` : ''}.`, next: tiny?.id ?? null, reload: false, hosted: true };
  }

  /** The hosted model to turn to when this computer cannot run one in the browser (Puter on the playground). */
  get hostedKind() { return this.kinds.find((k) => k === 'puter' || k === 'hosted') ?? null; }
  get useHosted() { const k = this.hostedKind; return k === 'puter' ? 'Use a hosted model through Puter instead.' : k ? 'Use the hosted model instead.' : 'Choose another model above.'; }
  /** One click to the hosted model; with `ask`, the same question goes to it at once. */
  hostedButton(ask = false) {
    const k = this.hostedKind;
    if (!k) return null;
    return h('button', { type: 'button', class: 'fl-btn fl-btn-ghost', onclick: () => { this.backendKind = k; this.renderBackends(); if (ask) this.run(); } },
      `${k === 'puter' ? 'Use a hosted model through Puter' : 'Use the hosted Qwen'}${ask ? ' and ask again' : ''}`);
  }

  /**
   * When this computer could not run the in-browser model (no WebGPU, a GPU that gave up, no room to store it), the
   * log says what to do instead of what broke: a smaller model and the same question, a fresh page, or a hosted model
   * through Puter. Returns false for any other failure.
   */
  adviceNote(e) {
    if (this.backendKind !== 'webllm' || !(e?.advice || GPU_FAIL.test(errorText(e)))) return false;
    const pick = this.webllmPick ?? this.defaultPick();
    const adv = e.advice ?? this.gpuAdvice(this.model(pick), errorText(e)), nxt = this.model(adv.next);
    const sw = nxt ? h('button', { type: 'button', class: 'fl-btn fl-btn-ghost', onclick: () => { this.webllmPick = nxt.id; this.renderBackends(); this.run(); } }, `Switch to ${nxt.label} and ask again`) : null;
    const buttons = (adv.hosted ? [this.hostedButton(true), sw, adv.reload ? this.reloadButton(pick) : null]
      : [sw, adv.reload ? this.reloadButton(pick) : null, this.hostedButton(true)]).filter(Boolean);
    this.add('advice', h('div', { class: 'fl-log-advice', role: 'status' }, h('span', {}, adv.text), buttons.length ? h('div', { class: 'fl-row fl-next' }, ...buttons) : null));
    return true;
  }

  /** Every rated model this page offers, best first: {id, name, where, r}. */
  ratingRows() {
    const rows = [
      ...(this.kinds.includes('webllm') ? this.models.filter((m) => m.f16).map((m) => ({ v: `webllm:${m.id}`, name: m.label, where: 'In your browser', r: ratingOf(m.id) })) : []),
      ...(this.kinds.includes('puter') ? PUTER_MODELS.map((m) => ({ v: `puter:${m.id}`, name: m.label.replace(/ Instruct$/, ''), where: 'Online through Puter', r: ratingOf(m.id) })) : []),
      ...(this.kinds.includes('hosted') && this.o.hosted?.url ? [{ v: 'hosted', name: this.o.hosted.label || this.o.hosted.model, where: 'Hosted by the project', r: ratingOf(this.o.hosted.model) }] : []),
    ];
    return rows.filter((x) => x.r != null).sort((a, b) => b.r - a.r);
  }

  /**
   * Every model side by side in a dialog, with the paper's FLaME on top for comparison: the authors' rating
   * (src/engine/llm/backends.js RATINGS), a rough guide rather than a measured score. A row chooses that model.
   */
  openCompare() {
    const cur = this.choiceValue();
    const dlg = h('dialog', { class: 'fl-dialog', 'aria-labelledby': 'fl-compare-h' });
    const pick = (v) => { dlg.close(); this.choose(v); };
    const row = (x) => h('tr', { class: x.v === cur ? 'is-on' : null },
      h('td', {}, x.v ? h('button', { type: 'button', class: 'fl-linkbtn', onclick: () => pick(x.v) }, x.name) : h('b', {}, x.name), h('span', { class: 'fl-ratings-where' }, x.where)),
      h('td', {}, stars(x.r)), h('td', {}, `${x.r}/10`));
    const own = this.kinds.some((k) => k === 'openai' || k === 'anthropic' || k === 'endpoint');
    dlg.append(h('div', { class: 'fl-dialog-in' },
      h('h3', { id: 'fl-compare-h' }, 'How the models compare'),
      h('p', {}, 'Our rating out of 10, a rough guide rather than a measured score. Choose a model to use it.'),
      h('table', { class: 'fl-ratings' }, h('tbody', {},
        row({ v: null, name: 'FLaME', where: 'The paper’s model, not on this page', r: FLAME_RATING }),
        ...this.ratingRows().map(row))),
      own ? h('p', {}, 'Models you reach with your own key or server are not rated: it depends on the model.') : null,
      h('div', { class: 'fl-row fl-dialog-foot' }, h('button', { type: 'button', class: 'fl-btn', onclick: () => dlg.close() }, 'Close'))));
    dlg.addEventListener('close', () => dlg.remove());
    dlg.addEventListener('click', (e) => { if (e.target === dlg) dlg.close(); });   // a click on the backdrop
    document.body.append(dlg);
    dlg.showModal();
  }

  /** Whether this browser keeps downloaded in-browser models (WebLLM stores them in the Cache API under webllm/…). */
  async refreshStored() {
    let stored = null;
    try {
      if (typeof caches !== 'undefined' && (await caches.has('webllm/model'))) {
        const n = (await (await caches.open('webllm/model')).keys()).length;
        const est = n ? await navigator.storage?.estimate?.().catch(() => null) : null;
        stored = n ? { bytes: est?.usage ?? 0 } : null;
      }
    } catch { stored = null; }
    const was = !!this.stored;
    this.stored = stored;
    if (was !== !!stored && this.backendKind === 'webllm' && this.el.isConnected && !this.running) this.renderBackends();
  }

  /** One click to delete the downloaded models from this browser, instead of clearing the site's data by hand. */
  storedButton() {
    if (!this.stored || this._webllmP) return null;
    const gb = this.stored.bytes > 1e8 ? ` (${(this.stored.bytes / 1e9).toFixed(1)} GB)` : '';
    return h('button', { type: 'button', class: 'fl-linkbtn', 'data-k': 'webllm-remove', title: 'Delete the language models this browser has downloaded', onclick: () => this.removeStored() }, `Remove downloads${gb}`);
  }

  async removeStored() {
    if (this._webllmP || this.running) return;
    forgetWebLLM(); this.webllm = null; this.webllmFor = null; this.webllmModel = null;
    try { for (const n of (await caches.keys()).filter((x) => x.startsWith('webllm/'))) await caches.delete(n); } catch { /* nothing stored */ }
    this.stored = null;
    this.renderBackends();
    const m = this.webllmUI?.msg;
    if (m?.isConnected) m.textContent = 'The downloaded models were removed from this browser. The next question downloads the model again.';
  }

  /** Remove every other downloaded model to make room for `keep`. True when there was something to remove. */
  async freeStorage(keep) {
    const st = await webllmStorage(this.models.filter((m) => m.url));
    let freed = false;
    for (const id of new Set(this.models.flatMap((m) => [m.id, m.id.replace('q4f16', 'q4f32')]))) {
      if (id !== keep && (await st.has(id))) { await st.dropWeights(id); freed = true; }
    }
    return freed;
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
        const cannot = (text) => Object.assign(new Error(text), { probe: true, advice: { text, next: null, reload: false, hosted: true } });
        if (!probe.ok) { this.noGPU = true; throw cannot(`This browser cannot run language models on this computer: ${probe.reason}. ${this.useHosted}`); }
        if (!probe.f16 && rec?.url) throw cannot(`This computer’s GPU cannot run ${label}: it has no 16-bit number support (shader-f16). ${this.useHosted}`);
        if (!probe.f16 && id.includes('q4f16')) { id = id.replace('q4f16', 'q4f32'); say('This GPU does not support shader-f16. Using the f32 build.'); }
        if (ui().load) ui().load.disabled = true;
        if (ui().remove) ui().remove.hidden = true;
        if (ui().bar) ui().bar.hidden = false;
        let shown = 0;
        const progress = (p) => {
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
        };
        // one more try, once per cause, before the visitor is asked to do anything
        const tried = new Set();
        const again = (why, text) => { if (tried.has(why)) return false; tried.add(why); shown = 0; say(text); if (this._runWaits) this.status(text); return true; };
        for (;;) {
          try { this.webllm = await loadWebLLM(id, progress, rec?.url ? rec : null); break; } catch (err) {
            const r = errorText(err);
            if (GPU_RESET.test(r) && again('gpu', 'The GPU on this computer reset. Trying again in a few seconds…')) { await pause(4000); continue; }
            if (GPU_FAIL.test(r)) throw err;
            if (NO_ROOM.test(r) && !tried.has('room') && (await this.freeStorage(id).catch(() => false)) && again('room', `Removed the other downloaded models to make room for ${label}. Trying again…`)) continue;
            if (NETWORK.test(r) && again('net', `The download of ${label} stopped. Trying again…`)) { await pause(2000); continue; }
            if (DAMAGED.test(r) && !tried.has('damaged')) {
              const st = await webllmStorage(this.models.filter((m) => m.url)).catch(() => null);
              if (st && (await st.has(id)) && again('damaged', `The stored copy of ${label} could not be read. Downloading it again…`)) { await st.drop(id); continue; }
            }
            throw err;
          }
        }
        this.refreshStored();
        this.webllmModel = id; this.webllmFor = pick;
        say('');
        track('model_load', { model: id, ok: true });
        return this.webllm;
      } catch (e) {
        const raw = errorText(e);
        if (!e?.probe) track('model_load', { model: id, ok: false, err: raw });
        // a GPU that cannot run the model (out of memory, a driver reset): say what to do instead, not what broke
        // what to do instead: a smaller model (the GPU gave up), a fresh page (it is still recovering), or a hosted
        // model through Puter (this computer cannot download or run one), never just what broke
        const adv = e?.advice ?? (GPU_FAIL.test(raw) ? this.gpuAdvice(rec, raw)
          : NO_ROOM.test(raw) ? { text: `This browser has no room to store ${label}, even without the other downloaded models. ${this.useHosted}`, next: this.smallerModel(rec)?.id ?? null, hosted: true }
            : NETWORK.test(raw) ? { text: `The download of ${label} stopped twice. Check the connection and press Load model again, or use a hosted model through Puter.`, hosted: true }
              : { text: `${label} could not start in this browser (${raw.replace(/[.\s]*$/, '')}). ${this.useHosted}`, hosted: true });
        say(adv.text);
        const small = this.model(adv.next);
        ui().next?.replaceChildren(...[
          adv.hosted ? this.hostedButton() : null,
          adv.reload ? this.reloadButton(pick) : null,
          small && pick !== small.id ? h('button', { type: 'button', class: 'fl-btn fl-btn-ghost', onclick: () => { this.webllmPick = small.id; this.renderBackends(); this.loadInBrowser().catch(() => {}); } }, `Switch to ${small.label}`) : null,
          adv.hosted ? null : this.hostedButton(),
        ].filter(Boolean));
        throw Object.assign(new Error(adv.text), { advice: adv });
      } finally { if (ui().load) ui().load.disabled = false; if (ui().remove) ui().remove.hidden = false; if (ui().bar) ui().bar.hidden = true; this._webllmProg = null; }
    })().finally(() => {
      this._webllmP = null;
      // the line under the list says Loaded, and the button too
      if (this.webllm && this.backendKind === 'webllm' && this.el.isConnected) this.renderBackends();
    }));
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
      if (!this.adviceNote(e)) this.add('err', h('div', { class: 'fl-log-err', role: 'alert' }, why));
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
    // with fixed evidence the robot cannot drive: a command to go somewhere gets the reason before the answer
    if (this.o.fixed && MOVE.test(q.text) && !isWhatIf(q.text)) { const n = this.hooks.fixedMove?.(); if (n) this.add('note', n); }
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
        if (this.adviceNote(e)) { track('agent_error', { q: q.id || 'custom', backend: this.backendKind, err: errorText(e) }); return; }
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
