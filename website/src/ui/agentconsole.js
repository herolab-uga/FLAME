// AgentConsole — mission list, model backend picker and the live closed-loop log.
// Visualisation is delegated to the host page through callbacks, so the same console
// drives the 3-D twin in V3, the inline demo in V1 and the explorable in V2.
import { h, icon, esc, jsonHTML, fmt, sleep } from './dom.js';
import { runEpisode, embodiedScore } from '../engine/agent.js';
import { standinBackend, webllmBackend, endpointBackend, claudeBackend, claudeSample, claudeAvailable, loadWebLLM, probeWebGPU, WEBLLM_MODELS } from '../engine/llm/backends.js';
import { newSessionId } from '../engine/client.js';
import { parseWhatIf, isWhatIf, describeIntervention } from '../engine/interventions.js';
import { CATEGORY_TEXT } from '../shared/paper.js';
import { TOKEN_COLORS } from './fieldmap.js';
import { track } from '../shared/track.js';

const CAT_ORDER = ['Descriptive', 'Spatial', 'Quantitative', 'Uncertainty', 'Explanatory', 'Physics', 'Counterfactual'];

/** Room ids as people write them (Room_2 -> Room 2); other values pass through. */
const roomName = (v) => String(v).replace(/\bRoom_(\d+)\b/g, 'Room $1');

export class AgentConsole {
  /**
   * @param el
   * @param o { eng, worldId, world, hooks: { onSnapshot, onDrive, onQuestion, onTokenHover, onReset, onCF }, compact, fmt }
   */
  constructor(el, o) {
    this.el = el; this.o = { fmt: 'full', compact: false, ...o };
    this.eng = o.eng; this.hooks = o.hooks || {};
    // which backends to offer; the deterministic stand-in only when a page asks for it
    this.kinds = (o.backends ?? ['standin', 'webllm', 'endpoint']).filter((k) => k !== 'claude' || claudeAvailable());
    this.backendKind = this.kinds[0];
    this.running = false;
    el.classList.add('fl-console');
    this.render();
  }

  render() {
    const c = this.o.compact;
    this.missionsEl = h('div', { class: 'fl-missions' });
    this.freeInput = this.o.freeText
      ? h('textarea', { class: 'fl-input fl-question', rows: 3, placeholder: this.o.placeholder ?? 'Ask about the WiFi field in this lab, for example: which room is best for a video call?', 'aria-label': 'Your question' })
      : h('input', { class: 'fl-input', type: 'text', placeholder: 'Or type your own question about this floor', 'aria-label': 'Custom question' });
    this.backendEl = h('div', { class: 'fl-backends' });
    this.logEl = h('div', { class: 'fl-log', 'aria-live': 'polite' });
    this.runBtn = h('button', { class: 'fl-btn fl-btn-primary', onclick: () => this.run() }, icon('play'), h('span', {}, 'Run the agent'));
    this.resetBtn = h('button', { class: 'fl-btn fl-btn-ghost', onclick: () => this.reset(), title: 'Reset the robot and belief' }, icon('reset'), h('span', {}, 'Reset'));
    this.statusEl = h('div', { class: 'fl-status' });
    this.el.replaceChildren(...[
      h('div', { class: 'fl-console-head' },
        h('div', { class: 'fl-eyebrow' }, 'Agent'),
        h('div', { class: 'fl-console-sub' }, 'Choose a question. The agent reads its memory, decides whether to measure, drives and answers.')),
      this.o.freeText ? null : this.missionsEl,
      c && !this.o.freeText ? null : this.freeInput,
      this.backendEl,
      h('div', { class: 'fl-console-actions' }, this.runBtn, this.resetBtn, this.statusEl),
      this.logEl,
    ].filter(Boolean));
    this.renderBackends();
  }

  renderBackends() {
    const opts = [
      { k: 'claude', name: 'Claude', note: 'In-context, in this viewer' },
      { k: 'standin', name: 'Stand-in policy', note: 'No LLM, instant' },
      { k: 'webllm', name: 'Qwen in browser', note: 'Free, WebGPU, 1–5 GB' },
      { k: 'endpoint', name: 'Your endpoint', note: 'For a fine-tuned FLaME' },
    ].filter((o) => this.kinds.includes(o.k));
    const ft = () => h('p', { class: 'fl-note' }, 'In-context learning only: the model gets FLaME’s system prompt, a few worked examples and the memory descriptors, and is not fine-tuned. For the best results, fine-tune a model with FLaME (',
      h('a', { href: 'https://github.com/herolab-uga/FLAME', target: '_blank', rel: 'noopener' }, 'code'), ').');
    const seg = h('div', { class: 'fl-seg', role: 'radiogroup', 'aria-label': 'Language model backend' },
      opts.map((o) => h('button', { class: `fl-seg-btn${this.backendKind === o.k ? ' is-on' : ''}`, role: 'radio', 'aria-checked': this.backendKind === o.k ? 'true' : 'false', onclick: () => { this.backendKind = o.k; this.renderBackends(); } },
        h('span', { class: 'fl-seg-name' }, o.name), h('span', { class: 'fl-seg-note' }, o.note))));
    const detail = h('div', { class: 'fl-backend-detail' });
    if (this.backendKind === 'claude') {
      detail.append(h('p', { class: 'fl-note' }, 'Runs on the Claude model of the claude.ai viewer. The first question asks for your permission.'), ft());
    } else if (this.backendKind === 'standin') {
      detail.append(h('p', { class: 'fl-note' }, 'Deterministic stand-in, not a language model. While a room relevant to the question has fewer than 6 readings or an uncertainty above 2.5 dB, it senses the most informative room. It then answers with the grounded program on its own belief. Use it to see the loop. Choose a live model to see an LLM drive it.'));
    } else if (this.backendKind === 'webllm') {
      const sel = h('select', { class: 'fl-select', 'aria-label': 'In-browser model' }, WEBLLM_MODELS.map((m) => h('option', { value: m.id, selected: m.default }, `${m.label}, ${m.size}`)));
      const bar = h('div', { class: 'fl-progress' }, h('div', { class: 'fl-progress-bar' }));
      const msg = h('div', { class: 'fl-note' }, this.webllm ? `Loaded: ${this.webllmModel}` : 'Runs on your GPU with WebLLM: free, with no server and no key. Needs a browser with WebGPU.');
      const load = h('button', { class: 'fl-btn', onclick: async () => {
        const probe = await probeWebGPU();
        if (!probe.ok) { msg.textContent = probe.reason; return; }
        let id = sel.value;
        if (!probe.f16 && id.includes('q4f16')) { id = 'Qwen2.5-3B-Instruct-q4f32_1-MLC'; msg.textContent = 'This GPU does not support shader-f16. Using the f32 build.'; }
        load.disabled = true;
        try {
          this.webllm = await loadWebLLM(id, (p) => { bar.firstChild.style.width = `${Math.round((p.progress || 0) * 100)}%`; msg.textContent = p.text; });
          this.webllmModel = id; msg.textContent = `Ready: ${id}`;
          track('model_load', { model: id, ok: true });
        } catch (e) { msg.textContent = `Could not load the model: ${e.message}`; track('model_load', { model: id, ok: false, err: e.message }); } finally { load.disabled = false; }
      } }, 'Load model');
      detail.append(h('div', { class: 'fl-row' }, sel, load), bar, msg, ft());
    } else {
      const saved = JSON.parse(sessionStorage.getItem('flame-endpoint') || '{}');
      const url = h('input', { class: 'fl-input', placeholder: 'https://host:8000/v1', value: saved.url || this.o.endpoint?.url || '' });
      const model = h('input', { class: 'fl-input', placeholder: 'model name', value: saved.model || this.o.endpoint?.model || '' });
      const key = h('input', { class: 'fl-input', type: 'password', placeholder: 'API key (optional, kept in this tab only)', value: saved.key || '' });
      const save = () => sessionStorage.setItem('flame-endpoint', JSON.stringify({ url: url.value, model: model.value, key: key.value }));
      [url, model, key].forEach((i) => i.addEventListener('change', save));
      detail.append(h('div', { class: 'fl-col' }, url, model, key), h('p', { class: 'fl-note' }, 'Any OpenAI-compatible /chat/completions endpoint, for example vLLM serving a model you fine-tuned with FLaME. Requests go directly from your browser to that server.'));
      this.endpointInputs = { url, model, key };
    }
    this.backendEl.replaceChildren(seg, detail);
  }

  async load(worldId, world) {
    this.o.worldId = worldId ?? this.o.worldId; this.o.world = world ?? this.o.world;
    await this.eng.ready;
    if (this.sid) this.eng.call('sessionDispose', { sid: this.sid });
    this.sid = newSessionId('agent');
    this.status('Loading the belief');
    const snap = await this.eng.call('sessionCreate', { sid: this.sid, worldId: this.o.worldId, precollect: true });
    this.snapshot = snap;
    this.hooks.onSnapshot?.(snap, { reset: true });
    this.questions = await this.eng.call('sessionQuestions', { sid: this.sid });
    if (!this.o.freeText) this.renderMissions();
    this.logEl.replaceChildren(h('div', { class: 'fl-log-empty' }, `${snap.precollected} readings pre-collected, ${snap.memory.lines.length} memory tokens. ${this.o.freeText ? 'Type a question' : 'Choose a question'} and press Run.`));
    this.status('');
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

  async backend(qid) {
    if (this.backendKind === 'claude') {
      this.claude ??= await claudeSample();
      if (!this.claude) throw new Error('Claude is not available for this viewer. Choose Qwen in browser or your endpoint.');
      return claudeBackend(this.claude);
    }
    if (this.backendKind === 'standin') return standinBackend(this.eng, this.sid, qid);
    if (this.backendKind === 'webllm') {
      if (!this.webllm) throw new Error('Load an in-browser model first (WebGPU required).');
      return webllmBackend(this.webllm, this.webllmModel);
    }
    const { url, model, key } = this.endpointInputs || {};
    if (!url?.value || !model?.value) throw new Error('Enter the endpoint URL and model name.');
    return endpointBackend({ url: url.value, model: model.value, apiKey: key.value });
  }

  async reset() {
    if (this.running) { this.abort?.abort(); }
    await this.load();
    this.hooks.onReset?.();
  }

  async run() {
    if (this.running) { this.abort?.abort(); return; }
    const free = this.freeInput.value.trim();
    const cfFree = free && this.o.world ? parseWhatIf(free, this.o.world) : null;
    const q = free ? { text: free, id: null, cf: cfFree, relevant: [] } : this.o.freeText ? null : this.current;
    if (!q) { if (this.o.freeText) this.status('Type a question first.'); return; }
    let backend;
    try { backend = await this.backend(q.id); } catch (e) { this.status(e.message); return; }
    this.running = true; this.abort = new AbortController();
    this.t0 = Date.now(); this.runQ = q.id || 'custom';
    track('agent_run', { q: q.id || 'custom', typed: !!free, chars: free.length, cf: q.cf?.type ?? null, backend: this.backendKind, world: this.o.worldId });
    this.runBtn.replaceChildren(icon('pause'), h('span', {}, 'Stop'));
    this.logEl.replaceChildren();
    this.add('q', h('div', { class: 'fl-log-q' }, h('span', { class: 'fl-eyebrow' }, q.category ?? 'Your question'), h('div', {}, q.text)));
    if (q.cf) this.hooks.onCF?.(q.cf);
    if (free && q.cf) this.add('cf', h('div', { class: 'fl-log-note' }, `Counterfactual memory for: ${describeIntervention(q.cf, this.o.world)}. Its numbers are predictions.`));
    else if (free && isWhatIf(free)) this.add('cf', h('div', { class: 'fl-log-note' }, 'This what-if does not match a supported edit (move, add or switch off a router; open or close all doors; change power), so no counterfactual memory is used.'));
    const fmtKind = this.backendKind === 'webllm' ? 'compact' : this.o.fmt;
    const cap = this.backendKind === 'webllm' ? 70 : 160;
    const demos = this.backendKind === 'webllm' ? 2 : 5;
    try {
      const res = await runEpisode({
        eng: this.eng, sid: this.sid, question: q, backend, fmt: fmtKind, cap, demos, demoSet: this.o.demoSet ?? 'paper', signal: this.abort.signal,
        onEvent: (e) => this.onEvent(e, backend),
      });
      this.lastResult = res;
    } catch (e) {
      if (e.name !== 'AbortError') { this.add('err', h('div', { class: 'fl-log-err' }, `Stopped: ${e.message}`)); track('agent_error', { q: q.id || 'custom', backend: this.backendKind, err: e.message }); }
      else track('agent_stop', { q: q.id || 'custom', backend: this.backendKind });
    } finally {
      this.running = false;
      this.runBtn.replaceChildren(icon('play'), h('span', {}, 'Run the agent'));
      this.status('');
    }
  }

  add(kind, node) { node.classList.add('fl-log-item', `fl-log-${kind}`); this.logEl.append(node); this.logEl.scrollTop = this.logEl.scrollHeight; return node; }

  async onEvent(e, backend) {
    if (e.type === 'prompt') {
      const p = e.prompt;
      const lines = p.factual.map((l, i) => h('div', { class: 'fl-mem-line', onmouseenter: () => this.hooks.onTokenHover?.(i), onmouseleave: () => this.hooks.onTokenHover?.(null) }, h('span', { class: 'fl-mem-dot', style: { background: TOKEN_COLORS[(l.match(/type=(\w+)/) || [])[1]] || '#94a3b8' } }), l));
      const det = h('details', { class: 'fl-prompt' },
        h('summary', {}, h('span', { class: 'fl-step' }, `Step ${e.step + 1}`), ` prompt, ${p.factual.length} memory tokens${p.counterfactual.length ? ` + ${p.counterfactual.length} edited` : ''}, ~${Math.round(p.text.length / 4).toLocaleString()} tokens`),
        h('div', { class: 'fl-mem' }, lines),
        p.counterfactual.length ? h('div', { class: 'fl-mem fl-mem-cf' }, p.counterfactual.slice(0, 40).map((l) => h('div', { class: 'fl-mem-line' }, l))) : null,
        h('pre', { class: 'fl-prompt-text' }, p.text));
      this.add('prompt', det);
      this.status(`${backend.name} is generating`);
    } else if (e.type === 'reply') {
      this.add('reply', h('div', { class: 'fl-reply' }, h('span', { class: 'fl-reply-who' }, e.retry ? `${backend.name}, retry` : backend.name), h('code', { html: jsonHTML(String(e.raw).slice(0, 600)) })));
    } else if (e.type === 'invalid') {
      this.add('warn', h('div', { class: 'fl-log-warn' }, `Rejected by the action parser: ${e.error}. Asking once more with the list of valid regions.`));
    } else if (e.type === 'navigate') {
      const r = e.result;
      const node = this.add('nav', h('div', { class: 'fl-nav' }, icon('robot'), h('span', {}, `Drove to ${String(e.region).replace(/^Room_(\d+)$/, 'Room $1')}: `), h('b', {}, `${r.measurements} readings over ${fmt(r.distance)} m`)));
      if (!r.ok) node.append(h('span', { class: 'fl-log-warn' }, ` (${r.reason})`));
      this.status(`Driving to ${String(e.region).replace(/^Room_(\d+)$/, 'Room $1')}`);
      await this.hooks.onDrive?.(r, e.snapshot);
      this.hooks.onSnapshot?.(e.snapshot, {});
    } else if (e.type === 'answer') {
      const g = e.grade;
      const verdict = g ? (g.pass === null ? 'Not graded automatically' : g.pass ? 'Within the tolerance' : 'Outside the tolerance') : 'Free-form question, no answer program';
      const A = g?.pass ? 100 : g?.pass === false ? 40 : null;
      const card = h('div', { class: `fl-answer${g?.pass ? ' is-pass' : g?.pass === false ? ' is-fail' : ''}` },
        h('div', { class: 'fl-eyebrow' }, `Answer after ${e.steps} sensing step${e.steps === 1 ? '' : 's'}`),
        h('div', { class: 'fl-answer-text' }, e.answer),
        g ? h('div', { class: 'fl-truth' },
          h('div', {}, h('span', { class: 'fl-eyebrow' }, 'Reference answer'), h('div', {}, g.truth.text)),
          h('div', { class: 'fl-checks' }, (g.checks || []).map((c) => h('div', { class: `fl-check ${c.pass === true ? 'ok' : c.pass === false ? 'no' : ''}` }, c.pass === true ? icon('check') : c.pass === false ? icon('x') : h('span', { class: 'fl-check-none' }), h('span', {}, `${c.rule}${c.expected !== undefined ? `: expected ${roomName(c.expected)}, got ${roomName(c.got)}` : ''}`)))),
          h('div', { class: 'fl-verdict' }, `${verdict} (tolerances from supplement Table 3, with a 1 dB floor added by this site).${A !== null ? ` Embodied-score multiplier for ${e.steps} sensing step${e.steps === 1 ? '' : 's'}: ${fmt(embodiedScore(1, e.steps), 2)}.` : ''}`)) : null);
      this.add('answer', card);
      track('agent_answer', { q: this.runQ, backend: this.backendKind, world: this.o.worldId, pass: g ? g.pass : null, steps: e.steps, ms: Date.now() - (this.t0 || Date.now()) });
      this.hooks.onAnswer?.(e);
    } else if (e.type === 'tool') {
      const args = e.args && Object.keys(e.args).length ? JSON.stringify(e.args) : '';
      this.add('tool', h('details', { class: 'fl-tool' },
        h('summary', {}, icon('data'), h('span', {}, ` ${e.name}(${args.slice(1, -1)})`), h('span', { class: 'fl-tool-note' }, ', belief tool, no ground truth')),
        h('code', { html: jsonHTML(JSON.stringify(e.result ?? null).slice(0, 900)) })));
      this.status(`${backend.name} is generating`);
    } else if (e.type === 'give-up') {
      this.add('warn', h('div', { class: 'fl-log-warn' }, `No valid action after one retry (${e.error}). The step is skipped.`));
    } else if (e.type === 'limit') {
      this.add('warn', h('div', { class: 'fl-log-warn' }, 'Interaction limit reached without an answer.'));
    }
    await sleep(0);
  }
}

export { esc };
