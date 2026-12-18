// Main-thread proxy for the engine worker (promise RPC).
// If the browser or the hosting page blocks module workers, the same engine module is
// imported on the main thread instead (slower: heavy calls block the page briefly).
import { assetRoot, binaryMode } from './assets.js';

let singleton = null;

export class EngineClient {
  constructor() {
    this.pending = new Map();
    this.queue = [];          // calls sent before the worker answered once (replayed on fallback)
    this.seq = 0;
    this.mode = 'worker';
    this.started = false;
    try {
      // ?noworker in the page URL forces the main-thread path (for testing)
      if (typeof location !== 'undefined' && /[?&]noworker\b/.test(location.search)) throw new Error('disabled by ?noworker');
      this.worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
      this.worker.onmessage = (e) => this._receive(e.data);
      this.worker.onerror = (ev) => {
        if (this.started) return;
        ev.preventDefault?.();
        this._fallback(ev.message || 'worker failed to start');
      };
    } catch (e) {
      this.worker = null;
      this._fallback(e.message);
    }
    this.ready = this.call('init', { assetRoot: assetRoot(), binary: binaryMode() }).then((r) => { this.started = true; this.queue = []; return r; });
  }

  _receive({ id, result, error }) {
    this.started = true;
    const p = this.pending.get(id);
    if (!p) return;
    this.pending.delete(id);
    // an engine failure carries the worker's stack: mark it, so the page shows plain words instead
    if (error) p.reject(Object.assign(new Error(error), { engine: true })); else p.resolve(result);
  }

  _fallback(reason) {
    if (this.mode === 'thread') return;
    this.mode = 'thread';
    console.warn(`[engine] module worker unavailable (${reason}); running the engine on the main thread.`);
    try { this.worker?.terminate(); } catch { /* ignore */ }
    this.worker = null;
    this.local = import('./worker.js');
    const replay = this.queue.splice(0);
    for (const c of replay) this._runLocal(c);
  }

  async _runLocal({ id, method, args }) {
    try {
      const mod = await this.local;
      // clone both ways so the page and the engine never share mutable objects (as with a worker)
      const result = await mod.handle(method, structuredClone(args));
      this._receive({ id, result: structuredClone(result) });
    } catch (err) {
      this._receive({ id, error: String(err?.stack || err) });
    }
  }

  call(method, args = {}) {
    const id = ++this.seq;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      const c = { id, method, args };
      if (this.mode === 'thread') { this._runLocal(c); return; }
      if (!this.started) this.queue.push(c);
      this.worker.postMessage(c);
    });
  }
}

/** Shared engine for the page. */
export function engine() {
  if (!singleton) singleton = new EngineClient();
  return singleton;
}

let sidSeq = 0;
export const newSessionId = (prefix = 's') => `${prefix}${++sidSeq}`;
