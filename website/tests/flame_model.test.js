// Our fine-tuned model in the browser: hidden until its MLC build has an address, then loaded through WebLLM on
// the prebuilt library of the Qwen2.5 model it was fine-tuned from, with the page's 8,192-token context.
import { describe, it, expect, vi } from 'vitest';

const created = [];
vi.mock('@mlc-ai/web-llm', () => ({
  prebuiltAppConfig: {
    useIndexedDBCache: false,
    model_list: [
      { model: 'https://huggingface.co/mlc-ai/Qwen2.5-7B-Instruct-q4f16_1-MLC', model_id: 'Qwen2.5-7B-Instruct-q4f16_1-MLC',
        model_lib: 'https://libs.example/v0_2_87/Qwen2-7B-Instruct-q4f16_1_cs1k-webgpu.wasm', vram_required_MB: 5106.67, overrides: { context_window_size: 4096 } },
      { model: 'https://huggingface.co/mlc-ai/Qwen2.5-3B-Instruct-q4f16_1-MLC', model_id: 'Qwen2.5-3B-Instruct-q4f16_1-MLC', model_lib: 'https://libs.example/3b.wasm' },
    ],
  },
  // reload fails for ids starting with "Broken", as a GPU or download failure would
  MLCEngine: class {
    constructor(engineCfg) { this.engineCfg = engineCfg; this.unloaded = false; }
    async reload(id, chatOpts) { created.push({ id, engineCfg: this.engineCfg, chatOpts, engine: this }); if (id.startsWith('Broken')) throw new Error('requestDevice failed'); }
    async unload() { this.unloaded = true; }
  },
}));

const { flameModel, flameModels, loadWebLLM, RATINGS, FLAME_RATING, ratingOf, WEBLLM_MODELS, PUTER_MODELS } = await import('../src/engine/llm/backends.js');

describe('our fine-tuned model', () => {
  it('is hidden until its build has an address', () => {
    expect(flameModel(undefined)).toBeNull();
    expect(flameModel({ url: '' })).toBeNull();
  });

  it('is a tool-loop model on the 7B base', () => {
    const m = flameModel({ url: 'https://huggingface.co/org/FLaME-Qwen2.5-7B-Instruct-q4f16_1-MLC', label: 'Qwen2.5 7B fine-tuned on FLaME-Sim' });
    expect(m).toMatchObject({ id: 'FLaME-Qwen2.5-7B-Instruct-q4f16_1-MLC', loop: 'tool', base: 'Qwen2.5-7B-Instruct-q4f16_1-MLC', f16: true });
    expect(m.label).toBe('Qwen2.5 7B fine-tuned on FLaME-Sim');
  });

  it('takes its base model and id from the size in the build name', () => {
    const m = flameModel({ url: 'https://huggingface.co/org/FLaME-Qwen2.5-3B-Instruct-q4f16_1-MLC', size: '1.5 GB' });
    expect(m).toMatchObject({ id: 'FLaME-Qwen2.5-3B-Instruct-q4f16_1-MLC', base: 'Qwen2.5-3B-Instruct-q4f16_1-MLC', label: 'Qwen2.5 3B fine-tuned on FLaME-Sim', size: '1.5 GB', loop: 'tool' });
  });

  it('lists every published build in order and leaves out the unpublished ones', () => {
    const list = flameModels([
      { url: '', label: 'Qwen2.5 3B fine-tuned on FLaME-Sim' },
      { url: 'https://huggingface.co/org/FLaME-Qwen2.5-7B-Instruct-q4f16_1-MLC' },
    ]);
    expect(list.map((m) => m.id)).toEqual(['FLaME-Qwen2.5-7B-Instruct-q4f16_1-MLC']);
    expect(flameModels({ url: 'https://huggingface.co/org/FLaME-Qwen2.5-3B-Instruct-q4f16_1-MLC' }).map((m) => m.base)).toEqual(['Qwen2.5-3B-Instruct-q4f16_1-MLC']);
    expect(flameModels(undefined)).toEqual([]);
  });

  it('loads with the base model library and our weights', async () => {
    const m = flameModel({ url: 'https://huggingface.co/org/FLaME-Qwen2.5-7B-Instruct-q4f16_1-MLC' });
    await loadWebLLM(m.id, () => {}, m);
    const c = created.at(-1);
    expect(c.id).toBe(m.id);
    expect(c.chatOpts).toEqual({ context_window_size: 8192 });
    const rec = c.engineCfg.appConfig.model_list.find((x) => x.model_id === m.id);
    expect(rec.model).toBe(m.url);
    expect(rec.model_lib).toMatch(/Qwen2-7B-Instruct-q4f16_1_cs1k-webgpu\.wasm$/);
    expect(rec.overrides.context_window_size).toBe(8192);
    // the prebuilt models stay available
    expect(c.engineCfg.appConfig.model_list.some((x) => x.model_id === 'Qwen2.5-3B-Instruct-q4f16_1-MLC')).toBe(true);
  });

  it('loads a prebuilt model without an app config', async () => {
    await loadWebLLM('Qwen2.5-3B-Instruct-q4f16_1-MLC', () => {});
    expect(created.at(-1).engineCfg.appConfig).toBeUndefined();
  });

  it('says so when this WebLLM has no library for the base model', async () => {
    const m = { ...flameModel({ url: 'https://huggingface.co/org/x' }), id: 'FLaME-other', base: 'Missing-Model' };
    await expect(loadWebLLM(m.id, () => {}, m)).rejects.toThrow(/no library for Missing-Model/);
  });

  it('gives the memory of a model that failed to load back, and does not reuse the old one after the failure', async () => {
    const a = await loadWebLLM('Qwen2.5-3B-Instruct-q4f16_1-MLC', () => {});
    await expect(loadWebLLM('Broken-model', () => {})).rejects.toThrow(/requestDevice/);
    expect(created.at(-1).engine.unloaded).toBe(true);
    // the 3B was unloaded for the failed load, so asking for it again builds a new engine
    expect(a.unloaded).toBe(true);
    const b = await loadWebLLM('Qwen2.5-3B-Instruct-q4f16_1-MLC', () => {});
    expect(b).not.toBe(a);
    expect(b.unloaded).toBe(false);
  });
});

describe('model ratings', () => {
  it('keeps the authors\' numbers: FLaME 9, fine-tuned 7B 6, fine-tuned 3B 4, base 7B 4, every other model 3 to 1', () => {
    expect(FLAME_RATING).toBe(9);
    expect(ratingOf('FLaME-Qwen2.5-7B-Instruct-q4f16_1-MLC')).toBe(6);
    expect(ratingOf('FLaME-Qwen2.5-3B-Instruct-q4f16_1-MLC')).toBe(4);
    expect(ratingOf('Qwen2.5-7B-Instruct-q4f16_1-MLC')).toBe(4);
    const top = new Set(['FLaME-Qwen2.5-7B-Instruct-q4f16_1-MLC', 'FLaME-Qwen2.5-3B-Instruct-q4f16_1-MLC', 'Qwen2.5-7B-Instruct-q4f16_1-MLC']);
    for (const [id, r] of Object.entries(RATINGS)) if (!top.has(id)) expect(r, id).toBeGreaterThanOrEqual(1), expect(r, id).toBeLessThan(4);
    expect(ratingOf('my-own-endpoint-model')).toBeNull();
  });

  it('rates every model the pickers offer and says what to expect from it', () => {
    const ours = flameModels([{ url: 'https://huggingface.co/org/FLaME-Qwen2.5-3B-Instruct-q4f16_1-MLC' }, { url: 'https://huggingface.co/org/FLaME-Qwen2.5-7B-Instruct-q4f16_1-MLC' }]);
    for (const m of [...ours, ...WEBLLM_MODELS, ...PUTER_MODELS]) {
      expect(ratingOf(m.id), m.id).not.toBeNull();
      expect(m.about, m.id).toMatch(/\.$/);
    }
  });
});

