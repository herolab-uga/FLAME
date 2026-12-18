// What a visitor reads when a model fails. Every backend throws an Error with text a person can act on, whatever
// the library threw (Puter rejects with plain objects, fetch with a bare TypeError, WebLLM with GPU messages).
import { describe, it, expect, vi, afterEach } from 'vitest';
import { errorText, puterErrorText, puterBackend, endpointBackend, webllmBackend, PUTER_MODELS } from '../src/engine/llm/backends.js';

const P = { system: 's', user: 'u' };
afterEach(() => vi.unstubAllGlobals());

describe('errorText', () => {
  it('reads Errors, strings and Puter-style objects', () => {
    expect(errorText(new Error('boom'))).toBe('boom');
    expect(errorText('plain')).toBe('plain');
    expect(errorText({ success: false, error: { code: 'x', message: 'from puter' } })).toBe('from puter');
    expect(errorText({ error: 'flat' })).toBe('flat');
    expect(errorText(null)).toBe('Unknown error');
    expect(errorText({ odd: 1 })).toBe('{"odd":1}');
  });
});

describe('puter backend', () => {
  it('offers only canonical model ids, with one default', () => {
    expect(PUTER_MODELS.filter((m) => m.default)).toHaveLength(1);
    for (const m of PUTER_MODELS) expect(m.id).toMatch(/^[a-z-]+:[\w.-]+\/[\w.-]+$/);
  });
  it('turns a rejected object into a readable Error', async () => {
    const puter = { ai: { chat: vi.fn().mockRejectedValue({ success: false, error: { code: 'insufficient_funds', message: 'Insufficient funds' } }) } };
    await expect(puterBackend(puter, PUTER_MODELS[0].id).complete(P)).rejects.toThrow(/free Puter allowance is used up/);
  });
  it('names a model Puter no longer offers', async () => {
    const puter = { ai: { chat: vi.fn().mockRejectedValue({ error: { message: 'Model not found: qwen/old' } }) } };
    await expect(puterBackend(puter, 'qwen/old').complete(P)).rejects.toThrow(/does not offer this model/);
  });
  it('treats a resolved { success: false } as a failure, not an empty reply', async () => {
    const puter = { ai: { chat: vi.fn().mockResolvedValue({ success: false, error: { message: 'Something odd' } }) } };
    await expect(puterBackend(puter, PUTER_MODELS[0].id).complete(P)).rejects.toThrow(/Puter returned an error \(Something odd\)/);
  });
  it('passes a normal reply through and drops a think block', async () => {
    const puter = { ai: { chat: vi.fn().mockResolvedValue({ message: { content: '<think>x</think>{"action":"answer","answer":"ok"}' } }) } };
    await expect(puterBackend(puter, PUTER_MODELS[0].id).complete(P)).resolves.toBe('{"action":"answer","answer":"ok"}');
  });
  it('keeps a stop as an AbortError', async () => {
    const puter = { ai: { chat: vi.fn().mockRejectedValue(new DOMException('aborted', 'AbortError')) } };
    await expect(puterBackend(puter, PUTER_MODELS[0].id).complete(P)).rejects.toMatchObject({ name: 'AbortError' });
  });
  it('maps auth failures and keeps unknown text', () => {
    expect(puterErrorText({ error: { message: 'Unauthorized' } })).toMatch(/sign in again/);
    expect(puterErrorText(new Error('weird.'))).toBe('Puter returned an error (weird)');
  });
});

describe('endpoint backend', () => {
  it('says what to check when the server cannot be reached', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')));
    await expect(endpointBackend({ url: 'https://example.invalid/v1', model: 'm' }).complete(P)).rejects.toThrow(/Could not reach the endpoint.*CORS/);
  });
  it('reports the status, the server message and the next check', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, status: 401, json: async () => ({ error: { message: 'bad key' } }) }));
    await expect(endpointBackend({ url: 'https://example.invalid/v1', model: 'm' }).complete(P)).rejects.toThrow('The endpoint returned 401 (bad key). Check the API key');
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, status: 404, json: async () => { throw new Error('not json'); } }));
    await expect(endpointBackend({ url: 'https://example.invalid/v1', model: 'm' }).complete(P)).rejects.toThrow('The endpoint returned 404. Check the URL and the model name');
  });
});

describe('webllm backend', () => {
  it('explains a lost GPU device', async () => {
    const eng = { chat: { completions: { create: vi.fn().mockRejectedValue(new Error('Device was lost. Out of memory')) } } };
    await expect(webllmBackend(eng, 'Qwen2.5-3B-Instruct-q4f16_1-MLC').complete({ ...P, schema: { type: 'object' } })).rejects.toThrow(/GPU stopped the model/);
  });
});
