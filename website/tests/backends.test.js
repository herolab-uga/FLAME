// What a visitor reads when a model fails. Every backend throws an Error with text a person can act on, whatever
// the library threw (Puter rejects with plain objects, fetch with a bare TypeError, WebLLM with GPU messages).
import { describe, it, expect, vi, afterEach } from 'vitest';
import { errorText, puterErrorText, puterBackend, endpointBackend, webllmBackend, ENGINE_LOST, GPU_RESET, GPU_NEED, flameModel, PUTER_MODELS, openaiBackend, openaiErrorText, listOpenAIModels, anthropicBackend, anthropicErrorText, CLAUDE_MODELS } from '../src/engine/llm/backends.js';
import * as AnthropicSDK from '@anthropic-ai/sdk';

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

describe('puter backend, Stop', () => {
  it('stops waiting at once when the run is stopped, even though Puter keeps going', async () => {
    let finish;
    const puter = { ai: { chat: vi.fn(() => new Promise((resolve) => { finish = resolve; })) } };
    const b = puterBackend(puter, PUTER_MODELS[0].id);
    const ctl = new AbortController(); b.signal = ctl.signal;
    const p = b.complete(P);
    ctl.abort();
    await expect(p).rejects.toMatchObject({ name: 'AbortError' });
    finish({ message: { content: 'late' } });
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

  // a lost device makes WebLLM unload the model mid-request; the request then fails on a deleted grammar matcher
  const dropped = () => new Error('Cannot pass deleted object as a pointer of type GrammarMatcher');
  const ok = (content) => ({ chat: { completions: { create: vi.fn().mockResolvedValue({ choices: [{ message: { content } }] }) } } });

  it('reloads a dropped model once and repeats the step', async () => {
    const dead = { chat: { completions: { create: vi.fn().mockRejectedValue(dropped()) } } };
    const fresh = ok('{"action":"answer","answer":"Room_2"}');
    const reload = vi.fn().mockResolvedValue(fresh);
    const b = webllmBackend(dead, 'FLaME-Qwen2.5-7B-Instruct-q4f16_1-MLC', reload);
    await expect(b.complete({ ...P, schema: { type: 'object' } })).resolves.toBe('{"action":"answer","answer":"Room_2"}');
    expect(reload).toHaveBeenCalledTimes(1);
    expect(fresh.chat.completions.create).toHaveBeenCalledTimes(1);
    // later steps of the same run use the reloaded engine
    await b.complete({ ...P, schema: { type: 'object' } });
    expect(dead.chat.completions.create).toHaveBeenCalledTimes(1);
  });

  it('gives up with plain words when the model drops again', async () => {
    const dead = () => ({ chat: { completions: { create: vi.fn().mockRejectedValue(dropped()) } } });
    const reload = vi.fn().mockImplementation(async () => dead());
    const b = webllmBackend(dead(), 'FLaME-Qwen2.5-7B-Instruct-q4f16_1-MLC', reload);
    await expect(b.complete({ ...P, schema: { type: 'object' } })).rejects.toThrow(/GPU dropped the model\. Press Ask the robot/);
    await expect(b.complete({ ...P, schema: { type: 'object' } })).rejects.toThrow(/GPU dropped the model\. Press Ask the robot/);
    expect(reload).toHaveBeenCalledTimes(1);
  });

  it('leaves other errors alone', async () => {
    const eng = { chat: { completions: { create: vi.fn().mockRejectedValue(new Error('Prompt is too long')) } } };
    const reload = vi.fn();
    await expect(webllmBackend(eng, 'm', reload).complete({ ...P, schema: { type: 'object' } })).rejects.toThrow('Prompt is too long');
    expect(reload).not.toHaveBeenCalled();
  });
});

// OpenAI and Claude run with the visitor's own key. Requests go straight to the provider and failures name the
// next step (check the key, pick another model, add credit).
const json = (status, body) => ({ ok: status < 400, status, json: async () => body });
describe('openai backend', () => {
  it('sends JSON mode with max_completion_tokens and no temperature, and returns the reply', async () => {
    const f = vi.fn().mockResolvedValue(json(200, { choices: [{ message: { content: '{"action":"answer","answer":"ok"}' } }] }));
    await expect(openaiBackend({ apiKey: 'sk-x', model: 'gpt-5.5' }, { fetchFn: f }).complete(P)).resolves.toBe('{"action":"answer","answer":"ok"}');
    const [url, init] = f.mock.calls[0];
    expect(url).toBe('https://api.openai.com/v1/chat/completions');
    expect(init.headers.Authorization).toBe('Bearer sk-x');
    const body = JSON.parse(init.body);
    expect(body).toMatchObject({ model: 'gpt-5.5', response_format: { type: 'json_object' }, max_completion_tokens: 8000 });
    expect(body).not.toHaveProperty('temperature');
    expect(body).not.toHaveProperty('max_tokens');
  });
  it('names the next step for a bad key, a model the key cannot use and an empty balance', async () => {
    const run = (r) => openaiBackend({ apiKey: 'k', model: 'gpt-5.5' }, { fetchFn: vi.fn().mockResolvedValue(r) }).complete(P);
    await expect(run(json(401, { error: { message: 'Incorrect API key' } }))).rejects.toThrow('OpenAI did not accept this API key. Check the key and try again');
    await expect(run(json(404, { error: { code: 'model_not_found' } }))).rejects.toThrow('This API key cannot use gpt-5.5. Choose another model in the list');
    await expect(run(json(429, { error: { code: 'insufficient_quota', message: 'You exceeded your current quota' } }))).rejects.toThrow(/no credit left/);
    expect(openaiErrorText(429, { error: { message: 'Rate limit reached' } }, 'm')).toMatch(/rate limit/);
    expect(openaiErrorText(503, null, 'm')).toMatch(/busy/);
    expect(openaiErrorText(400, { error: { message: 'Bad thing.' } }, 'm')).toBe('OpenAI returned 400 (Bad thing)');
  });
  it('says when api.openai.com cannot be reached', async () => {
    const f = vi.fn().mockRejectedValue(new TypeError('Failed to fetch'));
    await expect(openaiBackend({ apiKey: 'k', model: 'm' }, { fetchFn: f }).complete(P)).rejects.toThrow(/Could not reach api.openai.com/);
  });
  it('lists only current chat models, preferred ones first, never GPT-4', async () => {
    const data = ['gpt-4o', 'gpt-4.1', 'o3', 'gpt-5-mini', 'gpt-5.5', 'gpt-5.5-realtime', 'gpt-image-1', 'text-embedding-3-small', 'gpt-5.2', 'gpt-5-codex', 'gpt-5-chat-latest'].map((id) => ({ id }));
    const ids = await listOpenAIModels('k', { fetchFn: vi.fn().mockResolvedValue(json(200, { data })) });
    expect(ids).toEqual(['gpt-5.5', 'gpt-5.2', 'gpt-5-mini', 'o3']);
    expect(ids.some((id) => id.startsWith('gpt-4'))).toBe(false);
    await expect(listOpenAIModels('k', { fetchFn: vi.fn().mockResolvedValue(json(401, {})) })).rejects.toThrow('OpenAI did not accept this API key');
  });
});

describe('claude backend (official SDK)', () => {
  const ok = (content, stop = 'end_turn') => new Response(JSON.stringify({ id: 'msg_1', type: 'message', role: 'assistant', model: 'claude-opus-5-5', content, stop_reason: stop, usage: { input_tokens: 1, output_tokens: 1 } }), { status: 200, headers: { 'content-type': 'application/json' } });
  const fail = (status, message, type = 'invalid_request_error') => new Response(JSON.stringify({ type: 'error', error: { type, message } }), { status, headers: { 'content-type': 'application/json' } });
  const schema = { type: 'object', properties: { action: { type: 'string' } }, required: ['action'], additionalProperties: false };
  it('offers Claude Opus 5.5 by default', () => {
    expect(CLAUDE_MODELS.find((m) => m.default)?.id).toBe('claude-opus-5-5');
  });
  it('caches the system prompt, constrains the reply to the schema and asks for refusal fallbacks', async () => {
    const f = vi.fn().mockResolvedValue(ok([{ type: 'text', text: '{"action":"answer"}' }]));
    vi.stubGlobal('fetch', f);
    await expect(anthropicBackend({ apiKey: 'sk-ant-x', model: 'claude-opus-5-5' }, { sdk: AnthropicSDK }).complete({ ...P, schema })).resolves.toBe('{"action":"answer"}');
    const [url, init] = f.mock.calls[0];
    expect(String(url)).toBe('https://api.anthropic.com/v1/messages');
    const body = JSON.parse(init.body);
    expect(body).toMatchObject({ model: 'claude-opus-5-5', fallbacks: 'default', system: [{ type: 'text', text: 's', cache_control: { type: 'ephemeral' } }], messages: [{ role: 'user', content: 'u' }], output_config: { effort: 'medium', format: { type: 'json_schema', schema } } });
    const hdr = new Headers(init.headers);
    expect(`${hdr.get('x-api-key')} ${hdr.get('authorization')}`).toContain('sk-ant-x');   // SDK 1.x sends the key as a bearer token
    expect(hdr.get('anthropic-dangerous-direct-browser-access')).toBe('true');
    expect(hdr.get('anthropic-beta')).toContain('server-side-fallback-2026-07-01');
  });
  it('drops the format for a schema with an open object, and the fallbacks for Haiku', async () => {
    const f = vi.fn().mockResolvedValue(ok([{ type: 'text', text: '{}' }]));
    vi.stubGlobal('fetch', f);
    await anthropicBackend({ apiKey: 'k', model: 'claude-haiku-5-5' }, { sdk: AnthropicSDK }).complete({ ...P, schema: { type: 'object', additionalProperties: true } });
    const body = JSON.parse(f.mock.calls[0][1].body);
    expect(body.output_config).toEqual({ effort: 'medium' });
    expect(body).not.toHaveProperty('fallbacks');
  });
  it('goes on without the schema when the API turns it down', async () => {
    const f = vi.fn().mockResolvedValueOnce(fail(400, 'output_config.format.schema: anyOf is not supported at the root')).mockImplementation(async () => ok([{ type: 'text', text: '{"action":"answer","answer":"x"}' }]));
    vi.stubGlobal('fetch', f);
    const b = anthropicBackend({ apiKey: 'k', model: 'claude-opus-5-5' }, { sdk: AnthropicSDK });
    await expect(b.complete({ ...P, schema })).resolves.toBe('{"action":"answer","answer":"x"}');
    await b.complete({ ...P, schema });
    expect(f).toHaveBeenCalledTimes(3);
    expect(JSON.parse(f.mock.calls[1][1].body).output_config).toEqual({ effort: 'medium' });
    expect(JSON.parse(f.mock.calls[2][1].body).output_config).toEqual({ effort: 'medium' });
  });
  it('turns a refusal into a next step', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(ok([], 'refusal')));
    await expect(anthropicBackend({ apiKey: 'k', model: 'claude-opus-5-5' }, { sdk: AnthropicSDK }).complete(P)).rejects.toThrow('Claude Opus 5.5 declined this question. Ask it in other words, or choose another model');
  });
  it('names the next step for a bad key, an unavailable model and an empty balance', async () => {
    const run = (r) => { vi.stubGlobal('fetch', vi.fn().mockResolvedValue(r)); return anthropicBackend({ apiKey: 'k', model: 'claude-sonnet-5-5' }, { sdk: AnthropicSDK }).complete(P); };
    await expect(run(fail(401, 'invalid x-api-key', 'authentication_error'))).rejects.toThrow('Anthropic did not accept this API key. Check the key and try again');
    await expect(run(fail(404, 'model: claude-sonnet-5-5', 'not_found_error'))).rejects.toThrow('Claude Sonnet 5.5 is not available to this API key. Choose another Claude model');
    await expect(run(fail(400, 'Your credit balance is too low to access the Anthropic API.'))).rejects.toThrow(/no credit left/);
    const A = AnthropicSDK.default;
    expect(anthropicErrorText(new A.RateLimitError(429, { error: { message: 'slow down' } }, 'slow down', new Headers()), A)).toMatch(/rate limit/);
  });
  it('keeps a stop as an AbortError', async () => {
    // the visitor presses Stop while the request is out
    vi.stubGlobal('fetch', vi.fn((url, init) => new Promise((_, reject) => init.signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError'))))));
    const b = anthropicBackend({ apiKey: 'k', model: 'claude-opus-5-5' }, { sdk: AnthropicSDK });
    const ac = new AbortController();
    b.signal = ac.signal;
    const p = b.complete(P);
    setTimeout(() => ac.abort(), 10);
    await expect(p).rejects.toMatchObject({ name: 'AbortError' });
  });
});

describe('graphics driver reset (Windows)', () => {
  // as a visitor saw it when the in-browser 7B was loaded again after the GPU reset
  const seen = "Failed to execute 'requestDevice' on 'GPUAdapter': D3D12 create command queue failed with DXGI_ERROR_DEVICE_REMOVED (0x887A0005) at CheckHRESULTImpl (..\\..\\third_party\\dawn\\src\\dawn\\native\\d3d\\D3DError.cpp:119)";
  it('is recognised at load and mid-run', () => {
    expect(GPU_RESET.test(seen)).toBe(true);
    expect(ENGINE_LOST.test('D3D12 device removed')).toBe(true);
    expect(GPU_RESET.test('Network error: load failed')).toBe(false);
  });
  it('each model states the GPU memory it needs', () => {
    expect(flameModel({ url: 'https://huggingface.co/x/FLaME-Qwen2.5-7B-Instruct-q4f16_1-MLC' }).gpu).toBe(GPU_NEED['7']);
    expect(flameModel({ url: 'https://huggingface.co/x/FLaME-Qwen2.5-3B-Instruct-q4f16_1-MLC' }).gpu).toBe(GPU_NEED['3']);
  });
});
