// The in-browser model's constrained decoding. WebLLM 0.2.89 compiles `response_format: {type: 'json_object', schema}`
// with XGrammar's GrammarCompiler.compileJSONSchema(schema, true, undefined, undefined, true, 16), and the schema has
// to be a JSON string. These tests run the same XGrammar build (node_modules/@mlc-ai/web-xgrammar) through the same
// calls, so a grammar that fails to initialise in the browser fails here first.
import { describe, it, expect, beforeAll } from 'vitest';
import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { actionSchema, TOOL_NAMES } from '../src/engine/prompt.js';
import { webllmBackend } from '../src/engine/llm/backends.js';

// The package is an ES-module wrapper around an Emscripten CommonJS bundle that Node's ESM loader will not take
// as is: run it as CommonJS, letting its own dynamic import('module') through.
function loadXGrammar() {
  const file = createRequire(import.meta.url).resolve('@mlc-ai/web-xgrammar/lib/index.js');
  const mod = { exports: {} };
  const wrapped = `(function (exports, require, module, __filename, __dirname) {${readFileSync(file, 'utf8')}\n})`;
  vm.runInThisContext(wrapped, { filename: file, importModuleDynamically: vm.constants.USE_MAIN_CONTEXT_DEFAULT_LOADER })(
    mod.exports, createRequire(file), mod, file, path.dirname(file));
  return mod.exports;
}

const REGIONS = ['Room_1', 'Room_2', 'Room_3'];
let xg, compiler, info;

// A tiny byte-level vocabulary is enough for the compiler; acceptance is checked character by character.
beforeAll(async () => {
  xg = loadXGrammar();
  const vocab = [...Array(95)].map((_, i) => String.fromCharCode(32 + i));
  info = await xg.TokenizerInfo.createTokenizerInfo(vocab, 'raw', false, vocab.length, []);
  compiler = await xg.GrammarCompiler.createGrammarCompiler(info);
}, 60_000);

/** Compile exactly as WebLLM does and report whether the whole reply is accepted. */
async function accepts(schemaString, reply) {
  const g = await compiler.compileJSONSchema(schemaString, true, undefined, undefined, true, 16);
  const m = await xg.GrammarMatcher.createGrammarMatcher(g, undefined, true);
  const ok = m._acceptString(reply) && m.isTerminated();
  m.dispose(); g.dispose();
  return ok;
}

describe('action schema compiles in XGrammar (the in-browser model)', () => {
  it('an undefined schema is the reported "non-string to std::string" failure', async () => {
    await expect(compiler.compileJSONSchema(undefined, true, undefined, undefined, true, 16)).rejects.toThrow(/non-string/i);
  });

  it('the stringified closed-loop schema compiles and takes a navigate and an answer', async () => {
    const s = JSON.stringify(actionSchema(REGIONS));
    expect(await accepts(s, '{"action": "navigate", "region_id": "Room_2"}')).toBe(true);
    expect(await accepts(s, '{"action":"answer","answer":"Room_1 has the stronger signal."}')).toBe(true);
  });

  it('it rejects a region that is not in the scene and an answer without text', async () => {
    const s = JSON.stringify(actionSchema(REGIONS));
    expect(await accepts(s, '{"action": "navigate", "region_id": "Room_9"}')).toBe(false);
    expect(await accepts(s, '{"action": "answer"}')).toBe(false);
    expect(await accepts(s, 'Room_1')).toBe(false);
  });

  it('the navigate-only schema (no readings yet, measureFirst) takes a navigate and rejects an answer', async () => {
    const s = JSON.stringify(actionSchema(REGIONS, { answer: false }));
    expect(await accepts(s, '{"action": "navigate", "region_id": "Room_3"}')).toBe(true);
    expect(await accepts(s, '{"action":"answer","answer":"Room_1 has the stronger signal."}')).toBe(false);
  });

  it('the answer-only schema (fixed evidence, our lab) takes an answer and rejects a navigate', async () => {
    const s = JSON.stringify(actionSchema(REGIONS, { navigate: false }));
    expect(await accepts(s, '{"action":"answer","answer":"Room_1 has the stronger signal."}')).toBe(true);
    expect(await accepts(s, '{"action": "navigate", "region_id": "Room_3"}')).toBe(false);
  });

  it('the tool-agent schema takes a tool call with arguments', async () => {
    const s = JSON.stringify(actionSchema(REGIONS, { tools: TOOL_NAMES }));
    expect(await accepts(s, '{"action": "tool", "name": "rank_rooms", "args": {"metric": "mean", "rooms": ["Room_1", "Room_3"]}}')).toBe(true);
    expect(await accepts(s, '{"action": "tool", "name": "no_such_tool", "args": {}}')).toBe(false);
    expect(await accepts(s, '{"action": "navigate", "region_id": "Room_3"}')).toBe(true);
  });

  it('the tool-agent schema with go_to takes a region, an object id and the router, nothing else', async () => {
    const s = JSON.stringify(actionSchema(REGIONS, { tools: TOOL_NAMES, goTo: [...REGIONS, 'object_004', 'router'] }));
    expect(await accepts(s, '{"action": "go_to", "target": "Room_2"}')).toBe(true);
    expect(await accepts(s, '{"action": "go_to", "target": "object_004"}')).toBe(true);
    expect(await accepts(s, '{"action": "go_to", "target": "router"}')).toBe(true);
    expect(await accepts(s, '{"action": "go_to", "target": "the kitchen"}')).toBe(false);
    expect(await accepts(s, '{"action": "tool", "name": "scene", "args": {"object": "sofa"}}')).toBe(true);
    // fixed evidence: no go_to branch
    const f = JSON.stringify(actionSchema(REGIONS, { tools: TOOL_NAMES, navigate: false, goTo: [...REGIONS, 'router'] }));
    expect(await accepts(f, '{"action": "go_to", "target": "router"}')).toBe(false);
  });
});

describe('webllm backend request', () => {
  it('sends json_object with the schema as a JSON string', async () => {
    let req = null;
    const engine = { chat: { completions: { create: async (r) => { req = r; return { choices: [{ message: { content: '{"action":"answer","answer":"x"}' } }] }; } } } };
    const b = webllmBackend(engine, 'Qwen2.5-3B-Instruct-q4f16_1-MLC');
    const schema = actionSchema(REGIONS);
    await b.complete({ system: 's', user: 'u', schema });
    expect(req.response_format.type).toBe('json_object');
    expect(typeof req.response_format.schema).toBe('string');
    expect(JSON.parse(req.response_format.schema)).toEqual(schema);
    await b.complete({ system: 's', user: 'u' });
    expect(typeof req.response_format.schema).toBe('string');
  });
});
