import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { SYSTEM_PROMPT, DEFAULT_DEMONSTRATIONS } from '../src/engine/prompt.js';
import { describeToken } from '../src/engine/memory.js';
import { parseAction } from '../src/engine/llm/parse.js';

const ref = JSON.parse(readFileSync(new URL('./reference.json', import.meta.url)));

describe('prompt = release/flame/flame/llm/prompt.py', () => {
  it('system prompt is verbatim', () => expect(SYSTEM_PROMPT).toBe(ref.prompt.system));
  it('demonstrations render identically', () => expect(DEFAULT_DEMONSTRATIONS.map((d) => d.render())).toEqual(ref.prompt.demonstrations));
  it('descriptors match descriptors.describe_token', () => {
    const s = ref.descriptor.support;
    expect(describeToken(37, s)).toBe(ref.descriptor.full);
    expect(describeToken(37, s, 'factual', 'compact')).toBe(ref.descriptor.compact);
    expect(describeToken(37, s, 'factual', 'minimal')).toBe(ref.descriptor.minimal);
    expect(describeToken(37, s, 'counterfactual')).toBe(ref.descriptor.edited);
  });
});

describe('action parser', () => {
  const valid = ['Room_1', 'Room_2', 'Room_3'];
  it('accepts a clean navigate', () => expect(parseAction('{"action":"navigate","region_id":"Room_2"}', valid)).toMatchObject({ ok: true, action: 'navigate', region: 'Room_2' }));
  it('accepts an answer wrapped in prose / code fences', () => expect(parseAction('Sure!\n```json\n{"action": "answer", "answer": "Room_1 is strongest."}\n```', valid)).toMatchObject({ ok: true, action: 'answer' }));
  it('normalises region spelling', () => expect(parseAction('{"action":"navigate","region_id":"room 3"}', valid)).toMatchObject({ ok: true, region: 'Room_3' }));
  it('rejects an invented region', () => expect(parseAction('{"action":"navigate","region_id":"Kitchen_9"}', valid)).toMatchObject({ ok: false }));
  it('rejects garbage', () => expect(parseAction('I think we should go left', valid)).toMatchObject({ ok: false }));
  it('handles braces inside strings', () => expect(parseAction('{"action":"answer","answer":"use {this} wisely"}', valid)).toMatchObject({ ok: true, answer: 'use {this} wisely' }));
});
