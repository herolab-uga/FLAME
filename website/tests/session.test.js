import { describe, it, expect } from 'vitest';
import { SimWorld } from '../src/engine/world.js';
import { Session } from '../src/engine/session.js';
import { opts } from './helpers.js';

describe('FLaME-Sim scene session', () => {
  it('runs navigate + questions on a generated home', async () => {
    const w = await SimWorld.load('sim-medium-5107', opts);
    const s = new Session(w, { precollect: false });
    s.belief.add([[w.rooms[0].centroid[0], w.rooms[0].centroid[1]]], [w.fieldAt(...w.rooms[0].centroid)]);
    const res = s.navigate(w.rooms[2].id);
    expect(res.ok).toBe(true);
    const q = s.questions()[0];
    expect(s.truthOf(q.id).text.length).toBeGreaterThan(5);
  });
});

// The in-browser model has an 8,192-token context. A prompt given a token budget is shortened until its
// estimate fits; the estimate (PROMPT_CHARS_PER_TOKEN) is below the densest Qwen2.5 prompts measured.
describe('prompt token budget', () => {
  it('leaves the prompt unchanged without a budget and shortens a long one to fit', async () => {
    const { PROMPT_CHARS_PER_TOKEN } = await import('../src/engine/session.js');
    const { demonstrationSet } = await import('../src/engine/prompt.js');
    const w = await SimWorld.load('sim-complex-5209', opts);
    const s = new Session(w, { precollect: true });
    const cf = s.questions().find((q) => q.cf)?.cf ?? null;
    const base = { cf, fmt: 'full', cap: 160, cfCap: 60, ...demonstrationSet('explore', 4) };
    const free = s.prompt('If the router moves, which room gets better?', base);
    expect(free.fit).toEqual({ cap: 160, cfCap: 60, maxObjects: 40, demos: 4 });
    const est = (p) => (p.system.length + p.user.length) / PROMPT_CHARS_PER_TOKEN;
    const fitted = s.prompt('If the router moves, which room gets better?', { ...base, budget: 4000 });
    expect(est(free)).toBeGreaterThan(4000);
    expect(est(fitted)).toBeLessThanOrEqual(4000);
    expect(fitted.user).toContain('QUESTION: If the router moves');
    expect(fitted.user).toContain('VALID_REGIONS');
  });
});
