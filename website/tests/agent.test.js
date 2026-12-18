// The closed loop (src/engine/agent.js runEpisode) against a scripted engine and model: the measureFirst rule
// only binds while the robot has no readings, keeps the choice of region with the model, and stays out of the
// way otherwise. With navigate: false (fixed evidence, how the site asks about our lab) the robot never moves.
import { describe, it, expect } from 'vitest';
import { runEpisode } from '../src/engine/agent.js';
import { MEASURE_FIRST_NOTE, FIXED_EVIDENCE_NOTE, DBM_NOTE } from '../src/engine/prompt.js';

function engine(n0) {
  let n = n0;
  const navs = [];
  return {
    navs,
    async call(m, a) {
      if (m === 'sessionSnapshot') return { roomStats: [{ id: 'Room_1' }, { id: 'Room_2' }], nReadings: n };
      if (m === 'sessionPrompt') return { system: 'S', user: `QUESTION: ${a.question}\nACTION:`, text: '' };
      if (m === 'sessionNavigate') { navs.push(a.region); n += 12; return { result: { ok: true, measurements: 12 }, snapshot: { nReadings: n } }; }
      if (m === 'sessionGrade') return { pass: true };
      throw new Error(`unexpected ${m}`);
    },
  };
}
/** A model that replies with the scripted actions in turn, then keeps answering. */
function model(script) {
  const calls = [];
  return { calls, name: 'scripted', complete: async (p) => { calls.push(p); return script[calls.length - 1] ?? '{"action":"answer","answer":"Room_1"}'; } };
}
const question = { id: 'q', text: 'Is the signal stronger in Room 1 or Room 2?' };
const NAV2 = '{"action":"navigate","region_id":"Room_2"}';

describe('runEpisode measureFirst', () => {
  it('is off by default: with no readings the model may answer at once', async () => {
    const eng = engine(0), m = model([]);
    const r = await runEpisode({ eng, sid: 's', question, backend: m });
    expect(r.steps).toBe(0);
    expect(m.calls).toHaveLength(1);
    expect(m.calls[0].schema.anyOf).toHaveLength(2);
    expect(m.calls[0].user).not.toContain(MEASURE_FIRST_NOTE);
  });

  it('with no readings, rejects an answer and lets the model pick where to measure, then answers', async () => {
    const eng = engine(0), m = model(['{"action":"answer","answer":"Room_1"}', NAV2]);
    const events = [];
    const r = await runEpisode({ eng, sid: 's', question, backend: m, measureFirst: true, onEvent: (e) => events.push(e.type) });
    expect(m.calls[0].user).toContain(MEASURE_FIRST_NOTE);
    expect(m.calls[0].schema.anyOf).toBeUndefined();            // navigate only
    expect(m.calls[0].schema.properties.action.const).toBe('navigate');
    expect(eng.navs).toEqual(['Room_2']);                         // the model's own choice
    expect(m.calls[2].schema.anyOf).toHaveLength(2);              // readings now exist: answering is allowed again
    expect(m.calls[2].user).not.toContain(MEASURE_FIRST_NOTE);
    expect(r).toMatchObject({ answer: 'Room_1', steps: 1, invalid: 1 });
    expect(events).toContain('invalid');
  });

  it('does nothing when the robot already has readings', async () => {
    const eng = engine(50), m = model([]);
    const r = await runEpisode({ eng, sid: 's', question, backend: m, measureFirst: true });
    expect(r.steps).toBe(0);
    expect(m.calls[0].schema.anyOf).toHaveLength(2);
    expect(m.calls[0].user).not.toContain(MEASURE_FIRST_NOTE);
  });

  it('an engine that does not report its readings never triggers it', async () => {
    const eng = engine(0), m = model([]);
    const call = eng.call.bind(eng);
    eng.call = async (k, a) => { const o = await call(k, a); if (k === 'sessionSnapshot') delete o.nReadings; return o; };
    const r = await runEpisode({ eng, sid: 's', question, backend: m, measureFirst: true });
    expect(r.steps).toBe(0);
  });

  it('the last step may always answer', async () => {
    const eng = engine(0), m = model([]);
    const r = await runEpisode({ eng, sid: 's', question, backend: m, measureFirst: true, L: 1 });
    expect(r.answer).toBe('Room_1');
    expect(m.calls[0].schema.anyOf).toHaveLength(2);
  });
});

describe('runEpisode with fixed evidence (navigate: false)', () => {
  it('asks once, with an answer-only schema and the fixed-evidence note, and never moves the robot', async () => {
    const eng = engine(150), m = model([]);
    const r = await runEpisode({ eng, sid: 's', question, backend: m, navigate: false, measureFirst: true });
    expect(m.calls).toHaveLength(1);
    expect(m.calls[0].schema.anyOf).toBeUndefined();
    expect(m.calls[0].schema.properties.action.const).toBe('answer');
    expect(m.calls[0].user).toContain(FIXED_EVIDENCE_NOTE);
    expect(m.calls[0].user).not.toContain(MEASURE_FIRST_NOTE);
    expect(eng.navs).toEqual([]);
    expect(r).toMatchObject({ answer: 'Room_1', steps: 0, invalid: 0 });
  });

  it('rejects a navigate reply (a backend without schema support) and takes the answer of the retry', async () => {
    const eng = engine(150), m = model([NAV2, '{"action":"answer","answer":"Room_2"}']);
    const events = [];
    const r = await runEpisode({ eng, sid: 's', question, backend: m, navigate: false, onEvent: (e) => events.push(e.type) });
    expect(eng.navs).toEqual([]);
    expect(m.calls).toHaveLength(2);
    expect(m.calls[1].user).toContain('the robot cannot move in this setting');
    expect(m.calls[1].user).not.toContain('VALID_REGIONS:');
    expect(r).toMatchObject({ answer: 'Room_2', steps: 0, invalid: 1 });
    expect(events).toEqual(['prompt', 'reply', 'invalid', 'reply', 'answer']);
  });

  it('gives up without moving when the retry still navigates', async () => {
    const eng = engine(150), m = model([NAV2, NAV2]);
    const r = await runEpisode({ eng, sid: 's', question, backend: m, navigate: false });
    expect(eng.navs).toEqual([]);
    expect(r).toMatchObject({ answer: null, steps: 0 });
  });
});

describe('runEpisode dbmNote', () => {
  it('is off by default', async () => {
    const eng = engine(5), m = model([]);
    await runEpisode({ eng, sid: 's', question, backend: m });
    expect(m.calls[0].user).not.toContain(DBM_NOTE);
  });

  it('adds the dBm note at every step, after the other notes', async () => {
    const eng = engine(0), m = model([NAV2]);
    const r = await runEpisode({ eng, sid: 's', question, backend: m, measureFirst: true, dbmNote: true });
    expect(r.steps).toBe(1);
    expect(m.calls).toHaveLength(2);
    expect(m.calls[0].user).toContain(`${MEASURE_FIRST_NOTE}\n${DBM_NOTE}`);
    expect(m.calls[1].user).toContain(DBM_NOTE);
    expect(m.calls[1].user).not.toContain(MEASURE_FIRST_NOTE);
  });

  it('works with fixed evidence', async () => {
    const eng = engine(5), m = model([]);
    await runEpisode({ eng, sid: 's', question, backend: m, navigate: false, dbmNote: true });
    expect(m.calls[0].user).toContain(`${FIXED_EVIDENCE_NOTE}\n${DBM_NOTE}`);
  });
});
