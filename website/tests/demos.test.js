import { describe, it, expect } from 'vitest';
import { words, rankKinds, selectDemos } from '../src/engine/demos.js';
import { retryNote } from '../src/engine/agent.js';

const bank = {
  demos: [
    { key: 'nav-strongest', fixed: false, trace: ['QUESTION: Where is the signal strongest?', 'ACTION: {"action":"answer","answer":"Room 2"}'] },
    { key: 'nav-strongest', fixed: true, trace: ['QUESTION: Where is the signal strongest? (fixed)', 'ACTION: {"action":"answer","answer":"Room 2"}'] },
    { key: 'scene-count', fixed: false, trace: ['QUESTION: How many rooms are there?', 'ACTION: {"action":"answer","answer":"4 rooms"}'] },
    { key: 'cf-door-one', fixed: false, trace: ['QUESTION: If the door closes, what changes?', 'ACTION: {"action":"answer","answer":"-3 dB"}'] },
  ],
  keys: {
    'nav-strongest': ['Where is the WiFi signal strongest?', 'Which room has the strongest signal?'],
    'scene-count': ['How many rooms does the home have?', 'Count the rooms in this home.'],
    'cf-door-one': ['If the door between Room 1 and Room 2 were closed, how would the signal change?'],
  },
};

describe('in-context examples', () => {
  it('normalises words', () => {
    expect(words('The rooms have 3.5 dB')).toEqual(['room', 'have', '#', 'db']);
    expect(words('Is Room_2 or room 3 better than this room?')).toEqual(['roomid', 'roomid', 'better', 'than', 'room']);
  });

  it('ranks the kind whose phrasings match the question first', () => {
    expect(rankKinds('Which room gets the strongest WiFi?', bank)[0].key).toBe('nav-strongest');
    expect(rankKinds('How many rooms are in this house?', bank)[0].key).toBe('scene-count');
    expect(rankKinds('What happens if the door to Room 2 is closed?', bank)[0].key).toBe('cf-door-one');
  });

  it('picks examples in the setting of the question and stops at k', () => {
    const [a] = selectDemos('Which room has the strongest signal?', bank, { k: 1, fixed: true });
    expect(a).toContain('(fixed)');
    expect(selectDemos('Which room has the strongest signal?', bank, { k: 1 })[0]).not.toContain('(fixed)');
    expect(selectDemos('strongest rooms door count', bank, { k: 2 })).toHaveLength(2);
  });

  it('never gives a fixed-evidence question an example that moves the robot', () => {
    const b2 = { ...bank, _ix: undefined, demos: [...bank.demos, { key: 'scene-count', fixed: false, trace: ['QUESTION: x', 'ACTION: {"action":"navigate","region_id":"Room_1"}'] }] };
    b2.demos = b2.demos.filter((d) => d.key !== 'scene-count' || d.trace[1].includes('navigate'));
    for (const t of selectDemos('Count the rooms in this home', b2, { k: 2, fixed: true })) expect(t).not.toContain('navigate');
    expect(selectDemos('Count the rooms in this home', b2, { k: 1 })[0]).toContain('navigate');
  });

  it('returns nothing without a bank or a matching question', () => {
    expect(selectDemos('Which room?', null)).toEqual([]);
    expect(selectDemos('zebra giraffe', bank)).toEqual([]);
  });
});

describe('retry note', () => {
  it('shows each allowed action with a valid region and lists the regions', () => {
    const n = retryNote('unknown region "Room 2 (Kitchen)"', ['Room_1', 'Room_2'], { tool: true, navigate: true, answer: true }, ['room_stats', 'source_estimate']);
    expect(n).toContain('{"action":"tool","name":"room_stats","args":{"room":"Room_1"}}');
    expect(n).toContain('{"action":"navigate","region_id":"Room_1"}');
    expect(n).toContain('"action":"answer"');
    expect(n).not.toContain('go_to');
    expect(n).toContain('without the room\'s name');
    expect(n.endsWith('VALID_REGIONS: Room_1, Room_2')).toBe(true);
  });

  it('gives the hint that fits the error', () => {
    expect(retryNote('unknown tool "stats"', ['Room_1'], { tool: true }, ['room_stats', 'path_loss'])).toContain('The tools are room_stats, path_loss.');
    expect(retryNote('no JSON object found', ['Room_1'], { answer: true })).toContain('Write only the JSON object');
  });
});
