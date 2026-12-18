// The fine-tuned agent's go_to action and scene tool (src/engine/tools.js, sensing.js executeGoTo): go_to
// drives to a region, an object or the agent's own router estimate and stops, without navigate's sensing sweep;
// the scene tool reports where the robot is and what the scene graph holds; the parser maps go_to replies.
import { describe, it, expect, beforeAll } from 'vitest';
import { SimWorld } from '../src/engine/world.js';
import { Session } from '../src/engine/session.js';
import { toolboxOf, agentGoTo, regionAt, labelMatches, canonLabel } from '../src/engine/tools.js';
import { parseAction } from '../src/engine/llm/parse.js';
import { TOOL_NAMES } from '../src/engine/prompt.js';
import { opts } from './helpers.js';

let world;
beforeAll(async () => { world = await SimWorld.load('sim-medium-5107', opts); });
const session = () => new Session(world, { seed: 7 });

describe('object labels', () => {
  it('match plurals, synonyms and head nouns', () => {
    expect(canonLabel('Fridges')).toBe('refrigerator');
    expect(canonLabel('TV')).toBe('television');
    expect(labelMatches('office chair', 'chairs')).toBe(true);
    expect(labelMatches('cardboard boxes', 'box')).toBe(true);
    expect(labelMatches('microwave', 'microwaves')).toBe(true);
    expect(labelMatches('chair', 'office chair')).toBe(false);
  });
});

describe('scene tool', () => {
  it('reports the robot region and per-region object counts that add up', () => {
    const S = session(), tb = toolboxOf(S).reset();
    const r = tb.call('scene', {}).result;
    expect(r.robot.room).toBe(regionAt(world, S.robot.x, S.robot.y));
    expect(r.regions).toHaveLength(world.rooms.length);
    expect(r.regions.reduce((a, x) => a + x.objects, 0)).toBeLessThanOrEqual(r.object_count);
  });
  it('lists one region and finds objects by label', () => {
    const S = session(), tb = toolboxOf(S).reset();
    const k = tb.call('scene', { room: 'kitchen' }).result;
    expect(k.room).toBe('Room_3');
    expect(k.objects.microwave).toBe(4);
    const f = tb.call('scene', { object: 'fridge' }).result;
    expect(f.count).toBe(1);
    expect(f.rooms[0].room).toBe('Room_3');
    expect(tb.call('scene', { object: 'piano' }).result.count).toBe(0);
  });
});

describe('go_to', () => {
  it('drives into a region and stops there, counting one step, with readings only along the route', () => {
    const S = session(), tb = toolboxOf(S).reset();
    const target = world.rooms.find((r) => r.id !== regionAt(world, S.robot.x, S.robot.y)).id;
    const n0 = S.belief.readings.length, s0 = S.steps;
    const res = agentGoTo(S, tb, target);
    expect(res.ok).toBe(true);
    expect(res.region).toBe(target);
    expect(S.steps).toBe(s0 + 1);
    expect(res.segments).toHaveLength(1);                       // one route, no sensing sweep
    expect(S.belief.readings.length - n0).toBe(res.measurements);
    expect(tb.lines().at(-1)).toMatch(new RegExp(`^go_to\\("${target}"\\) -> .*"stopped_in":"${target}"`));
    const again = agentGoTo(S, tb, target);
    expect(again.already).toBe(true);
  });
  it('stops beside an object, on its side of the walls', () => {
    const S = session(), tb = toolboxOf(S).reset();
    const bed = world.objects.find((o) => o.label === 'bed');
    const res = agentGoTo(S, tb, bed.id);
    expect(res.ok).toBe(true);
    expect(res.region).toBe(bed.room);
    const gap = Math.hypot(Math.max(bed.rect[0] - S.robot.x, 0, S.robot.x - bed.rect[2]), Math.max(bed.rect[1] - S.robot.y, 0, S.robot.y - bed.rect[3]));
    expect(gap).toBeLessThan(1.2);
  });
  it('refuses the router before the agent has an estimate, without moving', () => {
    const S = session(), tb = toolboxOf(S).reset();
    const x0 = S.robot.x, y0 = S.robot.y;
    const res = agentGoTo(S, tb, 'router');
    expect(res.ok).toBe(false);
    expect([S.robot.x, S.robot.y]).toEqual([x0, y0]);
  });
});

describe('parser', () => {
  const valid = ['Room_1', 'Room_2'], goTo = [...valid, 'object_004', 'router'];
  it('reads go_to with a region, an object id or the router', () => {
    expect(parseAction('{"action":"go_to","target":"Room 2"}', valid, {}, { tools: TOOL_NAMES, goTo })).toMatchObject({ ok: true, action: 'go_to', target: 'Room_2' });
    expect(parseAction('{"action":"go_to","target":"object_004"}', valid, {}, { tools: TOOL_NAMES, goTo })).toMatchObject({ ok: true, target: 'object_004' });
    expect(parseAction('{"action":"go_to","target":"the access point"}', valid, {}, { tools: TOOL_NAMES, goTo })).toMatchObject({ ok: true, target: 'router' });
    expect(parseAction('{"action":"go_to","target":"Room_9"}', valid, {}, { tools: TOOL_NAMES, goTo }).ok).toBe(false);
  });
  it('keeps "go" meaning navigate for the paper loop (no go_to targets)', () => {
    expect(parseAction('{"action":"go","region_id":"Room_2"}', valid)).toMatchObject({ ok: true, action: 'navigate', region: 'Room_2' });
  });
});
