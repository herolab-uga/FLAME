// The scene graph a FLaME-Sim robot builds as it explores (src/engine/perception.js): the camera model, the
// persistence rule, and what the prompt, the tools and the page see while regions are unexplored.
import { describe, it, expect, beforeAll } from 'vitest';
import { SimWorld } from '../src/engine/world.js';
import { Session } from '../src/engine/session.js';
import { Perception, CAMERA } from '../src/engine/perception.js';
import { toolboxOf } from '../src/engine/tools.js';
import { AGENT_SYSTEM_PROMPT, AGENT_SYSTEM_PROMPT_EXPLORE } from '../src/engine/prompt.js';
import { opts } from './helpers.js';

let world;
beforeAll(async () => { world = await SimWorld.load('sim-medium-5107', opts); });
const explore = () => new Session(world, { seed: 7, graph: 'explore' });
const graphOf = (S) => JSON.parse(S.sceneGraph({ maxObjects: 99 }));

describe('camera', () => {
  it('sees within its range and field of view, not through walls', () => {
    const P = new Perception(world), r = world.rooms[0], [x, y] = r.centroid;
    const ahead = [x + 1, y], behind = [x - 1, y];
    expect(P.visible(x, y, 0, ahead)).toBe(true);
    expect(P.visible(x, y, 0, behind)).toBe(false);
    expect(P.visible(x, y, 0, [x + CAMERA.rangeM + 0.5, y])).toBe(false);
    // a point in a room that shares no doorway line with the robot's position is hidden by a wall
    const other = world.rooms.find((q) => q.id !== r.id && !P.visible(x, y, Math.atan2(q.centroid[1] - y, q.centroid[0] - x), q.centroid));
    expect(other).toBeTruthy();
  });

  it('keeps a node only after 3 sightings from 2 poses', () => {
    const P = new Perception(world);
    P.pose = 1; P.see('room:Room_1'); P.see('room:Room_1'); P.see('room:Room_1');
    expect(P.hasRoom('Room_1')).toBe(false);
    P.pose = 2; P.see('room:Room_1');
    expect(P.hasRoom('Room_1')).toBe(true);
  });
});

describe('exploring session', () => {
  it('starts with the room it stands in, and grows as the robot navigates', () => {
    const S = explore(), P = S.perception;
    const here = world.roomAt(S.robot.x, S.robot.y).id;
    expect(P.hasRoom(here)).toBe(true);
    expect(P.visited.has(here)).toBe(true);
    const seen0 = P.rooms().size, objs0 = P.objects().size;
    expect(seen0).toBeLessThan(world.rooms.length);
    for (const r of world.rooms) S.navigate(r.id);
    expect(P.rooms().size).toBe(world.rooms.length);
    expect(P.objects().size).toBeGreaterThan(objs0);
    expect(P.objects().size).toBeGreaterThanOrEqual(world.objects.length - 2);
  });

  it('lists unexplored regions without their type and only the objects seen', () => {
    const S = explore(), g = graphOf(S);
    const regions = g.nodes.filter((n) => n.type === 'region'), objects = g.nodes.filter((n) => n.type === 'object');
    expect(regions).toHaveLength(world.rooms.length);
    for (const n of regions) {
      const seen = S.perception.hasRoom(n.id), name = world.rooms.find((r) => r.id === n.id).name;
      expect(n.provisional).toBe(!seen);
      expect(n.label.includes(name)).toBe(seen);
    }
    expect(objects.map((n) => n.id).sort()).toEqual([...S.perception.objects()].sort());
  });

  it('tools withhold the type of an unseen room and send the robot to explore', () => {
    const S = explore(), tb = toolboxOf(S).reset();
    const unseen = world.rooms.find((r) => !S.perception.hasRoom(r.id) && world.rooms.filter((x) => x.name === r.name).length === 1);
    const byId = tb.run('room_stats', { room: unseen.id }).result;
    expect(byId.room).toBe(unseen.id);
    expect(byId.name).toBe(null);
    const byName = tb.run('room_stats', { room: unseen.name }).result;
    expect(byName.evidence).toBe('insufficient');
    expect(byName.unexplored).toContain(byName.next_region);
    const inside = tb.run('scene', { room: unseen.id }).result;
    expect(inside).toMatchObject({ room: unseen.id, evidence: 'insufficient', next_region: unseen.id });
    expect(tb.run('scene', { all: true }).result.evidence).toBe('insufficient');
    S.navigate(unseen.id);
    expect(tb.run('room_stats', { room: unseen.name }).result.room).toBe(unseen.id);
    expect(tb.run('scene', { room: unseen.id }).result.evidence).toBe('sufficient');
  });

  it('uses the explore wording of the scene tool only while exploring', () => {
    expect(AGENT_SYSTEM_PROMPT_EXPLORE).not.toBe(AGENT_SYSTEM_PROMPT);
    expect(AGENT_SYSTEM_PROMPT_EXPLORE).toContain('"all"');
    expect(AGENT_SYSTEM_PROMPT).not.toContain('"all"');
  });

  it('leaves the whole graph when the session does not explore', () => {
    const S = new Session(world, { seed: 7 });
    expect(S.perception).toBe(null);
    const g = graphOf(S);
    expect(g.nodes.filter((n) => n.type === 'object')).toHaveLength(Math.min(99, world.objects.length));
    expect(g.nodes.every((n) => !n.provisional)).toBe(true);
  });
});
