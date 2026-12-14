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
