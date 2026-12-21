// navigate inside one room (src/engine/sensing.js executeNavigate, planner.js planPathSafe): a room that furniture
// pinches into two halves is crossed through the gap, not by a tour of the house. In sim-simple-5011 the playground's
// robot starts in Room_1, whose halves meet in a gap with less than 0.22 m of clearance; the roomiest route between
// them went round all four rooms (82 m for one navigate, 7 drives).
import { describe, it, expect, beforeAll } from 'vitest';
import { SimWorld } from '../src/engine/world.js';
import { Session } from '../src/engine/session.js';
import { regionAt } from '../src/engine/tools.js';
import { labBreakdown } from '../src/engine/propagation.js';
import { opts } from './helpers.js';

let world;
beforeAll(async () => { world = await SimWorld.load('sim-simple-5011', opts); });

describe('navigate within the robot\'s own room', () => {
  it('keeps every drive inside the room and the trip short', () => {
    const S = new Session(world, { seed: 7 });
    const own = regionAt(world, S.robot.x, S.robot.y);
    expect(own).toBe('Room_1');
    const res = S.navigate(own);
    expect(res.ok).toBe(true);
    expect(res.segments.length).toBeGreaterThan(2);
    for (const s of res.segments) for (const [x, y] of s.points) expect(regionAt(world, x, y)).toBe(own);
    expect(res.distance).toBeLessThan(30);
  });
});

describe('lab distance/structure breakdown', () => {
  // a 4 m corridor with a wall across it at x = 2; the fitted wall loss (20 dB/m) is below the old 30 dB/m cut
  const grid = { x0: 0, y0: 0, res: 0.1, nx: 41, ny: 11 };
  const db = new Float32Array(grid.nx * grid.ny), wall = new Uint8Array(db.length);
  for (let i = 0; i < grid.ny; i++) { const k = i * grid.nx + 20; db[k] = 20; wall[k] = 1; }
  const phys = { apHeight: 0, pl0: 40, n: 2 };
  it('counts wall metres by the wall mask, whatever the fitted wall loss', () => {
    const b = labBreakdown(4, 0.5, { x: 0, y: 0.5 }, { grid, db, phys, wall });
    expect(b.structureLoss).toBeGreaterThan(0);
    expect(b.wallMetres).toBeGreaterThan(0);
    expect(b.furnitureMetres).toBe(0);
  });
});
