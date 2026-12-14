import { describe, it, expect } from 'vitest';
import { layoutRows, repack, GAP, CAPTION } from '../src/ui/collage.js';

const A = { robot: 16 / 9, agent: 1100 / 772, map: 1100 / 428, f1: 0.7, f2: 0.7, f3: 0.7 };
const aspect = (id) => A[id];

describe('collage layout', () => {
  it('a plain row fills the width and keeps every aspect ratio', () => {
    const [r] = layoutRows([['robot', 'agent']], aspect, 1200, { maxH: 2000 });
    expect(r.w).toBeCloseTo(1200, 6);
    for (const t of r.items) { expect(t.w / t.h).toBeCloseTo(A[t.id], 6); expect(t.h + CAPTION).toBeCloseTo(r.h, 6); }
  });
  it('a stack shares one column and is exactly as tall as the row', () => {
    const [r] = layoutRows([[['robot', 'map'], 'agent']], aspect, 1200, { maxH: 2000 });
    expect(r.w).toBeCloseTo(1200, 6);
    const s = r.items[0];
    const total = s.stack.reduce((a, t) => a + t.h + CAPTION, 0) + GAP * (s.stack.length - 1);
    expect(total).toBeCloseTo(r.h, 6);
    for (const t of s.stack) { expect(t.w).toBeCloseTo(s.w, 6); expect(t.w / t.h).toBeCloseTo(A[t.id], 6); }
  });
  it('a row taller than maxH is capped and narrower than the width', () => {
    const [r] = layoutRows([['f1']], aspect, 1200, { maxH: 400 });
    expect(r.h).toBe(400);
    expect(r.w).toBeCloseTo(0.7 * (400 - CAPTION), 6);
  });
  it('repack keeps the order and respects the per-row limit', () => {
    const rows = repack(['robot', 'f1', 'f2', 'f3', 'agent'], aspect, 360, { target: 150, maxPer: 3 });
    expect(rows.flat()).toEqual(['robot', 'f1', 'f2', 'f3', 'agent']);
    expect(Math.max(...rows.map((r) => r.length))).toBeLessThanOrEqual(3);
    expect(rows[0]).toEqual(['robot']);
  });
});
