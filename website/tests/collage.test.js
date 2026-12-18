import { describe, it, expect } from 'vitest';
import { layoutRows, repack, narrowRows, GAP, CAPTION, CAPTION2 } from '../src/ui/collage.js';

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

describe('narrow collage', () => {
  const B = { cam: 16 / 9, agent: 1100 / 772, cloud: 1100 / 428, m1: 634 / 900, m2: 634 / 900, m3: 634 / 900, m4: 634 / 900, m5: 634 / 900, m6: 634 / 900 };
  const asp = (id) => B[id];
  const W = 358;
  const ids = (r) => r.items.map((t) => t.id);
  it('gives each wide panel the full width of a phone, in order', () => {
    const rows = narrowRows(['cam', 'agent', 'cloud'], asp, W);
    expect(rows.map(ids)).toEqual([['cam'], ['agent'], ['cloud']]);
    for (const r of rows) expect(r.w).toBeCloseTo(W, 6);
  });
  it('puts maps in equal cells, two or three a row, never one alone at full width', () => {
    for (const n of [1, 2, 3, 4, 5, 6]) {
      const maps = ['m1', 'm2', 'm3', 'm4', 'm5', 'm6'].slice(0, n);
      const rows = narrowRows(['cam', ...maps], asp, W);
      expect(rows.flatMap(ids)).toEqual(['cam', ...maps]);
      const cells = rows.slice(1).flatMap((r) => r.items.map((t) => t.w));
      for (const w of cells) { expect(w).toBeCloseTo(cells[0], 6); expect(w).toBeLessThanOrEqual(W / 2); }
      for (const r of rows.slice(1)) { expect(r.items.length).toBeLessThanOrEqual(3); expect(r.w).toBeLessThanOrEqual(W + 1e-6); }
    }
  });
  it('lays four maps as two by two and six as three by two', () => {
    expect(narrowRows(['m1', 'm2', 'm3', 'm4'], asp, W).map((r) => r.items.length)).toEqual([2, 2]);
    expect(narrowRows(['m1', 'm2', 'm3', 'm4', 'm5', 'm6'], asp, W).map((r) => r.items.length)).toEqual([3, 3]);
  });
  it('lets captions wrap to two lines only where they do not fit', () => {
    expect(narrowRows(['m1', 'm2', 'm3'], asp, W, { fits: () => true })[0].two).toBeUndefined();
    const three = narrowRows(['m1', 'm2', 'm3'], asp, W);
    expect(three[0].two).toBe(true);
    expect(three[0].h - three[0].items[0].h).toBeCloseTo(CAPTION2, 6);
    const two = narrowRows(['m1', 'm2'], asp, W);
    expect(two[0].two).toBeUndefined();
    expect(two[0].h - two[0].items[0].h).toBeCloseTo(CAPTION, 6);
  });
  it('gives a lone landscape figure the full width', () => {
    const [r] = narrowRows(['fig'], (id) => 1100 / 854, W);
    expect(r.w).toBeCloseTo(W, 6);
  });
  it('pairs wide panels when the screen is wide enough', () => {
    const rows = narrowRows(['cam', 'agent', 'cloud', 'm1', 'm2'], asp, 620);
    expect(rows.map(ids)).toEqual([['cam', 'agent'], ['cloud'], ['m1', 'm2']]);
    expect(rows[2].items[0].w).toBeCloseTo((620 - 2 * GAP) / 3, 6);
  });
});
