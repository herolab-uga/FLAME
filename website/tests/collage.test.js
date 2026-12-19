import { describe, it, expect } from 'vitest';
import { layoutRows, repack, narrowRows, narrowFit, fitLayout, cuts, sideLayout, frameLayout, panelKind, GAP, CAPTION, CAPTION2 } from '../src/ui/collage.js';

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

describe('phone collage fitted to the screen', () => {
  const B = { cam: 16 / 9, agent: 1100 / 772, cloud: 1100 / 428, sem: 1100 / 428, m1: 1, m2: 1, m3: 1, m4: 1, m5: 1, m6: 1 };
  const asp = (id) => B[id];
  const height = (rows) => rows.reduce((a, r) => a + r.h, 0) + GAP * (rows.length - 1);
  const all = ['cam', 'agent', 'cloud', 'sem', 'm1', 'm2', 'm3', 'm4', 'm5', 'm6'];
  it('keeps every wide panel at full width when that fits', () => {
    const rows = narrowFit(['cam', 'm1', 'm2'], asp, 358, 900);
    expect(rows[0].w).toBeCloseTo(358, 6);
    expect(height(rows)).toBeLessThanOrEqual(900);
  });
  it('pairs the later wide panels and packs the maps tighter before it gives up the box', () => {
    const loose = narrowRows(all, asp, 358), fit = narrowFit(all, asp, 358, height(loose) - 200);
    expect(height(fit)).toBeLessThan(height(loose));
    expect(fit[0].items.map((t) => t.id)).toEqual(['cam']);   // the first panel keeps the full width
    expect(fit.flatMap((r) => r.items.map((t) => t.id))).toEqual(all);   // nothing lost, order kept
  });
});

describe('collage fitted to the screen', () => {
  const B = { cam: 16 / 9, agent: 1100 / 772, cloud: 1100 / 428, m1: 634 / 900, m2: 634 / 900, m3: 634 / 900, m4: 634 / 900 };
  const asp = (id) => B[id];
  const all = ['cam', 'agent', 'cloud', 'm1', 'm2', 'm3', 'm4'];
  const height = (rows) => rows.reduce((a, r) => a + r.h, 0) + GAP * (rows.length - 1);
  it('lists every cut of the panels into rows', () => {
    expect(cuts(['a', 'b', 'c'], 3)).toHaveLength(4);
    expect(cuts(['a', 'b', 'c', 'd'], 2)).toHaveLength(5);
  });
  it('shows every panel inside the box, on a phone and on a desktop', () => {
    for (const [W, H] of [[358, 640], [358, 420], [1100, 520], [1100, 700]]) {
      const rows = fitLayout(all, asp, W, H, { maxPer: W < 700 ? 4 : 6 });
      expect(rows.flatMap((r) => r.items.map((t) => t.id))).toEqual(all);
      expect(height(rows)).toBeLessThanOrEqual(H + 0.01);
      for (const r of rows) expect(r.w).toBeLessThanOrEqual(W + 0.01);
    }
  });
  it('never blows the camera up and shrinks the maps to thumbnails', () => {
    const ids = ['cam', 'agent', 'cloud', 'm1', 'm2', 'm3'];
    const rows = fitLayout(ids, asp, 699, 640, { maxPer: 6 });
    const ts = rows.flatMap((r) => r.items);
    const w = (id) => ts.find((t) => t.id === id).w;
    expect(Math.min(w('m1'), w('m2'), w('m3'))).toBeGreaterThan(150);
    expect(w('cam')).toBeLessThan(3 * w('m1'));
  });
  it('keeps a hand-made layout with stacks when it is as good', () => {
    const hand = [[['cam', 'agent'], 'm1', 'm2']];
    const rows = fitLayout(['cam', 'agent', 'm1', 'm2'], asp, 1100, 480, { candidates: [hand], maxPer: 6 });
    expect(height(rows)).toBeLessThanOrEqual(480.01);
    expect(rows.flatMap((r) => r.items.flatMap((t) => (t.stack ?? [t]).map((s) => s.id))).sort()).toEqual(['agent', 'cam', 'm1', 'm2']);
  });
});

// the real-world experiments' panels (site/main.js): every one gets the same arrangement
const XP = {
  s1e1: { robot: 960 / 540, agent: 1100 / 772, map: 1100 / 428, mean: 634 / 900, sigma: 634 / 900, decoded: 634 / 900 },
  s1e2: { agent: 1100 / 772, map: 1100 / 468, semantic: 1100 / 500, mean: 660 / 900, sigma: 660 / 900, decoded: 660 / 900, 'decoded-sigma': 660 / 900 },
  s2e1: { robot: 960 / 540, robot2: 1280 / 720, agent: 1100 / 772, mean: 740 / 900, sigma: 740 / 900 },
  s2e2: { robot: 1280 / 720, agent: 1100 / 750, mean: 734 / 900, cf: 734 / 900 },
  dp: { robot: 960 / 540, map: 1100 / 566, semantic: 1100 / 584, 'ap1-mean': 922 / 900, 'ap2-mean': 922 / 900, 'ap3-mean': 922 / 900, 'ap1-sigma': 922 / 900, 'ap2-sigma': 922 / 900, 'ap3-sigma': 922 / 900 },
};
describe('one arrangement for every real-world experiment', () => {
  const run = (k, W, H) => { const a = XP[k], ids = Object.keys(a).map((x) => `rw/${k}-${x}`); return { ids, r: sideLayout(ids, (id) => a[id.slice(`rw/${k}-`.length)], W, H) }; };
  const kinds = (ts) => ts.map((t) => panelKind(t.id));
  it('panel kinds come from the ids', () => {
    expect(['rw/s2e1-robot2', 'rw/s1e1-agent', 'rw/s1e2-semantic', 'rw/dp-map', 'rw/s2e2-cf', 'rw/dp-ap2-sigma'].map(panelKind)).toEqual(['camera', 'agent', 'view', 'view', 'map', 'map']);
  });
  for (const [W, H] of [[1032, 540], [1200, 700], [760, 600]]) it(`camera and question on the left, views above maps on the right, inside ${W} x ${H}`, () => {
    for (const k of ['s1e1', 's1e2', 's2e1', 's2e2']) {
      const { ids, r } = run(k, W, H);
      const left = kinds(r.side.items);
      expect(left.at(-1)).toBe('agent');
      expect(left.length).toBe(2);
      expect(['camera', 'view']).toContain(left[0]);
      const right = r.main.rows.map((row) => kinds(row.items));
      // the last row holds only maps, and no map is above a camera or a view
      expect(right.at(-1).every((x) => x === 'map')).toBe(true);
      const flat = right.flat();
      expect(flat.lastIndexOf('camera') < flat.indexOf('map') || !flat.includes('camera')).toBe(true);
      expect(flat.lastIndexOf('view') < flat.indexOf('map') || !flat.includes('view')).toBe(true);
      // every panel once, within the box, aspect ratios kept
      const all = [...r.side.items, ...r.main.rows.flatMap((row) => row.items)];
      expect(all.map((t) => t.id).sort()).toEqual([...ids].sort());
      expect(r.side.w + GAP + r.main.w).toBeLessThanOrEqual(W + 1e-6);
      expect(r.h).toBeLessThanOrEqual(H + 1e-6);
      for (const t of all) expect(t.w / t.h).toBeCloseTo(XP[k][t.id.slice(`rw/${k}-`.length)], 6);
    }
  });
  it('without a question panel the views make the left column and the maps two even rows', () => {
    const { r } = run('dp', 1032, 640);
    expect(kinds(r.side.items)).toEqual(['camera', 'view', 'view']);
    expect(r.main.rows.map((row) => row.items.map((t) => t.id.replace('rw/dp-', '')))).toEqual([['ap1-mean', 'ap2-mean', 'ap3-mean'], ['ap1-sigma', 'ap2-sigma', 'ap3-sigma']]);
    expect(Math.abs(r.main.h - (r.side.items.reduce((a, t) => a + t.h, 0) + 3 * CAPTION + 2 * GAP))).toBeLessThan(4);
  });
  it('a single panel is left to the other layouts', () => {
    expect(sideLayout(['rw/memory-tokens'], () => 1.3, 1032, 600)).toBeNull();
  });
});

describe('every real-world experiment in the first one\'s frame', () => {
  const withMem = { ...XP, mem: { tokens: 1100 / 854 } };
  for (const [W, H] of [[1032, 540], [1200, 700], [760, 600]]) it(`one frame size, panels inside it and apart, at ${W} x ${H}`, () => {
    const out = Object.entries(withMem).map(([k, a]) => frameLayout(Object.keys(a).map((x) => `rw/${k}-${x}`), (id) => a[id.slice(`rw/${k}-`.length)], W, H));
    for (const f of out) {
      expect(f.w).toBeCloseTo(out[0].w, 6); expect(f.h).toBeCloseTo(out[0].h, 6);
      expect(f.w).toBeLessThanOrEqual(W + 1e-6); expect(f.h).toBeLessThanOrEqual(H + 1e-6);
      for (const t of f.tiles) {
        const cap = t.two ? CAPTION2 : CAPTION;
        expect(t.w).toBeGreaterThan(40); expect(t.h).toBeGreaterThan(40);
        expect(t.x).toBeGreaterThanOrEqual(-1e-6); expect(t.y).toBeGreaterThanOrEqual(-1e-6);
        expect(t.x + t.w).toBeLessThanOrEqual(f.w + 1e-6); expect(t.y + t.h + cap).toBeLessThanOrEqual(f.h + 1e-6);
      }
      // no two panels (with their captions) overlap
      for (const a of f.tiles) for (const b of f.tiles) if (a !== b) {
        const ox = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x), oy = Math.min(a.y + a.h + CAPTION, b.y + b.h + CAPTION) - Math.max(a.y, b.y);
        expect(ox <= 1e-6 || oy <= 1e-6).toBe(true);
      }
    }
    // the first experiment fills its frame exactly: camera and question on the left, 3-D view and three maps on the right
    const f1 = out[0], at = (s) => f1.tiles.find((t) => t.id.endsWith(s));
    expect(at('-robot').x).toBeCloseTo(0, 6); expect(at('-agent').x).toBeCloseTo(0, 6);
    expect(at('-map').y).toBeCloseTo(0, 6); expect(at('-mean').y).toBeGreaterThan(at('-map').y + at('-map').h);
  });
});
