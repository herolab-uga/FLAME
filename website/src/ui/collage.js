// Justified collage layout (pure, no DOM). Each row fills the width exactly and every tile keeps
// its aspect ratio, so no panel is cropped or letterboxed. A row item is a tile id or an array of
// ids: a vertical stack that shares one column. Every tile has a caption line of fixed height
// below it.

export const GAP = 10;
export const CAPTION = 24;
export const CAPTION2 = 38;   // a caption that may wrap to two lines (narrow grid cells): 6 px gap + 2 × 16 px

// An item of a row whose height (captions included) is H is k·(H − c) wide.
function geometry(item, aspect, gap, caption) {
  if (Array.isArray(item)) {
    const inv = item.reduce((a, id) => a + 1 / aspect(id), 0);
    return { k: 1 / inv, c: item.length * caption + (item.length - 1) * gap };
  }
  return { k: aspect(item), c: caption };
}

/**
 * @param rows    [[id | [id, …], …], …]
 * @param aspect  id → width / height of the tile's media
 * @param width   available width in px
 * @returns [{ h, w, items: [{ id, w, h } | { stack: [{ id, w, h }], w }] }]; h is the row height
 *          with captions, w the row's used width (less than `width` only when maxH capped it)
 */
export function layoutRows(rows, aspect, width, { gap = GAP, caption = CAPTION, maxH = 480 } = {}) {
  return rows.filter((r) => r.length).map((row) => {
    const geo = row.map((it) => geometry(it, aspect, gap, caption));
    const K = geo.reduce((a, g) => a + g.k, 0);
    const KC = geo.reduce((a, g) => a + g.k * g.c, 0);
    const H = Math.min(maxH, (width - gap * (row.length - 1) + KC) / K);
    const items = row.map((it, i) => {
      const w = geo[i].k * (H - geo[i].c);
      if (!Array.isArray(it)) return { id: it, w, h: H - caption };
      return { stack: it.map((id) => ({ id, w, h: w / aspect(id) })), w };
    });
    return { h: H, w: items.reduce((a, t) => a + t.w, 0) + gap * (row.length - 1), items };
  });
}

/** Narrow screens: pack the tiles in order, about `target` px tall and at most `maxPer` a row. */
export function repack(ids, aspect, width, { target = 150, maxPer = 3 } = {}) {
  const out = [];
  let row = [], sum = 0;
  for (const id of ids) {
    const a = aspect(id);
    if (row.length && (row.length >= maxPer || (sum + a) * target > width)) { out.push(row); row = []; sum = 0; }
    row.push(id); sum += a;
  }
  if (row.length) out.push(row);
  return out;
}

/**
 * Narrow screens. Wide panels (cameras, the agent, point clouds) take the full width, or two share a
 * row when the screen has room for it. The maps between them go into a grid of equal cells, two or
 * three a row, so a map is never blown up on its own and maps shown together keep one size. A short
 * last row keeps the cell size and sits in the middle.
 * @param ids    tile ids in reading order
 * @param fits   (id, w) → whether the tile's caption fits on one line in w px (default: w ≥ 150)
 * @returns rows in the shape of layoutRows; a row whose captions wrap to two lines has `two`
 */
export function narrowRows(ids, aspect, width, { gap = GAP, caption = CAPTION, caption2 = CAPTION2, wide = 1.25, pairWide = 540, fits = (id, w) => w >= 150, maxH = 380 } = {}) {
  const roomy = width >= pairWide;
  const out = [];
  const put = (items, w, two = false) => {
    const [r] = layoutRows([items], aspect, w, { gap, caption: two ? caption2 : caption, maxH });
    if (two) r.two = true;
    out.push(r);
  };
  const runs = [];
  for (const id of ids) {
    const kind = aspect(id) >= wide ? 'wide' : 'map';
    if (runs.length && runs.at(-1).kind === kind) runs.at(-1).ids.push(id); else runs.push({ kind, ids: [id] });
  }
  for (const { kind, ids: run } of runs) {
    if (kind === 'wide') {
      const per = roomy ? 2 : 1;
      for (let i = 0; i < run.length; i += per) put(run.slice(i, i + per), width);
      continue;
    }
    const n = run.length;
    const per = roomy ? (n <= 4 ? n : 3) : (n === 1 ? 1 : n === 2 || n === 4 ? 2 : 3);
    const cols = Math.max(per, roomy ? 3 : 2);
    const cell = (width - gap * (cols - 1)) / cols;
    for (let i = 0; i < n; i += per) {
      const row = run.slice(i, i + per);
      put(row, row.length * cell + gap * (row.length - 1), row.some((id) => !fits(id, cell)));
    }
  }
  return out;
}
