// Justified collage layout (pure, no DOM). Each row fills the width exactly and every tile keeps
// its aspect ratio, so no panel is cropped or letterboxed. A row item is a tile id or an array of
// ids: a vertical stack that shares one column. Every tile has a caption line of fixed height
// below it.

export const GAP = 10;
export const CAPTION = 24;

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
