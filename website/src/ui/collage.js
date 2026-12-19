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
export function narrowRows(ids, aspect, width, { gap = GAP, caption = CAPTION, caption2 = CAPTION2, wide = 1.25, pairWide = 540, fits = (id, w) => w >= 150, maxH = 380, lead = null, widePer = null, mapPer = 3 } = {}) {
  const roomy = width >= pairWide;
  lead ??= roomy ? 0 : Infinity;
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
  let wi = 0;   // wide tiles placed so far: the first `lead` of them get the full width
  for (const { kind, ids: run } of runs) {
    if (kind === 'wide') {
      const per = widePer ?? (roomy ? 2 : 1);
      for (let i = 0; i < run.length;) {
        // past the lead, an odd panel out goes first at full width and the rest pair up
        const rest = run.length - i;
        const k = wi < lead || (!roomy && per > 1 && rest % per === 1 && rest > 1) ? 1 : Math.min(per, rest);
        const row = run.slice(i, i + k);
        put(row, width, k > 1 && row.some((id) => !fits(id, (width - gap) / k)));
        i += k; wi += k;
      }
      continue;
    }
    const n = run.length;
    // five and six maps stay in rows of three (a mean row over a variance row keeps its meaning)
    const per = roomy ? (n <= 4 ? n : 3) : (n <= 3 ? n : n === 4 ? (mapPer >= 4 ? 4 : 2) : n <= 6 ? 3 : mapPer);
    const cols = Math.max(per, roomy ? 3 : 2);
    const cell = (width - gap * (cols - 1)) / cols;
    for (let i = 0; i < n; i += per) {
      const row = run.slice(i, i + per);
      put(row, row.length * cell + gap * (row.length - 1), row.some((id) => !fits(id, cell)));
    }
  }
  return out;
}

/**
 * A phone layout that fits in H when it can: the most readable of a few arrangements that is no taller
 * than H (wide panels at full width first, then the later ones in pairs, then map panels four to a row),
 * or the most compact one when none fits.
 */
export function narrowFit(ids, aspect, W, H, opts = {}) {
  const tries = [{}, { lead: 2, widePer: 2 }, { lead: 1, widePer: 2 }, { lead: 1, widePer: 2, mapPer: 4 }, { lead: 0, widePer: 2, mapPer: 4 }];
  const gap = opts.gap ?? GAP;
  let last = null;
  for (const t of tries) {
    const rows = narrowRows(ids, aspect, W, { ...opts, ...t });
    const h = rows.reduce((a, r) => a + r.h, 0) + gap * (rows.length - 1);
    if (h <= H) return rows;
    last = rows;
  }
  return last;
}

/** Every way to cut `ids`, in order, into consecutive rows of at most `maxPer` tiles. */
export function cuts(ids, maxPer) {
  const out = [];
  const go = (i, rows) => {
    if (i === ids.length) { out.push(rows); return; }
    for (let k = 1; k <= maxPer && i + k <= ids.length; k++) go(i + k, [...rows, ids.slice(i, i + k)]);
  };
  go(0, []);
  return out;
}

/**
 * Fit a collage in a box W × H so that every panel is on screen at once. Each arrangement (the
 * hand-made row sets in `candidates`, and every way to cut `ids` in order into rows) is shrunk, centred,
 * until it is no taller than H, and the one that shows the panels largest wins. Captions wrap to two
 * lines in a row where `fits` says they do not fit on one.
 * @returns rows in the shape of layoutRows (a row narrower than W is centred by the page)
 */
export function fitLayout(ids, aspect, W, H, { gap = GAP, caption = CAPTION, caption2 = CAPTION2, fits = () => true, maxPer = 4, candidates = [], prefer = 1.06, minTile = 72 } = {}) {
  const at = (rows, w) => {
    let h = gap * (rows.length - 1);
    const out = rows.map((row) => {
      let [r] = layoutRows([row], aspect, w, { gap, caption, maxH: Infinity });
      if (!row.some(Array.isArray) && r.items.some((t) => !fits(t.id, t.w))) { [r] = layoutRows([row], aspect, w, { gap, caption: caption2, maxH: Infinity }); r.two = true; }
      h += r.h;
      return r;
    });
    return { rows: out, h };
  };
  const tiles = (rows) => rows.flatMap((r) => r.items.flatMap((t) => t.stack ?? [t]));
  let best = null;
  for (const [rows, bonus] of [...candidates.map((c) => [c, prefer]), ...cuts(ids, maxPer).map((c) => [c, 1])]) {
    let lay = at(rows, W);
    if (lay.h > H) {
      let a = 20, b = W;
      for (let i = 0; i < 24; i++) { const m = (a + b) / 2; if (at(rows, m).h <= H) a = m; else b = m; }
      lay = at(rows, a);
    }
    const ts = tiles(lay.rows);
    // the geometric mean of the panel areas: a layout that blows one panel up and shrinks the rest
    // to thumbnails loses against one that shows them all at a readable size
    let score = Math.exp(ts.reduce((s, t) => s + Math.log(t.w * t.h), 0) / ts.length) * bonus;
    if (Math.min(...ts.map((t) => t.w)) < minTile) score *= 0.4;
    // panels of one shape (the GP maps of an experiment) are shown at one size: a layout that makes
    // some of them much larger than the others loses against an even one
    const kinds = new Map();
    for (const t of ts) { const k = Math.round(Math.log(aspect(t.id)) * 8); if (!kinds.has(k)) kinds.set(k, []); kinds.get(k).push(t.w); }
    for (const ws of kinds.values()) if (ws.length > 1) score *= (Math.min(...ws) / Math.max(...ws)) ** 1.5;
    if (!best || score > best.score) best = { score, rows: lay.rows };
  }
  return best.rows;
}

/** A panel's part in an experiment, from its id: the robot's camera, the question-and-actions panel, a 3-D view
 * (point cloud and scene graph, semantic point cloud) or a map (GP mean and uncertainty, decoded and counterfactual fields). */
export function panelKind(id) {
  if (/-agent$/.test(id)) return 'agent';
  if (/-robot\d*$/.test(id)) return 'camera';
  if (/-(map|semantic)$/.test(id)) return 'view';
  return 'map';
}

/**
 * The one arrangement shared by the real-world experiments. On the left, the robot's camera (or, without one, its
 * first 3-D view) above the question-and-actions panel; on the right, the other cameras and 3-D views in a row above
 * the maps (up to four a row, else three). Without a question panel the cameras and 3-D views make the left column
 * and the maps the right block. The left column is as tall as the box allows (at most `maxSide` of the width); the
 * right block is justified to the rest of the width and shrunk, if needed, to be no taller than the left column.
 * @returns { h, side: { w, items: [{ id, w, h }] }, main: { w, h, rows } } (rows in the shape of layoutRows),
 *          or null for panels that do not make two columns (a single panel)
 */
export function sideLayout(ids, aspect, W, H, { gap = GAP, caption = CAPTION, caption2 = CAPTION2, fits = () => true, maxSide = 0.46, kind = panelKind } = {}) {
  const of = (k) => ids.filter((id) => kind(id) === k);
  const cams = of('camera'), views = of('view'), agent = of('agent'), maps = of('map');
  let side, rest;
  if (agent.length) {
    const first = cams[0] ?? views[0];
    side = first ? [first, ...agent] : agent;
    rest = [...cams, ...views].filter((id) => id !== first);
  } else { side = [...cams, ...views]; rest = []; }
  if (!side.length || !(rest.length + maps.length)) return null;
  const rows = rest.length ? [rest] : [];
  const per = maps.length <= 4 ? maps.length : 3;
  for (let i = 0; i < maps.length; i += per) rows.push(maps.slice(i, i + per));
  // the left column, L wide, is L·Σ(1/aspect) tall plus its captions and gaps
  const inv = side.reduce((a, id) => a + 1 / aspect(id), 0), cs = side.length * caption + (side.length - 1) * gap;
  const L = Math.max(100, Math.min(maxSide * W, (H - cs) / inv));
  const sideH = L * inv + cs;
  const at = (w) => {
    let h = gap * (rows.length - 1);
    const out = rows.map((row) => {
      let [r] = layoutRows([row], aspect, w, { gap, caption, maxH: Infinity });
      if (r.items.some((t) => !fits(t.id, t.w))) { [r] = layoutRows([row], aspect, w, { gap, caption: caption2, maxH: Infinity }); r.two = true; }
      h += r.h;
      return r;
    });
    return { rows: out, h, w };
  };
  // the right block at width R, shrunk until it is no taller than a left column of height sh
  const block = (R, sh) => {
    let m = at(R);
    if (m.h > sh) {
      let a = 20, b = R;
      for (let i = 0; i < 24; i++) { const x = (a + b) / 2; if (at(x).h <= sh) a = x; else b = x; }
      m = at(a);
    }
    return m;
  };
  let Lw = L, main = block(W - L - gap, sideH);
  // without a question panel the left column only holds views: when the maps leave room under them, narrow the
  // column (to a quarter of the width at least) until both sides are about as tall
  if (!agent.length && main.h < sideH - 1) {
    let a = Math.min(L, 0.25 * W), b = L;
    for (let i = 0; i < 24; i++) { const x = (a + b) / 2; if (block(W - x - gap, x * inv + cs).h < x * inv + cs - 1) b = x; else a = x; }
    Lw = a; main = block(W - Lw - gap, Lw * inv + cs);
  }
  const sh = Lw * inv + cs;
  return { h: Math.max(sh, main.h), side: { w: Lw, items: side.map((id) => ({ id, w: Lw, h: Lw / aspect(id) })) }, main };
}

/**
 * One frame for every real-world experiment: the arrangement of the first one ("Find the source": a 16:9 camera
 * above the question-and-actions panel on the left, a wide 3-D view above three maps on the right), at one size.
 * Each experiment's panels go into its slots, and a panel is shown whole inside its slot (white panels fill it;
 * a camera's frame shrinks to its picture). An experiment without a second camera or 3-D view gives the whole
 * right block to its maps; one without a question panel stacks its camera and 3-D views on the left; a single
 * panel takes the whole frame.
 * @returns { w, h, tiles: [{ id, x, y, w, h, two }] }: h of a tile is its picture, its caption goes below it
 */
export function frameLayout(ids, aspect, W, H, { gap = GAP, caption = CAPTION, caption2 = CAPTION2, fits = () => true, kind = panelKind } = {}) {
  const REF = { A: 16 / 9, B: 1100 / 772, C: 1100 / 428, D: 634 / 900 };
  const RK = { A: 'camera', B: 'agent', C: 'view', D1: 'map', D2: 'map', D3: 'map' };
  const ref = sideLayout(Object.keys(RK), (id) => REF[id[0]], W, H, { gap, caption, kind: (id) => RK[id] });
  const L = ref.side.w, R = ref.main.w, FH = ref.h, FW = L + gap + R, x0 = L + gap;
  const [rowC, rowD] = ref.main.rows;
  const tiles = [];
  const put = (id, x, y, w, h) => {
    let two = false;
    if (!fits(id, w)) { two = true; h -= caption2 - caption; }
    // a camera's frame is its picture, centred in the slot (no bars around a photograph)
    if (kind(id) === 'camera') { const a = aspect(id), fw = Math.min(w, h * a), fh = fw / a; x += (w - fw) / 2; y += (h - fh) / 2; w = fw; h = fh; }
    tiles.push({ id, x, y, w, h, two });
  };
  const row = (list, x, y, w, h) => { const n = list.length, cw = (w - gap * (n - 1)) / n; list.forEach((id, i) => put(id, x + i * (cw + gap), y, cw, h - caption)); };
  // a column of slots as tall as their panels' shapes ask, scaled to the height given
  const col = (list, x, y, w, h) => {
    const nat = list.map((id) => w / aspect(id)), room = h - list.length * caption - (list.length - 1) * gap;
    const k = Math.min(1, room / nat.reduce((a, b) => a + b, 0));
    let yy = y + (room - k * nat.reduce((a, b) => a + b, 0)) / 2;
    list.forEach((id, i) => { put(id, x, yy, w, nat[i] * k); yy += nat[i] * k + caption + gap; });
  };
  const maps = (list, x, y, w, h) => {
    if (!list.length) return;
    const rows = list.length <= 4 ? 1 : Math.ceil(list.length / 3), per = Math.ceil(list.length / rows), rh = (h - gap * (rows - 1)) / rows;
    for (let r = 0; r < rows; r++) row(list.slice(r * per, r * per + per), x, y + r * (rh + gap), w, rh);
  };
  const of = (k) => ids.filter((id) => kind(id) === k);
  const cams = of('camera'), views = of('view'), agent = of('agent'), mp = of('map');
  if (ids.length === 1) put(ids[0], 0, 0, FW, FH - caption);
  else if (agent.length) {
    const first = cams[0] ?? views[0], rest = [...cams, ...views].filter((id) => id !== first);
    const [A, B] = ref.side.items;
    if (first) { put(first, 0, 0, L, A.h); put(agent[0], 0, A.h + caption + gap, L, B.h); } else col(agent, 0, 0, L, FH);
    if (rest.length) { row(rest, x0, 0, R, rowC.h); maps(mp, x0, rowC.h + gap, R, rowD.h); } else maps(mp, x0, 0, R, FH);
  } else if (cams.length) {
    // no question panel: the camera keeps the first experiment's camera slot, the 3-D views share the slot below it
    const [A] = ref.side.items;
    put(cams[0], 0, 0, L, A.h); col([...cams.slice(1), ...views], 0, A.h + caption + gap, L, FH - A.h - caption - gap); maps(mp, x0, 0, R, FH);
  } else { col(views, 0, 0, L, FH); maps(mp, x0, 0, R, FH); }
  return { w: FW, h: FH, tiles };
}
