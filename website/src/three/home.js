// Realistic FLaME-Sim home for the 3-D views.
// Floors are textured by room type, walls come from the scene's wall segments (door openings cut
// out, lintels above the doors), doors are drawn open or closed, and every scene object gets a CC0
// furniture model from Poly Haven (assets/models, see manifest.json) fitted to its footprint.
// Categories Poly Haven has no model for (appliances, bathroom fixtures, racks) get simple
// procedural fixtures. Walls on the camera side are cut down so the rooms stay visible.
// The propagation model only sees the scene's segments and footprints; this file is appearance.
import { THREE } from './stage.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { assetURL, fetchBinary, loadJSON } from '../engine/assets.js';
import { wallParts } from '../engine/propagation.js';

export const WALL_H = 2.4, DOOR_H = 2.05, WALL_T = 0.12, CUT_H = 0.3;

const FLOOR_BY_ROOM = {
  'living room': 'floor_wood', 'dining room': 'floor_wood', hallway: 'floor_wood', bedroom: 'floor_carpet',
  office: 'floor_carpet', kitchen: 'floor_tile', bathroom: 'floor_tile', 'utility room': 'floor_concrete', storage: 'floor_concrete',
};
const WALL_BY_MAT = { brick: 'wall_brick', drywall: 'wall_plaster', tile: 'wall_tile', wood: 'wall_wood', metal: 'wall_metal', plastic: 'wall_plaster', fabric: 'wall_plaster' };
const HEIGHT_CAP = { wardrobe: 2.1, bookshelf: 2.0, 'shelving unit': 1.95, 'storage rack': 1.95, 'filing cabinet': 1.35, dresser: 1.1, bed: 1.3 };

// world (x, y) metres -> three (x, -y); heights are three's y
const W = (x, y, h = 0) => new THREE.Vector3(x, h, -y);

let manifestP = null;
const manifest = () => (manifestP ??= loadJSON('models/manifest.json').catch(() => ({ models: {}, textures: {} })));

// ------------------------------------------------------------- textures ----
const texCache = new Map();
const redraws = new Set();   // every live view redraws when a shared texture arrives
const onTexture = () => { for (const f of redraws) f(); };
function texture(path, srgb) {
  const key = `${path}|${srgb ? 's' : 'l'}`;
  if (!texCache.has(key)) {
    const t = new THREE.TextureLoader().load(assetURL(path), () => onTexture());
    t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 8;
    if (srgb) t.colorSpace = THREE.SRGBColorSpace;
    texCache.set(key, t);
  }
  return texCache.get(key);
}
const matCache = new Map();
function surface(M, set, extra = {}) {
  const key = `${set}|${JSON.stringify(extra)}`;
  if (matCache.has(key)) return matCache.get(key);
  const T = M.textures?.[set];
  const m = T ? new THREE.MeshStandardMaterial({ map: texture(T.diff, true), normalMap: texture(T.nor), roughnessMap: texture(T.rough), roughness: 1, metalness: 0, ...extra })
    : new THREE.MeshStandardMaterial({ color: '#e7e4de', roughness: 0.85, ...extra });
  matCache.set(key, m);
  return m;
}

/** UVs in world metres (planar, by the dominant normal axis), so one texture tiles at its real size. */
function worldUV(mesh, metres) {
  mesh.updateMatrixWorld(true);
  const g = mesh.geometry, pos = g.attributes.position, nor = g.attributes.normal;
  const uv = new Float32Array(pos.count * 2), p = new THREE.Vector3(), n = new THREE.Vector3();
  const nm = new THREE.Matrix3().getNormalMatrix(mesh.matrixWorld);
  for (let i = 0; i < pos.count; i++) {
    p.fromBufferAttribute(pos, i).applyMatrix4(mesh.matrixWorld);
    n.fromBufferAttribute(nor, i).applyMatrix3(nm);
    const ax = Math.abs(n.x), ay = Math.abs(n.y), az = Math.abs(n.z);
    let u, v;
    if (ay >= ax && ay >= az) { u = p.x; v = p.z; } else if (ax >= az) { u = p.z; v = p.y; } else { u = p.x; v = p.y; }
    uv[2 * i] = u / metres; uv[2 * i + 1] = v / metres;
  }
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
}

// ------------------------------------------------------------- materials ---
// Standard (not physical) materials only: every extra shader variant costs a compile on first view.
let P = null;
function mats() {
  return (P ??= {
    enamel: new THREE.MeshStandardMaterial({ color: '#f2f3f4', roughness: 0.22 }),
    steel: new THREE.MeshStandardMaterial({ color: '#c3c7cc', metalness: 0.85, roughness: 0.33 }),
    chrome: new THREE.MeshStandardMaterial({ color: '#eef0f3', metalness: 1, roughness: 0.12 }),
    glass: new THREE.MeshStandardMaterial({ color: '#1e2630', roughness: 0.06, metalness: 0.2 }),
    dark: new THREE.MeshStandardMaterial({ color: '#2a2e34', roughness: 0.55 }),
    cabinet: new THREE.MeshStandardMaterial({ color: '#eeeae3', roughness: 0.55 }),
    stone: new THREE.MeshStandardMaterial({ color: '#d6d2ca', roughness: 0.35 }),
    porcelain: new THREE.MeshStandardMaterial({ color: '#fbfbfa', roughness: 0.1 }),
    basin: new THREE.MeshStandardMaterial({ color: '#e3e7ea', roughness: 0.2 }),
    copper: new THREE.MeshStandardMaterial({ color: '#b87333', metalness: 0.9, roughness: 0.35 }),
    wood: new THREE.MeshStandardMaterial({ color: '#9b7752', roughness: 0.6 }),
    plastic: new THREE.MeshStandardMaterial({ color: '#dcdee1', roughness: 0.45 }),
    door: new THREE.MeshStandardMaterial({ color: '#f1ece3', roughness: 0.5 }),
    cap: new THREE.MeshStandardMaterial({ color: '#3b3f45', roughness: 0.9 }),
    glassWall: new THREE.MeshStandardMaterial({ color: '#cfe6f2', roughness: 0.05, metalness: 0, transparent: true, opacity: 0.32, depthWrite: false }),
    ground: new THREE.MeshStandardMaterial({ color: '#eef0f2', roughness: 1 }),
  });
}

// ------------------------------------------------- procedural fixtures -----
// Each returns a group: front +Z, bottom at y = 0, centred in x and z, natural size in metres.
const rbox = (w, h, d, m, r = 0.02) => new THREE.Mesh(new RoundedBoxGeometry(w, h, d, 3, Math.max(0.001, Math.min(r, w / 2 - 0.001, h / 2 - 0.001, d / 2 - 0.001))), m);
const cyl = (r, h, m, seg = 20) => new THREE.Mesh(new THREE.CylinderGeometry(r, r, h, seg), m);
const put = (g, mesh, x, y, z, rx = 0, ry = 0, rz = 0) => { mesh.position.set(x, y, z); mesh.rotation.set(rx, ry, rz); g.add(mesh); return mesh; };

function frontLoader(dryer) {
  const p = mats(), g = new THREE.Group(), w = 0.6, d = 0.6, h = 0.85;
  put(g, rbox(w, h, d, p.enamel, 0.03), 0, h / 2, 0);
  put(g, rbox(w - 0.03, 0.1, 0.012, p.plastic, 0.004), 0, h - 0.075, d / 2 + 0.003);
  put(g, cyl(0.026, 0.025, p.chrome, 24), 0.19, h - 0.075, d / 2 + 0.012, Math.PI / 2);
  put(g, new THREE.Mesh(new THREE.TorusGeometry(0.19, 0.022, 12, 48), dryer ? p.plastic : p.chrome), 0, 0.4, d / 2 + 0.008);
  put(g, new THREE.Mesh(new THREE.CircleGeometry(0.18, 48), dryer ? p.basin : p.glass), 0, 0.4, d / 2 + 0.006);
  return g;
}
function dishwasher() {
  const p = mats(), g = new THREE.Group(), w = 0.6, d = 0.6, h = 0.84;
  put(g, rbox(w, h, d, p.steel, 0.01), 0, h / 2, 0);
  put(g, rbox(w - 0.01, 0.08, 0.012, p.dark, 0.004), 0, h - 0.05, d / 2 + 0.003);
  put(g, cyl(0.012, w - 0.12, p.chrome, 12), 0, h - 0.14, d / 2 + 0.03, 0, 0, Math.PI / 2);
  return g;
}
function fridge() {
  const p = mats(), g = new THREE.Group(), w = 0.7, d = 0.68, h = 1.8;
  put(g, rbox(w, h, d, p.steel, 0.025), 0, h / 2, 0);
  put(g, rbox(w - 0.01, 0.012, 0.01, p.dark, 0.003), 0, 1.18, d / 2 + 0.002);
  put(g, cyl(0.012, 0.45, p.chrome, 12), w / 2 - 0.07, 1.45, d / 2 + 0.035);
  put(g, cyl(0.012, 0.6, p.chrome, 12), w / 2 - 0.07, 0.8, d / 2 + 0.035);
  return g;
}
function vanity() {
  const p = mats(), g = new THREE.Group(), w = 0.8, d = 0.5, h = 0.84;
  put(g, rbox(w, h, d, p.cabinet, 0.01), 0, h / 2, 0);
  put(g, rbox(w + 0.03, 0.04, d + 0.03, p.stone, 0.008), 0, h + 0.02, 0);
  put(g, rbox(0.46, 0.05, 0.32, p.porcelain, 0.02), 0, h + 0.05, 0.02);
  put(g, new THREE.Mesh(new THREE.CircleGeometry(0.15, 40), p.basin), 0, h + 0.077, 0.03, -Math.PI / 2).scale.set(1.25, 0.82, 1);
  put(g, cyl(0.014, 0.22, p.chrome, 12), 0, h + 0.15, -d / 2 + 0.07);
  put(g, cyl(0.011, 0.14, p.chrome, 12), 0, h + 0.25, -d / 2 + 0.13, Math.PI / 2);
  put(g, rbox(0.004, h - 0.08, 0.004, p.dark, 0.001), 0, h / 2, d / 2 + 0.001);
  return g;
}
function bathtub() {
  const p = mats(), g = new THREE.Group(), w = 1.7, d = 0.75, h = 0.56;
  put(g, rbox(w, h, d, p.porcelain, 0.06), 0, h / 2, 0);
  put(g, rbox(w - 0.16, 0.012, d - 0.16, p.basin, 0.05), 0, h + 0.001, 0);
  put(g, cyl(0.016, 0.16, p.chrome, 12), w / 2 - 0.12, h + 0.08, 0);
  put(g, cyl(0.012, 0.12, p.chrome, 12), w / 2 - 0.17, h + 0.15, 0, 0, 0, Math.PI / 2);
  return g;
}
function baseCabinet(w = 0.6, d = 0.55, h = 0.86, top = true) {
  const p = mats(), g = new THREE.Group();
  put(g, rbox(w, h - (top ? 0.04 : 0), d, p.cabinet, 0.008), 0, (h - (top ? 0.04 : 0)) / 2, 0);
  if (top) put(g, rbox(w + 0.02, 0.04, d + 0.02, p.stone, 0.006), 0, h - 0.02, 0);
  const n = Math.max(1, Math.round(w / 0.45));
  for (let i = 1; i < n; i++) put(g, rbox(0.004, h - 0.12, 0.004, p.dark, 0.001), -w / 2 + (w * i) / n, (h - 0.04) / 2, d / 2 + 0.001);
  for (let i = 0; i < n; i++) put(g, cyl(0.007, 0.1, p.chrome, 10), -w / 2 + (w * (i + 0.5)) / n + 0.08, h - 0.18, d / 2 + 0.02);
  return g;
}
function counter() { return baseCabinet(1.2, 0.6, 0.9); }
function printer() {
  const p = mats(), g = baseCabinet(0.56, 0.5, 0.72, false);
  put(g, rbox(0.5, 0.3, 0.44, p.plastic, 0.02), 0, 0.72 + 0.15, 0);
  put(g, rbox(0.36, 0.012, 0.24, p.dark, 0.004), 0, 0.72 + 0.302, -0.02);
  put(g, rbox(0.12, 0.012, 0.06, p.dark, 0.003), 0.15, 0.72 + 0.302, 0.17);
  return g;
}
function coatStand() {
  const p = mats(), g = new THREE.Group();
  put(g, cyl(0.2, 0.03, p.dark, 32), 0, 0.015, 0);
  put(g, cyl(0.018, 1.75, p.wood, 14), 0, 0.9, 0);
  for (let i = 0; i < 4; i++) put(g, cyl(0.009, 0.16, p.wood, 8), Math.cos(i * Math.PI / 2) * 0.06, 1.66, Math.sin(i * Math.PI / 2) * 0.06, Math.sin(i * Math.PI / 2) * 0.9, 0, -Math.cos(i * Math.PI / 2) * 0.9);
  const coat = new THREE.MeshStandardMaterial({ color: '#4a5563', roughness: 0.95 });
  put(g, rbox(0.34, 0.75, 0.16, coat, 0.07), 0.05, 1.22, 0.05, 0, 0.6);
  return g;
}
function shoeRack() {
  const p = mats(), g = new THREE.Group(), w = 0.8, d = 0.3, h = 0.5;
  for (const x of [-w / 2 + 0.01, w / 2 - 0.01]) put(g, rbox(0.02, h, d, p.wood, 0.004), x, h / 2, 0);
  for (const y of [0.04, 0.26, 0.49]) put(g, rbox(w, 0.018, d, p.wood, 0.004), 0, y, 0);
  const shoe = new THREE.MeshStandardMaterial({ color: '#3b3330', roughness: 0.7 });
  for (const [x, y] of [[-0.25, 0.08], [-0.05, 0.08], [0.2, 0.3], [0.0, 0.3]]) put(g, rbox(0.1, 0.07, 0.26, shoe, 0.03), x, y, 0);
  return g;
}
function boiler() {
  const p = mats(), g = new THREE.Group(), w = 0.42, d = 0.32, h = 0.7, y0 = 1.0;
  put(g, rbox(w, h, d, p.enamel, 0.025), 0, y0 + h / 2, 0);
  put(g, rbox(0.2, 0.05, 0.01, p.dark, 0.004), 0, y0 + 0.12, d / 2 + 0.002);
  for (const x of [-0.12, -0.04, 0.04, 0.12]) put(g, cyl(0.011, y0, p.copper, 10), x, y0 / 2, -0.04);
  return g;
}
function genericBox() { return (() => { const g = new THREE.Group(); put(g, rbox(0.6, 0.6, 0.5, mats().plastic, 0.02), 0, 0.3, 0); return g; })(); }

const PROCEDURAL = {
  'washing machine': () => frontLoader(false), dryer: () => frontLoader(true), dishwasher, refrigerator: fridge,
  sink: vanity, bathtub, printer, 'coat stand': coatStand, 'shoe rack': shoeRack, boiler, counter,
};

// ---------------------------------------------------------------- models ----
const gltf = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
const modelCache = new Map();
function loadModel(file) {
  if (!modelCache.has(file)) {
    modelCache.set(file, fetchBinary(`models/${file}`)
      .then((buf) => gltf.parseAsync(buf, assetURL('models/')))
      .then((g) => { g.scene.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } }); return g.scene; })
      .catch(() => null));
  }
  return modelCache.get(file);
}

function modelFile(M, cat, foot) {
  if (cat === 'bed') return M.models[foot[0] >= 1.25 && foot[1] >= 1.25 ? 'bed_gothic' : 'bed_daybed']?.file ?? M.models.bed_frame?.file;
  return M.models[cat]?.file ?? null;
}

/** Shadows on for every mesh of a procedural group. */
function shadowed(g) { g.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } }); return g; }

/**
 * Orientation and fit for an object of footprint [sx, sy] (world x, y) at (px, py) in room rect R:
 * back to the nearest room side, rotated a quarter turn if the model's aspect fits the other way.
 */
function placement(o, R, size) {
  const [px, py] = o.position, [sx, sy] = o.size;
  const gaps = [
    { b: [-1, 0], g: px - sx / 2 - R[0] }, { b: [1, 0], g: R[2] - (px + sx / 2) },
    { b: [0, -1], g: py - sy / 2 - R[1] }, { b: [0, 1], g: R[3] - (py + sy / 2) },
  ].sort((a, b) => a.g - b.g);
  const [mw, md] = [size.x, size.z];
  const fits = (b) => { const tw = Math.abs(b[0]) > 0.5 ? sy : sx, td = Math.abs(b[0]) > 0.5 ? sx : sy; return { tw, td, bad: (mw / md > 1.3 && tw / td < 0.8) || (mw / md < 0.77 && tw / td > 1.25) }; };
  let pick = gaps[0], f = fits(pick.b);
  if (f.bad) { const alt = gaps.find((c) => (Math.abs(c.b[0]) > 0.5) !== (Math.abs(pick.b[0]) > 0.5)); if (alt) { pick = alt; f = fits(alt.b); } }
  const yaw = Math.atan2(-pick.b[0], pick.b[1]);
  return { yaw, tw: f.tw, td: f.td };
}

function fitScale(size, tw, td, cat) {
  const kx = tw / size.x, kz = td / size.z, k = Math.sqrt(kx * kz);
  const clampR = (v) => k * Math.min(1.18, Math.max(0.85, v / k));
  let ky = Math.min(1.25, Math.max(0.75, k));
  const cap = HEIGHT_CAP[cat];
  if (cap && size.y * ky > cap) ky = cap / size.y;
  return new THREE.Vector3(clampR(kx), ky, clampR(kz));
}

async function objectNode(M, o, R) {
  const cat = o.category, grp = new THREE.Group();
  grp.name = `object:${o.object_id ?? cat}`;
  let node = null, base = 0;
  if (cat === 'television' || cat === 'microwave') {
    // on a stand: the TV stand model, or a kitchen base cabinet for the microwave
    const stand = cat === 'television' && M.models['tv stand'] ? await loadModel(M.models['tv stand'].file) : null;
    const standNode = stand ? stand.clone(true) : shadowed(baseCabinet(0.6, 0.5, 0.9));
    const sb = new THREE.Box3().setFromObject(standNode).getSize(new THREE.Vector3());
    const pl = placement(o, R, sb);
    standNode.scale.copy(fitScale(sb, pl.tw, pl.td, 'stand'));
    standNode.scale.y = Math.min(standNode.scale.y, (cat === 'television' ? 0.55 : 0.9) / sb.y);
    base = sb.y * standNode.scale.y;
    const inner = new THREE.Group(); inner.add(standNode);
    const file = M.models[cat]?.file, m = file ? await loadModel(file) : null;
    if (m) {
      const top = m.clone(true), tb = new THREE.Box3().setFromObject(top).getSize(new THREE.Vector3());
      const k = Math.min((pl.tw * 0.9) / tb.x, (pl.td * 0.95) / tb.z, cat === 'microwave' ? 0.5 : 1.6);
      top.scale.setScalar(k); top.position.y = base; inner.add(top);
    }
    inner.rotation.y = pl.yaw; grp.add(inner);
  } else if (cat === 'cardboard boxes' && M.models[cat]) {
    const m = await loadModel(M.models[cat].file);
    if (m) {
      const b = new THREE.Box3().setFromObject(m).getSize(new THREE.Vector3()), [sx, sy] = o.size;
      const k = Math.min(1.4, Math.max(0.6, Math.min(sx / 2 / b.x, sy / b.z) * 0.95));
      for (const [dx, dy, h, r] of [[-sx / 4, 0, 0, 0.1], [sx / 4, 0, 0, -0.15], [-sx / 8, 0, b.y * k, 0.35]]) {
        const c = m.clone(true); c.scale.setScalar(k * (h ? 0.85 : 1)); c.position.set(dx, h, -dy); c.rotation.y = r; grp.add(c);
      }
    }
  } else {
    const file = modelFile(M, cat, o.size);
    const m = file ? await loadModel(file) : null;
    node = m ? m.clone(true) : shadowed((PROCEDURAL[cat] ?? genericBox)());
    const size = new THREE.Box3().setFromObject(node).getSize(new THREE.Vector3());
    const pl = placement(o, R, size);
    node.scale.copy(fitScale(size, pl.tw, pl.td, cat));
    const inner = new THREE.Group(); inner.add(node); inner.rotation.y = pl.yaw; grp.add(inner);
  }
  grp.position.copy(W(o.position[0], o.position[1], 0));
  return grp;
}

// ----------------------------------------------------------------- walls ----
function roomAt(scene, x, y) {
  for (const r of Object.values(scene.rooms)) { const [x0, y0, x1, y1] = r.rect; if (x > x0 && x < x1 && y > y0 && y < y1) return r; }
  return null;
}

function wallMaterial(M, material) {
  const p = mats();
  if (material === 'glass') return p.glassWall;
  return surface(M, WALL_BY_MAT[material] ?? 'wall_plaster');
}

/** A wall-like slab from a to b (world xy), bottom y0, height h. */
function slab(M, a, b, y0, h, material, t = WALL_T, extend = WALL_T / 2) {
  const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy) + 2 * extend;
  const side = wallMaterial(M, material), cap = material === 'glass' ? side : mats().cap;
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(L, h, t), [side, side, cap, side, side, side]);
  mesh.position.copy(W((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, y0 + h / 2));
  mesh.rotation.y = Math.atan2(dy, dx);
  mesh.castShadow = material !== 'glass'; mesh.receiveShadow = true;
  const T = M.textures?.[WALL_BY_MAT[material] ?? 'wall_plaster'];
  worldUV(mesh, T?.metres ?? 1.5);
  return mesh;
}

function buildWalls(M, scene) {
  const g = new THREE.Group(); g.name = 'walls';
  const list = [];
  for (const p of wallParts(scene)) {
    const [a, b] = p.seg, mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
    const L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, nx = -(b[1] - a[1]) / L, ny = (b[0] - a[0]) / L;
    const exterior = !roomAt(scene, mx + nx * 0.2, my + ny * 0.2) || !roomAt(scene, mx - nx * 0.2, my - ny * 0.2);
    const full = slab(M, a, b, 0, WALL_H, p.material), cut = slab(M, a, b, 0, CUT_H, p.material);
    cut.visible = false; g.add(full, cut);
    list.push({ full, cut, extras: [], cx: mx, cy: my, nx, ny, exterior });
  }
  // lintels over door openings, in the material of the wall they sit in
  for (const d of scene.doors) {
    const host = scene.walls.find((w) => w.wall_id === d.wall_id);
    const [a, b] = d.segment, mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
    const lintel = slab(M, a, b, DOOR_H, WALL_H - DOOR_H, host?.material ?? 'drywall', WALL_T, 0);
    g.add(lintel);
    const L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
    list.push({ full: lintel, cut: null, extras: [], cx: mx, cy: my, nx: -(b[1] - a[1]) / L, ny: (b[0] - a[0]) / L, exterior: false, lintel: true });
  }
  return { group: g, list };
}

function buildDoors(scene) {
  const p = mats(), g = new THREE.Group(); g.name = 'doors';
  const leaves = [];
  for (const d of scene.doors) {
    const [a, b] = d.segment, dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy);
    const ang = Math.atan2(dy, dx);
    const leaf = new THREE.Group();
    const panel = new THREE.Mesh(new THREE.BoxGeometry(L - 0.03, DOOR_H - 0.02, 0.04), p.door);
    panel.castShadow = true; panel.receiveShadow = true;
    panel.position.set((L - 0.03) / 2 + 0.015, (DOOR_H - 0.02) / 2, 0); leaf.add(panel);
    const handle = cyl(0.01, 0.12, p.chrome, 10); handle.rotation.z = Math.PI / 2; handle.position.set(L - 0.12, 1.0, 0.04); leaf.add(handle);
    leaf.position.copy(W(a[0], a[1], 0));
    // closed: along the opening; open: a quarter turn counter-clockwise (world) about the hinge at a
    leaf.rotation.y = ang + (d.is_open ? Math.PI / 2 : 0);
    leaf.userData = { door: d, cx: a[0] + dx / 2, cy: a[1] + dy / 2, nx: -dy / L, ny: dx / L, open: d.is_open };
    g.add(leaf); leaves.push(leaf);
  }
  return { group: g, leaves };
}

function buildBarriers(M, scene) {
  const g = new THREE.Group(); g.name = 'barriers';
  for (const br of scene.barriers || []) g.add(slab(M, br.segment[0], br.segment[1], 0, 1.6, br.material, 0.08, 0.04));
  return g;
}

function buildFloors(M, scene) {
  const g = new THREE.Group(); g.name = 'floors';
  for (const r of Object.values(scene.rooms)) {
    const [x0, y0, x1, y1] = r.rect, w = x1 - x0, d = y1 - y0;
    const set = FLOOR_BY_ROOM[r.room_type] ?? 'floor_wood';
    const geo = new THREE.PlaneGeometry(w, d); geo.rotateX(-Math.PI / 2);
    const mesh = new THREE.Mesh(geo, surface(M, set));
    mesh.position.copy(W((x0 + x1) / 2, (y0 + y1) / 2, 0));
    mesh.receiveShadow = true;
    worldUV(mesh, M.textures?.[set]?.metres ?? 1.5);
    g.add(mesh);
  }
  return g;
}

/** A small round side table that holds a router at desk height. */
export function routerStand() {
  const p = mats(), g = new THREE.Group();
  put(g, cyl(0.2, 0.025, p.wood, 32), 0, 0.71, 0);
  for (let i = 0; i < 3; i++) put(g, cyl(0.012, 0.7, p.dark, 8), Math.cos(i * 2.1) * 0.14, 0.35, Math.sin(i * 2.1) * 0.14);
  return shadowed(g);
}

/**
 * Environment light and soft sun shadows sized to the home. Call once per stage.
 * Returns the sun so callers can retarget it.
 */
export function lightHome(stage, center, span) {
  const r = stage.renderer, s = stage.scene;
  r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFShadowMap;
  r.toneMapping = THREE.NeutralToneMapping; r.toneMappingExposure = 1.0;
  const pm = new THREE.PMREMGenerator(r);
  s.environment = pm.fromScene(new RoomEnvironment(), 0.04).texture;
  s.environmentIntensity = 0.6;
  pm.dispose();
  const sun = new THREE.DirectionalLight(0xfff6ea, 2.0);
  sun.position.copy(center).add(new THREE.Vector3(-0.35 * span, 1.1 * span, 0.55 * span));
  sun.target.position.copy(center);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  const c = sun.shadow.camera, e = span * 0.75;
  c.left = -e; c.right = e; c.top = e; c.bottom = -e; c.near = 0.5; c.far = span * 3;
  sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.025; sun.shadow.radius = 3;
  s.add(sun, sun.target);
  return sun;
}

/**
 * Build the home. Returns a group with userData:
 *   cutaway(cameraPosition)  lower the walls between the camera and the rooms
 *   update(scene)            redraw doors and barriers after an edit
 *   ready                    promise: every model placed
 * @param world SimWorld (uses world.scene)
 * @param opts  { invalidate, compile }  invalidate: called when textures or models arrive;
 *              compile(object): optional promise that compiles an object's shaders off the main
 *              thread (renderer.compileAsync) before it is shown, so the page does not stall
 */
export function buildHome(world, { invalidate = () => {}, compile = null } = {}) {
  const root = new THREE.Group(); root.name = 'flame-sim-home';
  redraws.add(invalidate);
  const scene = world.scene;
  let walls = null, doors = null, barriers = null;
  const xs = Object.values(scene.rooms).flatMap((r) => [r.rect[0], r.rect[2]]), ys = Object.values(scene.rooms).flatMap((r) => [r.rect[1], r.rect[3]]);
  const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
  const span = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
  let lastKey = '';

  const shown = async (obj) => { if (compile) { try { await compile(obj); } catch { /* compiles on first draw */ } } return obj; };
  const ready = manifest().then(async (M) => {
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(span * 6, span * 6).rotateX(-Math.PI / 2), mats().ground);
    ground.position.copy(W(cx, cy, -0.012)); ground.receiveShadow = true;
    const floors = buildFloors(M, scene), w = buildWalls(M, scene), d = buildDoors(scene), b = buildBarriers(M, scene);
    const shell = new THREE.Group(); shell.add(ground, floors, w.group, d.group, b);
    await shown(shell);
    root.add(ground, floors, w.group, d.group, b);
    walls = w; doors = d; barriers = b;
    lastKey = '';
    invalidate();
    const objs = new THREE.Group(); objs.name = 'objects'; root.add(objs);
    // place objects as their models arrive (each model file is fetched once)
    await Promise.all(scene.objects.map(async (o) => {
      const R = scene.rooms[o.room]?.rect ?? [o.position[0] - 1, o.position[1] - 1, o.position[0] + 1, o.position[1] + 1];
      objs.add(await shown(await objectNode(M, o, R))); invalidate();
    }));
    root.userData.M = M;
    return root;
  });

  root.userData = {
    center: W(cx, cy, 0), span, ready,
    cutaway(cam) {
      if (!walls) return false;
      const vx = cam.x - this.center.x, vz = cam.z - this.center.z, len = Math.hypot(vx, vz);
      const steep = cam.y / Math.max(1e-6, Math.hypot(vx, cam.y - this.center.y, vz)) > 0.94;
      const ux = len ? vx / len : 0, uz = len ? vz / len : 0;
      const key = steep ? 'top' : `${Math.round(Math.atan2(uz, ux) * 24 / Math.PI)}`;
      if (key === lastKey) return false;
      lastKey = key;
      const cutOf = (w) => {
        if (steep) return false;
        // three's (x, z) = world (x, -y): toward-camera offset of the wall and how squarely it faces the view
        const s = (w.cx - this.center.x) * ux + (-w.cy - this.center.z) * uz;
        const facing = Math.abs(w.nx * ux - w.ny * uz);
        return facing > 0.35 && (!w.exterior || s > -0.25);
      };
      for (const w of walls.list) {
        const cut = cutOf(w);
        if (w.lintel) w.full.visible = !cut; else { w.full.visible = !cut; w.cut.visible = cut; }
      }
      for (const leaf of doors?.leaves ?? []) {
        const u = leaf.userData;
        leaf.visible = u.open || !cutOf({ cx: u.cx, cy: u.cy, nx: u.nx, ny: u.ny, exterior: false });
      }
      return true;
    },
    dispose() { redraws.delete(invalidate); },
    update(sc) {
      if (!walls) return;
      const M = root.userData.M ?? { textures: {} };
      root.remove(doors.group); doors = buildDoors(sc); root.add(doors.group);
      root.remove(barriers); barriers = buildBarriers(M, sc); root.add(barriers);
      lastKey = '';
      invalidate();
    },
  };
  return root;
}
