// The 3-D scene graph of our laboratory (drawn just above its scan) or of a FLaME-Sim scene (above its model), as in
// the paper's figures: each room's node straight above the room, its objects around it (each with a thin line down to
// where it stands), the building's node above them all, and the doors between rooms. An object's spatial relations
// are drawn while the pointer is on it. Data: the lab package's rooms, objects and openings with the relations of the
// capture's scene graph (data/graph-<key>.json); for a FLaME-Sim scene its rooms, objects and doors with the
// proximity relations of the simulator's scene graph (objects closer than 1 m, flame/perception/incremental_graph.py).
// In FLaME-Sim the robot builds the graph as it explores (src/engine/perception.js): with `seen`, only the rooms and
// objects it has seen get nodes, and the rooms it has not seen yet stay as small grey nodes of the floor plan.
import * as THREE from 'three';
import { CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { semGroup, SEM_GROUPS } from '../shared/semantic.js';

// heights above the floor: just over the scan (cut at 1.72 m) and FLaME-Sim's walls (1.25 m), low enough that every
// node sits over its own room
const Y = { obj: 2.05, room: 2.75, root: 3.6 };
const C = { root: '#1f2937', room: '#27689f', tree: '#8a96a6', relation: '#c2410c', door: '#27689f', drop: '#a3adb9', unseen: '#c3cad3' };

const at = (x, y, h) => new THREE.Vector3(x, h, -y);

/** Edges as thin shaded rods (WebGL lines are one pixel wide, too faint over a dense scan). */
function lines(pairs, color, opacity, radius = 0.012) {
  const geo = new THREE.CylinderGeometry(1, 1, 1, 8, 1, true);
  geo.translate(0, 0.5, 0);
  const mat = new THREE.MeshStandardMaterial({ color, roughness: 0.6, transparent: opacity < 1, opacity, depthWrite: opacity >= 1 });
  const mesh = new THREE.InstancedMesh(geo, mat, Math.max(1, pairs.length));
  const up = new THREE.Vector3(0, 1, 0), d = new THREE.Vector3(), q = new THREE.Quaternion(), sc = new THREE.Vector3(), m4 = new THREE.Matrix4();
  pairs.forEach(([a, b], i) => {
    d.subVectors(b, a); const L = d.length() || 1e-6;
    q.setFromUnitVectors(up, d.normalize());
    m4.compose(a, q, sc.set(radius, L, radius)); mesh.setMatrixAt(i, m4);
  });
  mesh.count = pairs.length;
  mesh.frustumCulled = false;
  return mesh;
}

function nodes(list, radius, colorOf) {
  const geo = new THREE.SphereGeometry(radius, 20, 14);
  const mesh = new THREE.InstancedMesh(geo, new THREE.MeshStandardMaterial({ roughness: 0.45, metalness: 0.0 }), Math.max(1, list.length));
  const m4 = new THREE.Matrix4(), c = new THREE.Color();
  list.forEach((n, i) => { m4.makeTranslation(n.pos.x, n.pos.y, n.pos.z); mesh.setMatrixAt(i, m4); mesh.setColorAt(i, c.set(colorOf(n))); });
  mesh.count = list.length;
  mesh.frustumCulled = false;
  return mesh;
}

/**
 * @param world LabWorld or SimWorld (rooms with anchor/centroid, objects with a centroid or a footprint rect and a
 *              room, doors with a pair of rooms by number or by id)
 * @param edges [[a, b, relation]]: lab object indices (obj_<a>) or object ids
 * @param top   (object) => height of its top in metres, or null (objects without a stored height)
 * @param seen  { rooms: [id], objects: [id] } the robot has seen so far (FLaME-Sim while it explores), or null: all
 * @returns THREE.Group with userData { roomY, dispose() }
 */
export function buildSceneGraph(world, edges, { stage, el, top = () => null, seen = null } = {}) {
  const home = world.kind === 'sim';
  const fz = world.meta.floorZ ?? 0;
  const group = new THREE.Group(); group.name = 'scene-graph';
  const seenRooms = seen ? new Set(seen.rooms) : null, seenObjs = seen ? new Set(seen.objects) : null;
  const all = world.rooms.map((r) => { const c = r.anchor ?? r.centroid; return { id: r.id, number: r.number, name: r.name, xy: c, pos: at(c[0], c[1], Y.room) }; });
  const rooms = seenRooms ? all.filter((r) => seenRooms.has(r.id)) : all;
  const unseen = seenRooms ? all.filter((r) => !seenRooms.has(r.id)) : [];
  const roomOf = new Map(rooms.map((r) => [r.id, r]));
  const nearestRoom = (x, y) => {
    const inside = world.rooms.find((r) => r.bbox && x >= r.bbox[0] && x <= r.bbox[2] && y >= r.bbox[1] && y <= r.bbox[3]);
    if (inside) return roomOf.get(inside.id);
    let best = null, bd = Infinity;
    for (const r of rooms) { const d = Math.hypot(r.xy[0] - x, r.xy[1] - y); if (d < bd) { bd = d; best = r; } }
    return best;
  };
  const objs = world.objects.filter((o) => !seenObjs || seenObjs.has(o.id)).map((o) => {
    const [x, y, z] = o.centroid ?? [(o.rect[0] + o.rect[2]) / 2, (o.rect[1] + o.rect[3]) / 2, fz + (top(o) ?? 0.75)];
    // objects wear their group's colour, as in the semantic mesh (fixtures of the building in the grey of other objects)
    const grp = semGroup(o.label), col = new THREE.Color(['walls', 'floor', 'doors'].includes(grp.key) ? SEM_GROUPS.find((x) => x.key === 'other').color : grp.color);
    return { id: o.id, name: o.name ?? o.label, label: o.label, x, y, h: Math.max(0.02, z - fz), color: col, room: (o.room && roomOf.get(o.room)) || nearestRoom(x, y), pos: at(x, y, Y.obj) };
  });
  const byId = new Map(objs.map((o) => [o.id, o]));
  const cx = all.reduce((a, r) => a + r.xy[0], 0) / Math.max(1, all.length), cy = all.reduce((a, r) => a + r.xy[1], 0) / Math.max(1, all.length);
  const root = { pos: at(cx, cy, Y.root) };

  group.add(lines(rooms.map((r) => [root.pos, r.pos]), C.tree, 1, 0.022));
  group.add(lines(objs.filter((o) => o.room).map((o) => [o.room.pos, o.pos]), C.tree, 0.75, 0.012));
  group.add(lines(objs.map((o) => [at(o.x, o.y, o.h), o.pos]), C.drop, 0.55, 0.007));
  const node = (k) => byId.get(typeof k === 'number' ? `obj_${k}` : k);
  const rel = (edges || []).map(([a, b]) => [node(a), node(b)]).filter(([a, b]) => a && b);
  // the relations of the object under the pointer (all of them at once cover the rooms in a web of lines)
  const hot = lines(rel.map(([a, b]) => [a.pos, b.pos]), C.relation, 0.95, 0.014);
  hot.count = 0; hot.visible = false; group.add(hot);
  const showRelations = (o) => {
    const pairs = o ? rel.filter(([a, b]) => a === o || b === o) : [];
    const up = new THREE.Vector3(0, 1, 0), d = new THREE.Vector3(), q = new THREE.Quaternion(), sc = new THREE.Vector3(), m4 = new THREE.Matrix4();
    pairs.forEach(([a, b], i) => { d.subVectors(b.pos, a.pos); const L = d.length() || 1e-6; q.setFromUnitVectors(up, d.normalize()); m4.compose(a.pos, q, sc.set(0.014, L, 0.014)); hot.setMatrixAt(i, m4); });
    hot.count = pairs.length; hot.visible = pairs.length > 0; hot.instanceMatrix.needsUpdate = true;
  };
  const doors = (world.doors || []).map((d) => d.rooms?.map((n) => rooms.find((r) => r.number === n || r.id === n))).filter((p) => p && p[0] && p[1]);
  group.add(lines(doors.map(([a, b]) => [a.pos, b.pos]), C.door, 0.85, 0.02));
  group.add(nodes([root], 0.3, () => C.root));
  group.add(nodes(rooms, 0.22, () => C.room));
  if (unseen.length) group.add(nodes(unseen, 0.12, () => C.unseen));
  group.add(nodes(objs, 0.11, (o) => o.color));
  // where each object stands: a small bead on the scan
  group.add(nodes(objs.map((o) => ({ pos: at(o.x, o.y, o.h) })), 0.04, () => C.drop));

  // a node's name when the pointer is near it (the top node has no fixed label: it would cover a room's
  // label in the default view)
  const tag = (text, cls) => { const e = document.createElement('div'); e.className = cls; e.textContent = text; return new CSS2DObject(e); };
  const tip = tag('', 'fl-3d-label fl-3d-graph-tip'); tip.visible = false; group.add(tip);
  const pick = [{ pos: root.pos, text: home ? 'The building, the top of the scene graph' : 'Laboratory, the top of the scene graph' }, ...objs.map((o) => ({ pos: o.pos, obj: o, text: o.room ? `${o.name}, in room ${o.room.number}` : o.name })),
    ...unseen.map((r) => ({ pos: r.pos, text: `Room ${r.number}, not seen yet` }))];
  const legendFor = () => [['node', home ? 'Building (top) and rooms' : 'Laboratory (top) and rooms', C.room], ...(seen ? [['node', 'Rooms the robot has not seen yet', C.unseen]] : []),
    ['node', home ? 'Objects' : 'Objects, in the colours of the semantic mesh', null], ['edge', 'Doors between rooms', C.door], ['edge', 'Relations of the object under the pointer', C.relation]];
  const v = new THREE.Vector3();
  let raf = 0, last = null;
  const cv = stage?.renderer.domElement;
  const hover = (e) => {
    if (raf) return;
    raf = requestAnimationFrame(() => {
      raf = 0;
      const r = cv.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
      let best = null, bd = e.pointerType === 'touch' ? 26 : 14;
      for (const p of pick) {
        v.copy(p.pos); group.localToWorld(v); v.project(stage.camera);
        if (v.z > 1) continue;
        const d = Math.hypot((v.x + 1) / 2 * r.width - px, (1 - v.y) / 2 * r.height - py);
        if (d < bd) { bd = d; best = p; }
      }
      if (best === last) return;
      last = best;
      tip.visible = !!best;
      if (best) { tip.element.textContent = best.text; tip.position.copy(best.pos).add(new THREE.Vector3(0, 0.3, 0)); }
      showRelations(best?.obj);
      stage.invalidate();
    });
  };
  const leave = () => { if (last) { last = null; tip.visible = false; showRelations(null); stage.invalidate(); } };
  cv?.addEventListener('pointermove', hover);
  cv?.addEventListener('pointerdown', hover);
  cv?.addEventListener('pointerleave', leave);

  group.userData = {
    roomY: Y.room, top: Y.root + 0.6, legend: legendFor(),
    counts: { rooms: rooms.length, unseen: unseen.length, objects: objs.length, relations: rel.length, doors: doors.length },
    dispose() {
      cv?.removeEventListener('pointermove', hover); cv?.removeEventListener('pointerdown', hover); cv?.removeEventListener('pointerleave', leave);
      if (raf) cancelAnimationFrame(raf);
      tip.element.remove();
      group.traverse((o) => { o.geometry?.dispose(); o.material?.dispose?.(); });
    },
  };
  return group;
}
