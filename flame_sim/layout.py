"""Procedural environment generation.

A floorplan is produced by recursively partitioning a rectangular footprint,
which guarantees non-overlapping rooms that tile the plan exactly. Door
placement starts from a random spanning tree of the room adjacency graph, so
every scene is connected by construction; the remaining doors of the level's
budget are added on further adjacencies. Objects are then placed inside rooms
under clearance constraints, and sources are assigned to distinct rooms.

Discrete structural choices (partition sequence, adjacency, door subset, room
typing, source assignment) are drawn first; continuous parameters (dimensions,
source power, path-loss exponent, material assignment, measurement noise) are
sampled afterwards from the ranges of the target split.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import materials as mat
from .config import COMPLEXITY_LEVELS, SPLITS, ComplexityLevel, SplitSpec
from .geometry import Rect, Segment, shared_edge, sub_segment
from .occupancy import rooms_reachable
from .scene import Door, Object, Room, Scene, Source, Wall

MIN_ROOM_SIDE_M = 2.0
MIN_ROOM_AREA_M2 = 5.0
MIN_DOOR_WIDTH_M = 0.85
DOOR_WALL_MARGIN_M = 0.45      # keep a door clear of the corners of its wall
OBJECT_WALL_CLEARANCE_M = 0.10
DOOR_CLEARANCE_M = 0.70        # free space kept in front of every door
SOURCE_WALL_INSET_M = 0.35

ROOM_TYPES = (
    "living room",
    "kitchen",
    "bedroom",
    "bathroom",
    "office",
    "dining room",
    "hallway",
    "storage",
    "utility room",
)

# Furniture catalogue per room type: (category, (width range), (height range)).
FURNITURE: Dict[str, Tuple[Tuple[str, Tuple[float, float], Tuple[float, float]], ...]] = {
    "living room": (
        ("sofa", (1.6, 2.2), (0.8, 1.0)),
        ("coffee table", (0.8, 1.2), (0.5, 0.7)),
        ("television", (1.0, 1.4), (0.2, 0.3)),
        ("bookshelf", (0.8, 1.4), (0.3, 0.4)),
        ("armchair", (0.7, 0.9), (0.7, 0.9)),
    ),
    "kitchen": (
        ("refrigerator", (0.7, 0.9), (0.7, 0.8)),
        ("counter", (1.4, 2.4), (0.6, 0.7)),
        ("oven", (0.6, 0.8), (0.6, 0.7)),
        ("microwave", (0.5, 0.6), (0.35, 0.45)),
        ("dishwasher", (0.6, 0.7), (0.6, 0.7)),
    ),
    "bedroom": (
        ("bed", (1.4, 2.0), (1.9, 2.1)),
        ("wardrobe", (1.0, 1.8), (0.5, 0.7)),
        ("nightstand", (0.4, 0.6), (0.4, 0.6)),
        ("dresser", (0.9, 1.3), (0.45, 0.6)),
    ),
    "bathroom": (
        ("bathtub", (1.5, 1.8), (0.7, 0.8)),
        ("sink", (0.5, 0.7), (0.4, 0.5)),
        ("washing machine", (0.6, 0.7), (0.6, 0.7)),
    ),
    "office": (
        ("desk", (1.2, 1.8), (0.6, 0.8)),
        ("office chair", (0.6, 0.7), (0.6, 0.7)),
        ("filing cabinet", (0.4, 0.6), (0.5, 0.7)),
        ("shelving unit", (0.9, 1.6), (0.35, 0.5)),
        ("printer", (0.5, 0.6), (0.4, 0.5)),
    ),
    "dining room": (
        ("dining table", (1.2, 2.0), (0.8, 1.1)),
        ("chair", (0.45, 0.55), (0.45, 0.55)),
        ("sideboard", (1.0, 1.6), (0.4, 0.5)),
    ),
    "hallway": (
        ("shoe rack", (0.6, 1.0), (0.3, 0.4)),
        ("coat stand", (0.4, 0.5), (0.4, 0.5)),
        ("console table", (0.8, 1.2), (0.3, 0.4)),
    ),
    "storage": (
        ("storage rack", (0.9, 1.6), (0.4, 0.6)),
        ("cardboard boxes", (0.5, 0.9), (0.5, 0.9)),
    ),
    "utility room": (
        ("boiler", (0.6, 0.8), (0.5, 0.7)),
        ("tool cabinet", (0.7, 1.2), (0.4, 0.6)),
        ("dryer", (0.6, 0.7), (0.6, 0.7)),
    ),
}

# Object categories whose material is fixed by the category rather than sampled.
MATERIAL_BY_CATEGORY = {
    "refrigerator": "metal",
    "oven": "metal",
    "microwave": "metal",
    "dishwasher": "metal",
    "washing machine": "metal",
    "dryer": "metal",
    "boiler": "metal",
    "filing cabinet": "metal",
    "shelving unit": "metal",
    "storage rack": "metal",
    "tool cabinet": "metal",
    "bathtub": "plastic",
    "sink": "plastic",
    "printer": "plastic",
    "sofa": "fabric",
    "armchair": "fabric",
    "bed": "fabric",
    "cardboard boxes": "fabric",
    "television": "glass",
}


class LayoutError(RuntimeError):
    """Raised when a sampled configuration violates a structural constraint."""


def _partition(rect: Rect, n: int, rng: np.random.Generator) -> List[Rect]:
    """Split a rectangle into ``n`` rooms by recursive bisection."""
    if n <= 1:
        return [rect]
    left = n // 2
    right = n - left
    horizontal = rect.width >= rect.height
    # Split the longer axis, but allow the other axis on near-square rectangles;
    # this is what produces plans that are not simple stripes.
    if 0.8 < rect.width / max(rect.height, 1e-6) < 1.25:
        horizontal = bool(rng.integers(2))

    span = rect.width if horizontal else rect.height
    cross = rect.height if horizontal else rect.width
    # Each side must keep both a minimum side length and enough area for the
    # rooms it still has to hold.
    lo = max(MIN_ROOM_SIDE_M, MIN_ROOM_AREA_M2 * left / cross)
    hi = span - max(MIN_ROOM_SIDE_M, MIN_ROOM_AREA_M2 * right / cross)
    if hi <= lo:
        raise LayoutError("footprint too small for the requested room count")

    ideal = span * left / n
    jitter = float(rng.uniform(-0.12, 0.12)) * span
    cut = min(max(ideal + jitter, lo), hi)

    if horizontal:
        a = Rect(rect.x0, rect.y0, rect.x0 + cut, rect.y1)
        b = Rect(rect.x0 + cut, rect.y0, rect.x1, rect.y1)
    else:
        a = Rect(rect.x0, rect.y0, rect.x1, rect.y0 + cut)
        b = Rect(rect.x0, rect.y0 + cut, rect.x1, rect.y1)
    return _partition(a, left, rng) + _partition(b, right, rng)


def _adjacency(rects: Dict[str, Rect]) -> Dict[Tuple[str, str], Segment]:
    """Room pairs sharing a boundary long enough to hold a door."""
    names = sorted(rects)
    out: Dict[Tuple[str, str], Segment] = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            seg = shared_edge(rects[a], rects[b], min_length=MIN_DOOR_WIDTH_M + 2 * DOOR_WALL_MARGIN_M)
            if seg is not None:
                out[(a, b)] = seg
    return out


def _spanning_tree(
    nodes: Sequence[str],
    edges: Sequence[Tuple[str, str]],
    rng: np.random.Generator,
) -> List[Tuple[str, str]]:
    """Random spanning tree by randomised edge insertion (union-find)."""
    parent = {n: n for n in nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    order = [edges[i] for i in rng.permutation(len(edges))]
    tree: List[Tuple[str, str]] = []
    for a, b in order:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            tree.append((a, b))
    if len(tree) != len(nodes) - 1:
        raise LayoutError("room adjacency graph is disconnected")
    return tree


def _wall_segments(
    rects: Dict[str, Rect], footprint: Rect, tol: float = 1e-6
) -> List[Tuple[Segment, Tuple[str, Optional[str]]]]:
    """Interior walls (shared boundaries) plus the building envelope.

    The partition tiles the footprint exactly, so a room edge is exterior if and
    only if it lies on a boundary line of the footprint; everything else is a
    contact between two rooms.
    """
    names = sorted(rects)
    walls: List[Tuple[Segment, Tuple[str, Optional[str]]]] = []

    for i, a in enumerate(names):
        for b in names[i + 1:]:
            seg = shared_edge(rects[a], rects[b], min_length=0.05)
            if seg is not None:
                walls.append((seg, (a, b)))

    for name in names:
        rect = rects[name]
        for edge in rect.edges():
            (x0, y0), (x1, y1) = edge
            vertical = abs(x1 - x0) <= tol
            on_envelope = (
                (vertical and (abs(x0 - footprint.x0) <= tol or abs(x0 - footprint.x1) <= tol))
                or (not vertical and (abs(y0 - footprint.y0) <= tol or abs(y0 - footprint.y1) <= tol))
            )
            if on_envelope:
                walls.append((edge, (name, None)))
    return walls


def _place_objects(
    rooms: Dict[str, Room],
    doors: Sequence[Door],
    n_objects: int,
    rng: np.random.Generator,
    split: SplitSpec,
) -> List[Object]:
    """Place non-overlapping furniture inside rooms, clear of doors."""
    order = sorted(rooms)
    placed: List[Object] = []
    attempts = 0
    pool = mat.allowed("object", split.name)

    while len(placed) < n_objects and attempts < 40 * n_objects:
        attempts += 1
        name = order[int(rng.integers(len(order)))]
        room = rooms[name]
        # Keep rooms from being overfilled: cap occupancy at a third of the floor.
        occupied = sum(o.footprint for o in placed if o.room == name)
        if occupied > 0.33 * room.area:
            continue

        catalogue = FURNITURE.get(room.room_type, FURNITURE["storage"])
        category, wrange, hrange = catalogue[int(rng.integers(len(catalogue)))]
        w = float(rng.uniform(*wrange))
        h = float(rng.uniform(*hrange))
        if rng.integers(2):
            w, h = h, w

        inner = room.rect.inset(OBJECT_WALL_CLEARANCE_M + 0.5 * max(w, h))
        if inner.width <= 0 or inner.height <= 0:
            continue
        cx = float(rng.uniform(inner.x0, inner.x1))
        cy = float(rng.uniform(inner.y0, inner.y1))
        candidate = Rect(cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)

        if any(_overlaps(candidate, o.rect) for o in placed):
            continue
        if _blocks_door(candidate, doors):
            continue

        material = MATERIAL_BY_CATEGORY.get(category)
        if material is None or material not in pool:
            material = pool[int(rng.integers(len(pool)))]
        placed.append(
            Object(
                object_id=f"object_{len(placed) + 1:03d}",
                category=category,
                position=(cx, cy),
                size=(w, h),
                material=material,
                room=name,
            )
        )
    return placed


def _overlaps(a: Rect, b: Rect, pad: float = 0.15) -> bool:
    return not (a.x1 + pad <= b.x0 or b.x1 + pad <= a.x0 or a.y1 + pad <= b.y0 or b.y1 + pad <= a.y0)


def _blocks_door(rect: Rect, doors: Sequence[Door]) -> bool:
    for door in doors:
        (x0, y0), (x1, y1) = door.segment
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        clear = Rect(
            cx - DOOR_CLEARANCE_M,
            cy - DOOR_CLEARANCE_M,
            cx + DOOR_CLEARANCE_M,
            cy + DOOR_CLEARANCE_M,
        )
        if _overlaps(rect, clear, pad=0.0):
            return True
    return False


def _place_sources(
    rooms: Dict[str, Room],
    n_sources: int,
    objects: Sequence[Object],
    rng: np.random.Generator,
    split: SplitSpec,
) -> List[Source]:
    candidates = sorted(rooms, key=lambda n: -rooms[n].area)
    chosen = [str(name) for name in rng.permutation(candidates)[:n_sources]]
    sources: List[Source] = []
    for k, room_name in enumerate(chosen):
        room = rooms[room_name]
        inner = room.rect.inset(SOURCE_WALL_INSET_M)
        for _ in range(50):
            pos = (float(rng.uniform(inner.x0, inner.x1)), float(rng.uniform(inner.y0, inner.y1)))
            if not any(o.rect.contains(*pos, pad=0.05) for o in objects):
                break
        sources.append(
            Source(
                source_id=f"source_{k + 1}",
                position=pos,
                power_dbm=float(rng.uniform(*split.source_power_dbm)),
                path_loss_exponent=float(rng.uniform(*split.path_loss_exponent)),
                band="2.4GHz" if k % 2 == 0 else "5GHz",
                room=room_name,
            )
        )
    return sources


def _robot_start(rooms: Dict[str, Room], objects: Sequence[Object], rng: np.random.Generator):
    names = sorted(rooms)
    for _ in range(200):
        room = rooms[names[int(rng.integers(len(names)))]]
        inner = room.rect.inset(0.6)
        if inner.width <= 0 or inner.height <= 0:
            continue
        pos = (float(rng.uniform(inner.x0, inner.x1)), float(rng.uniform(inner.y0, inner.y1)))
        if not any(o.rect.contains(*pos, pad=0.35) for o in objects):
            return pos
    return rooms[names[0]].rect.centroid


def generate_scene(
    seed: int,
    complexity: str = "medium",
    split: str = "train",
    max_attempts: int = 25,
) -> Scene:
    """Sample one environment.

    The seed indexes the floorplan; splits draw from disjoint seed ranges so no
    test floorplan can coincide with a training one.
    """
    level = COMPLEXITY_LEVELS[complexity]
    spec = SPLITS[split]
    last_error: Optional[Exception] = None

    for attempt in range(max_attempts):
        rng = np.random.default_rng((seed << 8) ^ attempt)
        try:
            return _sample_scene(seed, level, spec, rng)
        except LayoutError as exc:      # retry with a different draw
            last_error = exc
    raise LayoutError(f"could not generate a valid scene for seed {seed}: {last_error}")


def _sample_scene(seed: int, level: ComplexityLevel, spec: SplitSpec, rng: np.random.Generator) -> Scene:
    width, height = level.footprint
    scale = float(rng.uniform(0.92, 1.08))
    aspect = float(rng.uniform(0.85, 1.18))
    width = width * scale * math.sqrt(aspect)
    height = height * scale / math.sqrt(aspect)
    footprint = Rect(0.0, 0.0, width, height)

    rects = _partition(footprint, level.n_rooms, rng)
    if len(rects) != level.n_rooms:
        raise LayoutError("partition produced the wrong number of rooms")
    if any(min(r.width, r.height) < MIN_ROOM_SIDE_M for r in rects):
        raise LayoutError("a room fell below the minimum side length")

    order = sorted(range(len(rects)), key=lambda i: (rects[i].y0, rects[i].x0))
    room_rects = {f"Room_{k + 1}": rects[i] for k, i in enumerate(order)}

    types = [str(t) for t in rng.permutation(list(ROOM_TYPES))[: len(room_rects)]]
    rooms = {
        name: Room(name=name, rect=rect, room_type=types[i])
        for i, (name, rect) in enumerate(sorted(room_rects.items()))
    }

    adjacency = _adjacency(room_rects)
    if not adjacency:
        raise LayoutError("no room pair shares a usable boundary")

    tree = _spanning_tree(sorted(room_rects), list(adjacency), rng)
    n_doors = int(rng.integers(level.doors[0], level.doors[1] + 1))
    n_doors = max(n_doors, len(tree))
    extra = [e for e in adjacency if e not in tree and tuple(reversed(e)) not in tree]
    extra = [extra[i] for i in rng.permutation(len(extra))] if extra else []
    door_edges = tree + extra[: max(0, n_doors - len(tree))]

    wall_pool = mat.allowed("wall", spec.name)
    door_pool = mat.allowed("door", spec.name)

    walls: List[Wall] = []
    for idx, (seg, pair) in enumerate(_wall_segments(room_rects, footprint)):
        walls.append(
            Wall(
                wall_id=f"wall_{idx + 1:03d}",
                segment=seg,
                material=wall_pool[int(rng.integers(len(wall_pool)))],
                rooms=pair,
            )
        )

    doors: List[Door] = []
    tree_edges = {tuple(sorted(e)) for e in tree}
    for idx, edge in enumerate(door_edges):
        key = edge if edge in adjacency else tuple(reversed(edge))
        seg = adjacency[key]
        width_m = float(rng.uniform(MIN_DOOR_WIDTH_M, 1.05))
        centre = float(rng.uniform(0.25, 0.75))
        leaf = sub_segment(seg, centre, width_m)
        wall_id = next(
            (w.wall_id for w in walls if set(w.rooms) == set(key)),
            None,
        )
        doors.append(
            Door(
                door_id=f"door_{idx + 1}",
                segment=leaf,
                rooms=(key[0], key[1]),
                material=door_pool[int(rng.integers(len(door_pool)))],
                # Doors of the spanning tree stay open so that every room
                # remains reachable; the remaining doors may be closed, which
                # gives the field a structural discontinuity for the door
                # interventions to act on.
                is_open=tuple(sorted(edge)) in tree_edges or bool(rng.random() < 0.65),
                wall_id=wall_id,
            )
        )

    lo = max(level.objects[0], spec.objects[0])
    hi = min(level.objects[1], spec.objects[1])
    n_objects = int(rng.integers(lo, hi + 1))
    objects = _place_objects(rooms, doors, n_objects, rng, spec)
    if len(objects) < lo:
        raise LayoutError(f"placed only {len(objects)} of {lo} required objects")

    sources = _place_sources(rooms, level.n_sources, objects, rng, spec)
    start = _robot_start(rooms, objects, rng)

    scene = Scene(
        scene_id=f"{level.name}_{spec.name}_{seed:06d}",
        complexity=level.name,
        rooms=rooms,
        walls=walls,
        doors=doors,
        objects=objects,
        sources=sources,
        robot_start=start,
        noise_std_db=float(rng.uniform(*spec.noise_std_db)),
        seed=seed,
        split=spec.name,
    )

    # A scene is only admissible if the robot can reach every room: an
    # unreachable room would carry questions no amount of sensing can answer.
    reachable = rooms_reachable(scene)
    if not all(reachable.values()):
        unreachable = [name for name, ok in reachable.items() if not ok]
        raise LayoutError(f"rooms not reachable from the start pose: {unreachable}")
    return scene
