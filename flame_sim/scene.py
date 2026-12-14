"""Privileged simulator state.

``Scene`` holds the exact geometry, materials and source parameters of a
generated environment. It is the substrate the physics renderer and the
deterministic question programs run on, and it is never handed to a model: what
the agent sees is the partially observed ``flame.scene_graph.SceneGraph`` it
builds from its own observations.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from flame.scene_graph import GraphNode, SceneGraph

from .geometry import Point, Rect, Segment, bounding_rect, segment_length, shared_edge


@dataclass
class Wall:
    wall_id: str
    segment: Segment
    material: str
    rooms: Tuple[str, Optional[str]]  # second entry is None for an exterior wall

    @property
    def length(self) -> float:
        return segment_length(self.segment)


@dataclass
class Door:
    door_id: str
    segment: Segment
    rooms: Tuple[str, Optional[str]]
    material: str
    is_open: bool = True
    wall_id: Optional[str] = None

    @property
    def width(self) -> float:
        return segment_length(self.segment)


@dataclass
class Room:
    name: str
    rect: Rect
    room_type: str = "room"

    @property
    def area(self) -> float:
        return self.rect.area

    @property
    def centroid(self) -> Point:
        return self.rect.centroid


@dataclass
class Object:
    object_id: str
    category: str
    position: Point
    size: Tuple[float, float]
    material: str
    room: Optional[str] = None

    @property
    def rect(self) -> Rect:
        (cx, cy), (w, h) = self.position, self.size
        return Rect(cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)

    @property
    def footprint(self) -> float:
        return self.size[0] * self.size[1]


@dataclass
class Source:
    source_id: str
    position: Point
    power_dbm: float           # reference power at d0 = 1 m
    path_loss_exponent: float
    band: str = "2.4GHz"
    room: Optional[str] = None


@dataclass
class Scene:
    """Privileged simulator state for one generated environment."""

    scene_id: str
    complexity: str
    rooms: Dict[str, Room]
    walls: List[Wall]
    doors: List[Door]
    objects: List[Object]
    sources: List[Source]
    robot_start: Point
    noise_std_db: float
    seed: int
    split: str = "train"

    @property
    def bounds(self) -> Rect:
        return bounding_rect([r.rect for r in self.rooms.values()])

    @property
    def area(self) -> float:
        return sum(r.area for r in self.rooms.values())

    def room_of(self, x: float, y: float) -> Optional[str]:
        for name, room in self.rooms.items():
            if room.rect.contains(x, y):
                return name
        return None

    def door_between(self, a: str, b: str) -> Optional[Door]:
        for door in self.doors:
            if set(door.rooms) == {a, b}:
                return door
        return None

    def object_by_id(self, object_id: str) -> Optional[Object]:
        return next((o for o in self.objects if o.object_id == object_id), None)

    def source_by_id(self, source_id: str) -> Optional[Source]:
        return next((s for s in self.sources if s.source_id == source_id), None)

    def to_json(self) -> Dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "complexity": self.complexity,
            "split": self.split,
            "seed": self.seed,
            "noise_std_db": self.noise_std_db,
            "robot_start": list(self.robot_start),
            "rooms": {
                name: {
                    "rect": list(room.rect.as_tuple()),
                    "room_type": room.room_type,
                }
                for name, room in self.rooms.items()
            },
            "walls": [
                {
                    "wall_id": w.wall_id,
                    "segment": [list(w.segment[0]), list(w.segment[1])],
                    "material": w.material,
                    "rooms": list(w.rooms),
                }
                for w in self.walls
            ],
            "doors": [
                {
                    "door_id": d.door_id,
                    "segment": [list(d.segment[0]), list(d.segment[1])],
                    "rooms": list(d.rooms),
                    "material": d.material,
                    "is_open": d.is_open,
                    "wall_id": d.wall_id,
                }
                for d in self.doors
            ],
            "objects": [
                {
                    "object_id": o.object_id,
                    "category": o.category,
                    "position": list(o.position),
                    "size": list(o.size),
                    "material": o.material,
                    "room": o.room,
                }
                for o in self.objects
            ],
            "sources": [
                {
                    "source_id": s.source_id,
                    "position": list(s.position),
                    "power_dbm": s.power_dbm,
                    "path_loss_exponent": s.path_loss_exponent,
                    "band": s.band,
                    "room": s.room,
                }
                for s in self.sources
            ],
        }

    @staticmethod
    def from_json(data: Dict[str, Any]) -> "Scene":
        rooms = {
            name: Room(name=name, rect=Rect(*payload["rect"]), room_type=payload.get("room_type", "room"))
            for name, payload in data["rooms"].items()
        }
        walls = [
            Wall(
                wall_id=w["wall_id"],
                segment=(tuple(w["segment"][0]), tuple(w["segment"][1])),
                material=w["material"],
                rooms=(w["rooms"][0], w["rooms"][1]),
            )
            for w in data["walls"]
        ]
        doors = [
            Door(
                door_id=d["door_id"],
                segment=(tuple(d["segment"][0]), tuple(d["segment"][1])),
                rooms=(d["rooms"][0], d["rooms"][1]),
                material=d["material"],
                is_open=bool(d["is_open"]),
                wall_id=d.get("wall_id"),
            )
            for d in data["doors"]
        ]
        objects = [
            Object(
                object_id=o["object_id"],
                category=o["category"],
                position=tuple(o["position"]),
                size=tuple(o["size"]),
                material=o["material"],
                room=o.get("room"),
            )
            for o in data["objects"]
        ]
        sources = [
            Source(
                source_id=s["source_id"],
                position=tuple(s["position"]),
                power_dbm=float(s["power_dbm"]),
                path_loss_exponent=float(s["path_loss_exponent"]),
                band=s.get("band", "2.4GHz"),
                room=s.get("room"),
            )
            for s in data["sources"]
        ]
        return Scene(
            scene_id=data["scene_id"],
            complexity=data["complexity"],
            rooms=rooms,
            walls=walls,
            doors=doors,
            objects=objects,
            sources=sources,
            robot_start=tuple(data["robot_start"]),
            noise_std_db=float(data["noise_std_db"]),
            seed=int(data["seed"]),
            split=data.get("split", "train"),
        )

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_json(), fh, indent=1)

    @staticmethod
    def load(path: str) -> "Scene":
        with open(path, encoding="utf-8") as fh:
            return Scene.from_json(json.load(fh))


def ground_truth_graph(scene: Scene) -> SceneGraph:
    """The graph a fully explored environment converges to.

    Used for the dense-reference conditions and for the oracle re-simulation
    control; it is not exposed during closed-loop evaluation.
    """
    graph = SceneGraph()
    for name, room in scene.rooms.items():
        graph.add_node(
            GraphNode(
                node_id=name,
                kind="room",
                label=room.room_type,
                centroid=room.centroid,
                extent=(room.rect.width, room.rect.height),
                observations=1,
                confidence=1.0,
            )
        )
    for obj in scene.objects:
        graph.add_node(
            GraphNode(
                node_id=obj.object_id,
                kind="object",
                label=obj.category,
                centroid=obj.position,
                extent=obj.size,
                observations=1,
            )
        )
        if obj.room:
            graph.add_edge(obj.object_id, obj.room, "containment")
    for src in scene.sources:
        graph.add_node(
            GraphNode(
                node_id=src.source_id,
                kind="source",
                label="access point",
                centroid=src.position,
                extent=(0.2, 0.2),
                observations=1,
            )
        )
        if src.room:
            graph.add_edge(src.source_id, src.room, "containment")
    for door in scene.doors:
        a, b = door.rooms
        if a and b:
            graph.add_edge(a, b, "connectivity")
    names = sorted(scene.rooms)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if shared_edge(scene.rooms[a].rect, scene.rooms[b].rect) is not None:
                graph.add_edge(a, b, "adjacency")
    for i, oi in enumerate(scene.objects):
        for oj in scene.objects[i + 1:]:
            if abs(oi.position[0] - oj.position[0]) < 1.0 and abs(oi.position[1] - oj.position[1]) < 1.0:
                graph.add_edge(oi.object_id, oj.object_id, "proximity")
    return graph
