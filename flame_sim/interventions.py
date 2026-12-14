"""The intervention space and its editor.

Twenty parametric, geometric and topological classes are predefined, including
the null intervention that retains the factual state. An intervention is a pair
e = (u, theta): a class and its typed parameters. Applying one produces an edited
copy of the scene which is re-rendered by the same propagation model, so a
factual and a counterfactual target differ by exactly the specified edit and by
nothing else.

Identity parameters reference entities of the factual scene, positions are
normalised by the map dimensions, and scalar parameters are normalised by their
valid simulator range. These are the normalisations the intervention encoder
predicts against, so the same vocabulary defines the supervision and the
simulator behaviour.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import materials as mat
from .config import SPLITS, SplitSpec
from .geometry import sub_segment
from .layout import FURNITURE, MATERIAL_BY_CATEGORY
from .scene import Door, Object, Scene, Source, Wall

BANDS = ("2.4GHz", "5GHz")

# Valid ranges used to normalise the continuous parameters. The encoder predicts
# values in [0, 1] (or [-1, 1] for signed quantities) against these.
PARAMETER_RANGES: Dict[str, Tuple[float, float]] = {
    "power_delta_db": (-15.0, 15.0),
    "power_multiplier": (0.25, 3.0),
    "path_loss_exponent": (2.0, 4.2),
    "noise_offset_db": (-10.0, 10.0),
    "scale": (0.4, 2.5),
    "thickness_m": (0.05, 0.4),
    "rotation_rad": (-np.pi, np.pi),
}


@dataclass(frozen=True)
class InterventionClass:
    class_id: int
    name: str
    group: str                       # parametric | geometric | topological | null
    parameters: Tuple[str, ...]
    description: str
    # Whether the class changes the rendered field. ``change_noise_floor`` acts
    # on the measurement process instead, so a question that compares two
    # rendered fields must not be built from it.
    affects_field: bool = True


INTERVENTION_CLASSES: Tuple[InterventionClass, ...] = (
    InterventionClass(1, "change_power", "parametric", ("source_id", "power_delta_db"),
                      "modify the transmitted power of a source"),
    InterventionClass(2, "change_carrier_band", "parametric", ("source_id", "band"),
                      "modify band dependent propagation"),
    InterventionClass(3, "change_path_loss", "parametric", ("path_loss_exponent",),
                      "modify global distance attenuation"),
    InterventionClass(4, "change_noise_floor", "parametric", ("room_id", "noise_offset_db"),
                      "modify regional background conditions", affects_field=False),
    InterventionClass(5, "change_material", "parametric", ("entity_id", "material"),
                      "modify local propagation properties"),
    InterventionClass(6, "move_source", "geometric", ("source_id", "position"),
                      "relocate an existing source"),
    InterventionClass(7, "move_barrier", "geometric", ("wall_id", "position", "rotation_rad"),
                      "change barrier position or orientation"),
    InterventionClass(8, "move_object", "geometric", ("object_id", "position"),
                      "relocate an existing object"),
    InterventionClass(9, "resize_object", "geometric", ("object_id", "scale"),
                      "modify the object extent"),
    InterventionClass(10, "add_source", "topological", ("position", "power_dbm", "band"),
                      "insert a new source"),
    InterventionClass(11, "remove_source", "topological", ("source_id",),
                      "remove an existing source"),
    InterventionClass(12, "open_door", "topological", ("door_id",),
                      "apply the open door state"),
    InterventionClass(13, "close_door", "topological", ("door_id", "material"),
                      "apply the closed door state"),
    InterventionClass(14, "add_door", "topological", ("wall_id", "position", "material"),
                      "create a door opening"),
    InterventionClass(15, "remove_door", "topological", ("door_id",),
                      "convert the door segment into wall"),
    InterventionClass(16, "add_barrier", "topological", ("endpoints", "material", "thickness_m"),
                      "insert an attenuating structure"),
    InterventionClass(17, "remove_barrier", "topological", ("wall_id",),
                      "remove an existing structure"),
    InterventionClass(18, "add_object", "topological", ("category", "position", "extent", "material"),
                      "insert an object into the scene"),
    InterventionClass(19, "remove_object", "topological", ("object_id",),
                      "remove an existing object"),
    InterventionClass(20, "null", "null", (),
                      "retain the factual memory and bypass the transition", affects_field=False),
)

CLASS_NAMES: Tuple[str, ...] = tuple(c.name for c in INTERVENTION_CLASSES)
FIELD_CLASS_NAMES: Tuple[str, ...] = tuple(c.name for c in INTERVENTION_CLASSES if c.affects_field)
CLASS_BY_NAME: Dict[str, InterventionClass] = {c.name: c for c in INTERVENTION_CLASSES}
NULL_CLASS_INDEX = CLASS_NAMES.index("null")
N_CLASSES = len(INTERVENTION_CLASSES)

# Compositions reserved for the test split. A composition is an unordered pair
# of classes applied in sequence; these fourteen never occur during training, so
# a test question that combines them probes generalisation of the transition
# network rather than recall.
HELD_OUT_COMPOSITIONS: Tuple[Tuple[str, str], ...] = (
    ("move_source", "remove_object"),
    ("move_source", "close_door"),
    ("add_source", "change_material"),
    ("add_source", "remove_barrier"),
    ("change_power", "add_barrier"),
    ("change_power", "remove_door"),
    ("change_path_loss", "move_object"),
    ("change_material", "resize_object"),
    ("close_door", "add_object"),
    ("open_door", "move_barrier"),
    ("remove_source", "add_door"),
    ("remove_barrier", "change_noise_floor"),
    ("add_barrier", "resize_object"),
    ("move_barrier", "change_carrier_band"),
)


class InterventionError(ValueError):
    """Raised when an intervention cannot be applied to the given scene."""


@dataclass
class Intervention:
    """e = (u, theta)."""

    name: str
    parameters: Dict[str, Any] = field(default_factory=dict)

    @property
    def spec(self) -> InterventionClass:
        return CLASS_BY_NAME[self.name]

    @property
    def class_index(self) -> int:
        return CLASS_NAMES.index(self.name)

    @property
    def is_null(self) -> bool:
        return self.name == "null"

    def to_json(self) -> Dict[str, Any]:
        return {"class": self.name, "parameters": _jsonable(self.parameters)}

    @staticmethod
    def from_json(data: Dict[str, Any]) -> "Intervention":
        return Intervention(name=data["class"], parameters=dict(data.get("parameters", {})))


def _jsonable(params: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, (tuple, list)):
            out[key] = [float(v) if isinstance(v, (int, float, np.floating)) else v for v in value]
        elif isinstance(value, (np.floating, np.integer)):
            out[key] = float(value)
        else:
            out[key] = value
    return out


# --------------------------------------------------------------------------- #
# Applying an intervention
# --------------------------------------------------------------------------- #


def apply(scene: Scene, intervention: Intervention) -> Scene:
    """Return an edited copy of the scene. The original is left untouched."""
    if intervention.is_null:
        return copy.deepcopy(scene)

    edited = copy.deepcopy(scene)
    handler = _HANDLERS.get(intervention.name)
    if handler is None:
        raise InterventionError(f"no handler for intervention {intervention.name!r}")
    handler(edited, intervention.parameters)
    return edited


def apply_all(scene: Scene, interventions: Sequence[Intervention]) -> Scene:
    """Apply a composition, in order. Combined edits are sequential, so the
    second edit sees the scene produced by the first."""
    edited = scene
    for intervention in interventions:
        edited = apply(edited, intervention)
    return edited


def _require_source(scene: Scene, source_id: str) -> Source:
    source = scene.source_by_id(source_id)
    if source is None:
        raise InterventionError(f"unknown source {source_id!r}")
    return source


def _require_object(scene: Scene, object_id: str) -> Object:
    obj = scene.object_by_id(object_id)
    if obj is None:
        raise InterventionError(f"unknown object {object_id!r}")
    return obj


def _require_door(scene: Scene, door_id: str) -> Door:
    door = next((d for d in scene.doors if d.door_id == door_id), None)
    if door is None:
        raise InterventionError(f"unknown door {door_id!r}")
    return door


def _require_wall(scene: Scene, wall_id: str) -> Wall:
    wall = next((w for w in scene.walls if w.wall_id == wall_id), None)
    if wall is None:
        raise InterventionError(f"unknown wall {wall_id!r}")
    return wall


def _change_power(scene: Scene, p: Dict[str, Any]) -> None:
    source = _require_source(scene, p["source_id"])
    if "power_delta_db" in p:
        source.power_dbm += float(p["power_delta_db"])
    else:
        # A multiplier on transmitted power is a shift of 10 log10 m in dB.
        source.power_dbm += 10.0 * float(np.log10(max(float(p["power_multiplier"]), 1e-3)))


def _change_carrier_band(scene: Scene, p: Dict[str, Any]) -> None:
    source = _require_source(scene, p["source_id"])
    band = str(p["band"])
    if band not in BANDS:
        raise InterventionError(f"unknown band {band!r}")
    # The higher band attenuates faster with distance and through structure.
    if band != source.band:
        source.path_loss_exponent *= 1.15 if band == "5GHz" else 1.0 / 1.15
    source.band = band


def _change_path_loss(scene: Scene, p: Dict[str, Any]) -> None:
    exponent = float(p["path_loss_exponent"])
    lo, hi = PARAMETER_RANGES["path_loss_exponent"]
    if not lo <= exponent <= hi:
        raise InterventionError(f"path loss exponent {exponent} outside the valid range")
    for source in scene.sources:
        source.path_loss_exponent = exponent


def _change_noise_floor(scene: Scene, p: Dict[str, Any]) -> None:
    # The noise floor is a property of the measurement process, not of the
    # rendered field: it changes what a measurement in that region looks like.
    room = p["room_id"]
    if room not in scene.rooms:
        raise InterventionError(f"unknown room {room!r}")
    scene.noise_std_db = max(0.1, scene.noise_std_db + 0.1 * float(p["noise_offset_db"]))


def _change_material(scene: Scene, p: Dict[str, Any]) -> None:
    entity_id, material = p["entity_id"], str(p["material"])
    if material not in mat.ATTENUATION_DB:
        raise InterventionError(f"unknown material {material!r}")
    for wall in scene.walls:
        if wall.wall_id == entity_id:
            wall.material = material
            return
    for door in scene.doors:
        if door.door_id == entity_id:
            door.material = material
            return
    obj = scene.object_by_id(entity_id)
    if obj is None:
        raise InterventionError(f"unknown entity {entity_id!r}")
    obj.material = material


def _move_source(scene: Scene, p: Dict[str, Any]) -> None:
    source = _require_source(scene, p["source_id"])
    source.position = (float(p["position"][0]), float(p["position"][1]))
    source.room = scene.room_of(*source.position)


def _move_barrier(scene: Scene, p: Dict[str, Any]) -> None:
    wall = _require_wall(scene, p["wall_id"])
    (x0, y0), (x1, y1) = wall.segment
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    tx, ty = float(p["position"][0]), float(p["position"][1])
    angle = float(p.get("rotation_rad", 0.0))
    cos, sin = np.cos(angle), np.sin(angle)

    def transform(px: float, py: float) -> Tuple[float, float]:
        dx, dy = px - cx, py - cy
        return (tx + cos * dx - sin * dy, ty + sin * dx + cos * dy)

    wall.segment = (transform(x0, y0), transform(x1, y1))
    # A moved barrier no longer carries the door that was cut into it.
    scene.doors = [d for d in scene.doors if d.wall_id != wall.wall_id]


def _move_object(scene: Scene, p: Dict[str, Any]) -> None:
    obj = _require_object(scene, p["object_id"])
    obj.position = (float(p["position"][0]), float(p["position"][1]))
    obj.room = scene.room_of(*obj.position)


def _resize_object(scene: Scene, p: Dict[str, Any]) -> None:
    obj = _require_object(scene, p["object_id"])
    if "extent" in p:
        obj.size = (float(p["extent"][0]), float(p["extent"][1]))
    else:
        scale = float(p["scale"])
        lo, hi = PARAMETER_RANGES["scale"]
        if not lo <= scale <= hi:
            raise InterventionError(f"scale {scale} outside the valid range")
        obj.size = (obj.size[0] * scale, obj.size[1] * scale)


def _add_source(scene: Scene, p: Dict[str, Any]) -> None:
    position = (float(p["position"][0]), float(p["position"][1]))
    index = len(scene.sources) + 1
    scene.sources.append(
        Source(
            source_id=p.get("source_id", f"source_{index}"),
            position=position,
            power_dbm=float(p.get("power_dbm", -30.0)),
            path_loss_exponent=float(
                p.get("path_loss_exponent", np.mean([s.path_loss_exponent for s in scene.sources]) if scene.sources else 3.0)
            ),
            band=str(p.get("band", "2.4GHz")),
            room=scene.room_of(*position),
        )
    )


def _remove_source(scene: Scene, p: Dict[str, Any]) -> None:
    source_id = p["source_id"]
    remaining = [s for s in scene.sources if s.source_id != source_id]
    if len(remaining) == len(scene.sources):
        raise InterventionError(f"unknown source {source_id!r}")
    if not remaining:
        raise InterventionError("removing the last source would leave no field")
    scene.sources = remaining


def _open_door(scene: Scene, p: Dict[str, Any]) -> None:
    _require_door(scene, p["door_id"]).is_open = True


def _close_door(scene: Scene, p: Dict[str, Any]) -> None:
    door = _require_door(scene, p["door_id"])
    door.is_open = False
    if p.get("material"):
        door.material = str(p["material"])


def _add_door(scene: Scene, p: Dict[str, Any]) -> None:
    wall = _require_wall(scene, p["wall_id"])
    centre = float(p.get("position", 0.5)) if not isinstance(p.get("position"), (list, tuple)) else 0.5
    width = float(p.get("width_m", 0.9))
    scene.doors.append(
        Door(
            door_id=p.get("door_id", f"door_{len(scene.doors) + 1}"),
            segment=sub_segment(wall.segment, centre, width),
            rooms=wall.rooms,
            material=str(p.get("material", "wood")),
            is_open=True,
            wall_id=wall.wall_id,
        )
    )


def _remove_door(scene: Scene, p: Dict[str, Any]) -> None:
    door = _require_door(scene, p["door_id"])
    # The opening becomes wall: the segment keeps its geometry and takes the
    # material of the wall it was cut into.
    host = next((w for w in scene.walls if w.wall_id == door.wall_id), None)
    scene.walls.append(
        Wall(
            wall_id=f"wall_from_{door.door_id}",
            segment=door.segment,
            material=host.material if host else mat.DEFAULT_MATERIAL,
            rooms=door.rooms,
        )
    )
    scene.doors = [d for d in scene.doors if d.door_id != door.door_id]


def _add_barrier(scene: Scene, p: Dict[str, Any]) -> None:
    (x0, y0), (x1, y1) = p["endpoints"]
    scene.walls.append(
        Wall(
            wall_id=p.get("wall_id", f"barrier_{len(scene.walls) + 1}"),
            segment=((float(x0), float(y0)), (float(x1), float(y1))),
            material=str(p.get("material", "drywall")),
            rooms=(scene.room_of(float(x0), float(y0)) or next(iter(scene.rooms)), None),
        )
    )


def _remove_barrier(scene: Scene, p: Dict[str, Any]) -> None:
    wall_id = p["wall_id"]
    remaining = [w for w in scene.walls if w.wall_id != wall_id]
    if len(remaining) == len(scene.walls):
        raise InterventionError(f"unknown barrier {wall_id!r}")
    scene.walls = remaining
    scene.doors = [d for d in scene.doors if d.wall_id != wall_id]


def _add_object(scene: Scene, p: Dict[str, Any]) -> None:
    position = (float(p["position"][0]), float(p["position"][1]))
    extent = tuple(float(v) for v in p.get("extent", (0.8, 0.6)))
    category = str(p.get("category", "cabinet"))
    scene.objects.append(
        Object(
            object_id=p.get("object_id", f"object_{len(scene.objects) + 1:03d}"),
            category=category,
            position=position,
            size=(extent[0], extent[1]),
            material=str(p.get("material", MATERIAL_BY_CATEGORY.get(category, "wood"))),
            room=scene.room_of(*position),
        )
    )


def _remove_object(scene: Scene, p: Dict[str, Any]) -> None:
    object_id = p["object_id"]
    remaining = [o for o in scene.objects if o.object_id != object_id]
    if len(remaining) == len(scene.objects):
        raise InterventionError(f"unknown object {object_id!r}")
    scene.objects = remaining


_HANDLERS = {
    "change_power": _change_power,
    "change_carrier_band": _change_carrier_band,
    "change_path_loss": _change_path_loss,
    "change_noise_floor": _change_noise_floor,
    "change_material": _change_material,
    "move_source": _move_source,
    "move_barrier": _move_barrier,
    "move_object": _move_object,
    "resize_object": _resize_object,
    "add_source": _add_source,
    "remove_source": _remove_source,
    "open_door": _open_door,
    "close_door": _close_door,
    "add_door": _add_door,
    "remove_door": _remove_door,
    "add_barrier": _add_barrier,
    "remove_barrier": _remove_barrier,
    "add_object": _add_object,
    "remove_object": _remove_object,
}


# --------------------------------------------------------------------------- #
# Sampling interventions for training and evaluation
# --------------------------------------------------------------------------- #


def sample(scene: Scene, rng: np.random.Generator, split: str = "train",
           name: Optional[str] = None,
           classes: Optional[Sequence[str]] = None) -> Intervention:
    """Draw one applicable intervention for a scene.

    Classes whose preconditions the scene cannot satisfy (removing the only
    source, opening a door in a scene without one) are skipped rather than
    sampled and rejected later.
    """
    spec = SPLITS[split]
    pool = classes or CLASS_NAMES
    applicable = [name] if name else [c for c in pool if _applicable(scene, c)]
    if not applicable:
        return Intervention("null", {})
    choice = name or str(rng.choice(applicable))
    for _ in range(20):
        try:
            return Intervention(choice, _sample_parameters(scene, choice, rng, spec))
        except InterventionError:
            choice = str(rng.choice(applicable))
    return Intervention("null", {})


def _applicable(scene: Scene, name: str) -> bool:
    if name == "remove_door" and not scene.doors:
        return False
    if name == "open_door" and not any(not d.is_open for d in scene.doors):
        return False
    if name == "close_door" and not any(d.is_open for d in scene.doors):
        return False
    if name in ("move_object", "resize_object", "remove_object", "change_material") and not scene.objects:
        return False
    if name == "remove_source" and len(scene.sources) < 2:
        return False
    if name in ("move_barrier", "remove_barrier", "add_door") and not scene.walls:
        return False
    return True


def _sample_parameters(scene: Scene, name: str, rng: np.random.Generator, split: SplitSpec) -> Dict[str, Any]:
    bounds = scene.bounds
    inner = bounds.inset(0.6)

    def free_position() -> Tuple[float, float]:
        for _ in range(50):
            candidate = (float(rng.uniform(inner.x0, inner.x1)), float(rng.uniform(inner.y0, inner.y1)))
            if scene.room_of(*candidate) is not None:
                return candidate
        return bounds.centroid

    if name == "null":
        return {}
    if name == "change_power":
        multiplier = float(rng.uniform(*split.power_multiplier))
        return {"source_id": _pick(scene.sources, rng).source_id,
                "power_multiplier": multiplier,
                "power_delta_db": 10.0 * float(np.log10(multiplier))}
    if name == "change_carrier_band":
        source = _pick(scene.sources, rng)
        return {"source_id": source.source_id,
                "band": BANDS[1] if source.band == BANDS[0] else BANDS[0]}
    if name == "change_path_loss":
        return {"path_loss_exponent": float(rng.uniform(*split.path_loss_exponent))}
    if name == "change_noise_floor":
        return {"room_id": _pick(sorted(scene.rooms), rng),
                "noise_offset_db": float(rng.uniform(*PARAMETER_RANGES["noise_offset_db"]))}
    if name == "change_material":
        entity = _pick(scene.objects, rng)
        pool = mat.allowed("object", split.name)
        return {"entity_id": entity.object_id, "material": str(rng.choice(pool))}
    if name == "move_source":
        return {"source_id": _pick(scene.sources, rng).source_id, "position": free_position()}
    if name == "move_barrier":
        wall = _pick([w for w in scene.walls if w.rooms[1] is not None] or scene.walls, rng)
        return {"wall_id": wall.wall_id, "position": free_position(),
                "rotation_rad": float(rng.uniform(-0.5, 0.5))}
    if name == "move_object":
        return {"object_id": _pick(scene.objects, rng).object_id, "position": free_position()}
    if name == "resize_object":
        return {"object_id": _pick(scene.objects, rng).object_id,
                "scale": float(rng.uniform(*PARAMETER_RANGES["scale"]))}
    if name == "add_source":
        return {"position": free_position(),
                "power_dbm": float(rng.uniform(*split.source_power_dbm)),
                "band": str(rng.choice(BANDS))}
    if name == "remove_source":
        return {"source_id": _pick(scene.sources, rng).source_id}
    if name == "open_door":
        # Opening an already open door is a no-op, so the class is only
        # instantiated where it can change the field.
        return {"door_id": _pick([d for d in scene.doors if not d.is_open], rng).door_id}
    if name == "remove_door":
        return {"door_id": _pick(scene.doors, rng).door_id}
    if name == "close_door":
        door = _pick([d for d in scene.doors if d.is_open], rng)
        return {"door_id": door.door_id, "material": str(rng.choice(mat.allowed("door", split.name)))}
    if name == "add_door":
        wall = _pick([w for w in scene.walls if w.rooms[1] is not None] or scene.walls, rng)
        return {"wall_id": wall.wall_id, "position": float(rng.uniform(0.3, 0.7)),
                "material": str(rng.choice(mat.allowed("door", split.name))), "width_m": 0.9}
    if name == "add_barrier":
        start = free_position()
        length = float(rng.uniform(1.0, 3.0))
        horizontal = bool(rng.integers(2))
        end = (start[0] + length, start[1]) if horizontal else (start[0], start[1] + length)
        return {"endpoints": (start, end),
                "material": str(rng.choice(mat.allowed("wall", split.name))),
                "thickness_m": float(rng.uniform(*PARAMETER_RANGES["thickness_m"]))}
    if name == "remove_barrier":
        interior = [w for w in scene.walls if w.rooms[1] is not None]
        return {"wall_id": _pick(interior or scene.walls, rng).wall_id}
    if name == "add_object":
        room_type = scene.rooms[_pick(sorted(scene.rooms), rng)].room_type
        catalogue = FURNITURE.get(room_type, FURNITURE["storage"])
        category, wrange, hrange = catalogue[int(rng.integers(len(catalogue)))]
        return {"category": category, "position": free_position(),
                "extent": (float(rng.uniform(*wrange)), float(rng.uniform(*hrange))),
                "material": MATERIAL_BY_CATEGORY.get(category, "wood")}
    if name == "remove_object":
        return {"object_id": _pick(scene.objects, rng).object_id}
    raise InterventionError(f"no sampler for {name!r}")


def _pick(items: Sequence[Any], rng: np.random.Generator) -> Any:
    if not items:
        raise InterventionError("no candidate entity for this intervention")
    return items[int(rng.integers(len(items)))]


def sample_composition(scene: Scene, rng: np.random.Generator, split: str = "train",
                       classes: Optional[Sequence[str]] = None) -> List[Intervention]:
    """Sample a pair of interventions applied in sequence.

    Compositions reserved for the test split are excluded from training and
    validation, which is what makes an unseen combination at test time a genuine
    generalisation case.
    """
    for _ in range(20):
        first = sample(scene, rng, split, classes=classes)
        second = sample(scene, rng, split, classes=classes)
        if first.is_null or second.is_null or first.name == second.name:
            continue
        pair = tuple(sorted((first.name, second.name)))
        held_out = any(tuple(sorted(c)) == pair for c in HELD_OUT_COMPOSITIONS)
        if held_out != (split == "test"):
            continue
        return [first, second]
    return [sample(scene, rng, split, classes=classes)]


def describe(intervention: Intervention, scene: Optional[Scene] = None) -> str:
    """A short natural-language rendering of an edit.

    Entities are named the way a person would refer to them - the door between
    two rooms, the metal shelving unit in a room - rather than by the simulator
    identifiers, which the agent has no way to resolve.
    """
    p = intervention.parameters
    name = intervention.name
    entity = _entity_phrase(scene, p)

    if name == "null":
        return "no change"
    if name == "change_power":
        return f"changing the transmit power of {entity} by {p.get('power_delta_db', 0.0):+.1f} dB"
    if name == "change_carrier_band":
        return f"switching {entity} to the {p['band']} band"
    if name == "change_path_loss":
        return f"setting the path loss exponent to {p['path_loss_exponent']:.2f}"
    if name == "change_noise_floor":
        return f"shifting the noise floor in {p['room_id']} by {p['noise_offset_db']:+.1f} dB"
    if name == "change_material":
        return f"changing {entity} to {p['material']}"
    if name in ("move_source", "move_object"):
        return f"moving {entity} to ({p['position'][0]:.1f}, {p['position'][1]:.1f}) m"
    if name == "move_barrier":
        return f"relocating {entity}"
    if name == "resize_object":
        return f"rescaling {entity} by a factor of {p['scale']:.2f}"
    if name == "add_source":
        room = scene.room_of(*p["position"]) if scene else None
        where = f" in {room}" if room else ""
        return f"adding an access point{where} at ({p['position'][0]:.1f}, {p['position'][1]:.1f}) m"
    if name == "remove_source":
        return f"removing {entity}"
    if name == "open_door":
        return f"opening {entity}"
    if name == "close_door":
        return f"closing {entity}"
    if name == "add_door":
        return f"cutting a doorway into {entity}"
    if name == "remove_door":
        return f"sealing {entity}"
    if name == "add_barrier":
        (x0, y0), _ = p["endpoints"]
        room = scene.room_of(float(x0), float(y0)) if scene else None
        return f"adding a {p.get('material', 'drywall')} partition" + (f" in {room}" if room else "")
    if name == "remove_barrier":
        return f"removing {entity}"
    if name == "add_object":
        room = scene.room_of(*p["position"]) if scene else None
        return f"adding a {p['category']}" + (f" to {room}" if room else "")
    if name == "remove_object":
        return f"removing {entity}"
    return name


def _entity_phrase(scene: Optional[Scene], params: Dict[str, Any]) -> str:
    """Name the entity an edit acts on the way a question would refer to it."""
    if scene is None:
        return next((str(params[k]) for k in
                     ("source_id", "object_id", "entity_id", "door_id", "wall_id") if k in params), "the entity")

    if "source_id" in params:
        source = scene.source_by_id(str(params["source_id"]))
        return f"the access point in {source.room}" if source and source.room else "the access point"

    for key in ("object_id", "entity_id"):
        if key in params:
            obj = scene.object_by_id(str(params[key]))
            if obj is not None:
                where = f" in {obj.room}" if obj.room else ""
                return f"the {obj.material} {obj.category}{where}"

    if "entity_id" in params:
        wall = next((w for w in scene.walls if w.wall_id == params["entity_id"]), None)
        if wall is not None:
            return _wall_phrase(wall)

    if "door_id" in params:
        door = next((d for d in scene.doors if d.door_id == params["door_id"]), None)
        if door is not None:
            a, b = door.rooms
            return f"the door between {a} and {b}" if a and b else f"the door of {a or b}"

    if "wall_id" in params:
        wall = next((w for w in scene.walls if w.wall_id == params["wall_id"]), None)
        if wall is not None:
            return _wall_phrase(wall)

    return "the entity"


def _wall_phrase(wall: Wall) -> str:
    a, b = wall.rooms
    if a and b:
        return f"the wall between {a} and {b}"
    return f"the exterior wall of {a or b}"
