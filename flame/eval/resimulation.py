"""Analytic re-simulation of an intervention.

Because the framework contains a physics-based renderer, the rigorous baseline
for a learned transition is not another language model but explicit
re-simulation: parse the intervention, apply it to the scene the agent has
estimated, and re-render the field. This module implements that control at the
three levels of privilege the comparison needs.

    oracle              exact geometry and material labels; an upper bound an
                        embodied agent has no way to reach
    estimated_materials the estimated graph with oracle material labels
    estimated           the estimated graph with a default material prior, which
                        is the information actually available

The gap between the last two isolates how much of the deficit comes from not
knowing materials, and the gap to the oracle how much comes from the geometry
the agent estimated. Re-simulation propagates every scene-graph error straight
into the predicted field, which is the property the learned transition is
compared against.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from flame_sim import materials as mat
from flame_sim.interventions import Intervention, apply_all
from flame_sim.propagation import RadioField, valid_mask
from flame_sim.scene import Object, Room, Scene, Source, Wall

from ..data_plane import DataPlane
from ..scene_graph import SceneGraph

LEVELS = ("oracle", "estimated_materials", "estimated")

# The class assigned to a structure whose material was never observed.
INFERRED_MATERIAL = mat.DEFAULT_MATERIAL


@dataclass
class ResimulationResult:
    field: np.ndarray
    scene: Scene
    level: str


def scene_from_graph(plane: DataPlane, reference: Scene, level: str = "estimated") -> Scene:
    """Build a renderable scene from what the agent has mapped.

    Rooms come from the observed region supports, partitions from the boundaries
    between adjacent regions, objects from the persistent object nodes, and
    sources from the hypotheses read off the posterior. Propagation parameters
    are defaults and are never fitted to the measurements being predicted.
    """
    if level not in LEVELS:
        raise ValueError(f"unknown re-simulation level {level!r}")
    if level == "oracle":
        return reference

    graph: SceneGraph = plane.graph
    rooms: Dict[str, Room] = {}
    for node in graph.regions:
        x0, y0, x1, y1 = node.support
        if x1 - x0 < 0.5 or y1 - y0 < 0.5:
            continue
        rooms[node.node_id] = Room(name=node.node_id, rect=_rect(node.support),
                                   room_type=node.label)
    if not rooms:
        # Falling back to the reference scene here would quietly turn an
        # estimated-level result into an oracle one, which is the comparison
        # this control exists to keep honest.
        raise ValueError("the observed graph carries no region large enough to render")

    with_materials = reference if level == "estimated_materials" else None
    return Scene(
        scene_id=f"{reference.scene_id}:resimulated:{level}",
        complexity=reference.complexity,
        rooms=rooms,
        walls=_walls_between(rooms, with_materials),
        doors=[],                       # openings are not observable as such
        objects=_objects_from_graph(graph, rooms, with_materials),
        sources=_sources_from_hypotheses(plane, reference, rooms),
        robot_start=plane.robot.position,
        noise_std_db=0.0,               # a prediction carries no measurement noise
        seed=reference.seed,
        split=reference.split,
    )


def _rect(support: Tuple[float, float, float, float]):
    from flame_sim.geometry import Rect
    return Rect(*support)


def _walls_between(rooms: Dict[str, Room], reference: Optional[Scene]) -> List[Wall]:
    """Partitions along the shared boundaries of the mapped regions.

    An estimated graph carries no wall entities, so the structure between two
    adjacent regions is inferred from their common edge.
    """
    from flame_sim.geometry import shared_edge

    walls: List[Wall] = []
    names = sorted(rooms)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            segment = shared_edge(rooms[a].rect, rooms[b].rect, min_length=0.4)
            if segment is None:
                continue
            material = INFERRED_MATERIAL if reference is None \
                else _nearest_wall_material(reference, segment)
            walls.append(Wall(wall_id=f"inferred_{len(walls) + 1:03d}", segment=segment,
                              material=material, rooms=(a, b)))
    return walls


def _nearest_wall_material(reference: Scene, segment) -> str:
    from flame_sim.geometry import point_segment_distance, segment_midpoint

    midpoint = segment_midpoint(segment)
    best, best_distance = INFERRED_MATERIAL, float("inf")
    for wall in reference.walls:
        distance = point_segment_distance(midpoint, wall.segment)
        if distance < best_distance:
            best, best_distance = wall.material, distance
    return best


def _objects_from_graph(graph: SceneGraph, rooms: Dict[str, Room],
                        reference: Optional[Scene]) -> List[Object]:
    objects: List[Object] = []
    for node in graph.of_kind("object"):
        material = INFERRED_MATERIAL if reference is None \
            else _nearest_object_material(reference, node.centroid)
        objects.append(
            Object(object_id=node.node_id, category=node.label, position=node.centroid,
                   size=node.extent, material=material,
                   room=graph.containing_room(node.node_id))
        )
    return objects


def _nearest_object_material(reference: Scene, position) -> str:
    best, best_distance = INFERRED_MATERIAL, float("inf")
    for obj in reference.objects:
        distance = float(np.hypot(obj.position[0] - position[0], obj.position[1] - position[1]))
        if distance < best_distance:
            best, best_distance = obj.material, distance
    return best


def _sources_from_hypotheses(plane: DataPlane, reference: Scene,
                             rooms: Dict[str, Room]) -> List[Source]:
    """Sources at the hypothesised positions, with default propagation.

    The reference power is taken from the strength of the peak, so the estimated
    scene reproduces the observed level at the hypothesis rather than assuming
    the simulator's transmit power.
    """
    exponent = float(np.mean([s.path_loss_exponent for s in reference.sources])) \
        if reference.sources else 3.0
    sources: List[Source] = []
    for index, hypothesis in enumerate(plane.sources):
        sources.append(
            Source(source_id=f"hypothesis_{index + 1}", position=hypothesis.position,
                   power_dbm=float(hypothesis.strength_dbm), path_loss_exponent=exponent,
                   band="2.4GHz",
                   room=next((name for name, room in rooms.items()
                              if room.rect.contains(*hypothesis.position)), None))
        )
    if not sources:
        # No hypothesis means nothing to re-simulate from; borrowing the true
        # source would leak the answer the control is meant to predict.
        raise ValueError("no source hypothesis to re-simulate from")
    return sources


def rebind(intervention: Intervention, reference: Scene, estimated: Scene) -> Optional[Intervention]:
    """Restate an intervention in terms of the entities of the estimated scene.

    An edit names entities of the true scene, which an agent cannot address. The
    identity is resolved to the nearest estimated entity of the same kind, which
    is what an embodied system would do with "the access point in the hall".
    Where the estimated scene has no counterpart at all - door edits, once
    openings are no longer represented - the edit cannot be re-simulated and the
    prediction falls back to the unedited field. That failure belongs to the
    baseline and is not hidden.
    """
    parameters = dict(intervention.parameters)

    if "source_id" in parameters:
        original = reference.source_by_id(str(parameters["source_id"]))
        target = _nearest(estimated.sources, original.position if original else None,
                          key=lambda s: s.position)
        if target is None:
            return None
        parameters["source_id"] = target.source_id

    for key in ("object_id", "entity_id"):
        if key in parameters:
            original = reference.object_by_id(str(parameters[key]))
            target = _nearest(estimated.objects, original.position if original else None,
                              key=lambda o: o.position)
            if target is None:
                return None
            parameters[key] = target.object_id

    if "room_id" in parameters:
        room = reference.rooms.get(str(parameters["room_id"]))
        target = _nearest(list(estimated.rooms.values()), room.centroid if room else None,
                          key=lambda r: r.centroid)
        if target is None:
            return None
        parameters["room_id"] = target.name

    if "wall_id" in parameters:
        wall = next((w for w in reference.walls if w.wall_id == parameters["wall_id"]), None)
        if wall is None or not estimated.walls:
            return None
        from flame_sim.geometry import point_segment_distance, segment_midpoint
        midpoint = segment_midpoint(wall.segment)
        parameters["wall_id"] = min(
            estimated.walls, key=lambda w: point_segment_distance(midpoint, w.segment)
        ).wall_id

    if "door_id" in parameters and not estimated.doors:
        return None

    return Intervention(intervention.name, parameters)


def _nearest(candidates, position, key):
    if not candidates:
        return None
    if position is None:
        return candidates[0]
    return min(candidates,
               key=lambda c: (key(c)[0] - position[0]) ** 2 + (key(c)[1] - position[1]) ** 2)


def resimulate(plane: DataPlane, reference: Scene, interventions: Sequence[Intervention],
               level: str = "estimated", resolution: int = 128) -> ResimulationResult:
    """Apply an intervention to the estimated scene and re-render the field."""
    scene = scene_from_graph(plane, reference, level)
    if level == "oracle":
        rebound = list(interventions)
    else:
        rebound = [r for r in (rebind(i, reference, scene) for i in interventions)
                   if r is not None]
    edited = apply_all(scene, rebound)
    _, _, field = RadioField(edited).raster(resolution)
    return ResimulationResult(field=field, scene=edited, level=level)


def field_rmse(prediction: np.ndarray, target: np.ndarray,
               mask: Optional[np.ndarray] = None) -> float:
    if mask is None:
        mask = np.ones_like(target, dtype=bool)
    error = (prediction - target)[mask]
    return float(np.sqrt(np.mean(error ** 2))) if error.size else float("nan")


def compare_levels(plane: DataPlane, reference: Scene, interventions: Sequence[Intervention],
                   target_field: np.ndarray, resolution: int = 128) -> Dict[str, float]:
    """Field error of each re-simulation level against a rendered or measured
    counterfactual target."""
    xs, ys, _ = RadioField(reference).raster(resolution)
    mask = valid_mask(reference, xs, ys)
    out: Dict[str, float] = {}
    for level in LEVELS:
        try:
            result = resimulate(plane, reference, interventions, level, resolution)
        except (ValueError, KeyError):
            # A level that cannot be built on this scene is reported as missing
            # rather than scored against a different scene.
            out[level] = float("nan")
            continue
        out[level] = field_rmse(result.field, target_field, mask)
    return out
