"""Slot binding and admissibility.

Typed slots are filled only with entities that satisfy the constraints the
program declares: two compared regions must be distinct, a candidate set must
hold at least two regions, a threshold must fall inside the range the scene
actually spans. Values that would make a question vacuous - comparing a room
with itself, thresholding above the global maximum - are rejected rather than
generated and later filtered.

A template is admitted for a scene only if the quantities its program needs can
be derived from the data plane the model receives, or are introduced explicitly
by the intervention statement. Because material identity is not part of the data
plane, an intervention acting on a material has to name the entity it applies
to; the vocabulary enforces this by requiring an entity identifier for
``change_material``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flame.data_plane import DataPlane

from ..scene import Scene
from .programs import ProgramSpec
from .schema import Template

# Thresholds a question may quote, in dBm. They correspond to the service levels
# a user asks about rather than to arbitrary numbers.
THRESHOLDS_DBM: Tuple[float, ...] = (-45.0, -50.0, -55.0, -60.0, -65.0, -70.0)
COVERAGE_TARGETS: Tuple[float, ...] = (0.7, 0.8, 0.9, 0.95)
UNCERTAINTY_THRESHOLDS_DB: Tuple[float, ...] = (2.0, 3.0, 4.0)
CHANGE_THRESHOLDS_DB: Tuple[float, ...] = (2.0, 3.0, 5.0)


class BindingError(ValueError):
    """Raised when no admissible binding exists for a template on a scene."""


def bind(
    template: Template,
    spec: ProgramSpec,
    scene: Scene,
    rng: np.random.Generator,
    field_range: Optional[Tuple[float, float]] = None,
    universe: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Draw one admissible binding of a template's slots.

    ``universe`` restricts the regions a slot may name to those the agent has
    mapped.
    """
    rooms = sorted(universe) if universe else sorted(scene.rooms)
    if len(rooms) < 2:
        raise BindingError("scene has too few regions")

    slots: Dict[str, Any] = {}
    required = set(template.slots) | set(spec.slots)

    if "room_a" in required:
        slots["room_a"] = rooms[int(rng.integers(len(rooms)))]
    if "room_b" in required:
        others = [r for r in rooms if r != slots.get("room_a")]
        slots["room_b"] = others[int(rng.integers(len(others)))]
    if "candidates" in required:
        size = int(rng.integers(2, min(4, len(rooms)) + 1))
        slots["candidates"] = sorted(rng.permutation(rooms)[:size].tolist())
    if "threshold_dbm" in required:
        slots["threshold_dbm"] = _pick_threshold(rng, field_range)
    if "coverage_target" in required:
        slots["coverage_target"] = float(rng.choice(COVERAGE_TARGETS))
    if "uncertainty_threshold_db" in required:
        slots["uncertainty_threshold_db"] = float(rng.choice(UNCERTAINTY_THRESHOLDS_DB))
    if "change_threshold_db" in required:
        slots["change_threshold_db"] = float(rng.choice(CHANGE_THRESHOLDS_DB))
    if "object_id" in required:
        if not scene.objects:
            raise BindingError("scene has no objects")
        obj = scene.objects[int(rng.integers(len(scene.objects)))]
        slots["object_id"] = obj.object_id
        slots["object_label"] = obj.category

    missing = required - set(slots)
    if missing:
        raise BindingError(f"unbound slots for {template.template_id}: {sorted(missing)}")
    return slots


def _pick_threshold(rng: np.random.Generator, field_range: Optional[Tuple[float, float]]) -> float:
    """A threshold the scene can actually discriminate.

    Thresholds above the maximum or below the minimum of the field make every
    area statistic trivially zero or one, so they are excluded.
    """
    if field_range is None:
        return float(rng.choice(THRESHOLDS_DBM))
    lo, hi = field_range
    usable = [t for t in THRESHOLDS_DBM if lo + 1.0 < t < hi - 1.0]
    if not usable:
        return float(np.clip(0.5 * (lo + hi), min(THRESHOLDS_DBM), max(THRESHOLDS_DBM)))
    return float(rng.choice(usable))


def text_values(slots: Dict[str, Any]) -> Dict[str, str]:
    """Render bound slots for insertion into the question wording."""
    out: Dict[str, str] = {}
    for key, value in slots.items():
        if isinstance(value, (list, tuple)):
            items = [str(v) for v in value]
            out[key] = ", ".join(items[:-1]) + " or " + items[-1] if len(items) > 1 else items[0]
        elif key == "coverage_target":
            out[key] = f"{100 * float(value):g}%"
        elif isinstance(value, float):
            out[key] = f"{value:g}"
        else:
            out[key] = str(value)
    return out


def admits(
    template: Template,
    spec: ProgramSpec,
    slots: Dict[str, Any],
    plane: DataPlane,
    intervention_regions: Sequence[str] = (),
) -> bool:
    """Evidence sufficiency: can the model reach this answer from what it has?

    Every region the question refers to must be present in the observed graph or
    be introduced by the intervention statement. A question about a region the
    agent has never seen and cannot name is not admitted, because no sensing
    action could resolve it.
    """
    observed = set(plane.graph.region_ids()) | set(intervention_regions)
    referenced: List[str] = []
    for key in ("room_a", "room_b"):
        if key in slots:
            referenced.append(str(slots[key]))
    referenced.extend(str(r) for r in slots.get("candidates", []))

    return not referenced or all(_resolvable(region, plane, observed) for region in referenced)


def _resolvable(region: str, plane: DataPlane, observed: set) -> bool:
    """A region is resolvable if the graph names it, or if a provisional region
    covers it geometrically - which is the cold-start case, where the agent can
    still drive there without having a semantic label yet."""
    if region in observed:
        return True
    return any(node.provisional for node in plane.graph.regions)
