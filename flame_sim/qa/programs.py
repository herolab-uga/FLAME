"""Deterministic answer programs.

Each program reads the privileged scene and the dense ground-truth field and
returns a typed target: the exact value the answer has to carry. Programs are
the only place where a ground-truth quantity is computed, and their output is
what both the answer text and the evaluation reference are built from.

A program also declares the set of regions whose evidence can affect its answer.
That set is the relevance set used to construct the sensing targets during
training. It states where evidence lives, not what the answer is, and it is not
available to the policy at evaluation time.

Programs run on the unclipped field so that a comparison near the clipping
bounds stays exact; only the model input is clipped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flame.data_plane import FieldBelief

from ..interventions import Intervention, apply_all
from ..propagation import RadioField, room_masks, valid_mask
from ..scene import Scene
from .schema import Target

Program = Callable[["ProgramContext"], Target]
_REGISTRY: Dict[str, "ProgramSpec"] = {}


@dataclass
class ProgramSpec:
    name: str
    category: str
    fn: Program
    slots: Tuple[str, ...] = ()
    needs_intervention: bool = False
    deterministic: bool = True
    description: str = ""


def program(name: str, category: str, slots: Tuple[str, ...] = (),
            needs_intervention: bool = False, deterministic: bool = True,
            description: str = "") -> Callable[[Program], Program]:
    def decorate(fn: Program) -> Program:
        _REGISTRY[name] = ProgramSpec(name, category, fn, slots, needs_intervention,
                                      deterministic, description or (fn.__doc__ or "").strip())
        return fn
    return decorate


def get(name: str) -> ProgramSpec:
    if name not in _REGISTRY:
        raise KeyError(f"unknown program {name!r}")
    return _REGISTRY[name]


def registry() -> Dict[str, ProgramSpec]:
    return dict(_REGISTRY)


class ProgramContext:
    """Everything a program may read.

    The ground-truth field, the room masks and the edited field of a
    counterfactual are computed once per scene and shared across the questions
    of that scene.
    """

    def __init__(
        self,
        scene: Scene,
        field: RadioField,
        belief: Optional[FieldBelief] = None,
        slots: Optional[Dict[str, Any]] = None,
        interventions: Sequence[Intervention] = (),
        resolution: int = 256,
        universe: Optional[Sequence[str]] = None,
    ):
        self.scene = scene
        self.field = field
        self.slots = dict(slots or {})
        self.interventions = list(interventions)
        self.resolution = resolution

        self.xs, self.ys, self.truth = field.raster(resolution)
        self.valid = valid_mask(scene, self.xs, self.ys)
        self.rooms = room_masks(scene, self.xs, self.ys)
        self.belief = belief

        self._edited_scene: Optional[Scene] = None
        self._edited_truth: Optional[np.ndarray] = None

        # Programs range over the regions the agent has actually mapped. A
        # question about a region absent from the data plane could not be
        # resolved by any sensing action, so it is never constructed.
        self._universe = sorted(universe) if universe else sorted(self.scene.rooms)

    # ----------------------------------------------------------- accessors --
    @property
    def room_names(self) -> List[str]:
        return list(self._universe)

    def room_mean(self, room: str, values: Optional[np.ndarray] = None) -> float:
        values = self.truth if values is None else values
        mask = self.rooms[room] & self.valid
        return float(values[mask].mean()) if mask.any() else float("nan")

    def room_means(self, values: Optional[np.ndarray] = None) -> Dict[str, float]:
        return {name: self.room_mean(name, values) for name in self.room_names}

    def coverage(self, threshold_dbm: float, values: Optional[np.ndarray] = None,
                 mask: Optional[np.ndarray] = None) -> float:
        values = self.truth if values is None else values
        mask = self.observed_mask() if mask is None else (mask & self.valid)
        if not mask.any():
            return float("nan")
        return float((values[mask] >= threshold_dbm).mean())

    @property
    def edited(self) -> Tuple[Scene, np.ndarray]:
        """The scene and field after the intervention, rendered once."""
        if self._edited_truth is None:
            scene = apply_all(self.scene, self.interventions)
            _, _, truth = RadioField(scene, self.field.config).raster(self.resolution)
            self._edited_scene, self._edited_truth = scene, truth
        return self._edited_scene, self._edited_truth

    def observed_mask(self) -> np.ndarray:
        """Valid cells inside the regions the agent has mapped."""
        mask = np.zeros_like(self.valid)
        for name in self._universe:
            mask |= self.rooms[name]
        return mask & self.valid

    def cell_area(self) -> float:
        dx = float(self.xs[1] - self.xs[0])
        dy = float(self.ys[1] - self.ys[0])
        return dx * dy


# --------------------------------------------------------------------------- #
# Descriptive
# --------------------------------------------------------------------------- #


@program("source_room", "descriptive",
         description="the region containing the strongest source")
def _source_room(ctx: ProgramContext) -> Target:
    source = max(ctx.scene.sources, key=lambda s: s.power_dbm)
    room = source.room or ctx.scene.room_of(*source.position)
    return Target(
        target_type="room_or_entity",
        value=room,
        fields={"position": [round(source.position[0], 2), round(source.position[1], 2)],
                "source_id": source.source_id},
        regions_required=[room] if room else ctx.room_names,
    )


@program("source_location", "descriptive",
         description="the position of the strongest source")
def _source_location(ctx: ProgramContext) -> Target:
    source = max(ctx.scene.sources, key=lambda s: s.power_dbm)
    room = source.room or ctx.scene.room_of(*source.position)
    return Target(
        target_type="coordinate",
        value=[round(source.position[0], 2), round(source.position[1], 2)],
        fields={"room": room, "source_id": source.source_id},
        regions_required=[room] if room else ctx.room_names,
    )


@program("strongest_room", "descriptive",
         description="the region with the highest mean field value")
def _strongest_room(ctx: ProgramContext) -> Target:
    means = ctx.room_means()
    room = max(means, key=lambda r: means[r])
    return Target("room_or_entity", room,
                  fields={"mean_dbm": round(means[room], 2)},
                  regions_required=ctx.room_names)


@program("weakest_room", "descriptive",
         description="the region with the lowest mean field value")
def _weakest_room(ctx: ProgramContext) -> Target:
    means = ctx.room_means()
    room = min(means, key=lambda r: means[r])
    return Target("room_or_entity", room,
                  fields={"mean_dbm": round(means[room], 2)},
                  regions_required=ctx.room_names)


@program("source_count", "descriptive",
         description="the number of distinct sources present")
def _source_count(ctx: ProgramContext) -> Target:
    return Target("rssi_value", float(len(ctx.scene.sources)),
                  fields={"unit": "sources"},
                  regions_required=ctx.room_names)


# --------------------------------------------------------------------------- #
# Spatial
# --------------------------------------------------------------------------- #


@program("compare_two_rooms", "spatial", slots=("room_a", "room_b"),
         description="which of two named regions carries the stronger field")
def _compare_two_rooms(ctx: ProgramContext) -> Target:
    a, b = ctx.slots["room_a"], ctx.slots["room_b"]
    mean_a, mean_b = ctx.room_mean(a), ctx.room_mean(b)
    winner = a if mean_a >= mean_b else b
    return Target(
        "room_or_entity", winner,
        fields={"mean_a": round(mean_a, 2), "mean_b": round(mean_b, 2),
                "difference_db": round(abs(mean_a - mean_b), 2),
                "candidate_set": [a, b], "all_entities": ctx.room_names},
        regions_required=[a, b],
    )


@program("rank_rooms", "spatial", slots=("candidates",),
         description="the candidate regions ordered from strongest to weakest")
def _rank_rooms(ctx: ProgramContext) -> Target:
    candidates = list(ctx.slots.get("candidates") or ctx.room_names)
    means = {room: ctx.room_mean(room) for room in candidates}
    ordering = sorted(candidates, key=lambda r: -means[r])
    return Target("ranked_rooms", ordering,
                  fields={"means_dbm": {r: round(means[r], 2) for r in ordering},
                          "candidate_set": candidates},
                  regions_required=candidates)


@program("sharpest_gradient", "spatial",
         description="the boundary across which the field changes most sharply")
def _sharpest_gradient(ctx: ProgramContext) -> Target:
    gy, gx = np.gradient(ctx.truth)
    magnitude = np.hypot(gx, gy)
    observed = np.zeros_like(ctx.valid)
    for name in ctx.room_names:
        observed |= ctx.rooms[name]
    magnitude[~(ctx.valid & observed)] = -np.inf
    i, j = np.unravel_index(int(np.argmax(magnitude)), magnitude.shape)
    x, y = float(ctx.xs[j]), float(ctx.ys[i])
    room = ctx.scene.room_of(x, y)
    neighbour = _nearest_other_room(ctx, x, y, room)
    return Target(
        "room_or_entity", room,
        fields={"position": [round(x, 2), round(y, 2)], "neighbour": neighbour,
                "all_entities": ctx.room_names},
        regions_required=[r for r in (room, neighbour) if r],
    )


def _nearest_other_room(ctx: ProgramContext, x: float, y: float, room: Optional[str]) -> Optional[str]:
    best, best_distance = None, math.inf
    for name in ctx.room_names:
        if name == room:
            continue
        cx, cy = ctx.scene.rooms[name].centroid
        distance = math.hypot(cx - x, cy - y)
        if distance < best_distance:
            best, best_distance = name, distance
    return best


@program("direction_to_source", "spatial", slots=("room_a",),
         description="the compass direction from a region to the strongest source")
def _direction_to_source(ctx: ProgramContext) -> Target:
    room = ctx.slots["room_a"]
    source = max(ctx.scene.sources, key=lambda s: s.power_dbm)
    cx, cy = ctx.scene.rooms[room].centroid
    dx, dy = source.position[0] - cx, source.position[1] - cy
    return Target(
        "room_or_entity", _compass(dx, dy),
        fields={"distance_m": round(math.hypot(dx, dy), 2), "source_room": source.room},
        regions_required=[room] + ([source.room] if source.room else []),
    )


def _compass(dx: float, dy: float) -> str:
    angle = math.degrees(math.atan2(dy, dx)) % 360.0
    sectors = ["east", "northeast", "north", "northwest", "west", "southwest", "south", "southeast"]
    return sectors[int(((angle + 22.5) % 360.0) // 45.0)]


@program("nearest_room_to_source", "spatial",
         description="the region whose centroid is closest to the strongest source")
def _nearest_room_to_source(ctx: ProgramContext) -> Target:
    source = max(ctx.scene.sources, key=lambda s: s.power_dbm)
    room = min(
        ctx.room_names,
        key=lambda r: math.dist(ctx.scene.rooms[r].centroid, source.position),
    )
    return Target("room_or_entity", room,
                  fields={"all_entities": ctx.room_names},
                  regions_required=[room])


# --------------------------------------------------------------------------- #
# Quantitative
# --------------------------------------------------------------------------- #


@program("room_mean_rssi", "quantitative", slots=("room_a",),
         description="the mean field value inside a region")
def _room_mean_rssi(ctx: ProgramContext) -> Target:
    room = ctx.slots["room_a"]
    value = ctx.room_mean(room)
    return Target("rssi_value", round(value, 2), fields={"unit": "dBm", "room": room},
                  regions_required=[room])


@program("room_minimum_rssi", "quantitative", slots=("room_a",),
         description="the weakest field value inside a region")
def _room_minimum_rssi(ctx: ProgramContext) -> Target:
    room = ctx.slots["room_a"]
    mask = ctx.rooms[room] & ctx.valid
    value = float(ctx.truth[mask].min()) if mask.any() else float("nan")
    return Target("rssi_value", round(value, 2), fields={"unit": "dBm", "room": room},
                  regions_required=[room])


@program("coverage_fraction", "quantitative", slots=("threshold_dbm",),
         description="the fraction of the mapped area above a threshold")
def _coverage_fraction(ctx: ProgramContext) -> Target:
    threshold = float(ctx.slots["threshold_dbm"])
    fraction = ctx.coverage(threshold)
    return Target("area_fraction", round(fraction, 4),
                  fields={"threshold_dbm": threshold,
                          "percent": round(100.0 * fraction, 1),
                          "area_m2": round(fraction * float(ctx.observed_mask().sum()) * ctx.cell_area(), 2)},
                  regions_required=ctx.room_names)


@program("room_coverage_fraction", "quantitative", slots=("room_a", "threshold_dbm"),
         description="the fraction of one region above a threshold")
def _room_coverage_fraction(ctx: ProgramContext) -> Target:
    room, threshold = ctx.slots["room_a"], float(ctx.slots["threshold_dbm"])
    fraction = ctx.coverage(threshold, mask=ctx.rooms[room])
    return Target("area_fraction", round(fraction, 4),
                  fields={"threshold_dbm": threshold, "room": room,
                          "percent": round(100.0 * fraction, 1)},
                  regions_required=[room])


@program("room_difference", "quantitative", slots=("room_a", "room_b"),
         description="the signed difference in mean field between two regions")
def _room_difference(ctx: ProgramContext) -> Target:
    a, b = ctx.slots["room_a"], ctx.slots["room_b"]
    difference = ctx.room_mean(a) - ctx.room_mean(b)
    return Target("rssi_value", round(difference, 2),
                  fields={"unit": "dB", "room_a": a, "room_b": b,
                          "stronger": a if difference >= 0 else b},
                  regions_required=[a, b])


@program("global_minimum", "quantitative",
         description="the weakest field value anywhere in the mapped area")
def _global_minimum(ctx: ProgramContext) -> Target:
    mask = ctx.observed_mask()
    value = float(ctx.truth[mask].min())
    i, j = np.unravel_index(int(np.argmin(np.where(mask, ctx.truth, np.inf))), ctx.truth.shape)
    room = ctx.scene.room_of(float(ctx.xs[j]), float(ctx.ys[i]))
    return Target("rssi_value", round(value, 2), fields={"unit": "dBm", "room": room},
                  regions_required=ctx.room_names)


# --------------------------------------------------------------------------- #
# Uncertainty
# --------------------------------------------------------------------------- #


@program("most_uncertain_room", "uncertainty",
         description="the regions ordered by epistemic uncertainty")
def _most_uncertain_room(ctx: ProgramContext) -> Target:
    if ctx.belief is None:
        raise ValueError("uncertainty programs require the current belief")
    scores = {}
    for room in ctx.room_names:
        rect = ctx.scene.rooms[room].rect.as_tuple()
        stats = ctx.belief.region_statistics(rect)
        scores[room] = stats["uncertainty_mean"]
    ordering = sorted(ctx.room_names, key=lambda r: -scores[r])
    return Target("ranked_rooms", ordering,
                  fields={"uncertainty_db": {r: round(scores[r], 2) for r in ordering},
                          "candidate_set": ctx.room_names},
                  regions_required=ordering[:2])


@program("evidence_sufficient", "uncertainty", slots=("room_a", "uncertainty_threshold_db"),
         description="whether a region carries enough evidence to answer about it")
def _evidence_sufficient(ctx: ProgramContext) -> Target:
    if ctx.belief is None:
        raise ValueError("uncertainty programs require the current belief")
    room = ctx.slots["room_a"]
    threshold = float(ctx.slots.get("uncertainty_threshold_db", 3.0))
    stats = ctx.belief.region_statistics(ctx.scene.rooms[room].rect.as_tuple())
    sufficient = bool(stats["uncertainty_mean"] <= threshold)
    return Target("feasibility", sufficient,
                  fields={"uncertainty_db": round(stats["uncertainty_mean"], 2),
                          "threshold_db": threshold, "room": room,
                          "verdict": "sufficient" if sufficient else "insufficient"},
                  regions_required=[room])


@program("least_certain_of_candidates", "uncertainty", slots=("candidates",),
         description="which candidate region most needs a further measurement")
def _least_certain_of_candidates(ctx: ProgramContext) -> Target:
    if ctx.belief is None:
        raise ValueError("uncertainty programs require the current belief")
    candidates = list(ctx.slots.get("candidates") or ctx.room_names)
    scores = {
        room: ctx.belief.region_statistics(ctx.scene.rooms[room].rect.as_tuple())["uncertainty_mean"]
        for room in candidates
    }
    room = max(candidates, key=lambda r: scores[r])
    return Target("room_or_entity", room,
                  fields={"uncertainty_db": {r: round(scores[r], 2) for r in candidates},
                          "candidate_set": candidates, "all_entities": ctx.room_names},
                  regions_required=candidates)


# --------------------------------------------------------------------------- #
# Explanatory
# --------------------------------------------------------------------------- #


@program("loss_attribution", "explanatory", slots=("room_a",), deterministic=False,
         description="decomposition of the loss in a region into distance and structure")
def _loss_attribution(ctx: ProgramContext) -> Target:
    room = ctx.slots["room_a"]
    breakdown = ctx.field.breakdown(*ctx.scene.rooms[room].centroid)
    dominant = next(e for e in breakdown["per_source"] if e["source_id"] == breakdown["dominant_source"])
    crossed = [
        {"kind": c["kind"], "material": c["material"], "attenuation_db": c["attenuation_db"]}
        for c in dominant["crossed"]
    ]
    ranked = sorted(
        [("distance", dominant["distance_loss_db"]), ("structure", dominant["structure_loss_db"])],
        key=lambda item: -item[1],
    )
    return Target(
        "area_fraction", round(breakdown["distance_fraction"], 4),
        fields={
            "room": room,
            "distance_loss_db": round(dominant["distance_loss_db"], 2),
            "structure_loss_db": round(dominant["structure_loss_db"], 2),
            "structure_fraction": round(breakdown["structure_fraction"], 4),
            "distance_percent": round(100.0 * breakdown["distance_fraction"], 1),
            "structure_percent": round(100.0 * breakdown["structure_fraction"], 1),
            "n_crossed": len(crossed),
            "structures": [f"{c['kind']} ({c['material']})" for c in crossed] or ["none"],
            "ranked_factors": [name for name, _ in ranked],
            "deterministic": False,
        },
        regions_required=[room],
    )


@program("blocking_structures", "explanatory", slots=("room_a",), deterministic=False,
         description="the structures that attenuate the path into a region")
def _blocking_structures(ctx: ProgramContext) -> Target:
    room = ctx.slots["room_a"]
    breakdown = ctx.field.breakdown(*ctx.scene.rooms[room].centroid)
    dominant = next(e for e in breakdown["per_source"] if e["source_id"] == breakdown["dominant_source"])
    crossed = sorted(dominant["crossed"], key=lambda c: -c["attenuation_db"])
    return Target(
        "area_fraction", round(breakdown["structure_fraction"], 4),
        fields={"room": room, "n_crossed": len(crossed),
                "structures": [f"{c['kind']} ({c['material']})" for c in crossed] or ["none"],
                "structure_loss_db": round(dominant["structure_loss_db"], 2),
                "structure_percent": round(100.0 * breakdown["structure_fraction"], 1),
                "deterministic": False},
        regions_required=[room],
    )


# --------------------------------------------------------------------------- #
# Physics
# --------------------------------------------------------------------------- #


@program("required_path_loss_exponent", "physics", slots=("threshold_dbm", "coverage_target"),
         description="the path-loss exponent needed to reach a coverage target")
def _required_path_loss_exponent(ctx: ProgramContext) -> Target:
    from ..interventions import PARAMETER_RANGES

    threshold = float(ctx.slots["threshold_dbm"])
    target_coverage = float(ctx.slots["coverage_target"])
    lo, hi = PARAMETER_RANGES["path_loss_exponent"]

    def coverage_at(exponent: float) -> float:
        scene = _with_exponent(ctx.scene, exponent)
        _, _, truth = RadioField(scene, ctx.field.config).raster(ctx.resolution)
        return ctx.coverage(threshold, values=truth)

    # Coverage is monotone decreasing in the exponent, so a bisection over the
    # valid range either finds the crossing or shows the target is unreachable.
    best_coverage = coverage_at(lo)
    if best_coverage < target_coverage:
        return Target("feasibility", False,
                      fields={"reason": "unreachable within the valid exponent range",
                              "best_coverage": round(best_coverage, 4),
                              "range": [lo, hi], "threshold_dbm": threshold,
                              "coverage_target": target_coverage,
                              "statement": (
                                  f"no path loss exponent in [{lo:g}, {hi:g}] reaches "
                                  f"{100 * target_coverage:.0f}% coverage above {threshold:g} dBm; "
                                  f"the best attainable coverage is "
                                  f"{100 * best_coverage:.1f}%")},
                      regions_required=ctx.room_names)

    low, high = lo, hi
    for _ in range(12):
        mid = 0.5 * (low + high)
        if coverage_at(mid) >= target_coverage:
            low = mid
        else:
            high = mid
    return Target("feasibility", True,
                  fields={"exponent": round(low, 3), "threshold_dbm": threshold,
                          "coverage_target": target_coverage,
                          "statement": (
                              f"a path loss exponent of at most {low:.2f} reaches "
                              f"{100 * target_coverage:.0f}% coverage above {threshold:g} dBm")},
                  regions_required=ctx.room_names)


def _with_exponent(scene: Scene, exponent: float) -> Scene:
    import copy
    edited = copy.deepcopy(scene)
    for source in edited.sources:
        source.path_loss_exponent = exponent
    return edited


@program("required_source_count", "physics", slots=("threshold_dbm", "coverage_target"),
         description="how many additional sources reach a coverage target")
def _required_source_count(ctx: ProgramContext) -> Target:
    import copy

    from ..interventions import Intervention, apply

    threshold = float(ctx.slots["threshold_dbm"])
    target_coverage = float(ctx.slots["coverage_target"])
    max_additional = 4

    scene = copy.deepcopy(ctx.scene)
    coverage = ctx.coverage(threshold)
    added = 0
    while coverage < target_coverage and added < max_additional:
        # Place the next source at the centroid of the weakest region, which is
        # the greedy placement the feasibility statement refers to.
        _, _, truth = RadioField(scene, ctx.field.config).raster(ctx.resolution)
        means = {room: float(truth[ctx.rooms[room] & ctx.valid].mean()) for room in ctx.room_names}
        weakest = min(means, key=lambda r: means[r])
        power = float(np.mean([s.power_dbm for s in scene.sources]))
        scene = apply(scene, Intervention("add_source", {
            "position": ctx.scene.rooms[weakest].centroid, "power_dbm": power, "band": "2.4GHz"}))
        added += 1
        _, _, truth = RadioField(scene, ctx.field.config).raster(ctx.resolution)
        coverage = ctx.coverage(threshold, values=truth)

    feasible = coverage >= target_coverage
    statement = (
        (f"the current configuration already reaches {100 * coverage:.1f}% coverage "
         f"above {threshold:g} dBm, so no additional source is needed" if added == 0 else
         f"adding {added} more source" + ("s" if added > 1 else "") +
         f" reaches {100 * coverage:.1f}% coverage above {threshold:g} dBm")
        if feasible else
        f"even {max_additional} additional sources reach only {100 * coverage:.1f}% coverage "
        f"above {threshold:g} dBm, short of the {100 * target_coverage:.0f}% target"
    )
    return Target("feasibility", bool(feasible),
                  fields={"additional_sources": added if feasible else max_additional,
                          "achieved_coverage": round(float(coverage), 4),
                          "achieved_percent": round(100.0 * float(coverage), 1),
                          "coverage_target": target_coverage, "threshold_dbm": threshold,
                          "statement": statement},
                  regions_required=ctx.room_names)


@program("attenuation_budget", "physics", slots=("room_a",),
         description="the total structural attenuation on the path into a region")
def _attenuation_budget(ctx: ProgramContext) -> Target:
    room = ctx.slots["room_a"]
    breakdown = ctx.field.breakdown(*ctx.scene.rooms[room].centroid)
    dominant = next(e for e in breakdown["per_source"] if e["source_id"] == breakdown["dominant_source"])
    return Target("rssi_value", round(dominant["structure_loss_db"], 2),
                  fields={"unit": "dB", "room": room,
                          "n_structures": len(dominant["crossed"])},
                  regions_required=[room])


# --------------------------------------------------------------------------- #
# Counterfactual
# --------------------------------------------------------------------------- #


@program("cf_room_change", "counterfactual", slots=("room_a",), needs_intervention=True,
         description="the signed change of a region's mean field under an intervention")
def _cf_room_change(ctx: ProgramContext) -> Target:
    room = ctx.slots["room_a"]
    _, edited = ctx.edited
    before = ctx.room_mean(room)
    after = ctx.room_mean(room, edited)
    return Target("relative_change", round(after - before, 2),
                  fields={"before_dbm": round(before, 2), "after_dbm": round(after, 2),
                          "unit": "dB", "room": room},
                  regions_required=_intervention_regions(ctx) + [room])


@program("cf_affected_regions", "counterfactual", slots=("change_threshold_db",),
         needs_intervention=True,
         description="the regions whose field changes materially under an intervention")
def _cf_affected_regions(ctx: ProgramContext) -> Target:
    threshold = float(ctx.slots.get("change_threshold_db", 3.0))
    _, edited = ctx.edited
    affected, deltas = [], {}
    for room in ctx.room_names:
        delta = ctx.room_mean(room, edited) - ctx.room_mean(room)
        deltas[room] = round(delta, 2)
        if abs(delta) >= threshold:
            affected.append(room)
    return Target("affected_regions", affected,
                  fields={"changes_db": deltas, "threshold_db": threshold,
                          "n_affected": len(affected),
                          "all_regions": ctx.room_names},
                  regions_required=_intervention_regions(ctx) or ctx.room_names)


@program("cf_global_extremum", "counterfactual", needs_intervention=True,
         description="the change of the global coverage minimum under an intervention")
def _cf_global_extremum(ctx: ProgramContext) -> Target:
    _, edited = ctx.edited
    before = float(ctx.truth[ctx.valid].min())
    after = float(edited[ctx.valid].min())
    return Target("relative_change", round(after - before, 2),
                  fields={"before_dbm": round(before, 2), "after_dbm": round(after, 2),
                          "unit": "dB"},
                  regions_required=_intervention_regions(ctx) or ctx.room_names)


@program("cf_best_room", "counterfactual", slots=("candidates",), needs_intervention=True,
         description="which candidate region gains most from an intervention")
def _cf_best_room(ctx: ProgramContext) -> Target:
    candidates = list(ctx.slots.get("candidates") or ctx.room_names)
    _, edited = ctx.edited
    gains = {room: ctx.room_mean(room, edited) - ctx.room_mean(room) for room in candidates}
    winner = max(candidates, key=lambda r: gains[r])
    return Target("room_or_entity", winner,
                  fields={"gains_db": {r: round(gains[r], 2) for r in candidates},
                          "candidate_set": candidates, "all_entities": ctx.room_names},
                  regions_required=_intervention_regions(ctx) + candidates)


@program("cf_coverage_change", "counterfactual", slots=("threshold_dbm",), needs_intervention=True,
         description="the change of coverage above a threshold under an intervention")
def _cf_coverage_change(ctx: ProgramContext) -> Target:
    threshold = float(ctx.slots["threshold_dbm"])
    _, edited = ctx.edited
    before = ctx.coverage(threshold)
    after = ctx.coverage(threshold, values=edited)
    return Target("relative_change", round(100.0 * (after - before), 2),
                  fields={"before_fraction": round(before, 4), "after_fraction": round(after, 4),
                          "before_percent": round(100.0 * before, 1),
                          "after_percent": round(100.0 * after, 1),
                          "unit": "percentage points", "threshold_dbm": threshold},
                  regions_required=_intervention_regions(ctx) or ctx.room_names)


def _intervention_regions(ctx: ProgramContext) -> List[str]:
    """Regions named by the intervention itself: where the edit is applied."""
    regions: List[str] = []
    for intervention in ctx.interventions:
        params = intervention.parameters
        if "room_id" in params:
            regions.append(str(params["room_id"]))
        if "position" in params and isinstance(params["position"], (list, tuple)) and len(params["position"]) == 2:
            room = ctx.scene.room_of(float(params["position"][0]), float(params["position"][1]))
            if room:
                regions.append(room)
        for key, lookup in (("source_id", ctx.scene.source_by_id), ("object_id", ctx.scene.object_by_id)):
            if key in params:
                entity = lookup(str(params[key]))
                if entity is not None and getattr(entity, "room", None):
                    regions.append(entity.room)
        if "door_id" in params:
            door = next((d for d in ctx.scene.doors if d.door_id == params["door_id"]), None)
            if door:
                regions.extend([r for r in door.rooms if r])
    return sorted(set(regions))
