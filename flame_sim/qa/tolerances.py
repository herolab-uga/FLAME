"""Deterministic grading tolerances.

Every response is scored against these rules before any language evaluation
takes place. The result is stored with the episode and is what caps the judge:
a numerical answer that violates its tolerance cannot score above 6, a
recommendation outside the candidate set cannot score above 4, and a
counterfactual answer with the wrong direction of change cannot score above 4.

The rules require no judgement, which is what makes them usable as an
independent check on the language-model judge rather than as a second opinion
drawn from the same source.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

COORDINATE_TOLERANCE_M = 0.75
RSSI_TOLERANCE_DB = 3.0
AREA_FRACTION_TOLERANCE_PP = 5.0
RELATIVE_CHANGE_TOLERANCE = 0.10
AFFECTED_REGION_IOU = 0.7

SCORE_CAP_NUMERICAL = 6
SCORE_CAP_CANDIDATE_SET = 4
SCORE_CAP_COUNTERFACTUAL_DIRECTION = 4

_NUMBER = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


@dataclass
class DeterministicResult:
    passed: bool
    rule: str
    detail: str = ""
    score_cap: Optional[int] = None


def parse_numbers(text: str) -> List[float]:
    return [float(m) for m in _NUMBER.findall(text or "")]


def normalise_entity(text: str) -> str:
    """Canonical form of a room or entity mention.

    Handles the aliases that appear in free-form answers (``Room 3``,
    ``room_3``, ``the third room``) without accepting a different entity.
    """
    lowered = (text or "").strip().lower().replace("-", " ")
    lowered = re.sub(r"[^a-z0-9_ ]", "", lowered)
    lowered = re.sub(r"\s+", "_", lowered.strip())
    lowered = re.sub(r"^the_", "", lowered)
    return lowered


def mentions_entity(answer: str, entity: str) -> bool:
    """Whether an answer names a specific entity.

    Matching is on the identifier and its spaced form, and requires a word
    boundary so that ``Room_1`` does not match ``Room_10``.
    """
    target = normalise_entity(entity)
    haystack = normalise_entity(answer)
    if not target:
        return False
    spaced = target.replace("_", "[ _]?")
    return re.search(rf"(?<![a-z0-9]){spaced}(?![a-z0-9])", haystack) is not None


def check(target_type: str, target: Any, answer: str, fields: Optional[Dict[str, Any]] = None
          ) -> DeterministicResult:
    """Apply the rule for a target type to a free-form answer."""
    fields = fields or {}
    handler = _RULES.get(target_type)
    if handler is None:
        return DeterministicResult(True, target_type, "no deterministic rule for this target type")
    return handler(target, answer, fields)


def _room_or_entity(target: Any, answer: str, fields: Dict[str, Any]) -> DeterministicResult:
    ok = mentions_entity(answer, str(target))
    candidates = fields.get("candidate_set") or []
    cap = None
    if candidates and not any(mentions_entity(answer, c) for c in candidates):
        cap = SCORE_CAP_CANDIDATE_SET
    elif candidates:
        # Recommending an entity outside the candidate set is capped even when
        # the named entity happens to be correct elsewhere in the answer.
        named = [c for c in candidates if mentions_entity(answer, c)]
        outside = [
            e for e in fields.get("all_entities", [])
            if e not in candidates and mentions_entity(answer, e)
        ]
        if outside and not named:
            cap = SCORE_CAP_CANDIDATE_SET
    return DeterministicResult(ok, "room_or_entity", f"expected {target}", cap)


def _coordinate(target: Any, answer: str, fields: Dict[str, Any]) -> DeterministicResult:
    numbers = parse_numbers(answer)
    if len(numbers) < 2:
        return DeterministicResult(False, "coordinate", "no coordinate pair in the answer",
                                   SCORE_CAP_NUMERICAL)
    tx, ty = float(target[0]), float(target[1])
    best = min(
        ((numbers[i] - tx) ** 2 + (numbers[i + 1] - ty) ** 2) ** 0.5
        for i in range(len(numbers) - 1)
    )
    ok = best <= COORDINATE_TOLERANCE_M
    return DeterministicResult(ok, "coordinate", f"error {best:.2f} m",
                               None if ok else SCORE_CAP_NUMERICAL)


def _rssi_value(target: Any, answer: str, fields: Dict[str, Any]) -> DeterministicResult:
    numbers = parse_numbers(answer)
    if not numbers:
        return DeterministicResult(False, "rssi_value", "no value in the answer", SCORE_CAP_NUMERICAL)
    error = min(abs(n - float(target)) for n in numbers)
    ok = error <= RSSI_TOLERANCE_DB
    return DeterministicResult(ok, "rssi_value", f"error {error:.2f} dB",
                               None if ok else SCORE_CAP_NUMERICAL)


def _area_fraction(target: Any, answer: str, fields: Dict[str, Any]) -> DeterministicResult:
    numbers = parse_numbers(answer)
    if not numbers:
        return DeterministicResult(False, "area_fraction", "no fraction in the answer",
                                   SCORE_CAP_NUMERICAL)
    target_pp = 100.0 * float(target)
    # Accept the value stated either as a percentage or as a fraction.
    error = min(min(abs(n - target_pp), abs(100.0 * n - target_pp)) for n in numbers)
    ok = error <= AREA_FRACTION_TOLERANCE_PP
    return DeterministicResult(ok, "area_fraction", f"error {error:.1f} pp",
                               None if ok else SCORE_CAP_NUMERICAL)


def _relative_change(target: Any, answer: str, fields: Dict[str, Any]) -> DeterministicResult:
    value = float(target)
    numbers = parse_numbers(answer)
    stated_direction = _direction_of(answer)
    true_direction = 0 if abs(value) < 1e-9 else (1 if value > 0 else -1)
    if stated_direction != 0 and true_direction != 0 and stated_direction != true_direction:
        return DeterministicResult(False, "relative_change", "direction of change is wrong",
                                   SCORE_CAP_COUNTERFACTUAL_DIRECTION)
    if not numbers:
        return DeterministicResult(False, "relative_change", "no magnitude in the answer",
                                   SCORE_CAP_NUMERICAL)
    error = min(abs(abs(n) - abs(value)) for n in numbers)
    relative = error / max(abs(value), 1e-6)
    ok = relative <= RELATIVE_CHANGE_TOLERANCE
    return DeterministicResult(ok, "relative_change", f"relative error {relative:.2f}",
                               None if ok else SCORE_CAP_NUMERICAL)


def _direction_of(answer: str) -> int:
    lowered = (answer or "").lower()
    up = any(w in lowered for w in ("increase", "improv", "stronger", "rises", "gain", "better", "higher"))
    down = any(w in lowered for w in ("decrease", "drop", "weaker", "falls", "loss", "worse", "lower"))
    if up and not down:
        return 1
    if down and not up:
        return -1
    return 0


def _ranked_rooms(target: Any, answer: str, fields: Dict[str, Any]) -> DeterministicResult:
    ranking = [str(r) for r in target]
    if not ranking:
        return DeterministicResult(True, "ranked_rooms", "empty ranking")
    if not mentions_entity(answer, ranking[0]):
        return DeterministicResult(False, "ranked_rooms", f"top choice should be {ranking[0]}")
    positions = {}
    haystack = normalise_entity(answer)
    for room in ranking:
        match = re.search(normalise_entity(room).replace("_", "[ _]?"), haystack)
        if match:
            positions[room] = match.start()
    ordered = [r for r in ranking if r in positions]
    pairwise_ok = all(
        positions[ordered[i]] <= positions[ordered[i + 1]] for i in range(len(ordered) - 1)
    )
    return DeterministicResult(pairwise_ok, "ranked_rooms",
                               "pairwise order" if pairwise_ok else "pairwise order violated")


def _affected_regions(target: Any, answer: str, fields: Dict[str, Any]) -> DeterministicResult:
    truth = {normalise_entity(r) for r in target}
    universe = fields.get("all_regions") or list(target)
    stated = {normalise_entity(r) for r in universe if mentions_entity(answer, r)}
    if not truth and not stated:
        return DeterministicResult(True, "affected_regions", "both empty")
    union = truth | stated
    iou = len(truth & stated) / len(union) if union else 0.0
    ok = iou >= AFFECTED_REGION_IOU
    return DeterministicResult(ok, "affected_regions", f"IoU {iou:.2f}")


def _feasibility(target: Any, answer: str, fields: Dict[str, Any]) -> DeterministicResult:
    feasible = bool(target if not isinstance(target, dict) else target.get("feasible"))
    lowered = (answer or "").lower()
    says_infeasible = any(
        w in lowered for w in ("not possible", "infeasible", "cannot", "can not", "impossible", "no value",
                               # the wording of the reference answers when the target is not met
                               # (evidence_sufficient, required_path_loss_exponent,
                               # required_source_count); without these the reference answer itself
                               # fails, and so does every correct answer worded like it
                               "insufficient", "not sufficient", "not enough", "unreachable",
                               "not reachable", "short of", "reach only", "reaches only",
                               "no path loss exponent")
    )
    ok = feasible != says_infeasible
    return DeterministicResult(ok, "feasibility",
                               f"expected {'feasible' if feasible else 'infeasible'}")


_RULES = {
    "room_or_entity": _room_or_entity,
    "coordinate": _coordinate,
    "rssi_value": _rssi_value,
    "area_fraction": _area_fraction,
    "relative_change": _relative_change,
    "ranked_rooms": _ranked_rooms,
    "affected_regions": _affected_regions,
    "feasibility": _feasibility,
}
