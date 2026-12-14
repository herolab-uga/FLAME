"""Question and answer generation.

For each scene the generator instantiates templates, binds their typed slots to
entities that satisfy the program constraints, runs the deterministic program on
the privileged state, and inserts the computed values into the verified answer
form. Counterfactual templates additionally sample an intervention, apply it to
a copy of the scene, re-render the field, and compare the two states at full
precision; rounding happens only in the final natural-language answer.

Regions are referred to by the identifier the agent's own map assigns, not by
the simulator's internal room key. The mapping between the two is computed by
spatial overlap and kept on the simulator side: it is used to evaluate the
program and to grade the answer, and is never part of the question.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flame.data_plane import DataPlane

from ..interventions import (FIELD_CLASS_NAMES, Intervention, describe, sample,
                             sample_composition)
from ..propagation import RadioField
from ..scene import Scene
from . import binding, programs
from .schema import QuestionRecord, Target, Template

MAX_ATTEMPTS_PER_TEMPLATE = 6


def region_alias(scene: Scene, observed: Dict[str, Tuple[float, float, float, float]]
                 ) -> Dict[str, str]:
    """Map each simulator room to the observed region that covers it best."""
    alias: Dict[str, str] = {}
    for name, room in scene.rooms.items():
        rect = room.rect
        best, best_overlap = None, 0.0
        for observed_id, support in observed.items():
            x0 = max(rect.x0, support[0])
            y0 = max(rect.y0, support[1])
            x1 = min(rect.x1, support[2])
            y1 = min(rect.y1, support[3])
            if x1 <= x0 or y1 <= y0:
                continue
            overlap = ((x1 - x0) * (y1 - y0)) / max(rect.area, 1e-9)
            if overlap > best_overlap:
                best, best_overlap = observed_id, overlap
        if best is not None and best_overlap > 0.25:
            alias[name] = best
    return alias


def translate_text(text: str, alias: Dict[str, str]) -> str:
    """Rewrite region names inside free text into the observed namespace.

    Substitution is simultaneous: the two namespaces use the same identifier
    format, so replacing one name at a time could rename a region twice.
    """
    if not alias:
        return text
    pattern = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(alias, key=len, reverse=True)) + r")\b")
    return pattern.sub(lambda m: alias[m.group(0)], text)


def _translate(value: Any, alias: Dict[str, str]) -> Any:
    if isinstance(value, str):
        return alias.get(value, value)
    if isinstance(value, list):
        return [_translate(v, alias) for v in value]
    if isinstance(value, tuple):
        return tuple(_translate(v, alias) for v in value)
    if isinstance(value, dict):
        return {alias.get(k, k): _translate(v, alias) for k, v in value.items()}
    return value


def translate_target(target: Target, alias: Dict[str, str]) -> Target:
    """Restate a target in the namespace the model answers in."""
    return Target(
        target_type=target.target_type,
        value=_translate(target.value, alias),
        fields=_translate(target.fields, alias),
        regions_required=[alias.get(r, r) for r in target.regions_required],
    )


@dataclass
class SceneQuestions:
    scene_id: str
    questions: List[QuestionRecord]
    alias: Dict[str, str]

    def to_json(self) -> Dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "region_alias": self.alias,
            "questions": [q.to_json() for q in self.questions],
        }


def generate_for_scene(
    scene: Scene,
    plane: DataPlane,
    templates: Sequence[Template],
    observed_rooms: Dict[str, Tuple[float, float, float, float]],
    rng: np.random.Generator,
    split: str = "train",
    questions_per_scene: Optional[int] = None,
    resolution: int = 256,
) -> SceneQuestions:
    """Instantiate the admissible templates on one scene."""
    field = RadioField(scene)
    alias = region_alias(scene, observed_rooms)
    xs, ys, truth = field.raster(resolution)
    field_range = (float(truth.min()), float(truth.max()))

    if len(alias) < 2:
        # Fewer than two mapped regions leaves nothing to ask a grounded
        # comparative question about.
        return SceneQuestions(scene_id=scene.scene_id, questions=[], alias=alias)

    records: List[QuestionRecord] = []
    order = list(rng.permutation(len(templates)))
    for index in order:
        template = templates[index]
        record = _instantiate(
            template, scene, field, plane, alias, rng, split, field_range, resolution
        )
        if record is not None:
            records.append(record)
        if questions_per_scene is not None and len(records) >= questions_per_scene:
            break
    return SceneQuestions(scene_id=scene.scene_id, questions=records, alias=alias)


def _instantiate(
    template: Template,
    scene: Scene,
    field: RadioField,
    plane: DataPlane,
    alias: Dict[str, str],
    rng: np.random.Generator,
    split: str,
    field_range: Tuple[float, float],
    resolution: int,
) -> Optional[QuestionRecord]:
    spec = programs.get(template.program)
    universe = sorted(alias)

    for attempt in range(MAX_ATTEMPTS_PER_TEMPLATE):
        try:
            slots = binding.bind(template, spec, scene, rng, field_range, universe)
        except binding.BindingError:
            return None

        interventions: List[Intervention] = []
        intervention_text = ""
        if spec.needs_intervention:
            interventions = _sample_interventions(scene, rng, split)
            if not interventions:
                continue
            intervention_text = "; ".join(
                translate_text(describe(i, scene), alias) for i in interventions
            )
            # The premise has to be readable in the agent's own namespace: an
            # edit stated in terms of a region it has not mapped names something
            # it cannot resolve, and no sensing action would help.
            if _names_unmapped_region_in_text(intervention_text, scene, alias):
                continue

        context = programs.ProgramContext(
            scene=scene,
            field=field,
            belief=plane.belief,
            slots=slots,
            interventions=interventions,
            resolution=resolution,
            universe=universe,
        )
        intervention_regions = programs._intervention_regions(context)
        if not binding.admits(template, spec, slots, plane, intervention_regions):
            continue

        try:
            target = spec.fn(context)
        except (ValueError, KeyError, ZeroDivisionError):
            continue
        if _degenerate(target) or _names_unmapped_region(target, scene, alias):
            continue

        aliased_slots = {k: _translate(v, alias) for k, v in slots.items()}
        aliased_target = translate_target(target, alias)
        paraphrase_index = int(rng.integers(len(template.paraphrases)))

        payload: Dict[str, Any] = {}
        payload.update({k: _format(v) for k, v in aliased_target.fields.items()})
        # Slot wordings take precedence: a threshold quoted in the question has
        # to read the way the question asked it.
        payload.update(binding.text_values(aliased_slots))
        payload["value"] = _format(aliased_target.value)
        payload["intervention"] = intervention_text

        try:
            question = template.wording(paraphrase_index).format(**payload)
            answer = template.answer_form.format(**payload)
        except KeyError:
            # A template whose wording references a value its program does not
            # produce is a template error, not a scene error.
            raise

        return QuestionRecord(
            question_id=f"{scene.scene_id}:{template.template_id}:{attempt}",
            scene_id=scene.scene_id,
            template_id=template.template_id,
            category=template.category,
            split=split,
            question=question,
            answer=answer,
            target=aliased_target,
            interventions=[i.to_json() for i in interventions],
            slots=aliased_slots,
            paraphrase_index=paraphrase_index,
        )
    return None


def _sample_interventions(scene: Scene, rng: np.random.Generator, split: str) -> List[Intervention]:
    """One edit, or a composition. Compositions are drawn from the pairs
    reserved for the split, so a test question may combine classes that never
    co-occurred during training."""
    if rng.random() < 0.25:
        composition = sample_composition(scene, rng, split, classes=FIELD_CLASS_NAMES)
        if len(composition) == 2:
            return composition
    intervention = sample(scene, rng, split, classes=FIELD_CLASS_NAMES)
    return [] if intervention.is_null else [intervention]


def _names_unmapped_region_in_text(text: str, scene: Scene, alias: Dict[str, str]) -> bool:
    """Whether free text mentions a region the agent has not mapped."""
    unmapped = [name for name in scene.rooms if name not in alias]
    if not unmapped or not text:
        return False
    pattern = re.compile(r"\b(" + "|".join(re.escape(n) for n in unmapped) + r")\b")
    return pattern.search(text) is not None


def _names_unmapped_region(target: Target, scene: Scene, alias: Dict[str, str]) -> bool:
    """Reject an answer that would name a region the agent has not mapped.

    Such an answer could not be reached from the data plane by any sensing
    action, so the question fails the evidence-sufficiency check even though its
    slots were bound inside the observed set.
    """
    unmapped = {name for name in scene.rooms if name not in alias}
    if not unmapped:
        return False

    def scan(value: Any) -> bool:
        if isinstance(value, str):
            return value in unmapped
        if isinstance(value, dict):
            return any(scan(k) or scan(v) for k, v in value.items())
        if isinstance(value, (list, tuple)):
            return any(scan(v) for v in value)
        return False

    return scan(target.value) or scan(target.fields)


def _degenerate(target: Target) -> bool:
    """Reject targets that carry no information."""
    value = target.value
    if isinstance(value, float) and not np.isfinite(value):
        return True
    if target.target_type == "affected_regions" and not value:
        return True
    if target.target_type == "relative_change" and abs(float(value)) < 0.05:
        # A counterfactual whose effect is below the measurement noise carries
        # no signal about whether the model predicted the intervention.
        return True
    if target.target_type in ("area_fraction",) and isinstance(value, float) and value in (0.0, 1.0):
        return True
    return False


def _format(value: Any) -> Any:
    if isinstance(value, float):
        return f"{value:.2f}" if abs(value) < 1e4 else f"{value:.3g}"
    if isinstance(value, list):
        return ", ".join(str(_format(v)) for v in value)
    if isinstance(value, dict):
        return ", ".join(f"{k}: {_format(v)}" for k, v in value.items())
    if isinstance(value, bool):
        return "yes" if value else "no"
    return value


def write_questions(path: str, payload: SceneQuestions) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload.to_json(), fh, indent=1)


def read_questions(path: str) -> Tuple[str, Dict[str, str], List[QuestionRecord]]:
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    return (
        payload["scene_id"],
        payload.get("region_alias", {}),
        [QuestionRecord.from_json(q) for q in payload["questions"]],
    )
