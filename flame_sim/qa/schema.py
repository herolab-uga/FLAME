"""Question and answer schema.

A template is a human-authored question form paired with a deterministic program
and an answer form. Five paraphrases vary the wording while leaving the program
untouched, so a paraphrase can never change the target. Typed slots are bound
only to entities that satisfy the constraints the program declares.

The split is performed at the level of the semantic program family: all
paraphrases of a template stay together, and training and test templates are
disjoint.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

CATEGORIES: Tuple[str, ...] = (
    "descriptive",
    "spatial",
    "quantitative",
    "uncertainty",
    "explanatory",
    "physics",
    "counterfactual",
)

# Target types and the deterministic rule each is graded by (see tolerances.py).
TARGET_TYPES: Tuple[str, ...] = (
    "room_or_entity",
    "coordinate",
    "rssi_value",
    "area_fraction",
    "relative_change",
    "ranked_rooms",
    "affected_regions",
    "feasibility",
)


@dataclass
class Template:
    """One semantic program together with its wordings."""

    template_id: str
    category: str
    program: str
    paraphrases: List[str]
    answer_form: str
    slots: List[str] = field(default_factory=list)
    program_arguments: Dict[str, Any] = field(default_factory=dict)
    family: str = ""

    def __post_init__(self) -> None:
        if self.category not in CATEGORIES:
            raise ValueError(f"unknown category {self.category!r}")
        if not self.family:
            self.family = self.program
        if len(self.paraphrases) != 5:
            raise ValueError(
                f"{self.template_id}: expected five paraphrases, found {len(self.paraphrases)}"
            )

    def wording(self, index: int) -> str:
        return self.paraphrases[index % len(self.paraphrases)]


@dataclass
class Target:
    """The value a deterministic program computed, before it is worded."""

    target_type: str
    value: Any
    fields: Dict[str, Any] = field(default_factory=dict)
    regions_required: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.target_type not in TARGET_TYPES:
            raise ValueError(f"unknown target type {self.target_type!r}")
        seen: Dict[str, None] = {}
        for region in self.regions_required:
            seen.setdefault(region, None)
        self.regions_required = list(seen)

    def to_json(self) -> Dict[str, Any]:
        return {
            "type": self.target_type,
            "value": _plain(self.value),
            "fields": {k: _plain(v) for k, v in self.fields.items()},
            "regions_required": list(self.regions_required),
        }


@dataclass
class QuestionRecord:
    """One generated question, its verified answer, and the metadata the
    training targets and the evaluation reference are built from.

    ``regions_required`` is the relevance set used to construct the sensing
    targets. It states which regions carry evidence that can change the answer;
    it contains no target answer, no target value and no optimal sequence, and
    it is not available to the policy at evaluation time.
    """

    question_id: str
    scene_id: str
    template_id: str
    category: str
    split: str
    question: str
    answer: str
    target: Target
    interventions: List[Dict[str, Any]] = field(default_factory=list)
    slots: Dict[str, Any] = field(default_factory=dict)
    paraphrase_index: int = 0

    @property
    def is_counterfactual(self) -> bool:
        return bool(self.interventions) and any(
            i.get("class") != "null" for i in self.interventions
        )

    def to_json(self) -> Dict[str, Any]:
        return {
            "question_id": self.question_id,
            "scene_id": self.scene_id,
            "template_id": self.template_id,
            "category": self.category,
            "split": self.split,
            "question": self.question,
            "answer": self.answer,
            "target": self.target.to_json(),
            "interventions": self.interventions,
            "slots": {k: _plain(v) for k, v in self.slots.items()},
            "paraphrase_index": self.paraphrase_index,
        }

    @staticmethod
    def from_json(data: Dict[str, Any]) -> "QuestionRecord":
        target = Target(
            target_type=data["target"]["type"],
            value=data["target"]["value"],
            fields=data["target"].get("fields", {}),
            regions_required=data["target"].get("regions_required", []),
        )
        return QuestionRecord(
            question_id=data["question_id"],
            scene_id=data["scene_id"],
            template_id=data["template_id"],
            category=data["category"],
            split=data["split"],
            question=data["question"],
            answer=data["answer"],
            target=target,
            interventions=data.get("interventions", []),
            slots=data.get("slots", {}),
            paraphrase_index=data.get("paraphrase_index", 0),
        )


def _plain(value: Any) -> Any:
    """Convert numpy scalars and containers into JSON-serialisable values."""
    import numpy as np

    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def load_templates(path: str) -> List[Template]:
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    return [Template(**entry) for entry in payload["templates"]]


def split_templates(
    templates: Sequence[Template], fraction: float = 0.5, seed: int = 0
) -> Tuple[List[Template], List[Template]]:
    """Partition templates by program family.

    Families rather than templates are split so that no test question shares a
    semantic program with a training question.
    """
    import random

    families = sorted({t.family for t in templates})
    rng = random.Random(seed)
    rng.shuffle(families)
    cut = int(round(fraction * len(families)))
    train_families = set(families[:cut])
    train = [t for t in templates if t.family in train_families]
    test = [t for t in templates if t.family not in train_families]
    return train, test
