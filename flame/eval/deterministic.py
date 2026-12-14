"""Deterministic scoring of an answer against its typed target.

Every response is checked with the tolerance rules before any language
evaluation. The rules require no judgement, which is what makes them an
independent check on the judge rather than a second opinion drawn from the same
source. Their results are stored with the episode and are also what cap the
judge score.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from flame_sim.qa.schema import QuestionRecord
from flame_sim.qa.tolerances import DeterministicResult, check

from .judge import normalise_answer


@dataclass
class DeterministicReport:
    question_id: str
    category: str
    results: List[DeterministicResult]

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def cap(self) -> Optional[int]:
        caps = [r.score_cap for r in self.results if not r.passed and r.score_cap is not None]
        return min(caps) if caps else None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "question_id": self.question_id,
            "category": self.category,
            "passed": self.passed,
            "cap": self.cap,
            "checks": [
                {"rule": r.rule, "passed": r.passed, "detail": r.detail} for r in self.results
            ],
        }


def evaluate(record: QuestionRecord, answer: str) -> DeterministicReport:
    """Apply the rule for the record's target type to a candidate answer."""
    normalised = normalise_answer(answer)
    result = check(record.target.target_type, record.target.value, normalised, record.target.fields)
    return DeterministicReport(
        question_id=record.question_id,
        category=record.category,
        results=[result],
    )


def summarise(reports: Sequence[DeterministicReport]) -> Dict[str, float]:
    """Pass rate per category and overall, on the deterministic subset."""
    from collections import defaultdict

    grouped: Dict[str, List[bool]] = defaultdict(list)
    for report in reports:
        grouped[report.category].append(report.passed)

    out = {
        category: 100.0 * sum(values) / len(values)
        for category, values in grouped.items()
    }
    total = [v for values in grouped.values() for v in values]
    out["overall"] = 100.0 * sum(total) / len(total) if total else float("nan")
    return out
