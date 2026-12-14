"""Evaluation metrics.

Three aggregate quantities are reported. The overall score is the judge score of
the free-form answer on a 0-10 rubric, multiplied by ten. The numerical score is
the same quantity restricted to the questions that require a value, a threshold,
a comparison or a location. The embodied score discounts answer quality by the
interaction cost,

    E_i = A_i / (1 + lambda * l_i / L),   lambda = 0.5,  L = 10,

so an answer produced without further sensing keeps its full score while an
agent that spends the whole budget keeps two thirds of it. The raw answer score,
the number of measurements, the travel distance and the number of interactions
are also reported separately, because a combined score hides which of them moved.

The independent unit for dispersion is the scene, not the question: questions
from one scene share geometry, field structure and posterior. Comparisons are
paired scene-level differences summarised with bootstrap intervals.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

EFFICIENCY_LAMBDA = 0.5
INTERACTION_LIMIT = 10

# Categories whose answers carry a value, a threshold, a comparison or a
# location, and therefore contribute to the numerical score.
NUMERICAL_CATEGORIES = ("quantitative", "counterfactual", "physics", "spatial")

# Explanatory questions ask for a ranked decomposition of causal contributions
# and admit no single scalar correctness rule, so they are excluded from the
# deterministic subset. They remain in the overall score.
DETERMINISTIC_CATEGORIES = (
    "descriptive", "spatial", "quantitative", "uncertainty", "physics", "counterfactual",
)


@dataclass
class EpisodeScore:
    question_id: str
    scene_id: str
    category: str
    answer_score: float                 # 0-100
    steps: int
    measurements: int = 0
    distance_m: float = 0.0
    deterministic_pass: Optional[bool] = None
    embodied: bool = True

    @property
    def embodied_score(self) -> float:
        return embodied_score(self.answer_score, self.steps)


def embodied_score(answer_score: float, steps: int,
                   efficiency: float = EFFICIENCY_LAMBDA,
                   limit: int = INTERACTION_LIMIT) -> float:
    """SPL-inspired discount of answer quality by interaction cost."""
    return answer_score / (1.0 + efficiency * steps / limit)


@dataclass
class Aggregate:
    overall: float
    numerical: float
    embodied: Optional[float]
    per_category: Dict[str, float]
    scenes: int
    questions: int
    steps: float
    measurements: float
    distance_m: float
    deterministic: Optional[float] = None

    def as_dict(self) -> Dict[str, object]:
        return {
            "overall": round(self.overall, 2),
            "numerical": round(self.numerical, 2),
            "embodied": None if self.embodied is None else round(self.embodied, 2),
            "deterministic": None if self.deterministic is None else round(self.deterministic, 2),
            "per_category": {k: round(v, 2) for k, v in sorted(self.per_category.items())},
            "scenes": self.scenes,
            "questions": self.questions,
            "steps": round(self.steps, 2),
            "measurements": round(self.measurements, 1),
            "distance_m": round(self.distance_m, 1),
        }


def aggregate(scores: Sequence[EpisodeScore]) -> Aggregate:
    if not scores:
        raise ValueError("no episodes to aggregate")

    by_category: Dict[str, List[float]] = defaultdict(list)
    for score in scores:
        by_category[score.category].append(score.answer_score)

    numerical = [s.answer_score for s in scores if s.category in NUMERICAL_CATEGORIES]
    embodied = [s.embodied_score for s in scores if s.embodied]
    deterministic = [s.deterministic_pass for s in scores
                     if s.deterministic_pass is not None
                     and s.category in DETERMINISTIC_CATEGORIES]

    return Aggregate(
        overall=float(np.mean([s.answer_score for s in scores])),
        numerical=float(np.mean(numerical)) if numerical else float("nan"),
        embodied=float(np.mean(embodied)) if embodied else None,
        per_category={k: float(np.mean(v)) for k, v in by_category.items()},
        scenes=len({s.scene_id for s in scores}),
        questions=len(scores),
        steps=float(np.mean([s.steps for s in scores])),
        measurements=float(np.mean([s.measurements for s in scores])),
        distance_m=float(np.mean([s.distance_m for s in scores])),
        deterministic=100.0 * float(np.mean(deterministic)) if deterministic else None,
    )


def by_scene(scores: Sequence[EpisodeScore], value: str = "answer_score") -> Dict[str, float]:
    """Scene-level means, the unit dispersion is computed over."""
    grouped: Dict[str, List[float]] = defaultdict(list)
    for score in scores:
        grouped[score.scene_id].append(
            score.embodied_score if value == "embodied_score" else getattr(score, value)
        )
    return {scene: float(np.mean(values)) for scene, values in grouped.items()}


def clustered_std(scores: Sequence[EpisodeScore], value: str = "answer_score") -> float:
    """Standard deviation over scenes rather than over questions.

    Treating questions as independent understates dispersion, because questions
    from one scene share the geometry and the posterior they are asked about.
    """
    means = list(by_scene(scores, value).values())
    return float(np.std(means, ddof=1)) if len(means) > 1 else 0.0


def paired_bootstrap(
    left: Sequence[EpisodeScore],
    right: Sequence[EpisodeScore],
    value: str = "answer_score",
    resamples: int = 10000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Tuple[float, Tuple[float, float]]:
    """Paired scene-level difference with a bootstrap interval.

    Scenes present in both systems are paired; the resampling is over scenes, so
    the interval reflects the clustered structure of the evaluation.
    """
    a, b = by_scene(left, value), by_scene(right, value)
    shared = sorted(set(a) & set(b))
    if not shared:
        raise ValueError("the two systems share no scene")

    differences = np.array([a[s] - b[s] for s in shared])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(differences), size=(resamples, len(differences)))
    means = differences[draws].mean(axis=1)
    lower = float(np.quantile(means, (1 - confidence) / 2))
    upper = float(np.quantile(means, 1 - (1 - confidence) / 2))
    return float(differences.mean()), (lower, upper)


def trial_summary(trials: Sequence[Aggregate], key: str = "overall") -> Tuple[float, float]:
    """Mean and standard deviation across independent evaluation trials."""
    values = [getattr(t, key) for t in trials]
    values = [v for v in values if v is not None and np.isfinite(v)]
    if not values:
        return float("nan"), float("nan")
    return float(np.mean(values)), float(np.std(values, ddof=1) if len(values) > 1 else 0.0)


def coverage_of_interval(errors: Sequence[float], sigmas: Sequence[float],
                         level: float = 0.9) -> float:
    """Empirical coverage of the nominal predictive interval.

    Reported alongside field error because the posterior variance is used for
    the epistemic tokens, the sensing targets and the uncertainty questions, so
    error alone does not tell whether the belief is calibrated.
    """
    z = 1.6448536269514722 if abs(level - 0.9) < 1e-9 else _quantile(level)
    errors = np.asarray(errors, dtype=np.float64)
    sigmas = np.maximum(np.asarray(sigmas, dtype=np.float64), 1e-9)
    return float(np.mean(np.abs(errors) <= z * sigmas))


def negative_log_predictive_density(errors: Sequence[float], sigmas: Sequence[float]) -> float:
    errors = np.asarray(errors, dtype=np.float64)
    sigmas = np.maximum(np.asarray(sigmas, dtype=np.float64), 1e-9)
    return float(np.mean(0.5 * np.log(2 * np.pi * sigmas ** 2) + 0.5 * (errors / sigmas) ** 2))


def _quantile(level: float) -> float:
    """Two-sided normal quantile by bisection, so no SciPy dependency is needed."""
    from math import erf, sqrt

    target = 0.5 * (1.0 + level)
    lo, hi = 0.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + erf(mid / sqrt(2.0))) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
