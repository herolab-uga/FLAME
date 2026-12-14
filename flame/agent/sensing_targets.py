"""Soft targets for the sensing objective.

At a step where the reference episode continued sensing, the auxiliary term
supervises which region to sense, given that the agent senses. It does not
supervise whether to sense, which is what makes the effect of the coefficient
counterintuitive: sharpening the region choice makes the required evidence
arrive sooner and shortens episodes.

The candidate set R_{j,t} is restricted to the regions whose evidence can affect
the answer, taken from the question metadata. Information gain is evaluated only
inside that set and normalised over it:

    q(r) = softmax( IG_t(r) / tau )   over r in R_{j,t}

Ground-truth relevance is used only to build training targets. At evaluation the
model chooses freely among all observed regions.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

SOFTMAX_TEMPERATURE = 0.2
LAMBDA_SENSING = 0.5


def information_gain_per_region(
    variance: np.ndarray,
    region_masks: Dict[str, np.ndarray],
    noise_std_db: float = 2.0,
) -> Dict[str, float]:
    """Mean single-observation information gain inside each region.

    For a Gaussian likelihood the gain of one measurement is
    0.5 log(1 + sigma^2 / sigma_n^2), so a region that is both large and poorly
    determined scores above a small uncertain pocket.
    """
    noise_variance = max(noise_std_db ** 2, 1e-9)
    out: Dict[str, float] = {}
    for region, mask in region_masks.items():
        if not np.any(mask):
            out[region] = 0.0
            continue
        gain = 0.5 * np.log1p(variance[mask] / noise_variance)
        out[region] = float(gain.mean())
    return out


def soft_targets(
    gains: Dict[str, float],
    candidates: Sequence[str],
    temperature: float = SOFTMAX_TEMPERATURE,
) -> Dict[str, float]:
    """Normalise information gain over the question-relevant candidate set."""
    usable = [r for r in candidates if r in gains]
    if not usable:
        # With no relevant region observed yet, every observed region is an
        # equally reasonable place to look.
        usable = sorted(gains)
    if not usable:
        return {}
    values = np.array([gains[r] for r in usable], dtype=np.float64)
    values = values - values.max()
    weights = np.exp(values / max(temperature, 1e-6))
    weights = weights / weights.sum()
    return {region: float(w) for region, w in zip(usable, weights)}


def cross_entropy(targets: Dict[str, float], log_probabilities: Dict[str, float]) -> float:
    """The auxiliary term for one step, in nats."""
    return -sum(weight * log_probabilities.get(region, -30.0) for region, weight in targets.items())
