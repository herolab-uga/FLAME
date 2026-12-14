"""The data plane P_t = (G_t, mu_t, sigma_t^2) and the embodied state b_t.

These containers are the interface between an environment and the model. The
simulator and the physical system both produce them and nothing downstream can
tell which one it is looking at, which is what allows a policy trained only in
simulation to be evaluated on the robot without a change of interface.

Everything is expressed in one shared world frame: the occupancy map, the graph
entities, the field rasters, the source hypotheses, the robot pose and the
parameters of an intervention.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .scene_graph import SceneGraph


@dataclass
class FieldBelief:
    """Posterior belief over the field on a regular raster.

    ``valid`` masks cells outside the mapped floor area; every statistic and
    every reconstruction loss is computed over the valid cells only.
    """

    xs: np.ndarray
    ys: np.ndarray
    mean: np.ndarray
    variance: np.ndarray
    valid: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.mean.shape != self.variance.shape:
            raise ValueError("mean and variance rasters disagree in shape")
        if self.valid is None:
            self.valid = np.ones_like(self.mean, dtype=bool)

    @property
    def shape(self) -> Tuple[int, int]:
        return self.mean.shape

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.variance, 0.0))

    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        return (float(self.xs[0]), float(self.ys[0]), float(self.xs[-1]), float(self.ys[-1]))

    def channels(self, epsilon: float = 1e-6) -> np.ndarray:
        """Encoder input [mu, log(sigma^2 + eps)].

        The logarithm compresses the range of the variance while preserving its
        ordering, which is what the epistemic tokens and the uncertainty
        questions depend on.
        """
        return np.stack([self.mean, np.log(self.variance + epsilon)], axis=0)

    def cell_size(self) -> Tuple[float, float]:
        dx = float(self.xs[1] - self.xs[0]) if len(self.xs) > 1 else 1.0
        dy = float(self.ys[1] - self.ys[0]) if len(self.ys) > 1 else 1.0
        return dx, dy

    def region_statistics(self, rect: Tuple[float, float, float, float]) -> Dict[str, float]:
        """Field statistics over a rectangular support, used by the token
        descriptors and by the regional question programs."""
        mask = self.rect_mask(rect)
        if not np.any(mask):
            return {"mean": float("nan"), "std": 0.0, "min": float("nan"), "max": float("nan"),
                    "uncertainty_mean": float("nan"), "uncertainty_max": float("nan"), "cells": 0}
        values = self.mean[mask]
        sigma = self.std[mask]
        return {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": float(values.min()),
            "max": float(values.max()),
            "uncertainty_mean": float(sigma.mean()),
            "uncertainty_max": float(sigma.max()),
            "cells": int(mask.sum()),
        }

    def rect_mask(self, rect: Tuple[float, float, float, float]) -> np.ndarray:
        x0, y0, x1, y1 = rect
        gx, gy = np.meshgrid(self.xs, self.ys)
        return (gx >= x0) & (gx <= x1) & (gy >= y0) & (gy <= y1) & self.valid

    def resample(self, res: int) -> "FieldBelief":
        """Area-average pooling to a lower resolution (encoder input), or
        bilinear upsampling back to the evaluation grid."""
        from .raster import resample_field
        return resample_field(self, res)


@dataclass
class RobotState:
    """b_t = (T_t, kappa_t): pose in SE(2) and the remaining interaction budget."""

    x: float
    y: float
    theta: float
    remaining_steps: int
    travelled_m: float = 0.0
    measurements: int = 0

    @property
    def position(self) -> Tuple[float, float]:
        return (self.x, self.y)

    def describe(self) -> str:
        return (
            f"pose=({self.x:.2f}, {self.y:.2f}, {self.theta:.2f} rad) "
            f"remaining_steps={self.remaining_steps} "
            f"measurements={self.measurements} travelled={self.travelled_m:.1f} m"
        )


@dataclass
class SourceHypothesis:
    """A candidate source read off the posterior, not a simulator annotation.

    Every method in a comparison receives the same hypotheses, computed from the
    same observations.
    """

    position: Tuple[float, float]
    strength_dbm: float
    region: Optional[str] = None


@dataclass
class DataPlane:
    graph: SceneGraph
    belief: FieldBelief
    robot: RobotState
    sources: List[SourceHypothesis] = field(default_factory=list)
    # Structure the agent has mapped, on the raster of the belief. Boundary
    # supports are cut from it; where no occupancy map is available the borders
    # of the observed regions are used instead.
    occupancy: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def region_supports(self) -> Dict[str, Tuple[float, float, float, float]]:
        return {node.node_id: node.support for node in self.graph.regions}

    def valid_regions(self) -> List[str]:
        return self.graph.region_ids()
