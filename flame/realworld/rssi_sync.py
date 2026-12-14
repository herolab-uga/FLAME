"""Synchronising RSSI readings with the robot pose.

RSSI is queried on its own timer while poses arrive from the mapping front end
at a different rate. A reading is placed at the interpolated pose for its
timestamp, so a measurement collected while driving is attached to where the
robot actually was rather than to the most recent pose update.

The same module builds the dense reference field used to evaluate a
reconstruction. A reference cell takes the median of the readings within the
aggregation radius, which removes short transients without smoothing away the
spatial variation the field is being measured for. A pass is repeated when
packet loss opens a gap wider than the configured limit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import DEFAULT, PlatformConfig


@dataclass
class PoseSample:
    timestamp: float
    x: float
    y: float
    theta: float


@dataclass
class RssiSample:
    timestamp: float
    value_dbm: float
    source_id: str = ""


def interpolate_pose(poses: Sequence[PoseSample], timestamp: float) -> Optional[PoseSample]:
    """Linear interpolation of the pose at a reading's timestamp.

    Readings outside the pose record are dropped rather than clamped: a
    measurement whose pose is unknown has no place in the field.
    """
    if len(poses) < 2:
        return None
    times = np.array([p.timestamp for p in poses])
    if timestamp < times[0] or timestamp > times[-1]:
        return None

    index = int(np.searchsorted(times, timestamp)) - 1
    index = max(0, min(index, len(poses) - 2))
    a, b = poses[index], poses[index + 1]
    span = max(b.timestamp - a.timestamp, 1e-9)
    t = (timestamp - a.timestamp) / span

    angle = np.arctan2(
        (1 - t) * np.sin(a.theta) + t * np.sin(b.theta),
        (1 - t) * np.cos(a.theta) + t * np.cos(b.theta),
    )
    return PoseSample(
        timestamp=timestamp,
        x=a.x + t * (b.x - a.x),
        y=a.y + t * (b.y - a.y),
        theta=float(angle),
    )


def localise(
    poses: Sequence[PoseSample],
    readings: Sequence[RssiSample],
) -> Tuple[np.ndarray, np.ndarray]:
    """Attach each RSSI reading to a world-frame position.

    Returns the positions and values of the readings that could be localised.
    """
    ordered = sorted(poses, key=lambda p: p.timestamp)
    positions: List[Tuple[float, float]] = []
    values: List[float] = []
    for reading in sorted(readings, key=lambda r: r.timestamp):
        pose = interpolate_pose(ordered, reading.timestamp)
        if pose is None:
            continue
        positions.append((pose.x, pose.y))
        values.append(reading.value_dbm)
    if not positions:
        return np.empty((0, 2)), np.empty((0,))
    return np.asarray(positions, dtype=np.float64), np.asarray(values, dtype=np.float64)


def trajectory_gaps(positions: np.ndarray, limit_m: float) -> List[int]:
    """Indices where consecutive reference samples are further apart than the
    limit; a pass with any of these is repeated."""
    if len(positions) < 2:
        return []
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    return [int(i) for i in np.nonzero(steps > limit_m)[0]]


def dense_reference(
    positions: np.ndarray,
    values: np.ndarray,
    bounds: Tuple[float, float, float, float],
    config: Optional[PlatformConfig] = None,
    resolution: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate a dense collection into a reference raster.

    Returns the axes, the reference field and a mask of the cells that received
    at least one reading. Cells with no reading are not filled in: the reference
    is a measurement, and an interpolated value would make an unmeasured cell
    look measured.
    """
    config = config or DEFAULT
    x0, y0, x1, y1 = bounds
    spacing = config.dense_reference_spacing_m
    cols = resolution or max(2, int(round((x1 - x0) / spacing)))
    rows = resolution or max(2, int(round((y1 - y0) / spacing)))

    xs = np.linspace(x0, x1, cols)
    ys = np.linspace(y0, y1, rows)
    field = np.full((rows, cols), np.nan)
    covered = np.zeros((rows, cols), dtype=bool)
    if len(positions) == 0:
        return xs, ys, field, covered

    radius = config.reference_aggregation_radius_m
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            distance = np.hypot(positions[:, 0] - x, positions[:, 1] - y)
            inside = distance <= radius
            if not np.any(inside):
                continue
            field[i, j] = float(np.median(values[inside]))
            covered[i, j] = True
    return xs, ys, field, covered


def coverage_report(covered: np.ndarray, valid: Optional[np.ndarray] = None) -> Dict[str, float]:
    """How much of the mapped area the dense pass actually reached."""
    mask = covered if valid is None else (covered & valid)
    total = covered.size if valid is None else int(valid.sum())
    return {
        "cells_measured": float(mask.sum()),
        "cells_total": float(total),
        "fraction": float(mask.sum()) / max(total, 1),
    }
