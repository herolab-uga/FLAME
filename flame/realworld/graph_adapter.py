"""Adapters from a perception front end to the data plane.

On the robot the semantic graph is built from an RGB-D stream: a mapping system
provides camera poses and a metric map, an open-vocabulary segmenter provides
masks with labels, and a multi-view association stage accumulates them into
persistent instances. This module converts that output into the observations the
shared incremental graph consumes, so the association rules, the region
partition and the resulting graph are the same ones the simulator uses.

Nothing here depends on a particular mapping or segmentation package. The two
entry points take plain records - a mask with a label, a depth image with an
intrinsic matrix - which is what any of them can produce.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..data_plane import DataPlane, FieldBelief, RobotState, SourceHypothesis
from ..perception.incremental_graph import IncrementalSceneGraph, Observation


@dataclass
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass
class MaskObservation:
    """One segmented instance in one frame."""

    label: str
    mask: np.ndarray            # boolean, image shaped
    confidence: float
    frame_id: int


def project_mask(
    mask: np.ndarray,
    depth: np.ndarray,
    intrinsics: CameraIntrinsics,
    camera_to_world: np.ndarray,
    max_depth_m: float = 6.0,
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Project a mask into the world frame and return its footprint.

    Points beyond ``max_depth_m`` are dropped: depth noise grows with range and
    a far mask would otherwise drag a footprint across the map. Returns the
    centroid and extent of the projected footprint, or None when the mask
    carries no usable depth.
    """
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        return None

    z = depth[rows, cols].astype(np.float64)
    keep = np.isfinite(z) & (z > 0.05) & (z < max_depth_m)
    if not np.any(keep):
        return None
    rows, cols, z = rows[keep], cols[keep], z[keep]

    x = (cols - intrinsics.cx) * z / intrinsics.fx
    y = (rows - intrinsics.cy) * z / intrinsics.fy
    points = np.stack([x, y, z, np.ones_like(z)], axis=0)
    world = camera_to_world @ points

    wx, wy = world[0], world[1]
    # Robust extent: the central 90 per cent, so a few stray depth returns do
    # not inflate the footprint of an object.
    x_lo, x_hi = np.quantile(wx, [0.05, 0.95])
    y_lo, y_hi = np.quantile(wy, [0.05, 0.95])
    centroid = (float(0.5 * (x_lo + x_hi)), float(0.5 * (y_lo + y_hi)))
    extent = (float(max(x_hi - x_lo, 0.05)), float(max(y_hi - y_lo, 0.05)))
    return centroid, extent


def to_observations(
    masks: Sequence[MaskObservation],
    depth: np.ndarray,
    intrinsics: CameraIntrinsics,
    camera_to_world: np.ndarray,
    room_labels: Sequence[str] = (),
) -> List[Observation]:
    """Convert one frame of segmented masks into graph observations."""
    out: List[Observation] = []
    for item in masks:
        projected = project_mask(item.mask, depth, intrinsics, camera_to_world)
        if projected is None:
            continue
        centroid, extent = projected
        kind = "room" if item.label.lower() in {label.lower() for label in room_labels} else "object"
        out.append(
            Observation(
                label=item.label,
                kind=kind,
                centroid=centroid,
                extent=extent,
                confidence=float(item.confidence),
                pose_id=item.frame_id,
            )
        )
    return out


def build_data_plane(
    graph_builder: IncrementalSceneGraph,
    belief: FieldBelief,
    pose: Tuple[float, float, float],
    remaining_steps: int,
    occupancy: Optional[np.ndarray] = None,
    source_hypotheses: Sequence[Tuple[Tuple[float, float], float]] = (),
    measurements: int = 0,
    travelled_m: float = 0.0,
) -> DataPlane:
    """Assemble the data plane the policy reads on the robot.

    Identical in type and in content to what the simulator produces; the policy
    has no way to tell which one it is looking at.
    """
    graph = graph_builder.graph(source_hypotheses)
    return DataPlane(
        graph=graph,
        belief=belief,
        robot=RobotState(
            x=pose[0], y=pose[1], theta=pose[2],
            remaining_steps=remaining_steps,
            travelled_m=travelled_m,
            measurements=measurements,
        ),
        sources=[
            SourceHypothesis(position=position, strength_dbm=strength)
            for position, strength in source_hypotheses
        ],
        occupancy=occupancy,
        metadata={"environment": "physical"},
    )


def occupancy_from_map(
    grid: np.ndarray,
    origin: Tuple[float, float],
    resolution: float,
    belief: FieldBelief,
    occupied_threshold: int = 50,
) -> np.ndarray:
    """Resample an occupancy grid onto the raster of the belief.

    Cells the mapper marks unknown are treated as free for the purpose of
    cutting boundary supports: an unobserved cell is not evidence of structure.
    """
    rows, cols = belief.shape
    i = np.clip(((belief.ys[:, None] - origin[1]) / resolution).astype(int), 0, grid.shape[0] - 1)
    j = np.clip(((belief.xs[None, :] - origin[0]) / resolution).astype(int), 0, grid.shape[1] - 1)
    sampled = grid[i, j]
    return sampled >= occupied_threshold
