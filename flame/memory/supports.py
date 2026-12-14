"""Spatial supports of the memory tokens.

The memory does not tile the map with a fixed grid. It partitions the scene into
six functional support types, each of which carries a different kind of
information about the field:

    global      the full map, a stable anchor for any question
    room        one per observed region, the unit the policy acts on
    patch       roughly 1.5 m squares inside a region, local field variation
    boundary    a 0.35 m band around mapped structure, where the field breaks
    object      persistent object footprints above 0.15 m^2
    epistemic   connected components of a region whose posterior variance
                exceeds the region's 80th percentile

Supports are rebuilt from the current data plane at every interaction rather
than carried forward, so token geometry never goes stale when the scene graph
changes. A deterministic priority rule caps the memory: global and room tokens
are retained unconditionally, then epistemic, boundary, object and patch tokens
ranked by area times posterior variance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..data_plane import DataPlane, FieldBelief

TOKEN_TYPES: Tuple[str, ...] = ("global", "room", "patch", "boundary", "object", "epistemic")
TYPE_INDEX: Dict[str, int] = {name: i for i, name in enumerate(TOKEN_TYPES)}

# Priority order when the budget is exceeded. Global and room tokens are never
# dropped; the remaining types are ranked within themselves by area times
# posterior variance.
PRIORITY: Tuple[str, ...] = ("global", "room", "epistemic", "boundary", "object", "patch")


@dataclass
class SupportConfig:
    patch_size_m: float = 1.5
    boundary_band_m: float = 0.35
    min_object_footprint_m2: float = 0.15
    epistemic_quantile: float = 0.80
    min_epistemic_area_m2: float = 0.25
    max_tokens: int = 160


@dataclass
class Support:
    """One token support: where it is, what it means, and what the field does
    inside it."""

    kind: str
    rect: Tuple[float, float, float, float]
    mask: np.ndarray                       # on the raster of the belief
    label: str = ""
    parent: int = -1                       # index of the parent support, -1 for global
    region: Optional[str] = None           # observed region this support belongs to
    entity: Optional[str] = None           # graph node, for room and object supports
    statistics: Dict[str, float] = field(default_factory=dict)

    @property
    def type_index(self) -> int:
        return TYPE_INDEX[self.kind]

    @property
    def centroid(self) -> Tuple[float, float]:
        x0, y0, x1, y1 = self.rect
        return (0.5 * (x0 + x1), 0.5 * (y0 + y1))

    @property
    def extent(self) -> Tuple[float, float]:
        x0, y0, x1, y1 = self.rect
        return (x1 - x0, y1 - y0)

    @property
    def area(self) -> float:
        return max(self.extent[0], 1e-6) * max(self.extent[1], 1e-6)


def build_supports(plane: DataPlane, config: Optional[SupportConfig] = None) -> List[Support]:
    """Cut the six support types out of the current data plane."""
    config = config or SupportConfig()
    belief = plane.belief
    supports: List[Support] = []

    x0, y0, x1, y1 = belief.bounds
    global_mask = belief.valid.copy()
    supports.append(
        Support(kind="global", rect=(x0, y0, x1, y1), mask=global_mask, label="map", parent=-1)
    )

    region_index: Dict[str, int] = {}
    for node in sorted(plane.graph.regions, key=lambda n: n.node_id):
        mask = belief.rect_mask(node.support)
        if not mask.any():
            continue
        region_index[node.node_id] = len(supports)
        supports.append(
            Support(kind="room", rect=node.support, mask=mask, label=node.label,
                    parent=0, region=node.node_id, entity=node.node_id)
        )

    for region_id, parent in list(region_index.items()):
        supports.extend(_patch_supports(supports[parent], belief, config, parent, region_id))

    supports.extend(_boundary_supports(plane, config, region_index))
    supports.extend(_object_supports(plane, config, region_index))
    supports.extend(_epistemic_supports(plane, config, region_index))

    for support in supports:
        support.statistics = _statistics(belief, support.mask)
    return _apply_budget(supports, config)


def _patch_supports(
    room: Support,
    belief: FieldBelief,
    config: SupportConfig,
    parent: int,
    region_id: str,
) -> List[Support]:
    x0, y0, x1, y1 = room.rect
    nx = max(1, int(round((x1 - x0) / config.patch_size_m)))
    ny = max(1, int(round((y1 - y0) / config.patch_size_m)))
    out: List[Support] = []
    for i in range(ny):
        for j in range(nx):
            rect = (
                x0 + j * (x1 - x0) / nx,
                y0 + i * (y1 - y0) / ny,
                x0 + (j + 1) * (x1 - x0) / nx,
                y0 + (i + 1) * (y1 - y0) / ny,
            )
            mask = belief.rect_mask(rect)
            if mask.any():
                out.append(Support(kind="patch", rect=rect, mask=mask, label="patch",
                                   parent=parent, region=region_id))
    return out


def _boundary_supports(
    plane: DataPlane,
    config: SupportConfig,
    region_index: Dict[str, int],
) -> List[Support]:
    """Bands around mapped structure.

    Where an occupancy map is available the band follows the structure the agent
    has actually seen; otherwise it follows the borders of the observed regions,
    which is where walls and doorways lie.
    """
    belief = plane.belief
    dx, dy = belief.cell_size()
    radius_x = max(1, int(round(config.boundary_band_m / max(dx, 1e-6))))
    radius_y = max(1, int(round(config.boundary_band_m / max(dy, 1e-6))))

    if plane.occupancy is not None and plane.occupancy.shape == belief.shape:
        band = _dilate(plane.occupancy, radius_y, radius_x) & belief.valid
    else:
        border = np.zeros(belief.shape, dtype=bool)
        for node in plane.graph.regions:
            mask = belief.rect_mask(node.support)
            border |= mask & ~_erode(mask, radius_y, radius_x)
        band = border & belief.valid

    out: List[Support] = []
    for region_id, parent_index in region_index.items():
        room = plane.graph.nodes[region_id]
        mask = band & belief.rect_mask(room.support)
        if mask.sum() < 2:
            continue
        out.append(
            Support(kind="boundary", rect=_bbox(belief, mask), mask=mask,
                    label="boundary", parent=parent_index, region=region_id)
        )
    return out


def _object_supports(
    plane: DataPlane,
    config: SupportConfig,
    region_index: Dict[str, int],
) -> List[Support]:
    belief = plane.belief
    out: List[Support] = []
    for node in plane.graph.of_kind("object"):
        if node.area < config.min_object_footprint_m2:
            continue
        mask = belief.rect_mask(node.support)
        if not mask.any():
            continue
        host = plane.graph.containing_room(node.node_id)
        out.append(
            Support(kind="object", rect=node.support, mask=mask, label=node.label,
                    parent=region_index.get(host, 0), region=host, entity=node.node_id)
        )
    return out


def _epistemic_supports(
    plane: DataPlane,
    config: SupportConfig,
    region_index: Dict[str, int],
) -> List[Support]:
    """High-variance components of each region, kept as separate tokens.

    Two distinct uncertain pockets in one room are two tokens: merging them
    would hide the fact that either could be resolved on its own.
    """
    belief = plane.belief
    dx, dy = belief.cell_size()
    cell_area = max(dx * dy, 1e-9)
    minimum_cells = max(1, int(round(config.min_epistemic_area_m2 / cell_area)))

    out: List[Support] = []
    for region_id, parent_index in region_index.items():
        room_mask = belief.rect_mask(plane.graph.nodes[region_id].support)
        if room_mask.sum() < 4:
            continue
        threshold = float(np.quantile(belief.variance[room_mask], config.epistemic_quantile))
        uncertain = room_mask & (belief.variance >= threshold)
        labels, count = _components(uncertain)
        for label in range(1, count + 1):
            mask = labels == label
            if mask.sum() < minimum_cells:
                continue
            out.append(
                Support(kind="epistemic", rect=_bbox(belief, mask), mask=mask,
                        label="uncertain", parent=parent_index, region=region_id)
            )
    return out


def _apply_budget(supports: Sequence[Support], config: SupportConfig) -> List[Support]:
    """Deterministic truncation to the token cap.

    Global and room supports are retained unconditionally; the rest are ranked
    within their type by area times mean posterior variance, so a large,
    poorly determined region survives over a small, well determined one.
    """
    if len(supports) <= config.max_tokens:
        return list(supports)

    keep: List[int] = [i for i, s in enumerate(supports) if s.kind in ("global", "room")]
    remaining = config.max_tokens - len(keep)
    for kind in PRIORITY[2:]:
        if remaining <= 0:
            break
        pool = [i for i, s in enumerate(supports) if s.kind == kind]
        pool.sort(key=lambda i: -(supports[i].area * supports[i].statistics.get("variance_mean", 0.0)))
        take = pool[:remaining]
        keep.extend(take)
        remaining -= len(take)

    keep_set = set(keep)
    ordered = [s for i, s in enumerate(supports) if i in keep_set]
    return _reindex_parents(supports, ordered)


def _reindex_parents(original: Sequence[Support], kept: Sequence[Support]) -> List[Support]:
    """Repair parent indices after truncation.

    A support whose parent was dropped is attached to the global token, which
    keeps the parent-child consistency term well defined.
    """
    position = {id(s): i for i, s in enumerate(kept)}
    for support in kept:
        if support.parent < 0:
            continue
        parent = original[support.parent]
        support.parent = position.get(id(parent), 0)
    return list(kept)


def children_of(supports: Sequence[Support]) -> Dict[int, List[int]]:
    """Immediate children of each support, used by the hierarchy loss."""
    out: Dict[int, List[int]] = {}
    for index, support in enumerate(supports):
        if support.parent >= 0 and support.parent != index:
            out.setdefault(support.parent, []).append(index)
    return out


def _statistics(belief: FieldBelief, mask: np.ndarray) -> Dict[str, float]:
    if not mask.any():
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0,
                "variance_mean": 0.0, "uncertainty_mean": 0.0, "uncertainty_max": 0.0, "cells": 0.0}
    values = belief.mean[mask]
    variance = belief.variance[mask]
    sigma = np.sqrt(np.maximum(variance, 0.0))
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
        "variance_mean": float(variance.mean()),
        "uncertainty_mean": float(sigma.mean()),
        "uncertainty_max": float(sigma.max()),
        "cells": float(mask.sum()),
    }


def _bbox(belief: FieldBelief, mask: np.ndarray) -> Tuple[float, float, float, float]:
    rows, cols = np.where(mask)
    if len(rows) == 0:
        return belief.bounds
    return (
        float(belief.xs[cols.min()]),
        float(belief.ys[rows.min()]),
        float(belief.xs[cols.max()]),
        float(belief.ys[rows.max()]),
    )


def _dilate(mask: np.ndarray, radius_y: int, radius_x: int) -> np.ndarray:
    out = mask.copy()
    rows, cols = mask.shape
    for di in range(-radius_y, radius_y + 1):
        for dj in range(-radius_x, radius_x + 1):
            if di == 0 and dj == 0:
                continue
            src_i = slice(max(0, -di), rows - max(0, di))
            dst_i = slice(max(0, di), rows - max(0, -di))
            src_j = slice(max(0, -dj), cols - max(0, dj))
            dst_j = slice(max(0, dj), cols - max(0, -dj))
            out[dst_i, dst_j] |= mask[src_i, src_j]
    return out


def _erode(mask: np.ndarray, radius_y: int, radius_x: int) -> np.ndarray:
    return ~_dilate(~mask, radius_y, radius_x)


def _components(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    labels = np.zeros(mask.shape, dtype=np.int32)
    current = 0
    rows, cols = mask.shape
    for i in range(rows):
        for j in range(cols):
            if not mask[i, j] or labels[i, j]:
                continue
            current += 1
            stack = [(i, j)]
            labels[i, j] = current
            while stack:
                r, c = stack.pop()
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < rows and 0 <= cc < cols and mask[rr, cc] and not labels[rr, cc]:
                        labels[rr, cc] = current
                        stack.append((rr, cc))
    return labels, current


def pool_to(mask: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """Down-sample a support mask onto the field-feature grid.

    A feature cell belongs to the support if any of the raster cells it covers
    does, so a thin boundary band survives the reduction.
    """
    rows, cols = mask.shape
    out_rows, out_cols = shape
    if (rows, cols) == (out_rows, out_cols):
        return mask.copy()
    fi = max(1, rows // out_rows)
    fj = max(1, cols // out_cols)
    trimmed = mask[: out_rows * fi, : out_cols * fj]
    if trimmed.size == 0:
        return np.zeros(shape, dtype=bool)
    pooled = trimmed.reshape(out_rows, fi, out_cols, fj).any(axis=(1, 3))
    return pooled
