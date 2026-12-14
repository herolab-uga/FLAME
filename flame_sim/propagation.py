"""Radio propagation model and field rendering.

For a source s with reference power P_s at d0 = 1 m, the uncombined received
power at x is

    P_s(x) = P_s - 10 n_s log10( max(||x - x_s||, d0) / d0 ) - sum_b A_b ,

where the sum runs over the structural and object supports intersected by the
segment from the source to x and A_b is the per-crossing attenuation of the
material of b. Several sources are combined in the linear domain,

    P(x) = 10 log10( sum_s 10^{P_s(x)/10} ) + eps(x),  eps ~ N(0, sigma_meas^2).

A door contributes the attenuation of its leaf when closed and nothing when
open, so a door intervention changes only the loss assigned to the door segment
and leaves the rest of the renderer untouched. Factual and counterfactual fields
therefore differ by exactly the specified edit.

The dense field is evaluated on a 0.1 m grid and resampled to the 512 x 512
evaluation raster. The unclipped field is kept for the deterministic question
programs; the model only ever sees the version clipped to [-100, -20] dBm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import materials as mat
from .config import PropagationConfig
from .geometry import Point, Rect, Segment
from .scene import Door, Scene, Source, Wall


@dataclass
class Blocker:
    """One attenuating support: a segment together with its loss per crossing."""

    segment: Segment
    attenuation_db: float
    kind: str               # wall | door | object
    entity_id: str
    material: Optional[str]


def _overlap_1d(a0: float, a1: float, b0: float, b1: float, tol: float = 1e-6) -> bool:
    return min(a1, b1) - max(a0, b0) > tol


def split_wall(wall: Wall, doors: Sequence[Door], tol: float = 1e-6) -> List[Segment]:
    """Remove the door leaves cut into a wall, returning the solid parts."""
    (x0, y0), (x1, y1) = wall.segment
    vertical = abs(x1 - x0) <= tol
    axis0, axis1 = (y0, y1) if vertical else (x0, x1)
    lo, hi = min(axis0, axis1), max(axis0, axis1)

    cuts: List[Tuple[float, float]] = []
    for door in doors:
        (dx0, dy0), (dx1, dy1) = door.segment
        if vertical:
            if abs(dx0 - x0) > 1e-3 or abs(dx1 - x0) > 1e-3:
                continue
            d_lo, d_hi = min(dy0, dy1), max(dy0, dy1)
        else:
            if abs(dy0 - y0) > 1e-3 or abs(dy1 - y0) > 1e-3:
                continue
            d_lo, d_hi = min(dx0, dx1), max(dx0, dx1)
        if _overlap_1d(lo, hi, d_lo, d_hi):
            cuts.append((max(lo, d_lo), min(hi, d_hi)))

    parts: List[Tuple[float, float]] = []
    cursor = lo
    for c_lo, c_hi in sorted(cuts):
        if c_lo - cursor > 1e-3:
            parts.append((cursor, c_lo))
        cursor = max(cursor, c_hi)
    if hi - cursor > 1e-3:
        parts.append((cursor, hi))

    if vertical:
        return [((x0, a), (x0, b)) for a, b in parts]
    return [((a, y0), (b, y0)) for a, b in parts]


def build_blockers(scene: Scene) -> List[Blocker]:
    """Attenuating supports of a scene: solid wall parts, door leaves, objects.

    Object footprints are entered as their four edges but counted once per
    support by the crossing test, so passing through a wardrobe costs its
    attenuation a single time rather than once per face.
    """
    blockers: List[Blocker] = []

    for wall in scene.walls:
        loss = mat.attenuation(wall.material)
        for part in split_wall(wall, scene.doors):
            blockers.append(
                Blocker(part, loss, "wall", wall.wall_id, wall.material)
            )

    for door in scene.doors:
        loss = mat.OPEN_DOOR_ATTENUATION_DB if door.is_open else mat.attenuation(door.material)
        blockers.append(Blocker(door.segment, loss, "door", door.door_id, door.material))

    for obj in scene.objects:
        blockers.append(
            Blocker(_rect_marker(obj.rect), mat.attenuation(obj.material), "object", obj.object_id, obj.material)
        )
    return blockers


def _rect_marker(rect: Rect) -> Segment:
    """Object supports are stored by their diagonal; the crossing test expands
    them to the four edges. Keeping one entry per object is what makes the
    per-support accounting exact."""
    return ((rect.x0, rect.y0), (rect.x1, rect.y1))


def _rect_edges(seg: Segment) -> List[Segment]:
    (x0, y0), (x1, y1) = seg
    return [
        ((x0, y0), (x1, y0)),
        ((x1, y0), (x1, y1)),
        ((x1, y1), (x0, y1)),
        ((x0, y1), (x0, y0)),
    ]


def _crosses(src: Point, pts: np.ndarray, seg: Segment) -> np.ndarray:
    """Vectorised segment crossing test between (src, p) for every p and ``seg``."""
    (ax, ay), (bx, by) = seg
    sx, sy = src
    px, py = pts[:, 0], pts[:, 1]

    abx, aby = bx - ax, by - ay
    d1 = abx * (sy - ay) - aby * (sx - ax)
    d2 = abx * (py - ay) - aby * (px - ax)

    spx, spy = px - sx, py - sy
    d3 = spx * (ay - sy) - spy * (ax - sx)
    d4 = spx * (by - sy) - spy * (bx - sx)

    return ((d1 * d2) < 0.0) & ((d3 * d4) < 0.0)


def structure_loss(
    src: Point,
    pts: np.ndarray,
    blockers: Sequence[Blocker],
) -> np.ndarray:
    """Accumulated attenuation from source to each point, one term per support."""
    total = np.zeros(len(pts), dtype=np.float64)
    for b in blockers:
        if b.attenuation_db <= 0.0:
            continue
        if b.kind == "object":
            hit = np.zeros(len(pts), dtype=bool)
            for edge in _rect_edges(b.segment):
                hit |= _crosses(src, pts, edge)
        else:
            hit = _crosses(src, pts, b.segment)
        total += b.attenuation_db * hit
    return total


def source_power(
    source: Source,
    pts: np.ndarray,
    blockers: Sequence[Blocker],
    config: PropagationConfig,
) -> np.ndarray:
    """Uncombined received power of one source, in dBm (no measurement noise)."""
    d0 = config.reference_distance_m
    delta = pts - np.asarray(source.position, dtype=np.float64)[None, :]
    dist = np.maximum(np.linalg.norm(delta, axis=1), d0)
    path = 10.0 * source.path_loss_exponent * np.log10(dist / d0)
    return source.power_dbm - path - structure_loss(source.position, pts, blockers)


def combine(per_source: Sequence[np.ndarray]) -> np.ndarray:
    """Linear-domain sum of per-source powers, returned in dBm."""
    stack = np.stack(per_source, axis=0)
    linear = np.power(10.0, stack / 10.0).sum(axis=0)
    return 10.0 * np.log10(np.maximum(linear, 1e-30))


class RadioField:
    """The ground-truth field of one scene.

    The same object serves the dense reference raster, the point measurements a
    robot collects, and the analytic re-simulation control, so a counterfactual
    target can never diverge from the factual one for any reason other than the
    applied edit.
    """

    def __init__(self, scene: Scene, config: Optional[PropagationConfig] = None):
        self.scene = scene
        self.config = config or PropagationConfig()
        self.blockers = build_blockers(scene)

    def at(self, pts: np.ndarray, noise_rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Combined power at arbitrary points, optionally with measurement noise."""
        pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        per_source = [source_power(s, pts, self.blockers, self.config) for s in self.scene.sources]
        field = combine(per_source)
        if noise_rng is not None and self.scene.noise_std_db > 0:
            field = field + noise_rng.normal(0.0, self.scene.noise_std_db, size=field.shape)
        return field

    def dense(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Noise-free field on the 0.1 m grid: (xs, ys, field[y, x])."""
        bounds = self.scene.bounds
        step = self.config.dense_spacing_m
        xs = np.arange(bounds.x0 + 0.5 * step, bounds.x1, step)
        ys = np.arange(bounds.y0 + 0.5 * step, bounds.y1, step)
        gx, gy = np.meshgrid(xs, ys)
        pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
        field = self.at(pts).reshape(len(ys), len(xs))
        return xs, ys, field

    def raster(self, res: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Dense field resampled onto the ``res`` x ``res`` evaluation grid."""
        res = res or self.config.eval_raster
        xs, ys, dense = self.dense()
        bounds = self.scene.bounds
        qx = bounds.x0 + (np.arange(res) + 0.5) * (bounds.width / res)
        qy = bounds.y0 + (np.arange(res) + 0.5) * (bounds.height / res)
        out = _bilinear(dense, xs, ys, qx, qy)
        return qx, qy, out

    def clipped(self, field: np.ndarray) -> np.ndarray:
        lo, hi = self.config.field_clip_dbm
        return np.clip(field, lo, hi)

    def breakdown(self, x: float, y: float) -> Dict[str, object]:
        """Decomposition of the field at one point into a distance term and the
        structures crossed. Used by the explanatory question programs and by the
        causal-attribution answers.
        """
        pt = np.array([[float(x), float(y)]])
        d0 = self.config.reference_distance_m
        entries = []
        for src in self.scene.sources:
            dist = float(max(np.linalg.norm(np.array(src.position) - pt[0]), d0))
            distance_loss = 10.0 * src.path_loss_exponent * np.log10(dist / d0)
            crossed = []
            for b in self.blockers:
                if b.attenuation_db <= 0.0:
                    continue
                if b.kind == "object":
                    hit = any(bool(_crosses(src.position, pt, e)[0]) for e in _rect_edges(b.segment))
                else:
                    hit = bool(_crosses(src.position, pt, b.segment)[0])
                if hit:
                    crossed.append(
                        {"id": b.entity_id, "kind": b.kind, "material": b.material,
                         "attenuation_db": b.attenuation_db}
                    )
            structure_db = sum(c["attenuation_db"] for c in crossed)
            entries.append(
                {
                    "source_id": src.source_id,
                    "distance_m": dist,
                    "distance_loss_db": float(distance_loss),
                    "structure_loss_db": float(structure_db),
                    "crossed": crossed,
                    "received_dbm": float(src.power_dbm - distance_loss - structure_db),
                }
            )
        combined = float(combine([np.array([e["received_dbm"]]) for e in entries])[0])
        dominant = max(entries, key=lambda e: e["received_dbm"])
        total_loss = dominant["distance_loss_db"] + dominant["structure_loss_db"]
        return {
            "rssi_dbm": combined,
            "per_source": entries,
            "dominant_source": dominant["source_id"],
            "distance_fraction": dominant["distance_loss_db"] / total_loss if total_loss > 0 else 1.0,
            "structure_fraction": dominant["structure_loss_db"] / total_loss if total_loss > 0 else 0.0,
        }


def _bilinear(values: np.ndarray, xs: np.ndarray, ys: np.ndarray, qx: np.ndarray, qy: np.ndarray) -> np.ndarray:
    """Bilinear resampling of a regular grid onto another regular grid."""
    ix = np.clip(np.searchsorted(xs, qx) - 1, 0, len(xs) - 2)
    iy = np.clip(np.searchsorted(ys, qy) - 1, 0, len(ys) - 2)
    tx = np.clip((qx - xs[ix]) / np.maximum(xs[ix + 1] - xs[ix], 1e-9), 0.0, 1.0)
    ty = np.clip((qy - ys[iy]) / np.maximum(ys[iy + 1] - ys[iy], 1e-9), 0.0, 1.0)

    v00 = values[np.ix_(iy, ix)]
    v01 = values[np.ix_(iy, ix + 1)]
    v10 = values[np.ix_(iy + 1, ix)]
    v11 = values[np.ix_(iy + 1, ix + 1)]
    tx = tx[None, :]
    ty = ty[:, None]
    return (1 - ty) * ((1 - tx) * v00 + tx * v01) + ty * ((1 - tx) * v10 + tx * v11)


def valid_mask(scene: Scene, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Cells inside the floorplan. Everything outside is masked out of the
    reconstruction losses and of every field statistic."""
    gx, gy = np.meshgrid(xs, ys)
    mask = np.zeros(gx.shape, dtype=bool)
    for room in scene.rooms.values():
        r = room.rect
        mask |= (gx >= r.x0) & (gx <= r.x1) & (gy >= r.y0) & (gy <= r.y1)
    return mask


def room_masks(scene: Scene, xs: np.ndarray, ys: np.ndarray) -> Dict[str, np.ndarray]:
    gx, gy = np.meshgrid(xs, ys)
    out = {}
    for name, room in scene.rooms.items():
        r = room.rect
        out[name] = (gx >= r.x0) & (gx <= r.x1) & (gy >= r.y0) & (gy <= r.y1)
    return out
