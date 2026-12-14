"""Planar geometry helpers shared by the layout generator, the renderer and the
occupancy map.

Everything is expressed in the shared world frame W (metres). Rooms and object
footprints are axis-aligned rectangles, walls and doors are segments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

Point = Tuple[float, float]
Segment = Tuple[Point, Point]

EPS = 1e-9


@dataclass(frozen=True)
class Rect:
    """Axis-aligned rectangle, stored by its lower-left and upper-right corner."""

    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError(f"degenerate rectangle: {self}")

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def centroid(self) -> Point:
        return (0.5 * (self.x0 + self.x1), 0.5 * (self.y0 + self.y1))

    @property
    def corners(self) -> List[Point]:
        return [(self.x0, self.y0), (self.x1, self.y0), (self.x1, self.y1), (self.x0, self.y1)]

    def contains(self, x: float, y: float, pad: float = 0.0) -> bool:
        return (self.x0 - pad <= x <= self.x1 + pad) and (self.y0 - pad <= y <= self.y1 + pad)

    def inset(self, d: float) -> "Rect":
        cx, cy = self.centroid
        x0, x1 = min(self.x0 + d, cx), max(self.x1 - d, cx)
        y0, y1 = min(self.y0 + d, cy), max(self.y1 - d, cy)
        return Rect(x0, y0, x1, y1)

    def edges(self) -> List[Segment]:
        c = self.corners
        return [(c[0], c[1]), (c[1], c[2]), (c[2], c[3]), (c[3], c[0])]

    def as_tuple(self) -> Tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)


def rect_overlap(a: Rect, b: Rect, pad: float = 0.0) -> bool:
    return not (
        a.x1 + pad <= b.x0
        or b.x1 + pad <= a.x0
        or a.y1 + pad <= b.y0
        or b.y1 + pad <= a.y0
    )


def rect_intersection(a: Rect, b: Rect) -> Optional[Rect]:
    x0, y0 = max(a.x0, b.x0), max(a.y0, b.y0)
    x1, y1 = min(a.x1, b.x1), min(a.y1, b.y1)
    if x1 <= x0 or y1 <= y0:
        return None
    return Rect(x0, y0, x1, y1)


def iou(a: Rect, b: Rect) -> float:
    inter = rect_intersection(a, b)
    if inter is None:
        return 0.0
    union = a.area + b.area - inter.area
    return inter.area / union if union > EPS else 0.0


def bounding_rect(rects: Sequence[Rect]) -> Rect:
    if not rects:
        raise ValueError("no rectangles")
    return Rect(
        min(r.x0 for r in rects),
        min(r.y0 for r in rects),
        max(r.x1 for r in rects),
        max(r.y1 for r in rects),
    )


def shared_edge(a: Rect, b: Rect, tol: float = 1e-6, min_length: float = 0.6) -> Optional[Segment]:
    """Return the segment two rectangles share, or None if they only touch at a
    corner or are apart. ``min_length`` filters out contacts too short to hold a
    door.
    """
    if abs(a.x1 - b.x0) <= tol or abs(b.x1 - a.x0) <= tol:
        x = a.x1 if abs(a.x1 - b.x0) <= tol else b.x1
        y0, y1 = max(a.y0, b.y0), min(a.y1, b.y1)
        if y1 - y0 >= min_length:
            return ((x, y0), (x, y1))
    if abs(a.y1 - b.y0) <= tol or abs(b.y1 - a.y0) <= tol:
        y = a.y1 if abs(a.y1 - b.y0) <= tol else b.y1
        x0, x1 = max(a.x0, b.x0), min(a.x1, b.x1)
        if x1 - x0 >= min_length:
            return ((x0, y), (x1, y))
    return None


def segment_length(seg: Segment) -> float:
    (x0, y0), (x1, y1) = seg
    return math.hypot(x1 - x0, y1 - y0)


def segment_midpoint(seg: Segment) -> Point:
    (x0, y0), (x1, y1) = seg
    return (0.5 * (x0 + x1), 0.5 * (y0 + y1))


def sub_segment(seg: Segment, centre_t: float, length: float) -> Segment:
    """Cut a sub-segment of the given length centred at parameter ``centre_t``."""
    (x0, y0), (x1, y1) = seg
    total = segment_length(seg)
    if total <= EPS:
        return seg
    half = 0.5 * min(length, total) / total
    t0 = min(max(centre_t - half, 0.0), 1.0 - 2 * half)
    t1 = t0 + 2 * half
    return (
        (x0 + t0 * (x1 - x0), y0 + t0 * (y1 - y0)),
        (x0 + t1 * (x1 - x0), y0 + t1 * (y1 - y0)),
    )


def point_segment_distance(p: Point, seg: Segment) -> float:
    (px, py), ((x0, y0), (x1, y1)) = p, seg
    dx, dy = x1 - x0, y1 - y0
    denom = dx * dx + dy * dy
    if denom <= EPS:
        return math.hypot(px - x0, py - y0)
    t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / denom))
    return math.hypot(px - (x0 + t * dx), py - (y0 + t * dy))


def _orientation(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def segments_intersect(s1: Segment, s2: Segment) -> bool:
    """Proper or improper intersection test for two closed segments."""
    p1, p2 = s1
    p3, p4 = s2
    d1, d2 = _orientation(p3, p4, p1), _orientation(p3, p4, p2)
    d3, d4 = _orientation(p1, p2, p3), _orientation(p1, p2, p4)
    if ((d1 > EPS and d2 < -EPS) or (d1 < -EPS and d2 > EPS)) and (
        (d3 > EPS and d4 < -EPS) or (d3 < -EPS and d4 > EPS)
    ):
        return True
    # Collinear touching cases.
    for d, (a, b, c) in (
        (d1, (p3, p4, p1)),
        (d2, (p3, p4, p2)),
        (d3, (p1, p2, p3)),
        (d4, (p1, p2, p4)),
    ):
        if abs(d) <= EPS and _on_segment(a, b, c):
            return True
    return False


def _on_segment(a: Point, b: Point, c: Point) -> bool:
    return (
        min(a[0], b[0]) - EPS <= c[0] <= max(a[0], b[0]) + EPS
        and min(a[1], b[1]) - EPS <= c[1] <= max(a[1], b[1]) + EPS
    )


def segment_intersects_rect(seg: Segment, rect: Rect) -> bool:
    (x0, y0), (x1, y1) = seg
    if rect.contains(x0, y0) or rect.contains(x1, y1):
        return True
    return any(segments_intersect(seg, edge) for edge in rect.edges())


def segment_grid_cells(seg: Segment, origin: Point, res: float, shape: Tuple[int, int]):
    """Rasterise a segment onto a grid, yielding (row, col) index pairs.

    Uses a step of half a cell, which is enough for the wall/door masks written
    into the occupancy map at 0.05 m resolution.
    """
    (x0, y0), (x1, y1) = seg
    n = max(2, int(math.ceil(2.0 * segment_length(seg) / max(res, EPS))))
    rows, cols = shape
    for k in range(n + 1):
        t = k / n
        x = x0 + t * (x1 - x0)
        y = y0 + t * (y1 - y0)
        j = int((x - origin[0]) / res)
        i = int((y - origin[1]) / res)
        if 0 <= i < rows and 0 <= j < cols:
            yield i, j


def farthest_point_sampling(points: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of a max-min spread subset of size ``k`` (greedy, O(nk))."""
    n = len(points)
    if k >= n:
        return np.arange(n)
    first = int(rng.integers(n))
    chosen = [first]
    dist = np.linalg.norm(points - points[first], axis=1)
    for _ in range(k - 1):
        nxt = int(np.argmax(dist))
        chosen.append(nxt)
        dist = np.minimum(dist, np.linalg.norm(points - points[nxt], axis=1))
    return np.asarray(chosen, dtype=int)


def connected_components(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """4-connected labelling of a boolean mask (iterative flood fill).

    Returns the label image (0 = background) and the number of components.
    """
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


def grid_axes(bounds: Rect, res: int) -> Tuple[np.ndarray, np.ndarray]:
    """Cell-centre axes of a ``res`` x ``res`` raster covering ``bounds``."""
    xs = bounds.x0 + (np.arange(res) + 0.5) * (bounds.width / res)
    ys = bounds.y0 + (np.arange(res) + 0.5) * (bounds.height / res)
    return xs.astype(np.float64), ys.astype(np.float64)


def polyline_length(points: Iterable[Point]) -> float:
    pts = list(points)
    return sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
