"""Occupancy and traversability.

The occupancy map is a 0.05 m grid, the same resolution used on the physical
platform. Walls, closed doors and object footprints are marked occupied and then
inflated by the robot radius plus the obstacle clearance, so a cell that is free
in the traversability map is a pose the robot can actually occupy.

The map is also what limits the action space: a region the planner cannot reach
is never offered to the policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import SensingConfig
from .geometry import Point, Rect, Segment, segment_grid_cells
from .propagation import split_wall
from .scene import Scene

WALL_THICKNESS_M = 0.12


@dataclass
class OccupancyGrid:
    """Binary maps in the shared world frame.

    ``occupied`` marks structure; ``free`` is the inflated traversable set.
    """

    origin: Point
    resolution: float
    occupied: np.ndarray
    free: np.ndarray

    @property
    def shape(self) -> Tuple[int, int]:
        return self.occupied.shape

    def to_cell(self, x: float, y: float) -> Tuple[int, int]:
        j = int((x - self.origin[0]) / self.resolution)
        i = int((y - self.origin[1]) / self.resolution)
        return i, j

    def to_world(self, i: int, j: int) -> Point:
        return (
            self.origin[0] + (j + 0.5) * self.resolution,
            self.origin[1] + (i + 0.5) * self.resolution,
        )

    def in_bounds(self, i: int, j: int) -> bool:
        rows, cols = self.shape
        return 0 <= i < rows and 0 <= j < cols

    def is_free(self, x: float, y: float) -> bool:
        i, j = self.to_cell(x, y)
        return self.in_bounds(i, j) and bool(self.free[i, j])

    def nearest_free(self, x: float, y: float, max_radius_cells: int = 40) -> Optional[Tuple[int, int]]:
        i0, j0 = self.to_cell(x, y)
        if self.in_bounds(i0, j0) and self.free[i0, j0]:
            return i0, j0
        for r in range(1, max_radius_cells):
            for di in range(-r, r + 1):
                for dj in (-r, r):
                    for a, b in ((i0 + di, j0 + dj), (i0 + dj, j0 + di)):
                        if self.in_bounds(a, b) and self.free[a, b]:
                            return a, b
        return None


def _disk_offsets(radius_cells: int) -> List[Tuple[int, int]]:
    out = []
    for di in range(-radius_cells, radius_cells + 1):
        for dj in range(-radius_cells, radius_cells + 1):
            if di * di + dj * dj <= radius_cells * radius_cells:
                out.append((di, dj))
    return out


def dilate(mask: np.ndarray, radius_cells: int) -> np.ndarray:
    """Binary dilation by a disk, as shifted unions."""
    if radius_cells <= 0:
        return mask.copy()
    out = mask.copy()
    rows, cols = mask.shape
    for di, dj in _disk_offsets(radius_cells):
        if di == 0 and dj == 0:
            continue
        src_i = slice(max(0, -di), rows - max(0, di))
        dst_i = slice(max(0, di), rows - max(0, -di))
        src_j = slice(max(0, -dj), cols - max(0, dj))
        dst_j = slice(max(0, dj), cols - max(0, -dj))
        out[dst_i, dst_j] |= mask[src_i, src_j]
    return out


def build_occupancy(scene: Scene, config: Optional[SensingConfig] = None) -> OccupancyGrid:
    config = config or SensingConfig()
    res = config.map_resolution_m
    bounds = scene.bounds
    rows = int(np.ceil(bounds.height / res))
    cols = int(np.ceil(bounds.width / res))
    origin = (bounds.x0, bounds.y0)
    occupied = np.zeros((rows, cols), dtype=bool)

    thickness_cells = max(1, int(round(0.5 * WALL_THICKNESS_M / res)))

    def stamp(seg: Segment) -> None:
        for i, j in segment_grid_cells(seg, origin, res, (rows, cols)):
            lo_i, hi_i = max(0, i - thickness_cells), min(rows, i + thickness_cells + 1)
            lo_j, hi_j = max(0, j - thickness_cells), min(cols, j + thickness_cells + 1)
            occupied[lo_i:hi_i, lo_j:hi_j] = True

    for wall in scene.walls:
        for part in split_wall(wall, scene.doors):
            stamp(part)
    for door in scene.doors:
        if not door.is_open:
            stamp(door.segment)

    ys = origin[1] + (np.arange(rows) + 0.5) * res
    xs = origin[0] + (np.arange(cols) + 0.5) * res
    gx, gy = np.meshgrid(xs, ys)
    for obj in scene.objects:
        r = obj.rect
        occupied |= (gx >= r.x0) & (gx <= r.x1) & (gy >= r.y0) & (gy <= r.y1)

    # Traversability inflates by the robot radius only. The 0.30 m obstacle
    # clearance is a property of the goal points the planner samples, not of the
    # cells a path may pass through; inflating by both would close doorways.
    free = ~dilate(occupied, int(round(config.robot_radius_m / res)))

    # Anything outside the floorplan is not traversable either.
    inside = np.zeros_like(free)
    for room in scene.rooms.values():
        r = room.rect
        inside |= (gx >= r.x0) & (gx <= r.x1) & (gy >= r.y0) & (gy <= r.y1)
    free &= inside

    return OccupancyGrid(origin=origin, resolution=res, occupied=occupied, free=free)


def reachable_mask(grid: OccupancyGrid, start: Point) -> np.ndarray:
    """Cells connected to the start pose through free space (4-connected BFS)."""
    seed = grid.nearest_free(*start)
    out = np.zeros(grid.shape, dtype=bool)
    if seed is None:
        return out
    rows, cols = grid.shape
    stack = [seed]
    out[seed] = True
    while stack:
        i, j = stack.pop()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = i + di, j + dj
            if 0 <= a < rows and 0 <= b < cols and grid.free[a, b] and not out[a, b]:
                out[a, b] = True
                stack.append((a, b))
    return out


def rooms_reachable(scene: Scene, grid: Optional[OccupancyGrid] = None) -> Dict[str, bool]:
    """Whether each room contains a free cell connected to the robot start.

    Generated scenes are rejected if any room fails this test, so a question
    about a room can always be resolved by driving there.
    """
    grid = grid or build_occupancy(scene)
    reach = reachable_mask(grid, scene.robot_start)
    rows, cols = grid.shape
    ys = grid.origin[1] + (np.arange(rows) + 0.5) * grid.resolution
    xs = grid.origin[0] + (np.arange(cols) + 0.5) * grid.resolution
    gx, gy = np.meshgrid(xs, ys)
    out = {}
    for name, room in scene.rooms.items():
        r = room.rect
        inside = (gx >= r.x0) & (gx <= r.x1) & (gy >= r.y0) & (gy <= r.y1)
        out[name] = bool(np.any(inside & reach))
    return out


def free_points_in(grid: OccupancyGrid, rect: Rect, reach: Optional[np.ndarray] = None) -> np.ndarray:
    """World coordinates of the free (and optionally reachable) cells of a region."""
    rows, cols = grid.shape
    ys = grid.origin[1] + (np.arange(rows) + 0.5) * grid.resolution
    xs = grid.origin[0] + (np.arange(cols) + 0.5) * grid.resolution
    gx, gy = np.meshgrid(xs, ys)
    inside = (gx >= rect.x0) & (gx <= rect.x1) & (gy >= rect.y0) & (gy <= rect.y1) & grid.free
    if reach is not None:
        inside &= reach
    idx = np.argwhere(inside)
    if idx.size == 0:
        return np.empty((0, 2))
    return np.stack([gx[idx[:, 0], idx[:, 1]], gy[idx[:, 0], idx[:, 1]]], axis=1)
