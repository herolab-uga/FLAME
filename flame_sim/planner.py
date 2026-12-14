"""Low-level planner.

The policy chooses a region; everything geometric below that decision is
deterministic and is handled here. Given a region support, the planner samples
collision-free candidate points inside it, rejects any point within the obstacle
clearance, keeps the reachable candidate with the largest posterior variance,
computes a grid path with A* and smooths it before execution.

Once the robot arrives, sampling inside the region continues greedily at the
locations of maximum uncertainty, which is also the acquisition function of the
global greedy baseline; the two policies differ only in whether the region is
chosen by the model or by global uncertainty.
"""

from __future__ import annotations

import heapq
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import SensingConfig
from .geometry import Point, Rect
from .occupancy import OccupancyGrid, free_points_in

Cell = Tuple[int, int]

_NEIGHBOURS = (
    (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
    (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2)),
)


def astar(grid: OccupancyGrid, start: Cell, goal: Cell) -> Optional[List[Cell]]:
    """Shortest collision-free path on the traversability grid, or None."""
    if not (grid.in_bounds(*start) and grid.in_bounds(*goal)):
        return None
    if not grid.free[start] or not grid.free[goal]:
        return None

    def heuristic(cell: Cell) -> float:
        return math.hypot(cell[0] - goal[0], cell[1] - goal[1])

    open_set: List[Tuple[float, Cell]] = [(heuristic(start), start)]
    came: Dict[Cell, Cell] = {}
    cost: Dict[Cell, float] = {start: 0.0}
    visited = set()

    while open_set:
        _, current = heapq.heappop(open_set)
        if current == goal:
            path = [current]
            while current in came:
                current = came[current]
                path.append(current)
            return path[::-1]
        if current in visited:
            continue
        visited.add(current)

        for di, dj, step in _NEIGHBOURS:
            nxt = (current[0] + di, current[1] + dj)
            if not grid.in_bounds(*nxt) or not grid.free[nxt]:
                continue
            if di and dj and not (grid.free[current[0] + di, current[1]] and grid.free[current[0], current[1] + dj]):
                continue                                  # no corner cutting
            new_cost = cost[current] + step
            if new_cost < cost.get(nxt, math.inf):
                cost[nxt] = new_cost
                came[nxt] = current
                heapq.heappush(open_set, (new_cost + heuristic(nxt), nxt))
    return None


def line_of_sight(grid: OccupancyGrid, a: Cell, b: Cell) -> bool:
    steps = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) + 1
    for k in range(steps + 1):
        t = k / steps
        i = int(round(a[0] + t * (b[0] - a[0])))
        j = int(round(a[1] + t * (b[1] - a[1])))
        if not grid.in_bounds(i, j) or not grid.free[i, j]:
            return False
    return True


def smooth(grid: OccupancyGrid, path: Sequence[Cell]) -> List[Cell]:
    """Shortcut a grid path to the waypoints the controller actually needs."""
    if len(path) <= 2:
        return list(path)
    out = [path[0]]
    anchor = 0
    for k in range(2, len(path)):
        if not line_of_sight(grid, path[anchor], path[k]):
            out.append(path[k - 1])
            anchor = k - 1
    out.append(path[-1])
    return out


def clearance_ok(grid: OccupancyGrid, cell: Cell, clearance_m: float) -> bool:
    """Reject points closer than the clearance to any occupied cell."""
    radius = int(round(clearance_m / grid.resolution))
    i, j = cell
    lo_i, hi_i = max(0, i - radius), min(grid.shape[0], i + radius + 1)
    lo_j, hi_j = max(0, j - radius), min(grid.shape[1], j + radius + 1)
    return not grid.occupied[lo_i:hi_i, lo_j:hi_j].any()


def select_measurement_point(
    grid: OccupancyGrid,
    support: Rect,
    variance: Callable[[np.ndarray], np.ndarray],
    reach: Optional[np.ndarray] = None,
    config: Optional[SensingConfig] = None,
    exclude: Sequence[Point] = (),
    exclusion_radius_m: float = 0.4,
) -> Optional[Point]:
    """Reachable point of maximum posterior variance inside a region support.

    ``variance`` maps candidate points to their posterior variance; passing the
    GP query directly avoids rasterising the belief inside the sensing loop.
    """
    config = config or SensingConfig()
    candidates = free_points_in(grid, support, reach)
    if len(candidates) == 0:
        return None

    cells = [grid.to_cell(x, y) for x, y in candidates]
    keep = [k for k, cell in enumerate(cells) if clearance_ok(grid, cell, config.obstacle_clearance_m)]
    if not keep:
        keep = list(range(len(candidates)))          # fall back to the free set
    candidates = candidates[keep]

    if exclude:
        visited = np.asarray(exclude, dtype=np.float64)
        distance = np.linalg.norm(candidates[:, None, :] - visited[None, :, :], axis=2).min(axis=1)
        far = distance > exclusion_radius_m
        if far.any():
            candidates = candidates[far]

    values = np.asarray(variance(candidates), dtype=np.float64)
    return tuple(candidates[int(np.argmax(values))])


def _sample_raster(values: np.ndarray, xs: np.ndarray, ys: np.ndarray, points: np.ndarray) -> np.ndarray:
    jx = np.clip(np.searchsorted(xs, points[:, 0]) - 1, 0, len(xs) - 1)
    iy = np.clip(np.searchsorted(ys, points[:, 1]) - 1, 0, len(ys) - 1)
    return values[iy, jx]


def plan_path(grid: OccupancyGrid, start: Point, goal: Point) -> Optional[List[Point]]:
    """World-frame waypoints from ``start`` to ``goal``."""
    start_cell = grid.nearest_free(*start)
    goal_cell = grid.nearest_free(*goal)
    if start_cell is None or goal_cell is None:
        return None
    cells = astar(grid, start_cell, goal_cell)
    if cells is None:
        return None
    return [grid.to_world(i, j) for i, j in smooth(grid, cells)]


def path_length(waypoints: Sequence[Point]) -> float:
    return sum(math.dist(waypoints[k], waypoints[k + 1]) for k in range(len(waypoints) - 1))


def sample_along(waypoints: Sequence[Point], spacing: float) -> List[Point]:
    """Points spaced along a polyline, which is where RSSI is recorded while the
    robot drives. With the default speed and sampling rate the spacing is about
    0.11 m; the GP then thins it to 0.15 m."""
    if len(waypoints) < 2:
        return list(waypoints)
    out: List[Point] = [tuple(waypoints[0])]
    carry = 0.0
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        segment = math.dist(a, b)
        if segment <= 1e-9:
            continue
        travelled = spacing - carry
        while travelled < segment:
            t = travelled / segment
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
            travelled += spacing
        carry = segment - (travelled - spacing)
    if math.dist(out[-1], waypoints[-1]) > 1e-6:
        out.append(tuple(waypoints[-1]))
    return out


def greedy_information_gain_target(
    grid: OccupancyGrid,
    variance: Callable[[np.ndarray], np.ndarray],
    reach: Optional[np.ndarray],
    supports: Dict[str, Rect],
    config: Optional[SensingConfig] = None,
) -> Optional[Tuple[str, Point]]:
    """Global greedy baseline: the highest-variance reachable point anywhere.

    Used both as the sensing-policy baseline and as the in-region sampler once a
    region has been selected.
    """
    best: Optional[Tuple[str, Point]] = None
    best_value = -np.inf
    for region_id, support in supports.items():
        point = select_measurement_point(grid, support, variance, reach, config)
        if point is None:
            continue
        value = float(np.asarray(variance(np.array([point])))[0])
        if value > best_value:
            best, best_value = (region_id, point), value
    return best
