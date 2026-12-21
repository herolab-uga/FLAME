"""Incremental construction of the observed scene graph.

The same association logic runs in simulation and on the robot. In simulation
only the entities inside the current field of view and sensor range are exposed;
on the robot the observations come from the mapping and open-vocabulary
segmentation front end (see flame/realworld/graph_adapter.py). Everything after
the observation interface is shared, so the graph the policy reads is built the
same way in both settings.

Association rules:

* an observation matches an existing node when their footprints overlap by more
  than ``iou_threshold`` and their centroids lie within ``centroid_threshold``;
* when several candidates qualify, geometric overlap and semantic similarity are
  weighted equally;
* unmatched observations open provisional nodes, which become persistent only
  after ``min_observations`` sightings from at least ``min_poses`` distinct
  camera poses;
* the geometry and label of a persistent node are updated by
  confidence-weighted averaging.

Until room boundaries are known, the observed free space is partitioned into
provisional regions so that the policy always has an action space: each region
carries a stable identifier and a support polygon, and is later associated with
a persistent room node by spatial overlap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Sequence, Set, Tuple

import numpy as np

from ..scene_graph import GraphNode, SceneGraph

Point = Tuple[float, float]
Support = Tuple[float, float, float, float]


@dataclass
class Observation:
    """One projected mask observation in the world frame."""

    label: str
    kind: str                       # object | room | structure
    centroid: Point
    extent: Tuple[float, float]
    confidence: float = 1.0
    pose_id: int = 0


@dataclass
class GraphConfig:
    iou_threshold: float = 0.25
    centroid_threshold_m: float = 0.75
    min_observations: int = 3
    min_poses: int = 2
    proximity_m: float = 1.0
    min_object_footprint_m2: float = 0.15
    region_merge_overlap: float = 0.5


def _support(centroid: Point, extent: Tuple[float, float]) -> Support:
    (cx, cy), (w, h) = centroid, extent
    return (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)


def _iou(a: Support, b: Support) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _overlap_fraction(a: Support, b: Support) -> float:
    """Fraction of ``a`` covered by ``b``."""
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    area_a = max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)
    return ((x1 - x0) * (y1 - y0)) / area_a


def semantic_similarity(a: str, b: str) -> float:
    """Token overlap between two open-vocabulary labels.

    A deliberately simple stand-in for the detector's embedding similarity: the
    association rule only needs a monotone score to break ties between
    geometrically plausible candidates.
    """
    ta, tb = set(a.lower().split()), set(b.lower().split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


@dataclass
class _Track:
    node_id: str
    kind: str
    label: str
    centroid: Point
    extent: Tuple[float, float]
    confidence: float
    observations: int = 0
    poses: Set[int] = field(default_factory=set)
    persistent: bool = False
    persistent_rank: Optional[int] = None
    weight: float = 0.0             # accumulated confidence of every observation merged so far

    @property
    def support(self) -> Support:
        return _support(self.centroid, self.extent)


class IncrementalSceneGraph:
    """Accumulates observations into the graph the policy reads."""

    def __init__(self, config: Optional[GraphConfig] = None):
        self.config = config or GraphConfig()
        self._tracks: Dict[str, _Track] = {}
        self._counter = 0
        self._regions: Dict[str, Support] = {}
        self._region_to_room: Dict[str, str] = {}
        self._room_rank = 0

    # ------------------------------------------------------------ tracking --
    def integrate(self, observations: Iterable[Observation]) -> None:
        for obs in observations:
            if obs.kind == "object" and obs.extent[0] * obs.extent[1] < self.config.min_object_footprint_m2:
                continue
            track = self._match(obs)
            if track is None:
                self._open_track(obs)
            else:
                self._update_track(track, obs)

    def _match(self, obs: Observation) -> Optional[_Track]:
        best, best_score = None, 0.0
        obs_support = _support(obs.centroid, obs.extent)
        for track in self._tracks.values():
            if track.kind != obs.kind:
                continue
            overlap = _iou(obs_support, track.support)
            distance = float(np.hypot(obs.centroid[0] - track.centroid[0], obs.centroid[1] - track.centroid[1]))
            if overlap <= self.config.iou_threshold or distance > self.config.centroid_threshold_m:
                continue
            score = 0.5 * overlap + 0.5 * semantic_similarity(obs.label, track.label)
            if score > best_score:
                best, best_score = track, score
        return best

    def _open_track(self, obs: Observation) -> None:
        self._counter += 1
        prefix = {"object": "object", "room": "region", "structure": "structure"}[obs.kind]
        node_id = f"{prefix}_{self._counter:03d}"
        track = _Track(
            node_id=node_id,
            kind=obs.kind,
            label=obs.label,
            centroid=obs.centroid,
            extent=obs.extent,
            confidence=obs.confidence,
            observations=1,
            poses={obs.pose_id},
            weight=obs.confidence,
        )
        self._tracks[node_id] = track

    def _update_track(self, track: _Track, obs: Observation) -> None:
        # Confidence-weighted average over every observation merged so far: the
        # track's side carries the accumulated weight, not the confidence of the
        # latest state, so a new sighting does not count as much as all
        # earlier ones together.
        w_old, w_new = track.weight, obs.confidence
        total = max(w_old + w_new, 1e-6)
        track.centroid = (
            (w_old * track.centroid[0] + w_new * obs.centroid[0]) / total,
            (w_old * track.centroid[1] + w_new * obs.centroid[1]) / total,
        )
        track.extent = (
            (w_old * track.extent[0] + w_new * obs.extent[0]) / total,
            (w_old * track.extent[1] + w_new * obs.extent[1]) / total,
        )
        if obs.confidence > track.confidence:
            track.label = obs.label
        track.confidence = min(1.0, 0.5 * (track.confidence + obs.confidence) + 0.1)
        track.weight = total
        track.observations += 1
        track.poses.add(obs.pose_id)
        if track.observations >= self.config.min_observations and len(track.poses) >= self.config.min_poses:
            if not track.persistent:
                track.persistent = True
                if track.kind == "room":
                    # Mapped rooms are numbered in the order they are
                    # discovered. This identifier is what the policy navigates
                    # to and what a question refers to; it carries no
                    # information about rooms that have not been observed.
                    self._room_rank += 1
                    track.persistent_rank = self._room_rank

    # ------------------------------------------------------------- regions --
    def update_regions(
        self,
        observed_free: np.ndarray,
        origin: Point,
        resolution: float,
        boundaries: Optional[np.ndarray] = None,
    ) -> None:
        """Partition the currently observed free space into spatial regions.

        ``boundaries`` marks the cells where the free space is cut, the observed
        doorways: one region per room-sized piece of observed space rather than
        one for everything the robot has seen. Regions are recomputed from the
        current map and matched to the previous ones by overlap, so identifiers
        stay stable while the extents grow with exploration.
        """
        mask = observed_free if boundaries is None else observed_free & ~boundaries
        labels, count = _label_components(mask)
        supports = []
        for label in range(1, count + 1):
            cells = np.argwhere(labels == label)
            if len(cells) < 4:
                continue
            ys = origin[1] + (cells[:, 0] + 0.5) * resolution
            xs = origin[0] + (cells[:, 1] + 0.5) * resolution
            supports.append((len(cells), (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))))
        # Largest pieces claim identifiers first, and each previous identifier
        # is reused at most once: two pieces must never share an id, or one of
        # them would silently overwrite the other.
        new_regions: Dict[str, Support] = {}
        for _, support in sorted(supports, key=lambda item: -item[0]):
            new_regions[self._region_id(support, claimed=new_regions)] = support
        self._regions = new_regions

    def _region_id(self, support: Support, claimed: Optional[Dict[str, Support]] = None) -> str:
        """Reuse the identifier of the previous region this one mostly covers."""
        best, best_overlap = None, 0.0
        for region_id, previous in self._regions.items():
            if claimed and region_id in claimed:
                continue
            overlap = _overlap_fraction(previous, support)
            if overlap >= self.config.region_merge_overlap and overlap > best_overlap:
                best, best_overlap = region_id, overlap
        if best is not None:
            return best
        self._counter += 1
        return f"region_{self._counter:03d}"

    def associate_rooms(self, rooms: Dict[str, Support]) -> None:
        """Bind provisional regions to persistent room nodes by spatial overlap."""
        for region_id, support in self._regions.items():
            for room_id, room_support in rooms.items():
                if _overlap_fraction(support, room_support) >= self.config.region_merge_overlap:
                    self._region_to_room[region_id] = room_id
                    break

    # --------------------------------------------------------------- graph --
    def graph(self, source_hypotheses: Sequence[Tuple[Point, float]] = ()) -> SceneGraph:
        graph = SceneGraph()

        rooms: Dict[str, Support] = {}
        self._names = {}
        for track in sorted(self._tracks.values(), key=lambda t: t.persistent_rank or 0):
            if track.kind != "room" or not track.persistent:
                continue
            node_id = f"Room_{track.persistent_rank}"
            self._names[track.node_id] = node_id
            rooms[node_id] = track.support
            graph.add_node(
                GraphNode(
                    node_id=node_id,
                    kind="room",
                    label=track.label,
                    centroid=track.centroid,
                    extent=track.extent,
                    observations=track.observations,
                    confidence=track.confidence,
                )
            )

        # A provisional region that a mapped room now covers is retired; the
        # room node supersedes it, and emitting both would offer the policy the
        # same place under two identifiers.
        self.associate_rooms(rooms)
        for region_id, support in self._regions.items():
            if self._region_to_room.get(region_id) in rooms:
                continue
            cx, cy = 0.5 * (support[0] + support[2]), 0.5 * (support[1] + support[3])
            graph.add_node(
                GraphNode(
                    node_id=region_id,
                    kind="room",
                    label="unlabelled region",
                    centroid=(cx, cy),
                    extent=(support[2] - support[0], support[3] - support[1]),
                    observations=1,
                    provisional=True,
                )
            )
            rooms[region_id] = support

        for track in self._tracks.values():
            if track.kind != "object" or not track.persistent:
                continue
            graph.add_node(
                GraphNode(
                    node_id=track.node_id,
                    kind="object",
                    label=track.label,
                    centroid=track.centroid,
                    extent=track.extent,
                    observations=track.observations,
                    confidence=track.confidence,
                )
            )
            host = _containing(track.support, rooms)
            if host:
                graph.add_edge(track.node_id, host, "containment")

        for k, (position, strength) in enumerate(source_hypotheses):
            node_id = f"source_hypothesis_{k + 1}"
            graph.add_node(
                GraphNode(
                    node_id=node_id,
                    kind="source",
                    label="source hypothesis",
                    centroid=position,
                    extent=(0.2, 0.2),
                    observations=1,
                    attributes={"strength_dbm": float(strength)},
                )
            )
            host = _containing(_support(position, (0.2, 0.2)), rooms)
            if host:
                graph.add_edge(node_id, host, "containment")

        _add_structural_edges(graph, rooms)
        _add_proximity_edges(graph, self.config.proximity_m)
        return graph

    @property
    def region_supports(self) -> Dict[str, Support]:
        return dict(self._regions)

    def observed_room_supports(self) -> Dict[str, Support]:
        """Supports of the persistent room nodes, keyed by their observed
        identifier. Used to associate an observed region with the region a
        deterministic program is evaluated on."""
        return {
            f"Room_{track.persistent_rank}": track.support
            for track in self._tracks.values()
            if track.kind == "room" and track.persistent
        }


def _containing(support: Support, rooms: Dict[str, Support]) -> Optional[str]:
    best, best_overlap = None, 0.0
    for room_id, room_support in rooms.items():
        overlap = _overlap_fraction(support, room_support)
        if overlap > best_overlap:
            best, best_overlap = room_id, overlap
    return best if best_overlap > 0.0 else None


def _add_structural_edges(graph: SceneGraph, rooms: Dict[str, Support], tolerance: float = 0.35) -> None:
    """Adjacency between regions that share a structural boundary."""
    ids = sorted(rooms)
    for i, a in enumerate(ids):
        ax0, ay0, ax1, ay1 = rooms[a]
        for b in ids[i + 1:]:
            bx0, by0, bx1, by1 = rooms[b]
            touch_x = min(abs(ax1 - bx0), abs(bx1 - ax0)) <= tolerance
            touch_y = min(abs(ay1 - by0), abs(by1 - ay0)) <= tolerance
            overlap_y = min(ay1, by1) - max(ay0, by0) > 0.5
            overlap_x = min(ax1, bx1) - max(ax0, bx0) > 0.5
            if (touch_x and overlap_y) or (touch_y and overlap_x):
                graph.add_edge(a, b, "adjacency")


def _add_proximity_edges(graph: SceneGraph, radius: float) -> None:
    objects = graph.of_kind("object")
    for i, a in enumerate(objects):
        for b in objects[i + 1:]:
            if np.hypot(a.centroid[0] - b.centroid[0], a.centroid[1] - b.centroid[1]) < radius:
                graph.add_edge(a.node_id, b.node_id, "proximity")


def _label_components(mask: np.ndarray) -> Tuple[np.ndarray, int]:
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
