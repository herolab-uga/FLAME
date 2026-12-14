"""Turning a data plane into the tensors the memory consumes.

One sample carries the two posterior channels at the encoder resolution, the
graph with its relations, and one entry per support giving the field cells it
covers, the graph nodes it overlaps, and its typed descriptor.

Normalisation constants are fixed rather than estimated per batch, so a model
trained on simulated planes reads a physically measured plane on the same scale.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..data_plane import DataPlane, FieldBelief, RobotState, SourceHypothesis
from ..raster import resample_field
from ..scene_graph import RELATIONS, SceneGraph
from .encoders import GEOMETRY_DIM, LABEL_DIM, EncoderConfig, FieldEncoder, LabelEmbedding
from .memory import DESCRIPTOR_DIM, MemoryBatch
from .supports import Support, SupportConfig, build_supports, pool_to

# Physical scales used to standardise the encoder input and the descriptors.
# The field is expressed in dBm over a bounded range and the log variance in
# nepers, so fixed constants are well defined and transfer across environments.
FIELD_MEAN_DBM = -60.0
FIELD_SCALE_DB = 20.0
LOG_VARIANCE_MEAN = 1.5
LOG_VARIANCE_SCALE = 2.0
MAP_SCALE_M = 20.0

NODE_KIND_INDEX = {"room": 0, "object": 1, "source": 2}
RELATION_INDEX = {name: i + 1 for i, name in enumerate(RELATIONS)}   # 0 means no edge


def standardise_channels(belief: FieldBelief, epsilon: float = 1e-6) -> np.ndarray:
    channels = belief.channels(epsilon)
    out = np.empty_like(channels)
    out[0] = (channels[0] - FIELD_MEAN_DBM) / FIELD_SCALE_DB
    out[1] = (channels[1] - LOG_VARIANCE_MEAN) / LOG_VARIANCE_SCALE
    return out


def load_plane(path: str) -> Tuple[DataPlane, int]:
    """Read a stored plane back into a ``DataPlane``."""
    with np.load(path, allow_pickle=False) as payload:
        belief = FieldBelief(
            xs=payload["xs"],
            ys=payload["ys"],
            mean=payload["mean"].astype(np.float64),
            variance=payload["variance"].astype(np.float64),
            valid=payload["valid"],
        )
        graph = SceneGraph.from_json(json.loads(str(payload["graph"])))
        robot = json.loads(str(payload["robot"]))
        sources = json.loads(str(payload["sources"]))
        budget = int(payload["budget"])

    plane = DataPlane(
        graph=graph,
        belief=belief,
        robot=RobotState(
            x=robot["x"], y=robot["y"], theta=robot["theta"],
            remaining_steps=robot["remaining_steps"],
            travelled_m=robot.get("travelled_m", 0.0),
            measurements=robot.get("measurements", 0),
        ),
        sources=[
            SourceHypothesis(position=tuple(s["position"]), strength_dbm=s["strength_dbm"],
                             region=s.get("region"))
            for s in sources
        ],
    )
    return plane, budget


@dataclass
class MemorySample:
    """Per-plane tensors, before padding."""

    field: torch.Tensor
    field_coordinates: torch.Tensor
    query_coordinates: torch.Tensor
    node_labels: torch.Tensor
    node_geometry: torch.Tensor
    node_kinds: torch.Tensor
    node_relations: torch.Tensor
    support_cells: torch.Tensor
    support_nodes: torch.Tensor
    descriptors: torch.Tensor
    token_types: torch.Tensor
    parents: torch.Tensor
    areas: torch.Tensor
    target: torch.Tensor
    target_mask: torch.Tensor
    supports: List[Support]


def build_memory_sample(
    plane: DataPlane,
    label_embedder: LabelEmbedding,
    encoder_config: Optional[EncoderConfig] = None,
    support_config: Optional[SupportConfig] = None,
    target_resolution: int = 128,
) -> MemorySample:
    encoder_config = encoder_config or EncoderConfig()
    belief = plane.belief
    if belief.shape[0] != encoder_config.field_input:
        belief = resample_field(belief, encoder_config.field_input)
        plane = DataPlane(graph=plane.graph, belief=belief, robot=plane.robot,
                          sources=plane.sources, occupancy=None, metadata=plane.metadata)

    supports = build_supports(plane, support_config)
    channels = standardise_channels(belief)

    feature_h, feature_w = FieldEncoder.feature_shape(encoder_config.field_input, encoder_config)
    field_coordinates = _cell_coordinates(belief, feature_h, feature_w)
    query_coordinates = _cell_coordinates(belief, target_resolution, target_resolution)

    nodes = sorted(plane.graph.nodes.values(), key=lambda n: n.node_id)
    node_index = {node.node_id: i for i, node in enumerate(nodes)}
    labels = label_embedder([n.label for n in nodes]) if nodes else torch.zeros(0, LABEL_DIM)
    geometry = torch.tensor(
        [_node_geometry(node, belief) for node in nodes], dtype=torch.float32
    ).reshape(len(nodes), GEOMETRY_DIM)
    kinds = torch.tensor([NODE_KIND_INDEX.get(n.kind, 0) for n in nodes], dtype=torch.long)

    relations = torch.zeros(len(nodes), len(nodes), dtype=torch.long)
    for edge in plane.graph.edges:
        if edge.source in node_index and edge.target in node_index:
            i, j = node_index[edge.source], node_index[edge.target]
            relations[i, j] = RELATION_INDEX[edge.relation]
            relations[j, i] = RELATION_INDEX[edge.relation]

    support_cells = torch.stack([
        torch.from_numpy(pool_to(s.mask, (feature_h, feature_w)).reshape(-1)) for s in supports
    ]) if supports else torch.zeros(0, feature_h * feature_w, dtype=torch.bool)

    support_nodes = torch.zeros(len(supports), len(nodes), dtype=torch.bool)
    for k, support in enumerate(supports):
        for i, node in enumerate(nodes):
            if _overlaps(support.rect, node.support):
                support_nodes[k, i] = True

    descriptors = torch.tensor(
        [_descriptor(s, belief) for s in supports], dtype=torch.float32
    ).reshape(len(supports), DESCRIPTOR_DIM)
    token_types = torch.tensor([s.type_index for s in supports], dtype=torch.long)
    parents = torch.tensor([s.parent for s in supports], dtype=torch.long)
    areas = torch.tensor([s.area for s in supports], dtype=torch.float32)

    target_belief = resample_field(belief, target_resolution) if belief.shape[0] != target_resolution else belief
    target = torch.from_numpy(standardise_channels(target_belief)).float()
    target_mask = torch.from_numpy(target_belief.valid.copy())

    return MemorySample(
        field=torch.from_numpy(channels).float(),
        field_coordinates=field_coordinates,
        query_coordinates=query_coordinates,
        node_labels=labels.float(),
        node_geometry=geometry,
        node_kinds=kinds,
        node_relations=relations,
        support_cells=support_cells,
        support_nodes=support_nodes,
        descriptors=descriptors,
        token_types=token_types,
        parents=parents,
        areas=areas,
        target=target,
        target_mask=target_mask,
        supports=supports,
    )


def _cell_coordinates(belief: FieldBelief, rows: int, cols: int) -> torch.Tensor:
    x0, y0, x1, y1 = belief.bounds
    xs = np.linspace(x0, x1, cols)
    ys = np.linspace(y0, y1, rows)
    gx, gy = np.meshgrid(xs, ys)
    coordinates = np.stack([gx, gy], axis=-1) / MAP_SCALE_M
    return torch.from_numpy(coordinates).float()


def _node_geometry(node, belief: FieldBelief) -> List[float]:
    x0, y0, x1, y1 = belief.bounds
    width = max(x1 - x0, 1e-6)
    height = max(y1 - y0, 1e-6)
    return [
        (node.centroid[0] - x0) / width,
        (node.centroid[1] - y0) / height,
        node.extent[0] / width,
        node.extent[1] / height,
        node.area / (width * height),
        float(np.log1p(node.observations)) / 5.0,
        float(node.confidence),
        float(node.provisional),
    ]


def _descriptor(support: Support, belief: FieldBelief) -> List[float]:
    x0, y0, x1, y1 = belief.bounds
    width = max(x1 - x0, 1e-6)
    height = max(y1 - y0, 1e-6)
    cx, cy = support.centroid
    w, h = support.extent
    stats = support.statistics
    return [
        (cx - x0) / width,
        (cy - y0) / height,
        w / width,
        h / height,
        support.area / (width * height),
        (stats.get("mean", 0.0) - FIELD_MEAN_DBM) / FIELD_SCALE_DB,
        stats.get("std", 0.0) / FIELD_SCALE_DB,
        (stats.get("min", 0.0) - FIELD_MEAN_DBM) / FIELD_SCALE_DB,
        (stats.get("max", 0.0) - FIELD_MEAN_DBM) / FIELD_SCALE_DB,
        stats.get("uncertainty_mean", 0.0) / 10.0,
        stats.get("uncertainty_max", 0.0) / 10.0,
        stats.get("cells", 0.0) / 4096.0,
    ]


def _overlaps(a: Sequence[float], b: Sequence[float]) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def collate_memory(samples: Sequence[MemorySample]) -> Tuple[MemoryBatch, torch.Tensor]:
    """Pad a list of samples into a batch, returning the batch and token areas."""
    batch_size = len(samples)
    max_nodes = max(1, max(s.node_kinds.shape[0] for s in samples))
    max_tokens = max(1, max(s.token_types.shape[0] for s in samples))
    cells = samples[0].support_cells.shape[1] if samples[0].support_cells.numel() else 1

    def zeros(*shape, dtype=torch.float32):
        return torch.zeros(*shape, dtype=dtype)

    node_labels = zeros(batch_size, max_nodes, LABEL_DIM)
    node_geometry = zeros(batch_size, max_nodes, GEOMETRY_DIM)
    node_kinds = zeros(batch_size, max_nodes, dtype=torch.long)
    node_relations = zeros(batch_size, max_nodes, max_nodes, dtype=torch.long)
    node_mask = zeros(batch_size, max_nodes, dtype=torch.bool)
    support_cells = zeros(batch_size, max_tokens, cells, dtype=torch.bool)
    support_nodes = zeros(batch_size, max_tokens, max_nodes, dtype=torch.bool)
    descriptors = zeros(batch_size, max_tokens, DESCRIPTOR_DIM)
    token_types = zeros(batch_size, max_tokens, dtype=torch.long)
    parents = torch.full((batch_size, max_tokens), -1, dtype=torch.long)
    token_mask = zeros(batch_size, max_tokens, dtype=torch.bool)
    areas = zeros(batch_size, max_tokens)

    for b, sample in enumerate(samples):
        n = sample.node_kinds.shape[0]
        k = sample.token_types.shape[0]
        if n:
            node_labels[b, :n] = sample.node_labels
            node_geometry[b, :n] = sample.node_geometry
            node_kinds[b, :n] = sample.node_kinds
            node_relations[b, :n, :n] = sample.node_relations
            node_mask[b, :n] = True
        if k:
            support_cells[b, :k] = sample.support_cells
            support_nodes[b, :k, :n] = sample.support_nodes[:, :n]
            descriptors[b, :k] = sample.descriptors
            token_types[b, :k] = sample.token_types
            parents[b, :k] = sample.parents
            token_mask[b, :k] = True
            areas[b, :k] = sample.areas

    batch = MemoryBatch(
        field=torch.stack([s.field for s in samples]),
        field_coordinates=torch.stack([s.field_coordinates for s in samples]),
        query_coordinates=torch.stack([s.query_coordinates for s in samples]),
        node_labels=node_labels,
        node_geometry=node_geometry,
        node_kinds=node_kinds,
        node_relations=node_relations,
        node_mask=node_mask,
        support_cells=support_cells,
        support_nodes=support_nodes,
        descriptors=descriptors,
        token_types=token_types,
        parents=parents,
        token_mask=token_mask,
        target=torch.stack([s.target for s in samples]),
        target_mask=torch.stack([s.target_mask for s in samples]),
    )
    return batch, areas


