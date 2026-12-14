"""Checks on the supports, the memory module and its objective."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flame.memory.batching import build_memory_sample, collate_memory
from flame.memory.encoders import LabelEmbedding
from flame.memory.losses import alignment_loss, hierarchy_loss, memory_objective
from flame.memory.memory import HierarchicalSpatialMemory, MemoryConfig
from flame.memory.supports import SupportConfig, TOKEN_TYPES, build_supports, children_of

from conftest import make_plane


def test_supports_cover_the_expected_types():
    supports = build_supports(make_plane())
    kinds = {s.kind for s in supports}
    assert "global" in kinds and "room" in kinds and "patch" in kinds
    assert kinds <= set(TOKEN_TYPES)
    assert sum(1 for s in supports if s.kind == "global") == 1


def test_parents_are_consistent():
    supports = build_supports(make_plane())
    assert supports[0].kind == "global" and supports[0].parent == -1
    for index, support in enumerate(supports[1:], start=1):
        assert 0 <= support.parent < len(supports)
        assert support.parent != index
    children = children_of(supports)
    assert children, "at least the global token should have children"


def test_token_budget_is_respected():
    supports = build_supports(make_plane(rooms=6), SupportConfig(max_tokens=20))
    assert len(supports) <= 20
    assert sum(1 for s in supports if s.kind in ("global", "room")) >= 6


def test_epistemic_supports_follow_the_variance():
    plane = make_plane()
    supports = build_supports(plane)
    epistemic = [s for s in supports if s.kind == "epistemic"]
    if not epistemic:
        pytest.skip("no epistemic component in this synthetic plane")
    room_variance = np.mean([s.statistics["variance_mean"] for s in supports if s.kind == "room"])
    assert max(s.statistics["variance_mean"] for s in epistemic) >= room_variance


def test_memory_forward_and_backward():
    samples = [build_memory_sample(make_plane(), LabelEmbedding(), target_resolution=32)]
    batch, areas = collate_memory(samples)
    model = HierarchicalSpatialMemory(MemoryConfig(width=64))
    output = model(batch)

    tokens = batch.token_mask.shape[1]
    assert output.tokens.shape == (1, tokens, 64)
    assert output.reconstruction.shape == (1, 2, 32, 32)
    assert torch.isfinite(output.tokens).all()

    losses = memory_objective(model, batch, output, areas)
    assert torch.isfinite(losses.total)
    losses.total.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters() if p.requires_grad)


def test_padded_tokens_do_not_leak_into_the_memory():
    a = build_memory_sample(make_plane(rooms=2), LabelEmbedding(), target_resolution=32)
    b = build_memory_sample(make_plane(rooms=5), LabelEmbedding(), target_resolution=32)
    batch, _ = collate_memory([a, b])
    model = HierarchicalSpatialMemory(MemoryConfig(width=64))
    output = model(batch)
    padded = ~batch.token_mask
    assert torch.allclose(output.tokens[padded], torch.zeros_like(output.tokens[padded]))


def test_alignment_loss_prefers_matched_pairs():
    torch.manual_seed(0)
    scene = torch.nn.functional.normalize(torch.randn(1, 8, 16), dim=-1)
    mask = torch.ones(1, 8, dtype=torch.bool)
    matched = alignment_loss(scene, scene, mask)
    shuffled = alignment_loss(scene, scene[:, torch.randperm(8)], mask)
    assert float(matched) < float(shuffled)


def test_hierarchy_loss_is_zero_for_a_consistent_tree():
    features = torch.zeros(1, 3, 4)
    features[0, 1] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    features[0, 2] = torch.tensor([-1.0, 0.0, 0.0, 0.0])
    parents = torch.tensor([[-1, 0, 0]])
    areas = torch.tensor([[1.0, 1.0, 1.0]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    assert float(hierarchy_loss(features, parents, areas, mask)) == pytest.approx(0.0, abs=1e-6)


def test_a_mapped_room_retires_the_provisional_region_covering_it():
    """Both would otherwise be offered, giving the policy two identifiers for
    one place."""
    from flame.perception.incremental_graph import IncrementalSceneGraph, Observation

    builder = IncrementalSceneGraph()
    for pose in range(4):
        builder.integrate([
            Observation(label="kitchen", kind="room", centroid=(2.0, 2.0),
                        extent=(4.0, 4.0), confidence=0.9, pose_id=pose)
        ])
    free = np.zeros((30, 30), dtype=bool)
    free[2:18, 2:18] = True
    builder.update_regions(free, origin=(0.0, 0.0), resolution=0.25)

    graph = builder.graph()
    rooms = [n for n in graph.regions if not n.provisional]
    provisional = [n for n in graph.regions if n.provisional]
    assert len(rooms) == 1
    assert not provisional, "the mapped room should supersede the provisional region"
