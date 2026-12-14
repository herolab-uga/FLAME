"""Datasets over the generated corpus.

Each item is one stored data plane, or one plane paired with the fields its
interventions produce. The heavy lifting - supports, descriptors, padding - is
in ``flame.memory.batching``, which the policy uses as well, so training and
inference build memory the same way.
"""

from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, Optional

import numpy as np
from torch.utils.data import Dataset

from ..memory.batching import (MemorySample, build_memory_sample, collate_memory,
                               load_plane, standardise_channels)
from ..memory.encoders import EncoderConfig, LabelEmbedding
from ..memory.supports import SupportConfig

__all__ = [
    "PlaneDataset",
    "CounterfactualDataset",
    "MemorySample",
    "build_memory_sample",
    "collate_memory",
    "load_plane",
    "standardise_channels",
]


class PlaneDataset(Dataset):
    """Stored data planes of one split, one item per (scene, budget)."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        encoder_config: Optional[EncoderConfig] = None,
        support_config: Optional[SupportConfig] = None,
        target_resolution: int = 128,
        limit: Optional[int] = None,
    ):
        self.paths = sorted(glob.glob(os.path.join(root, split, "planes", "*.npz")))
        if limit is not None:
            self.paths = self.paths[:limit]
        if not self.paths:
            raise FileNotFoundError(f"no planes under {os.path.join(root, split, 'planes')}")
        self.encoder_config = encoder_config or EncoderConfig()
        self.support_config = support_config or SupportConfig()
        self.target_resolution = target_resolution
        self.label_embedder = LabelEmbedding()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> MemorySample:
        plane, _ = load_plane(self.paths[index])
        return build_memory_sample(
            plane, self.label_embedder, self.encoder_config,
            self.support_config, self.target_resolution,
        )


class CounterfactualDataset(Dataset):
    """Factual planes paired with the fields their interventions produce."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        encoder_config: Optional[EncoderConfig] = None,
        support_config: Optional[SupportConfig] = None,
        target_resolution: int = 128,
        limit: Optional[int] = None,
    ):
        self.plane_paths = sorted(glob.glob(os.path.join(root, split, "planes", "*.npz")))
        self.root = os.path.join(root, split, "counterfactual")
        self.plane_paths = [
            p for p in self.plane_paths
            if os.path.exists(os.path.join(self.root, os.path.basename(p)))
        ]
        if limit is not None:
            self.plane_paths = self.plane_paths[:limit]
        if not self.plane_paths:
            raise FileNotFoundError(f"no counterfactual pairs under {self.root}")
        self.encoder_config = encoder_config or EncoderConfig()
        self.support_config = support_config or SupportConfig()
        self.target_resolution = target_resolution
        self.label_embedder = LabelEmbedding()

    def __len__(self) -> int:
        return len(self.plane_paths)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        path = self.plane_paths[index]
        plane, _ = load_plane(path)
        sample = build_memory_sample(
            plane, self.label_embedder, self.encoder_config,
            self.support_config, self.target_resolution,
        )
        with np.load(os.path.join(self.root, os.path.basename(path)), allow_pickle=False) as payload:
            factual = payload["factual"].astype(np.float32)
            counterfactual = payload["counterfactual"].astype(np.float32)
            edits = json.loads(str(payload["edits"]))
        return {"sample": sample, "factual": factual, "counterfactual": counterfactual,
                "edits": edits, "plane": plane}
