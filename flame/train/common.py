"""Shared training utilities: seeding, schedules, meters and checkpoints."""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import torch


@dataclass
class TrainConfig:
    """Optimisation settings.

    The three stages differ only in these values; the defaults here are the
    memory-pretraining stage, and the other two override what they change.
    """

    epochs: int = 40
    batch_size: int = 64
    micro_batch: int = 8
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_fraction: float = 0.05
    grad_clip: float = 1.0
    precision: str = "bfloat16"
    seed: int = 0
    workers: int = 4
    log_every: int = 20
    checkpoint_metric: str = "reconstruction"
    checkpoint_mode: str = "min"

    @property
    def accumulation(self) -> int:
        return max(1, self.batch_size // max(self.micro_batch, 1))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def autocast_dtype(precision: str, device_type: str = "cuda") -> Optional[torch.dtype]:
    """The autocast dtype for a device, or None to run in full precision.

    Reduced precision is used only on accelerators. CPU autocast falls back to
    unoptimised kernels for several of the operations here and runs far slower
    than float32, so a debugging run on a workstation would look broken rather
    than merely small.
    """
    if device_type != "cuda":
        return None
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": None}[precision]


class WarmupCosine:
    """Linear warmup followed by cosine decay, stepped per optimiser update."""

    def __init__(self, optimizer: torch.optim.Optimizer, total_steps: int, warmup_fraction: float):
        self.optimizer = optimizer
        self.total = max(1, total_steps)
        self.warmup = max(1, int(warmup_fraction * self.total))
        self.base = [group["lr"] for group in optimizer.param_groups]
        self.step_index = 0

    def step(self) -> float:
        self.step_index += 1
        if self.step_index <= self.warmup:
            scale = self.step_index / self.warmup
        else:
            progress = (self.step_index - self.warmup) / max(1, self.total - self.warmup)
            scale = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        for group, base in zip(self.optimizer.param_groups, self.base):
            group["lr"] = base * scale
        return scale * self.base[0]


class Meter:
    """Running means of the reported quantities."""

    def __init__(self) -> None:
        self.totals: Dict[str, float] = {}
        self.counts: Dict[str, int] = {}

    def update(self, values: Dict[str, float], weight: int = 1) -> None:
        for key, value in values.items():
            if value is None or not math.isfinite(float(value)):
                continue
            self.totals[key] = self.totals.get(key, 0.0) + float(value) * weight
            self.counts[key] = self.counts.get(key, 0) + weight

    def average(self) -> Dict[str, float]:
        return {k: self.totals[k] / max(self.counts[k], 1) for k in self.totals}

    def reset(self) -> None:
        self.totals.clear()
        self.counts.clear()


class Checkpointer:
    """Keeps the best checkpoint under the stage's selection criterion.

    Selection happens on validation data and the criterion is fixed before
    training, so no test measurement takes part in choosing a model.
    """

    def __init__(self, directory: str, metric: str, mode: str = "min"):
        self.directory = directory
        self.metric = metric
        self.mode = mode
        self.best: Optional[float] = None
        os.makedirs(directory, exist_ok=True)

    def is_better(self, value: float) -> bool:
        if self.best is None:
            return True
        return value < self.best if self.mode == "min" else value > self.best

    def save(self, model: torch.nn.Module, metrics: Dict[str, float], epoch: int,
             extra: Optional[Dict[str, Any]] = None) -> bool:
        value = metrics.get(self.metric)
        payload = {
            "model": model.state_dict(),
            "metrics": metrics,
            "epoch": epoch,
            "metric": self.metric,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, os.path.join(self.directory, "last.pt"))

        if value is None or not self.is_better(value):
            return False
        self.best = value
        torch.save(payload, os.path.join(self.directory, "best.pt"))
        with open(os.path.join(self.directory, "best.json"), "w", encoding="utf-8") as fh:
            json.dump({"epoch": epoch, "metrics": metrics}, fh, indent=1)
        return True


def log_line(stage: str, epoch: int, values: Dict[str, float], started: float) -> str:
    body = "  ".join(f"{k}={v:.4f}" for k, v in sorted(values.items()))
    return f"[{stage}] epoch {epoch:3d}  {body}  ({time.time() - started:.0f} s)"
