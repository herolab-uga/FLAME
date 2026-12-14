"""Stage one: pretraining the hierarchical spatial memory.

The scene encoder, field encoder, cross-modal memory and field decoder are
trained on factual posterior states with

    L_mem = L_rec + 0.2 L_align + 0.1 L_hier

Model selection is on the validation reconstruction loss. Nothing in this stage
sees a question or an intervention: the memory is asked only to preserve the
belief, to tie the two views of a support together, and to stay consistent
across spatial scales.

Run:

    python -m flame.train.memory --data data --out runs/memory
"""

from __future__ import annotations

import argparse
import time
from typing import Dict, Optional, Sequence

import torch
from torch.utils.data import DataLoader

from ..memory.losses import field_rmse, memory_objective
from ..memory.memory import HierarchicalSpatialMemory, MemoryConfig
from ..memory.supports import SupportConfig
from ..memory.batching import FIELD_SCALE_DB
from .common import Checkpointer, Meter, TrainConfig, WarmupCosine, autocast_dtype, log_line, set_seed
from .datasets import PlaneDataset, collate_memory

STAGE = "memory"


def make_loader(dataset: PlaneDataset, config: TrainConfig, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=config.micro_batch,
        shuffle=shuffle,
        num_workers=config.workers,
        collate_fn=collate_memory,
        drop_last=False,
        pin_memory=torch.cuda.is_available(),
    )


def run_epoch(
    model: HierarchicalSpatialMemory,
    loader: DataLoader,
    device: torch.device,
    config: TrainConfig,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[WarmupCosine] = None,
) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)
    meter = Meter()
    dtype = autocast_dtype(config.precision, device.type)
    accumulated = 0

    for step, (batch, areas) in enumerate(loader):
        batch = batch.to(device)
        areas = areas.to(device)

        with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
            output = model(batch)
            losses = memory_objective(model, batch, output, areas)

        if training:
            (losses.total / config.accumulation).backward()
            accumulated += 1
            if accumulated == config.accumulation:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()
                accumulated = 0

        with torch.no_grad():
            # Reported in decibels against the posterior the memory encodes;
            # this measures compression, not agreement with the true field.
            rmse = field_rmse(
                output.reconstruction[:, 0] * FIELD_SCALE_DB,
                batch.target[:, 0] * FIELD_SCALE_DB,
                batch.target_mask,
            )
        meter.update({**losses.detached(), "rmse_db": float(rmse)}, weight=batch.batch_size)

    if training and accumulated:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return meter.average()


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="runs/memory")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--warmup", type=float, default=0.05)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--target-resolution", type=int, default=128,
                        help="raster the decoder reconstructs; evaluation upsamples it to 512")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="cap the number of planes")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        micro_batch=args.micro_batch,
        learning_rate=args.learning_rate,
        warmup_fraction=args.warmup,
        workers=args.workers,
        seed=args.seed,
        checkpoint_metric="reconstruction",
        checkpoint_mode="min",
    )
    set_seed(config.seed)
    device = torch.device(args.device)

    supports = SupportConfig(max_tokens=args.max_tokens)
    train_set = PlaneDataset(args.data, "train", support_config=supports,
                             target_resolution=args.target_resolution, limit=args.limit)
    validation_set = PlaneDataset(args.data, "val", support_config=supports,
                                  target_resolution=args.target_resolution, limit=args.limit)
    train_loader = make_loader(train_set, config, shuffle=True)
    validation_loader = make_loader(validation_set, config, shuffle=False)

    model = HierarchicalSpatialMemory(MemoryConfig(width=args.width)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    steps = config.epochs * max(1, len(train_loader) // config.accumulation)
    scheduler = WarmupCosine(optimizer, steps, config.warmup_fraction)
    checkpointer = Checkpointer(args.out, config.checkpoint_metric, config.checkpoint_mode)

    print(f"[{STAGE}] {len(train_set)} training planes, {len(validation_set)} validation planes")
    started = time.time()
    for epoch in range(1, config.epochs + 1):
        train_metrics = run_epoch(model, train_loader, device, config, optimizer, scheduler)
        with torch.no_grad():
            validation_metrics = run_epoch(model, validation_loader, device, config)
        print(log_line(STAGE, epoch, {f"train_{k}": v for k, v in train_metrics.items()}, started))
        print(log_line(STAGE, epoch, {f"val_{k}": v for k, v in validation_metrics.items()}, started))
        if checkpointer.save(model, validation_metrics, epoch):
            print(f"[{STAGE}] new best at epoch {epoch}: "
                  f"{config.checkpoint_metric}={validation_metrics[config.checkpoint_metric]:.4f}")


if __name__ == "__main__":
    main()
