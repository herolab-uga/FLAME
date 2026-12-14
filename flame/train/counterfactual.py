"""Stage two: the intervention encoder and the transition network.

Each factual state is paired with the fields its interventions produce, five
non-null and one null. The encoder reads the premise and the factual memory and
predicts the edit; the transition network conditions the patch tokens on it and
predicts a residual; the shared field decoder turns the edited tokens back into
a field. The objective is

    L_cf = L_field + 0.5 L_change + 0.25 L_edit

Model selection is on the validation counterfactual field RMSE.

The memory is loaded from stage one and frozen by default: the transition is
asked to predict how an existing representation moves under an edit, not to
reshape the representation itself.

Premises are rendered from the stored edit records, so the text the encoder
reads names the entity the edit acts on the way a question would. Pass
``--questions`` to train on a corpus of counterfactual questions instead.

Run:

    python -m flame.train.counterfactual --data data --memory runs/memory/best.pt \\
        --out runs/counterfactual
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Dict, Optional, Sequence

import numpy as np
import torch

from flame_sim.interventions import Intervention, describe

from ..counterfactual.intervention_encoder import InterventionEncoder, InterventionEncoderConfig
from ..counterfactual.losses import counterfactual_objective, edit_loss
from ..counterfactual.supervision import build_targets
from ..counterfactual.transition import TransitionConfig, TransitionNetwork, pack_parameters
from ..memory.batching import FIELD_MEAN_DBM, FIELD_SCALE_DB
from ..raster import area_average_pool, bilinear_upsample
from ..memory.memory import HierarchicalSpatialMemory, MemoryConfig
from ..memory.supports import SupportConfig
from .common import Checkpointer, Meter, TrainConfig, WarmupCosine, autocast_dtype, log_line, set_seed
from .datasets import CounterfactualDataset, collate_memory

STAGE = "counterfactual"

# Frames the premise is wrapped in. They vary the wording without touching the
# edit, which is what the encoder has to recover.
QUESTION_FRAMES = (
    "What happens to the coverage if we try {premise}?",
    "Suppose we were {premise}. How does the field change?",
    "Predict the effect of {premise} on the signal.",
    "If we went ahead with {premise}, what would the coverage become?",
    "Which regions change under {premise}?",
)


def render_premise(records: Sequence[Dict], scene=None, rng: Optional[np.random.Generator] = None) -> str:
    interventions = [Intervention.from_json(r) for r in records]
    if not interventions or all(i.is_null for i in interventions):
        return "How does the coverage look right now?"
    premise = "; ".join(describe(i, scene) for i in interventions if not i.is_null)
    frame = QUESTION_FRAMES[int(rng.integers(len(QUESTION_FRAMES))) if rng is not None else 0]
    return frame.format(premise=premise)


def _to_channels(field: np.ndarray, resolution: int) -> torch.Tensor:
    """Bring a rendered field onto the raster and the scale of the decoder.

    Stored fields are rendered at the resolution the dataset was written with;
    the decoder reconstructs at its own, so the target is resampled rather than
    the decoder being tied to the storage format.
    """
    if field.shape[0] != resolution or field.shape[1] != resolution:
        field = (area_average_pool(field, resolution) if field.shape[0] > resolution
                 else bilinear_upsample(field, resolution))
    return torch.from_numpy((field - FIELD_MEAN_DBM) / FIELD_SCALE_DB).float()


def run_epoch(
    memory: HierarchicalSpatialMemory,
    encoder: InterventionEncoder,
    transition: TransitionNetwork,
    dataset: CounterfactualDataset,
    device: torch.device,
    config: TrainConfig,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[WarmupCosine] = None,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, float]:
    training = optimizer is not None
    encoder.train(training)
    transition.train(training)
    memory.eval()
    meter = Meter()
    dtype = autocast_dtype(config.precision, device.type)
    rng = rng or np.random.default_rng(0)
    accumulated = 0

    order = rng.permutation(len(dataset)) if training else np.arange(len(dataset))
    for position, index in enumerate(order):
        item = dataset[int(index)]
        batch, _ = collate_memory([item["sample"]])
        batch = batch.to(device)

        with torch.no_grad():
            output = memory(batch)

        patch_mask = (batch.token_types == 2) & batch.token_mask
        if not bool(patch_mask.any()):
            continue
        indices = torch.nonzero(patch_mask[0], as_tuple=False).flatten()
        patch_tokens = output.tokens[:, indices]
        token_mask = torch.ones(1, len(indices), dtype=torch.bool, device=device)

        resolution = batch.query_coordinates.shape[1]
        factual = _to_channels(item["factual"], resolution).to(device)
        bounds = item["plane"].belief.bounds
        graph = item["plane"].graph

        for edit_index, records in enumerate(item["edits"]):
            question = render_premise(records, None, rng)
            targets = build_targets([records], [graph], [bounds]).to(device)

            with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
                node_kind_masks = {
                    kind: (batch.node_kinds == kind_index) & batch.node_mask
                    for kind, kind_index in (("room", 0), ("object", 1), ("source", 2))
                }
                prediction = encoder(
                    [question], output.tokens, output.token_mask,
                    node_features=output.node_features, node_kind_masks=node_kind_masks,
                )
                scalars, categoricals = pack_parameters(prediction.scalars, prediction.categoricals)
                edited = transition(
                    patch_tokens, token_mask, targets.class_index,
                    scalars, categoricals, prediction.position, prediction.latent,
                )
                decoded = memory.decoder(edited, token_mask, batch.query_coordinates)

                target_field = _to_channels(item["counterfactual"][edit_index], resolution).to(device)
                edit_term = edit_loss(
                    prediction, targets.class_index,
                    targets.scalars, targets.scalar_masks,
                    targets.categoricals, targets.categorical_masks,
                    targets.identities, targets.identity_masks,
                    targets.position, targets.position_mask,
                )
                losses = counterfactual_objective(
                    decoded[:, 0], target_field.unsqueeze(0), factual.unsqueeze(0),
                    edit_term, batch.target_mask,
                )

            if training:
                (losses.total / config.accumulation).backward()
                accumulated += 1
                if accumulated == config.accumulation:
                    torch.nn.utils.clip_grad_norm_(
                        list(encoder.parameters()) + list(transition.parameters()), config.grad_clip
                    )
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if scheduler is not None:
                        scheduler.step()
                    accumulated = 0

            with torch.no_grad():
                rmse = torch.sqrt(
                    (((decoded[:, 0] - target_field.unsqueeze(0)) * FIELD_SCALE_DB) ** 2).mean()
                )
                accuracy = float(prediction.logits.argmax(dim=-1) == targets.class_index)
            meter.update({**losses.detached(), "rmse_db": float(rmse), "class_accuracy": accuracy})

    if training and accumulated:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return meter.average()


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data")
    parser.add_argument("--memory", default="runs/memory/best.pt")
    parser.add_argument("--out", default="runs/counterfactual")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--warmup", type=float, default=0.05)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--target-resolution", type=int, default=128)
    parser.add_argument("--finetune-memory", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    config = TrainConfig(
        epochs=args.epochs, batch_size=args.batch_size, micro_batch=args.micro_batch,
        learning_rate=args.learning_rate, warmup_fraction=args.warmup, seed=args.seed,
        checkpoint_metric="rmse_db", checkpoint_mode="min",
    )
    set_seed(config.seed)
    device = torch.device(args.device)

    supports = SupportConfig(max_tokens=args.max_tokens)
    train_set = CounterfactualDataset(args.data, "train", support_config=supports,
                                      target_resolution=args.target_resolution, limit=args.limit)
    validation_set = CounterfactualDataset(args.data, "val", support_config=supports,
                                           target_resolution=args.target_resolution, limit=args.limit)

    memory = HierarchicalSpatialMemory(MemoryConfig(width=args.width)).to(device)
    if os.path.exists(args.memory):
        state = torch.load(args.memory, map_location="cpu")
        memory.load_state_dict(state["model"])
        print(f"[{STAGE}] loaded memory from {args.memory} (epoch {state.get('epoch')})")
    elif args.finetune_memory:
        print(f"[{STAGE}] no memory checkpoint at {args.memory}; training the memory from scratch")
    else:
        # A frozen memory that was never trained would make the transition fit random features.
        raise SystemExit(f"[{STAGE}] no memory checkpoint at {args.memory}: run stage one first, "
                         "or pass --finetune-memory to train the memory in this stage")
    if not args.finetune_memory:
        for parameter in memory.parameters():
            parameter.requires_grad_(False)

    encoder = InterventionEncoder(
        InterventionEncoderConfig(width=args.width), memory_width=args.width
    ).to(device)
    transition = TransitionNetwork(TransitionConfig(width=args.width)).to(device)

    parameters = list(encoder.parameters()) + list(transition.parameters())
    if args.finetune_memory:
        parameters += list(memory.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    steps = config.epochs * max(1, len(train_set) * 6 // config.batch_size)
    scheduler = WarmupCosine(optimizer, steps, config.warmup_fraction)
    checkpointer = Checkpointer(args.out, config.checkpoint_metric, config.checkpoint_mode)

    print(f"[{STAGE}] {len(train_set)} training states, {len(validation_set)} validation states")
    started = time.time()
    rng = np.random.default_rng(config.seed)
    for epoch in range(1, config.epochs + 1):
        train_metrics = run_epoch(memory, encoder, transition, train_set, device, config,
                                  optimizer, scheduler, rng)
        with torch.no_grad():
            validation_metrics = run_epoch(memory, encoder, transition, validation_set,
                                           device, config, rng=np.random.default_rng(0))
        print(log_line(STAGE, epoch, {f"train_{k}": v for k, v in train_metrics.items()}, started))
        print(log_line(STAGE, epoch, {f"val_{k}": v for k, v in validation_metrics.items()}, started))

        bundle = torch.nn.ModuleDict({"encoder": encoder, "transition": transition})
        if checkpointer.save(bundle, validation_metrics, epoch):
            print(f"[{STAGE}] new best at epoch {epoch}: "
                  f"rmse_db={validation_metrics['rmse_db']:.3f}")


if __name__ == "__main__":
    main()
