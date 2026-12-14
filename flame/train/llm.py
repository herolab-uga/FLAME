"""Stage three: grounding the language model.

The memory module, the adapter, the action head, the stopping head and the
low-rank adapters of the backbone are optimised jointly on embodied question
episodes:

    L = - sum_j log p(a*_j | chi_{j,l_j})
        - lambda_n sum_j sum_{t < l_j} sum_{r in R_{j,t}} q(r) log p(Navigate(r) | chi_{j,t})

The first term is terminal-answer supervision: the verified answer supervises the
last interaction step. The second is the auxiliary sensing objective, applied
only at steps where the reference episode continued sensing, and only over the
regions whose evidence can affect the answer. Ground-truth relevance is used to
build these targets and for nothing else; at evaluation the model chooses freely
among the observed regions.

One paraphrase is sampled per semantic template each epoch, and sampling is
balanced across categories so that the most common category does not dominate.
Episodes whose deterministic answer program cannot be evaluated are dropped
before training.

Run:

    python -m flame.train.llm --data data --memory runs/memory/best.pt \\
        --counterfactual runs/counterfactual/best.pt --backbone /path/to/model \\
        --out runs/llm
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from flame_sim.qa.generate import read_questions
from flame_sim.qa.schema import QuestionRecord

from ..agent.sensing_targets import LAMBDA_SENSING, information_gain_per_region, soft_targets
from ..data_plane import DataPlane
from ..llm.descriptors import describe_memory
from ..llm.policy import FLaME, PolicyConfig
from ..llm.prompt import build_prompt
from ..memory.batching import build_memory_sample, collate_memory, load_plane
from ..memory.supports import SupportConfig
from .common import Checkpointer, Meter, TrainConfig, WarmupCosine, autocast_dtype, log_line, set_seed

STAGE = "llm"

# Weight of the stopping term, and the posterior standard deviation below which
# the evidence about a region counts as sufficient. The threshold is the one the
# uncertainty questions are written against, so the head and the questions agree
# on what "enough evidence" means.
LAMBDA_STOPPING = 0.5
EVIDENCE_SUFFICIENT_DB = 3.0


@dataclass
class Episode:
    """One training episode: a plane, a question and its verified answer."""

    plane_path: str
    record: QuestionRecord

    @property
    def category(self) -> str:
        return self.record.category


def collect_episodes(data_root: str, split: str) -> List[Episode]:
    """Pair every question with the planes of its scene.

    A question is instantiated once per stored sampling budget, which is what
    exposes the model to the same question under different levels of evidence.
    """
    episodes: List[Episode] = []
    for path in sorted(glob.glob(os.path.join(data_root, split, "questions", "*.json"))):
        scene_id, _, records = read_questions(path)
        planes = sorted(glob.glob(os.path.join(data_root, split, "planes", f"{scene_id}_t*.npz")))
        if not planes:
            continue
        for record in records:
            if not record.answer.strip():
                # The deterministic program could not be evaluated for this
                # binding; the episode carries no verified target.
                continue
            for plane_path in planes:
                episodes.append(Episode(plane_path=plane_path, record=record))
    return episodes


def balanced_sample(
    episodes: Sequence[Episode],
    rng: random.Random,
    per_category: Optional[int] = None,
) -> List[Episode]:
    """Draw a category-balanced epoch.

    Without this, descriptive questions dominate simply because more templates
    admit on any given scene.
    """
    grouped: Dict[str, List[Episode]] = defaultdict(list)
    for episode in episodes:
        grouped[episode.category].append(episode)
    if not grouped:
        return []
    quota = per_category or min(len(v) for v in grouped.values())
    out: List[Episode] = []
    for category in sorted(grouped):
        pool = grouped[category]
        rng.shuffle(pool)
        out.extend(pool[:quota])
    rng.shuffle(out)
    return out


def sensing_target(
    record: QuestionRecord,
    plane: DataPlane,
    region_ids: Sequence[str],
) -> Dict[str, float]:
    """Soft target over the question-relevant regions for one step."""
    masks = {}
    for node in plane.graph.regions:
        masks[node.node_id] = plane.belief.rect_mask(node.support)
    gains = information_gain_per_region(plane.belief.variance, masks)
    candidates = [r for r in record.target.regions_required if r in set(region_ids)]
    return soft_targets(gains, candidates or list(region_ids))


def answer_loss(policy: FLaME, prompt: str, memory_embeddings: torch.Tensor, answer: str
                ) -> torch.Tensor:
    """Token-level negative log likelihood of the verified answer.

    The answer is scored in the constrained action form the model has to emit,
    so training and inference agree on what a correct output looks like.
    """
    backbone = policy.backbone
    target = json.dumps({"action": "answer", "answer": answer})
    context, attention = backbone.embed(prompt, memory_embeddings)

    tokens = backbone.tokenizer(target, return_tensors="pt", add_special_tokens=False)
    ids = tokens["input_ids"].to(context.device)
    embeddings = backbone.model.get_input_embeddings()(ids)

    sequence = torch.cat([context, embeddings], dim=1)
    mask = torch.cat([attention, torch.ones_like(ids)], dim=1)
    output = backbone.model(inputs_embeds=sequence, attention_mask=mask)

    logits = output.logits[:, context.shape[1] - 1: -1]
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), ids.reshape(-1))


def region_loss(policy: FLaME, output, batch, region_ids: Sequence[str],
                targets: Dict[str, float]) -> torch.Tensor:
    """Cross entropy of the action head against the soft sensing target."""
    logits, mask = policy.region_logits(output, batch)
    if not bool(mask.any()) or not targets:
        return logits.sum() * 0.0

    index = torch.nonzero(mask[0], as_tuple=False).flatten()
    log_probabilities = torch.log_softmax(logits[0, index], dim=-1)
    weights = torch.zeros(len(index), device=logits.device)
    for position, token in enumerate(index):
        region = region_ids[position] if position < len(region_ids) else None
        if region in targets:
            weights[position] = targets[region]
    if float(weights.sum()) <= 0:
        return logits.sum() * 0.0
    weights = weights / weights.sum()
    return -(weights * log_probabilities).sum()


def stopping_loss(policy: FLaME, output, plane: DataPlane, record: QuestionRecord
                 ) -> torch.Tensor:
    """Supervise the decision to answer rather than sense again.

    The label is the evidence-sufficiency criterion the uncertainty programs
    use: the reference answers when the posterior standard deviation over the
    regions the question depends on is within tolerance, and senses again
    otherwise. It is derived from the belief the model is looking at, not from
    the answer, so it states when enough evidence is present rather than what
    the evidence implies.
    """
    relevant = [r for r in record.target.regions_required
                if r in {node.node_id for node in plane.graph.regions}]
    if not relevant:
        relevant = plane.valid_regions()
    if not relevant:
        return policy.stopping_logits(output).sum() * 0.0

    uncertainty = float(np.mean([
        plane.belief.region_statistics(plane.graph.nodes[r].support)["uncertainty_mean"]
        for r in relevant
    ]))
    label = int(uncertainty <= EVIDENCE_SUFFICIENT_DB)
    logits = policy.stopping_logits(output)
    target = torch.full((logits.shape[0],), label, dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits.float(), target)


def run_epoch(
    policy: FLaME,
    episodes: Sequence[Episode],
    device: torch.device,
    config: TrainConfig,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[WarmupCosine] = None,
    lambda_sensing: float = LAMBDA_SENSING,
    supports: Optional[SupportConfig] = None,
) -> Dict[str, float]:
    training = optimizer is not None
    policy.train(training)
    meter = Meter()
    dtype = autocast_dtype(config.precision, device.type)
    label_embedder = policy.label_embedder
    accumulated = 0

    for episode in episodes:
        plane, _ = load_plane(episode.plane_path)
        sample = build_memory_sample(plane, label_embedder, policy.encoder_config,
                                     supports or policy.support_config)
        batch, _ = collate_memory([sample])
        batch = batch.to(device)

        with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
            output = policy.memory(batch)
            descriptors = describe_memory(sample.supports, "factual",
                                          policy.config.descriptor_format)
            projected = [policy.adapter(output.tokens, "factual")[0]]

            # A question that carries an intervention is trained with the
            # counterfactual memory in context, exactly as it is served at
            # inference; training only on the factual half would leave the
            # adapter's state embeddings and the edited descriptors unseen.
            counterfactual_descriptors: List[str] = []
            if episode.record.is_counterfactual and policy.config.use_counterfactual:
                edited, patch_supports, _ = policy.counterfactual_memory(
                    episode.record.question, output, batch, sample.supports, plane
                )
                if edited is not None:
                    counterfactual_descriptors = describe_memory(
                        patch_supports, "counterfactual",
                        policy.config.descriptor_format, offset=len(sample.supports),
                    )
                    projected.append(policy.adapter(edited, "counterfactual")[0])

            parts = build_prompt(episode.record.question, plane, descriptors,
                                 counterfactual_descriptors, policy.config.demonstrations)
            memory_embeddings = torch.cat(projected, dim=0)

            terminal = answer_loss(policy, parts.render(), memory_embeddings,
                                   episode.record.answer)
            region_ids = [s.region for s in sample.supports if s.kind == "room"]
            targets = sensing_target(episode.record, plane, [r for r in region_ids if r])
            sensing = region_loss(policy, output, batch, region_ids, targets)
            stopping = stopping_loss(policy, output, plane, episode.record)
            loss = terminal + lambda_sensing * sensing + LAMBDA_STOPPING * stopping

        if training:
            (loss / config.accumulation).backward()
            accumulated += 1
            if accumulated == config.accumulation:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in policy.parameters() if p.requires_grad], config.grad_clip
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()
                accumulated = 0

        meter.update({
            "loss": float(loss.detach()),
            "terminal": float(terminal.detach()),
            "sensing": float(sensing.detach()),
            "stopping": float(stopping.detach()),
        })

    if training and accumulated:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return meter.average()


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="runs/llm")
    parser.add_argument("--backbone", required=True, help="local path or identifier of the backbone")
    parser.add_argument("--memory", default="runs/memory/best.pt")
    parser.add_argument("--counterfactual", default="runs/counterfactual/best.pt")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup", type=float, default=0.03)
    parser.add_argument("--lambda-sensing", type=float, default=LAMBDA_SENSING)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--per-category", type=int, default=None)
    parser.add_argument("--descriptor", choices=("full", "compact", "minimal"), default="full")
    parser.add_argument("--no-four-bit", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    from ..llm.backbone import BackboneConfig, CausalBackbone

    config = TrainConfig(
        epochs=args.epochs, batch_size=args.batch_size, micro_batch=args.micro_batch,
        learning_rate=args.learning_rate, warmup_fraction=args.warmup, seed=args.seed,
        checkpoint_metric="loss", checkpoint_mode="min",
    )
    set_seed(config.seed)
    device = torch.device(args.device)

    backbone = CausalBackbone(BackboneConfig(
        model_name=args.backbone,
        lora_rank=args.lora_rank,
        lora_alpha=2 * args.lora_rank,
        load_in_4bit=not args.no_four_bit,
    ))
    backbone.attach_adapters()

    policy = FLaME(backbone=backbone, config=PolicyConfig(descriptor_format=args.descriptor))
    _load_stage(policy, args.memory, args.counterfactual)
    policy.to(device)

    train_episodes = collect_episodes(args.data, "train")
    validation_episodes = collect_episodes(args.data, "val")
    print(f"[{STAGE}] {len(train_episodes)} training episodes, "
          f"{len(validation_episodes)} validation episodes")

    trainable = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    steps = config.epochs * max(1, len(train_episodes) // config.batch_size)
    scheduler = WarmupCosine(optimizer, steps, config.warmup_fraction)
    checkpointer = Checkpointer(args.out, config.checkpoint_metric, config.checkpoint_mode)

    rng = random.Random(config.seed)
    started = time.time()
    for epoch in range(1, config.epochs + 1):
        epoch_episodes = balanced_sample(train_episodes, rng, args.per_category)
        train_metrics = run_epoch(policy, epoch_episodes, device, config, optimizer,
                                  scheduler, args.lambda_sensing)
        with torch.no_grad():
            validation_metrics = run_epoch(policy, balanced_sample(validation_episodes, rng),
                                           device, config, lambda_sensing=args.lambda_sensing)
        print(log_line(STAGE, epoch, {f"train_{k}": v for k, v in train_metrics.items()}, started))
        print(log_line(STAGE, epoch, {f"val_{k}": v for k, v in validation_metrics.items()}, started))
        checkpointer.save(policy, validation_metrics, epoch)


def _load_stage(policy: FLaME, memory_path: str, counterfactual_path: str) -> None:
    if os.path.exists(memory_path):
        state = torch.load(memory_path, map_location="cpu")
        policy.memory.load_state_dict(state["model"])
        print(f"[{STAGE}] loaded memory from {memory_path}")
    else:
        print(f"[{STAGE}] warning: no memory checkpoint at {memory_path}; the memory starts untrained")
    if os.path.exists(counterfactual_path):
        state = torch.load(counterfactual_path, map_location="cpu")
        weights = state["model"]
        policy.intervention_encoder.load_state_dict(
            {k[len("encoder."):]: v for k, v in weights.items() if k.startswith("encoder.")}
        )
        policy.transition.load_state_dict(
            {k[len("transition."):]: v for k, v in weights.items() if k.startswith("transition.")}
        )
        print(f"[{STAGE}] loaded counterfactual model from {counterfactual_path}")
    else:
        print(f"[{STAGE}] warning: no counterfactual checkpoint at {counterfactual_path}; "
              "the intervention encoder and transition network start untrained")


if __name__ == "__main__":
    main()
