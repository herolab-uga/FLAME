#!/usr/bin/env bash
# Generate the three splits. Pass a shard index and a shard count to run one
# slice of the training split on this machine; scenes are independent.
set -euo pipefail

DATA=${DATA:-data}
SHARD=${1:-0}
NUM_SHARDS=${2:-1}

python -m flame_sim.generate_dataset --split train --scenes 4000 --out "$DATA" \
    --shard "$SHARD" --num-shards "$NUM_SHARDS"
python -m flame_sim.generate_dataset --split val   --scenes 400  --out "$DATA" \
    --shard "$SHARD" --num-shards "$NUM_SHARDS"
python -m flame_sim.generate_dataset --split test  --scenes 1500 --out "$DATA" \
    --shard "$SHARD" --num-shards "$NUM_SHARDS"
