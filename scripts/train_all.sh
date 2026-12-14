#!/usr/bin/env bash
# The three training stages, in order. BACKBONE must point at a local model
# directory or an identifier the backbone loader can resolve.
set -euo pipefail

DATA=${DATA:-data}
RUNS=${RUNS:-runs}
BACKBONE=${BACKBONE:?set BACKBONE to the language model to adapt}

python -m flame.train.memory --data "$DATA" --out "$RUNS/memory"

python -m flame.train.counterfactual --data "$DATA" \
    --memory "$RUNS/memory/best.pt" --out "$RUNS/counterfactual"

python -m flame.train.llm --data "$DATA" --backbone "$BACKBONE" \
    --memory "$RUNS/memory/best.pt" \
    --counterfactual "$RUNS/counterfactual/best.pt" --out "$RUNS/llm"
