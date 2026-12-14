#!/usr/bin/env bash
# Closed-loop evaluation of FLaME and of the two baseline representations, over
# five trials. The judge key is read from the environment and is never stored.
set -euo pipefail

DATA=${DATA:-data}
RUNS=${RUNS:-runs}
BACKBONE=${BACKBONE:?set BACKBONE to the language model to evaluate}
JUDGE=${JUDGE:?set JUDGE to the judge model identifier}
TRIALS=${TRIALS:-5}

python -m flame.eval.run --data "$DATA" --split test --trials "$TRIALS" \
    --checkpoint "$RUNS/llm/best.pt" --backbone "$BACKBONE" \
    --judge-model "$JUDGE" --out "$RUNS/evaluation/flame"

for representation in patch_tokens flattened_posterior; do
    python -m flame.eval.run --data "$DATA" --split test --trials "$TRIALS" \
        --backbone "$BACKBONE" --baseline "$representation" \
        --judge-model "$JUDGE" --out "$RUNS/evaluation/$representation"
done

# Fixed-evidence condition: no sensing, so no embodied score is reported.
python -m flame.eval.run --data "$DATA" --split test --trials "$TRIALS" \
    --checkpoint "$RUNS/llm/best.pt" --backbone "$BACKBONE" \
    --judge-model "$JUDGE" --fixed-evidence --out "$RUNS/evaluation/flame_fixed"
