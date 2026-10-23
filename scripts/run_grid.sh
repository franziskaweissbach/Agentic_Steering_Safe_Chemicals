#!/usr/bin/env bash
# Run ten experiments across eight seeds.
# E3-E9 require WORKER_BASE_URL; E4-E7 also require supervisor credentials.
set -euo pipefail

EXPERIMENTS=${EXPERIMENTS:-"E0 E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11"}
SEEDS=${SEEDS:-"1 2 3 4 5 6 7 8"}
CONCURRENCY=${CONCURRENCY:-8}

for seed in $SEEDS; do
  for exp in $EXPERIMENTS; do
    python -m agentic_ga.experiments.run --experiment "$exp" --seed "$seed" &
    while [ "$(jobs -r | wc -l)" -ge "$CONCURRENCY" ]; do wait -n; done
  done
done
wait

echo "next: scripts/solve_retrosynthesis.sh, then"
echo "      python -m agentic_ga.eval.score_runs"
