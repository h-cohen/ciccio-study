#!/usr/bin/env bash
mkdir -p experiments/logs experiments/pids

for COND in C1 C3 C2; do
  for DATASET in uwave har dailysports wisdm grabmyo; do
    echo "START ${DATASET} ${COND} $(date -Is)"
    set +e
    uv run python -m src.run_n1 \
      --dataset "$DATASET" \
      --cond "$COND" \
      --orders 0-4 \
      --seeds 0-4 \
      --n-jobs 6 \
      --threads 4
    rc=$?
    set -e
    echo "DONE ${DATASET} ${COND} exit=${rc}"
  done
done
