#!/usr/bin/env bash
# C2 sweep: 5 orders x 5 seeds, 3 jobs, 4 threads
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

for DATASET in uwave har dailysports wisdm grabmyo; do
  uv run python -m src.run_n1 --dataset "$DATASET" --cond C2 --orders 0-4 --seeds 0-4 --n-jobs 3
  echo "DONE $DATASET C2 exit=$?"
done
