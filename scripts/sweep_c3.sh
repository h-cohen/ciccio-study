#!/usr/bin/env bash
# C3 sweep: 5 orders x seed 0, 1 job, 8 threads
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

for DATASET in uwave har dailysports wisdm grabmyo; do
  uv run python -m src.run_n1 --dataset "$DATASET" --cond C3 --orders 0-4 --seeds 0 --n-jobs 1
  echo "DONE $DATASET C3 exit=$?"
done
