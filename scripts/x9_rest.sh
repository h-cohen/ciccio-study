#!/bin/bash
# x9 remaining runs: grabmyo lift (orders 0-4), then c1 for wisdm and grabmyo (orders 0-4).
# Two runs in parallel, seed 0, --threads 8.
cd /mnt5/home/hadar/projects/minirocket-incremental-learning
mkdir -p experiments/logs experiments/pids

run_job() {
  local ds="$1" method="$2" o="$3"
  local log="experiments/logs/x9_${ds}_${method}_o${o}.log"
  uv run python -m src.x9_gcv --datasets "$ds" --methods "$method" --orders "$o" --seed 0 \
    --threads 8 --report "experiments/reports/x9_rest_${ds}_${method}_o${o}_report.md" \
    > "$log" 2>&1
  echo "DONE x9_${ds}_${method}_o${o}" >> experiments/logs/x9_rest.log
}

jobs=(
  "grabmyo lift 0"
  "grabmyo lift 1"
  "grabmyo lift 2"
  "grabmyo lift 3"
  "grabmyo lift 4"
  "wisdm c1 0"
  "wisdm c1 1"
  "wisdm c1 2"
  "wisdm c1 3"
  "wisdm c1 4"
  "grabmyo c1 0"
  "grabmyo c1 1"
  "grabmyo c1 2"
  "grabmyo c1 3"
  "grabmyo c1 4"
)

for ((i=0; i<${#jobs[@]}; i+=2)); do
  read a b c <<<"${jobs[$i]}"
  read d e f <<<"${jobs[$((i+1))]:-}"
  run_job "$a" "$b" "$c" &
  p1=$!
  if [ -n "$d" ]; then
    run_job "$d" "$e" "$f" &
    p2=$!
    wait "$p1" "$p2"
  else
    wait "$p1"
  fi
done
