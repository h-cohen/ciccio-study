#!/usr/bin/env bash
# N3-WISDM confirmatory launcher (PREREG_N3_WISDM.md): config F2 + H3,
# orders 0-4 x seeds 1-4 (20 new runs; seed 0 already exists in the x25
# results and is reused, not rerun).
#
#   nohup scripts/n3w_launch.sh > experiments/logs/n3w_launch.log 2>&1 &
#   echo $! > experiments/pids/n3w.pid        # done by the caller
#
# Each run is one process: uv run --project gpu python -m src.x25_run with a
# fixed --gpu ordinal (checked free by smi MiB, < 500) and --threads 7, per the
# x25 convention.  The x25 runner writes metrics to
# results/raw_x25/wisdm_F2_H3_o<o>_s<s>/metrics.json and appends one line to
# experiments/results.jsonl.  Only PIDs recorded in experiments/pids/n3w_*.pid
# are ever waited on; no pkill / killall.
set -u
cd "$(dirname "$0")/.." || exit 1
LOG_DIR=experiments/logs
PID_DIR=experiments/pids
CACHE_ROOT=/tmp/opencode/x25_cache
CUDA_TO_SMI=(0 1 2 4 6 7)   # x13_probe.CUDA_TO_SMI
MAX_USED=500
mkdir -p "$LOG_DIR" "$PID_DIR" "$CACHE_ROOT"

# free CUDA ordinals on this node (by smi memory used and utilisation)
free_ords() {
  local o smi used
  for o in 0 1 2 3 4 5; do
    smi=${CUDA_TO_SMI[$o]}
    used=$(nvidia-smi -i "$smi" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null) || continue
    [ -n "$used" ] && [ "$used" -lt "$MAX_USED" ] && echo "$o"
  done
}

# launch one run: feature head order seed ordinal
launch() {
  local f=$1 h=$2 o=$3 s=$4 g=$5
  local id="wisdm_${f}_${h}_o${o}_s${s}"
  if [ -s "$PID_DIR/${id}.pid" ] && kill -0 "$(cat "$PID_DIR/${id}.pid")" 2>/dev/null; then
    echo "[launch] $id already running (pid $(cat "$PID_DIR/${id}.pid"))" >&2
    cat "$PID_DIR/${id}.pid"
    return 0
  fi
  nohup uv run --project gpu python -m src.x25_run \
      --features "$f" --heads "$h" --orders "$o" --seed "$s" --gpu "$g" \
      --threads 7 --cache-root "$CACHE_ROOT" \
      > "$LOG_DIR/${id}.log" 2>&1 &
  local pid=$!
  echo "$pid" > "$PID_DIR/${id}.pid"
  echo "[launch] $id gpu=$g pid=$pid" >&2
  echo "$pid"
}

# one wave: feature head [order seed ...]; assigns pairs to free ordinals
wave() {
  local f=$1 h=$2; shift 2
  local -a pairs=("$@")
  local ords=(); mapfile -t ords < <(free_ords)
  echo "[wave] free ordinals: ${ords[*]:-none}"
  local -a pids=()
  for pair in "${pairs[@]}"; do
    local o=${pair%%:*} s=${pair##*:}
    while [ ${#ords[@]} -eq 0 ]; do   # wait for a GPU to free up
      sleep 60
      ords=(); mapfile -t ords < <(free_ords)
    done
    local g=${ords[0]}
    ords=("${ords[@]:1}")
    pids+=("$(launch "$f" "$h" "$o" "$s" "$g")")
  done
  echo "[wave] waiting on ${#pids[@]} pids: ${pids[*]}"
  local -A failed=()
  while [ ${#pids[@]} -gt 0 ]; do
    local -a alive=()
    for p in "${pids[@]}"; do
      if kill -0 "$p" 2>/dev/null; then
        alive+=("$p")
      elif [ -z "${failed[$p]:-}" ]; then
        failed[$p]=1
        # a finished run leaves its metrics.json behind; a failed one does not
        echo "[wave] pid $p exited"
      fi
    done
    pids=("${alive[@]}")
    [ ${#pids[@]} -gt 0 ] || break
    sleep 15
  done
  echo "[wave] done"
  return 0
}

# 5 waves x 4 runs (seeds 1-4, orders 0-4); wave = seed-major so each wave
# touches four distinct (order, seed) feature caches
wave F2 H3 0:1 1:1 2:1 3:1
wave F2 H3 4:1 0:2 1:2 2:2
wave F2 H3 3:2 4:2 0:3 1:3
wave F2 H3 2:3 3:3 4:3 0:4
wave F2 H3 1:4 2:4 3:4 4:4

# sweep: rerun (once each, serially on a free GPU) any cell whose metrics.json
# is still missing (e.g. a GPU was grabbed by another job between the check
# and the launch)
for s in 1 2 3 4; do for o in 0 1 2 3 4; do
  f=results/raw_x25/wisdm_F2_H3_o${o}_s${s}/metrics.json
  if [ ! -s "$f" ]; then
    echo "[sweep] missing $f"
    ords=(); mapfile -t ords < <(free_ords)
    while [ ${#ords[@]} -eq 0 ]; do sleep 60; ords=(); mapfile -t ords < <(free_ords); done
    pid=$(launch F2 H3 "$o" "$s" "${ords[0]}")
    while kill -0 "$pid" 2>/dev/null; do sleep 15; done
    if [ ! -s "results/raw_x25/wisdm_F2_H3_o${o}_s${s}/metrics.json" ]; then
      echo "[sweep] $o s$s FAILED"
    fi
  fi
done; done

echo "[n3w] all waves finished $(date -Is)"
