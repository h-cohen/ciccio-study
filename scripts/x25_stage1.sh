#!/usr/bin/env bash
# x25_wisdm Stage 1 launcher: one process per free GPU (by UUID ordinal), PID
# and log per cell.  Ordinals here are CUDA ordinals of src.x13_probe
# (0,1,2 -> smi 0,1,2; 3,4,5 -> smi 4,6,7).  This node currently has ordinals
# 0, 2, 4, 5 free (1 and 3 are used by other jobs), so the waves below use
# exactly those four.
#
#   scripts/x25_stage1.sh batch1                 # order 0, wave A
#   scripts/x25_stage1.sh batch2                 # order 0, wave B
#   scripts/x25_stage1.sh batch3                 # order 0, wave C
#   scripts/x25_stage1.sh orders14 F2 H2K8       # orders 1-4 for one cell
#
# Every process runs src.x25_run for exactly one (feature, head, order, seed)
# cell, so no shared source or config file is edited concurrently.  Logs go to
# experiments/logs/, PIDs to experiments/pids/ (only these PIDs are ever
# touched; no pkill / killall).
set -u
cd "$(dirname "$0")/.." || exit 1
LOG_DIR=experiments/logs
PID_DIR=experiments/pids
CACHE_ROOT="${X25_CACHE_ROOT:-/tmp/opencode/x25_cache}"
mkdir -p "$LOG_DIR" "$PID_DIR"

launch() {  # feature head order gpu
  local f=$1 h=$2 o=$3 g=$4
  local id="wisdm_${f}_${h}_o${o}_s0"
  if [ -s "$PID_DIR/${id}.pid" ] && kill -0 "$(cat "$PID_DIR/${id}.pid")" 2>/dev/null; then
    echo "[launch] $id already running (pid $(cat "$PID_DIR/${id}.pid"))"
    return 0
  fi
  nohup uv run --project gpu python -m src.x25_run \
      --features "$f" --heads "$h" --orders "$o" --seed 0 --gpu "$g" \
      --threads 7 --cache-root "$CACHE_ROOT" \
      > "$LOG_DIR/${id}.log" 2>&1 &
  echo $! > "$PID_DIR/${id}.pid"
  echo "[launch] $id gpu=$g pid=$!"
}

wait_ids() {  # run ids
  local id p rc=0
  for id in "$@"; do
    p=$(cat "$PID_DIR/${id}.pid")
    wait "$p" || rc=1
    echo "[done] $id rc=0"
  done
  return $rc
}

case "${1:-}" in
  batch1)
    launch F1 H2K4 0 0
    launch F1 H2K8 0 2
    launch F1 H3   0 4
    launch F2 H1   0 5
    wait_ids wisdm_F1_H2K4_o0_s0 wisdm_F1_H2K8_o0_s0 wisdm_F1_H3_o0_s0 \
             wisdm_F2_H1_o0_s0
    ;;
  batch1b)
    launch F1 H2K4 0 0
    launch F1 H2K8 0 2
    launch F2 H2K4 0 4
    launch F2 H2K8 0 5
    wait_ids wisdm_F1_H2K4_o0_s0 wisdm_F1_H2K8_o0_s0 wisdm_F2_H2K4_o0_s0 \
             wisdm_F2_H2K8_o0_s0
    ;;
  batch2)
    launch F2 H2K4 0 0
    launch F2 H2K8 0 2
    launch F3 H1   0 4
    launch F3 H2K4 0 5
    wait_ids wisdm_F2_H2K4_o0_s0 wisdm_F2_H2K8_o0_s0 wisdm_F3_H1_o0_s0 \
             wisdm_F3_H2K4_o0_s0
    ;;
  batch3)
    launch F3 H1   0 0
    launch F3 H2K4 0 2
    launch F3 H2K8 0 4
    launch F3 H3   0 5
    wait_ids wisdm_F3_H1_o0_s0 wisdm_F3_H2K4_o0_s0 wisdm_F3_H2K8_o0_s0 \
             wisdm_F3_H3_o0_s0
    ;;
  batch3b)
    launch F1 H1 0 0
    wait_ids wisdm_F1_H1_o0_s0
    ;;
  orders14)
    f=$2; h=$3; ids=(); gpus=(0 2 4 5); i=0
    for o in 1 2 3 4; do
      launch "$f" "$h" "$o" "${gpus[$i]}"
      ids+=("wisdm_${f}_${h}_o${o}_s0")
      i=$(( (i + 1) % 4 ))
    done
    wait_ids "${ids[@]}"
    ;;
  orders14_pair)
    f=$2; h1=$3; h2=$4; ids=()
    for o in 1 2; do
      launch "$f" "$h1" "$o" 0
      launch "$f" "$h2" "$o" 2
      ids+=("wisdm_${f}_${h1}_o${o}_s0" "wisdm_${f}_${h2}_o${o}_s0")
    done
    launch "$f" "$h1" 3 4
    launch "$f" "$h2" 3 5
    ids+=("wisdm_${f}_${h1}_o3_s0" "wisdm_${f}_${h2}_o3_s0")
    launch "$f" "$h1" 4 4
    launch "$f" "$h2" 4 5
    ids+=("wisdm_${f}_${h1}_o4_s0" "wisdm_${f}_${h2}_o4_s0")
    wait_ids "${ids[@]}"
    ;;
  retry4)
    launch F2 H2K8 1 0
    launch F2 H3   1 2
    launch F2 H2K8 3 4
    launch F2 H3   4 5
    wait_ids wisdm_F2_H2K8_o1_s0 wisdm_F2_H3_o1_s0 wisdm_F2_H2K8_o3_s0 \
             wisdm_F2_H3_o4_s0
    ;;
  report)
    uv run python -m src.x25_run --report-only
    ;;
  *)
    echo "usage: $0 batch1|batch2|batch3|orders14 <feature> <head>|report" >&2
    exit 2
    ;;
esac
