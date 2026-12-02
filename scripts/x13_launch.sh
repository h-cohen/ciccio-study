#!/usr/bin/env bash
# Spec x13 launcher: one probe run (or feature build) on one GPU.
# usage: scripts/x13_launch.sh <run_id> <gpu> --probe N1 --dataset grabmyo ...
set -u
run_id="$1"; gpu="$2"; shift 2
repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo" || exit 1
log="experiments/logs/x13_${run_id}.log"
pidf="experiments/pids/x13_${run_id}.pid"
mkdir -p experiments/logs experiments/pids
nohup uv run --project gpu python -m src.x13_probe --gpu "$gpu" "$@" \
    > "$log" 2>&1 &
echo $! > "$pidf"
echo "launched ${run_id} gpu=${gpu} pid=$(cat "$pidf") log=${log}"
