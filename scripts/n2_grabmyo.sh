#!/usr/bin/env bash
# GrabMyo confirmatory batch of PREREG_N2 (Amendment 1): variants A,B x
# orders 0-4 x seeds 0-4 = 25 jobs / 50 runs, nothing else.  Results go to
# results/raw_n2/; per-job logs to experiments/logs/n2_grabmyo_o<o>_s<s>.log
# and per-job PIDs to experiments/pids/n2_<job>.pid (both written by the
# scheduler).  The launcher PID is recorded in experiments/pids/n2_grabmyo.pid.
#
#     bash scripts/n2_grabmyo.sh
#     tail -f experiments/logs/n2_grabmyo.out
#
# To stop the batch, kill only the launcher PID recorded above and the
# per-job PIDs in experiments/pids/n2_<job>.pid; never pkill/killall.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p experiments/pids experiments/logs
nohup uv run --project gpu python -m src.n2_run --stage confirm \
    --datasets grabmyo --orders 0-4 --seeds 0-4 --variants A,B \
    > experiments/logs/n2_grabmyo.out 2>&1 &
echo $! > experiments/pids/n2_grabmyo.pid
echo "[n2_grabmyo] launcher pid $(cat experiments/pids/n2_grabmyo.pid), " \
     "log experiments/logs/n2_grabmyo.out"
