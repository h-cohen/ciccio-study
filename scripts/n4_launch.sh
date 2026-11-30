#!/usr/bin/env bash
# N4 confirmatory launch: rule R3 of src/x26_* on all five datasets,
# 5 orders x 5 seeds = 125 runs (5 reused from results/raw_x26).
#
# Detached, per project rules: the dispatcher writes its own PID to
# experiments/pids/n4.pid and every worker log goes to experiments/logs/.
# Branch R runs on a GPU (UUID-mapped, < 500 MiB used, one run per GPU);
# branch G is computed in the same worker process. Nothing is ever killed.
#
# The dispatcher itself is supervised here: if it dies (a stray signal, a
# reaped process group, a driver hiccup) it is restarted after a short pause
# and skips every (dataset, order, seed) whose result already exists. Per-run
# flock files under experiments/locks/ stop a restart from duplicating a
# worker that is still in flight.
set -uo pipefail
cd "$(dirname "$0")/.."

N4_RESTART_MAX="${N4_RESTART_MAX:-20}"
N4_RESTART_SLEEP="${N4_RESTART_SLEEP:-30}"

mkdir -p experiments/logs experiments/pids results/raw_n4 experiments/locks

(
    for attempt in $(seq 1 "$N4_RESTART_MAX"); do
        echo "[n4] dispatcher attempt $attempt/$N4_RESTART_MAX"
        if uv run python -m src.n4_run --stage run --verbose; then
            echo "[n4] dispatcher finished cleanly"
            exit 0
        else
            rc=$?
        fi
        if [ "$rc" -eq 75 ]; then
            echo "[n4] another dispatcher already owns the lock; supervisor exits"
            exit 0
        fi
        echo "[n4] WARNING dispatcher exited $rc; restarting in ${N4_RESTART_SLEEP}s" >&2
        sleep "$N4_RESTART_SLEEP"
    done
    echo "[n4] ERROR dispatcher restarts exhausted" >&2
    exit 1
) > experiments/logs/n4_launch.log 2>&1 &
echo "launcher pid $!"
