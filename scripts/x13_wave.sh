#!/usr/bin/env bash
# Spec x13 wave runner: launch probe runs (one process per GPU), wait, summarise.
# usage: WAVE=/path/desc.sh bash scripts/x13_wave.sh
set -u
cd /mnt5/home/hadar/projects/minirocket-incremental-learning || exit 1
mkdir -p experiments/logs experiments/pids

pids=()

launch() {
    local run_id="$1" gpu="$2"
    shift 2
    local log="experiments/logs/x13_${run_id}.log"
    local pidf="experiments/pids/x13_${run_id}.pid"
    nohup uv run --project gpu python -m src.x13_probe --gpu "$gpu" "$@" \
        > "$log" 2>&1 &
    echo $! > "$pidf"
    pids+=("$!")
    echo "launched ${run_id} gpu=${gpu} pid=$!"
}

wait_all() {
    local fail=0
    for p in "${pids[@]:-}"; do
        [ -n "$p" ] || continue
        if ! wait "$p"; then
            fail=$((fail + 1))
            echo "job pid=$p FAILED"
        fi
    done
    pids=()
    echo "--- subwave done (failed=${fail}) ---"
}

source "${WAVE:?set WAVE to a wave description file}"
wait_all
echo "--- all waves done ---"
