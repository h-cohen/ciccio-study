#!/usr/bin/env bash
# N9 pilot launch: block-diagonal ridge ensemble at equal memory
# (experiments/specs/n9_block_ensemble.md, user-authorized 2026-12-06).
#
#   scripts/n9_launch.sh [--dry-run] [--out-dir DIR] [--jobs PATH] [--max-parallel N]
#
#   30 pilot jobs: WISDM + GrabMyo (the M-sensitive datasets), orders 0-4,
#   seed 0, arms (D35, user 2026-12-06; 8x5000 dropped after the review)
#     E-4x7500    B=4, per-block m=7500   -> <out>/b4_m7500/   (~430 MiB Gram)
#     E-3x9000    B=3, per-block m=9000   -> <out>/b3_m9000/   (~464 MiB Gram)
#     E-2x11000   B=2, per-block m=11000  -> <out>/b2_m11000/  (~462 MiB Gram)
#   all --solver primal --g-input n4 --lambda-guard n5b, rule R3 w=0.75.
#   The single M=15000 seed-0 baseline comes from the N5 records (no rerun).
#
#   --dry-run          print the job count (30) and the first 12 queued jobs
#                      and start nothing (no GPU probe, no RAM wait, no
#                      supervisor); it only writes the job list.
#   --out-dir DIR      output tree, default results/raw_n9; each run goes to
#                      <out-dir>/b<B>_m<m>/<dataset>_o<order>_s<seed>/.
#   --jobs PATH        job-list path, default <out-dir>/jobs_n9_pilot.json.
#   --max-parallel N   max concurrent workers (default: number of free GPUs).
#
# Device policy is identical to scripts/n5_launch.sh (the same
# src/n5_run --job-list supervisor): skip-existing on every job dimension
# (dataset, order, seed, m, blocks, solver, g_input, lambda_guard), GPU by
# UUID with the per-device nvidia-smi probe (the global query is broken on
# this host), one worker per free card with < 500 MiB used, CPU fallback +
# one retry, RAM guard (24 GiB, GrabMyo 40 GiB in src/n5_run.py), nohup
# supervisor with bounded restarts, per-run pid files in experiments/pids/,
# nothing ever killed.  Features come from the x25 cache when present (the
# N5 sweep already built the WISDM / GrabMyo F2 blocks), so a relaunch
# reuses them.
#
# Environment: N9_RAM_MIN_GIB (default 28), N9_RAM_WAIT_S (default 1800),
# N9_RESTART_MAX (default 20), N9_RESTART_SLEEP (default 30), N9_TAG
# (default pilot_<basename of out-dir>) name the log/pid files, so a check
# like E1 can write experiments/logs/n9_<tag>_*.log.
set -uo pipefail
cd "$(dirname "$0")/.."

usage() {
    echo "usage: scripts/n9_launch.sh [--dry-run] [--out-dir DIR] [--jobs PATH] [--max-parallel N]" >&2
}

DRY=0
OUTDIR_FLAG=""
JOBS_FLAG=""
MAXPAR_FLAG=""
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run)          DRY=1; shift ;;
        --out-dir)          OUTDIR_FLAG="${2:-}"; shift 2 ;;
        --out-dir=*)        OUTDIR_FLAG="${1#*=}"; shift ;;
        --jobs)             JOBS_FLAG="${2:-}"; shift 2 ;;
        --jobs=*)           JOBS_FLAG="${1#*=}"; shift ;;
        --max-parallel)     MAXPAR_FLAG="${2:-}"; shift 2 ;;
        --max-parallel=*)   MAXPAR_FLAG="${1#*=}"; shift ;;
        -h|--help)          usage; exit 0 ;;
        -*)                 echo "[n9] ERROR unknown option $1" >&2; usage; exit 2 ;;
        *)                  echo "[n9] ERROR unexpected argument $1" >&2; usage; exit 2 ;;
    esac
done

OUTDIR="${OUTDIR_FLAG:-results/raw_n9}"
JOBLIST="${JOBS_FLAG:-$OUTDIR/jobs_n9_pilot.json}"
MAXPAR="${MAXPAR_FLAG:-auto}"
RAM_MIN="${N9_RAM_MIN_GIB:-28}"
RAM_WAIT="${N9_RAM_WAIT_S:-1800}"
RESTART_MAX="${N9_RESTART_MAX:-20}"
RESTART_SLEEP="${N9_RESTART_SLEEP:-30}"

command -v uv >/dev/null || { echo "[n9] ERROR uv not on PATH" >&2; exit 1; }

TAG="${N9_TAG:-pilot_$(basename "$OUTDIR")}"
LOG="experiments/logs/n9_${TAG}_launch.log"

# Materialize the pre-registered 30-job pilot queue.  D35 (user 2026-12-06)
# changed the arms AFTER the code review (8x5000 dropped: HAR/DailySports
# final task would sit inside the n/m band), so the arms are pinned HERE,
# launcher-only; src/ stays at the reviewed commit (its N9_ARMS /
# --gen-n9-grid keep the superseded 20-job grid and are no longer called).
# Everything else stays pinned by the reviewed src.n5_run.pilot_grid_n9:
# WISDM + GrabMyo, orders 0-4, seed 0, --solver primal --g-input n4
# --lambda-guard n5b, rule R3, per-arm out_dir b<B>_m<m>, GrabMyo-first
# queue, so this launcher cannot silently run another provenance;
# --out-dir only moves the tree.  Only the job list's parent is created
# here, so a --jobs PATH outside the repo leaves the repo untouched.
mkdir -p "$(dirname "$JOBLIST")"
echo "[n9] writing pilot job list -> $JOBLIST"
uv run python - "$JOBLIST" "$OUTDIR" <<'PYGEN' || exit $?
import json
import sys
from pathlib import Path

from src import n5_run

# D35 arms (launcher-pinned, supersedes src's N9_ARMS):
# 3 arms x 2 datasets x orders 0-4, seed 0 = 30 pilot jobs.
n5_run.N9_ARMS = ((4, 7_500), (3, 9_000), (2, 11_000))
n5_run.N9_PILOT_JOBS = 30
jobs = n5_run.pilot_grid_n9(base_out_dir=sys.argv[2])
assert len(jobs) == 30
assert {(j["blocks"], j["m"]) for j in jobs} == \
    {(4, 7_500), (3, 9_000), (2, 11_000)}
path = Path(sys.argv[1])
path.write_text(json.dumps({"jobs": jobs}, indent=1) + "\n")
n5_run._preview(jobs, f"N9 pilot grid {path}")
PYGEN

# --dry-run: show the queue and stop.  Nothing is launched, probed or waited
# for; only the (already materialized) job list was written.
if [ "$DRY" = 1 ]; then
    uv run python -m src.n5_run --print-jobs "$JOBLIST" || exit $?
    echo "[n9] dry-run: nothing launched (would write $OUTDIR, log $LOG)"
    exit 0
fi

mkdir -p experiments/logs experiments/pids "$OUTDIR"

ram_avail_gib() { awk '/MemAvailable/{printf "%d", $2/1048576}' /proc/meminfo; }

# free GPUs by UUID (per-device probe; the global query is broken on this host)
free_gpu_uuids() {
    local i txt uuid used util
    for i in 0 1 2 3 4 5 6 7; do
        txt=$(timeout 5 nvidia-smi -i "$i" \
              --query-gpu=uuid,memory.used,utilization.gpu \
              --format=csv,noheader,nounits 2>/dev/null | head -1) || continue
        [ -n "$txt" ] || continue
        uuid=$(echo "$txt" | cut -d, -f1 | tr -d ' ')
        used=$(echo "$txt" | cut -d, -f2 | tr -d ' ')
        util=$(echo "$txt" | cut -d, -f3 | tr -d ' ')
        case "$uuid" in GPU-*) ;; *) continue;; esac
        [ "$used" -lt 500 ] && [ "$util" -eq 0 ] && echo "$uuid"
    done
}

# RAM guard (shared 251 GB node; other users' jobs matter): wait for room
# before starting the supervisor, as n5_launch.sh does.
waited=0
avail=$(ram_avail_gib)
while [ "$avail" -lt "$RAM_MIN" ]; do
    if [ "$waited" -ge "$RAM_WAIT" ]; then
        echo "[n9] ERROR only ${avail} GiB available (< ${RAM_MIN} GiB) after ${waited}s; not launching" >&2
        exit 1
    fi
    echo "[n9] waiting for RAM: ${avail} GiB < ${RAM_MIN} GiB (${waited}/${RAM_WAIT}s)"
    sleep 30
    waited=$((waited + 30))
    avail=$(ram_avail_gib)
done

n_gpu=$(free_gpu_uuids | wc -l)
if [ "$MAXPAR" = "auto" ]; then
    MAXPAR=$(( n_gpu > 0 ? n_gpu : 1 ))
fi

echo "[n9] out=${OUTDIR} jobs=${JOBLIST} ram=${avail}GiB free_gpus=${n_gpu} max_parallel=${MAXPAR}"

(
    PIDFILE="experiments/pids/n9_${TAG}.pid"
    trap 'rm -f "$PIDFILE"' EXIT
    for attempt in $(seq 1 "$RESTART_MAX"); do
        echo "[n9] supervisor attempt ${attempt}/${RESTART_MAX} $(date -Is)"
        # --m 7500 is only the fill default: every pilot job carries its
        # own m / blocks / out_dir; the supervisor pidfile inside the driver
        # is n5_dispatch_m7500.pid (no N5 dispatch runs at that width).
        if uv run python -m src.n5_run --job-list "$JOBLIST" --m 7500 \
                --g-input n4 --lambda-guard n5b \
                --out-dir "$OUTDIR" --max-parallel "$MAXPAR" --verbose; then
            echo "[n9] supervisor finished cleanly $(date -Is)"
            exit 0
        else
            rc=$?
        fi
        echo "[n9] WARNING supervisor exited ${rc}; restarting in ${RESTART_SLEEP}s" >&2
        sleep "$RESTART_SLEEP"
    done
    echo "[n9] ERROR supervisor restarts exhausted" >&2
    exit 1
) >"$LOG" 2>&1 &
sup=$!
echo "$sup" > "experiments/pids/n9_${TAG}.pid"
echo "launcher pid ${sup} (log ${LOG}, pid experiments/pids/n9_${TAG}.pid)"
