#!/usr/bin/env bash
# N10 launch: PREREG_N10.md Step-1 pilot (default) and Step-2 confirmatory
# arm (--grid; user direction D37).
#
#   scripts/n10_launch.sh [--dry-run] [--out-dir DIR] [--jobs PATH] [--max-parallel N]
#   scripts/n10_launch.sh --grid [--dry-run] [--out-dir DIR] [--jobs PATH] [--max-parallel N]
#
#   Default (no --grid), unchanged: the Step-1 selection pilot, 5 jobs:
#   WISDM orders 0-4, seed 0, M=18500 (the Step-1 candidate;
#   n/M 0.786, packed Gram ~653 MiB), --blocks 1 (the unchanged single-lift
#   N5 primal path), --solver primal --g-input n4 --lambda-guard n5b, rule
#   R3 w=0.75.  Selection rule (committed in PREREG_N10.md before any run):
#   M* = 18500 if the seed-0 5-order mean's t(df=4) CI lower bound >= 80.52
#   (TRACE 80.02 + 0.5 margin); otherwise M* = 20000 (N5 curve evidence,
#   WISDM [81.72, 82.73]).  Only WISDM is piloted: at both candidates every
#   other dataset clears TRACE by >= 0.9 pt at seed 0 (N5 curve).  The
#   pilot passed: M* = 18500.
#
#   --grid             the Step-2 confirmatory arm at M* = 18500: 5 datasets
#                      x orders 0-4 x seeds 0-4 = 125 cells, the identical
#                      pinned provenance (--blocks 1, --solver primal,
#                      --g-input n4, --lambda-guard n5b, rule R3), out
#                      <out-dir>/m18500/.  Queue order (N10-CONFIRM task):
#                      wisdm and grabmyo first, then dailysports, har,
#                      uwave.  The 5 done Step-1 pilot cells (WISDM seed 0,
#                      same out tree) are skipped by the reviewed
#                      skip-existing and never rerun -> 120 jobs run.
#                      Job list defaults to <out-dir>/jobs_n10_confirm.json
#                      and the tag to "confirm" (log
#                      experiments/logs/n10_confirm_launch.log, supervisor
#                      pid experiments/pids/n10_confirm.pid).
#   --dry-run          print the job count and the queued jobs and
#                      start nothing (no GPU probe, no RAM wait, no
#                      supervisor); it only writes the job list.  With
#                      --grid it also prints the skip-existing breakdown
#                      (cells / done / to-run) and names the skipped cells.
#   --out-dir DIR      output tree, default results/raw_n10; each run goes
#                      to <out-dir>/m18500/<dataset>_o<order>_s<seed>/.
#   --jobs PATH        job-list path, default <out-dir>/jobs_n10_pilot.json
#                      (pilot) or <out-dir>/jobs_n10_confirm.json (--grid).
#   --max-parallel N   max concurrent workers (default: number of free GPUs).
#
# Device policy is identical to scripts/n5_launch.sh (the same reviewed
# src/n5_run --job-list supervisor): skip-existing on every job dimension
# (dataset, order, seed, m, blocks, solver, g_input, lambda_guard), GPU by
# UUID with the per-device nvidia-smi probe (the global query is broken on
# this host), one worker per free card with < 500 MiB used, each worker on
# its own card as cuda:0, CPU fallback + one retry, RAM guard (24 GiB in
# src/n5_run.py), nohup supervisor with bounded restarts, per-run pid files
# in experiments/pids/, nothing ever killed.  Features come from the x25
# cache when present (the N5 sweep already built the WISDM F2 blocks), so a
# relaunch reuses them.
#
# Environment: N10_RAM_MIN_GIB (default 28), N10_RAM_WAIT_S (default 1800),
# N10_RESTART_MAX (default 20), N10_RESTART_SLEEP (default 30), N10_TAG
# (default pilot, or confirm with --grid) names the log/pid files:
# experiments/logs/n10_<tag>_*.log and the supervisor pid
# experiments/pids/n10_<tag>.pid (default experiments/pids/n10_pilot.pid,
# or experiments/pids/n10_confirm.pid with --grid).
set -uo pipefail
cd "$(dirname "$0")/.."

usage() {
    echo "usage: scripts/n10_launch.sh [--grid] [--dry-run] [--out-dir DIR] [--jobs PATH] [--max-parallel N]" >&2
}

GRID=0
DRY=0
OUTDIR_FLAG=""
JOBS_FLAG=""
MAXPAR_FLAG=""
while [ $# -gt 0 ]; do
    case "$1" in
        --grid)             GRID=1; shift ;;
        --dry-run)          DRY=1; shift ;;
        --out-dir)          OUTDIR_FLAG="${2:-}"; shift 2 ;;
        --out-dir=*)        OUTDIR_FLAG="${1#*=}"; shift ;;
        --jobs)             JOBS_FLAG="${2:-}"; shift 2 ;;
        --jobs=*)           JOBS_FLAG="${1#*=}"; shift ;;
        --max-parallel)     MAXPAR_FLAG="${2:-}"; shift 2 ;;
        --max-parallel=*)   MAXPAR_FLAG="${1#*=}"; shift ;;
        -h|--help)          usage; exit 0 ;;
        -*)                 echo "[n10] ERROR unknown option $1" >&2; usage; exit 2 ;;
        *)                  echo "[n10] ERROR unexpected argument $1" >&2; usage; exit 2 ;;
    esac
done

M=18500                     # PREREG_N10 M* (a priori; not a flag)
OUTDIR="${OUTDIR_FLAG:-results/raw_n10}"
if [ "$GRID" = 1 ]; then
    JOBLIST="${JOBS_FLAG:-$OUTDIR/jobs_n10_confirm.json}"
else
    JOBLIST="${JOBS_FLAG:-$OUTDIR/jobs_n10_pilot.json}"
fi
MAXPAR="${MAXPAR_FLAG:-auto}"
RAM_MIN="${N10_RAM_MIN_GIB:-28}"
RAM_WAIT="${N10_RAM_WAIT_S:-1800}"
RESTART_MAX="${N10_RESTART_MAX:-20}"
RESTART_SLEEP="${N10_RESTART_SLEEP:-30}"

command -v uv >/dev/null || { echo "[n10] ERROR uv not on PATH" >&2; exit 1; }

if [ "$GRID" = 1 ]; then
    TAG="${N10_TAG:-confirm}"
else
    TAG="${N10_TAG:-pilot}"
fi
LOG="experiments/logs/n10_${TAG}_launch.log"

# Materialize the pre-registered N10 queue (5-job pilot, or the 125-cell
# Step-2 confirmatory grid with --grid).  The grid is pinned HERE,
# launcher-only (the pattern of the D35 repin in scripts/n9_launch.sh):
# src/ stays at the reviewed commit and its grid helpers are not used;
# only the reviewed src.n5_run job schema and supervisor run the queue,
# so this launcher cannot silently run another provenance.  --out-dir
# only moves the tree.  Only the job list's parent is created here, so a
# --jobs PATH outside the repo leaves the repo untouched.
mkdir -p "$(dirname "$JOBLIST")"
echo "[n10] writing job list (grid=${GRID}) -> $JOBLIST"
uv run python - "$JOBLIST" "$OUTDIR" "$M" "$GRID" <<'PYGEN' || exit $?
import json
import sys
from pathlib import Path

from src import n5_run

m = int(sys.argv[3])
base = Path(sys.argv[2])
grid = bool(int(sys.argv[4]))
if grid:
    # PREREG_N10 Step 2 (confirmatory, M* = 18500 from the Step-1 pilot):
    # 5 datasets x orders 0-4 x seeds 0-4 = 125 cells, the identical
    # pinned provenance as the pilot (blocks 1 single-lift N5 primal
    # path, --g-input n4 --lambda-guard n5b, rule R3).  Queue order
    # (N10-CONFIRM task): wisdm and grabmyo first, then dailysports,
    # har, uwave; prio pins it.  The 5 done pilot cells (WISDM seed 0,
    # same out tree) are skipped by the reviewed is_done, never rerun.
    jobs = []
    for dataset in ("wisdm", "grabmyo", "dailysports", "har", "uwave"):
        for order in range(5):
            for seed in range(5):
                jobs.append({
                    "dataset": dataset, "order": int(order),
                    "seed": int(seed), "m": m, "blocks": 1,
                    "solver": "primal", "g_input": "n4",
                    "lambda_guard": "n5b", "rules": list(n5_run.RULES),
                    "prio": len(jobs), "out_dir": str(base / f"m{m}"),
                })
    assert len(jobs) == 125, len(jobs)
    keys = {(j["dataset"], j["order"], j["seed"], j["m"], j["blocks"])
            for j in jobs}
    assert len(keys) == 125, "duplicate confirm cell"
    assert {(j["dataset"], j["order"], j["seed"]) for j in jobs
            if j["dataset"] == "wisdm" and j["seed"] == 0} \
        == {("wisdm", o, 0) for o in range(5)}, "pilot cells not queued"
    label = "N10 confirm grid"
else:
    # PREREG_N10 Step 1: WISDM orders 0-4, seed 0, M=18500, blocks=1 (the
    # unchanged single-lift N5 primal path, bit-identical), pinned
    # --g-input n4 --lambda-guard n5b, rule R3 -> 5 pilot jobs,
    # out_dir <out>/m<M>.
    jobs = [{
        "dataset": "wisdm", "order": order, "seed": 0, "m": m,
        "blocks": 1, "solver": "primal", "g_input": "n4",
        "lambda_guard": "n5b", "rules": list(n5_run.RULES),
        "prio": order, "out_dir": str(base / f"m{m}"),
    } for order in range(5)]
    assert len(jobs) == 5, len(jobs)
    keys = {(j["dataset"], j["order"], j["seed"], j["m"], j["blocks"])
            for j in jobs}
    assert len(keys) == 5, "duplicate pilot cell"
    assert {j["dataset"] for j in jobs} == {"wisdm"}
    label = "N10 pilot grid"
path = Path(sys.argv[1])
path.write_text(json.dumps({"jobs": jobs}, indent=1) + "\n")
n5_run._preview(jobs, f"{label} {path}")
PYGEN

# --dry-run: show the queue and stop.  Nothing is launched, probed or
# waited for; only the (already materialized) job list was written.  With
# --grid it also prints the skip-existing breakdown through the reviewed
# is_done, so the 5 done pilot cells show up as skipped, not rerun.
if [ "$DRY" = 1 ]; then
    uv run python -m src.n5_run --print-jobs "$JOBLIST" \
        --m "$M" --g-input n4 --lambda-guard n5b --blocks 1 || exit $?
    if [ "$GRID" = 1 ]; then
        uv run python - "$JOBLIST" <<'PYDRY' || exit $?
import sys

from src import n5_run

jobs = n5_run._queue_order(n5_run.read_job_list(sys.argv[1]))
done = [j for j in jobs if n5_run.is_done(j)]
todo = [j for j in jobs if not n5_run.is_done(j)]
print(f"[n10] confirm dry-run: {len(jobs)} cells, {len(done)} done "
      f"(skipped, not rerun), {len(todo)} to run", flush=True)
for j in done:
    print(f"[n10]   skip {n5_run.job_summary(j)}", flush=True)
PYDRY
    fi
    echo "[n10] dry-run: nothing launched (would write $OUTDIR/m$M, log $LOG)"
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
        echo "[n10] ERROR only ${avail} GiB available (< ${RAM_MIN} GiB) after ${waited}s; not launching" >&2
        exit 1
    fi
    echo "[n10] waiting for RAM: ${avail} GiB < ${RAM_MIN} GiB (${waited}/${RAM_WAIT}s)"
    sleep 30
    waited=$((waited + 30))
    avail=$(ram_avail_gib)
done

n_gpu=$(free_gpu_uuids | wc -l)
if [ "$MAXPAR" = "auto" ]; then
    MAXPAR=$(( n_gpu > 0 ? n_gpu : 1 ))
fi

echo "[n10] out=${OUTDIR} jobs=${JOBLIST} ram=${avail}GiB free_gpus=${n_gpu} max_parallel=${MAXPAR}"

(
    PIDFILE="experiments/pids/n10_${TAG}.pid"
    trap 'rm -f "$PIDFILE"' EXIT
    for attempt in $(seq 1 "$RESTART_MAX"); do
        echo "[n10] supervisor attempt ${attempt}/${RESTART_MAX} $(date -Is)"
        # --m/--blocks/--g-input/--lambda-guard are only fill defaults:
        # every queued job carries its own m / blocks / out_dir; the
        # supervisor pidfile inside the driver is n5_dispatch_m18500.pid
        # (no N5 dispatch runs at that width).
        if uv run python -m src.n5_run --job-list "$JOBLIST" --m "$M" \
                --blocks 1 --g-input n4 --lambda-guard n5b \
                --out-dir "$OUTDIR" --max-parallel "$MAXPAR" --verbose; then
            echo "[n10] supervisor finished cleanly $(date -Is)"
            exit 0
        else
            rc=$?
        fi
        echo "[n10] WARNING supervisor exited ${rc}; restarting in ${RESTART_SLEEP}s" >&2
        sleep "$RESTART_SLEEP"
    done
    echo "[n10] ERROR supervisor restarts exhausted" >&2
    exit 1
) >"$LOG" 2>&1 &
sup=$!
echo "$sup" > "experiments/pids/n10_${TAG}.pid"
echo "launcher pid ${sup} (out ${OUTDIR}/m${M}, log ${LOG}, pid experiments/pids/n10_${TAG}.pid)"
