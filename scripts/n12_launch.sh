#!/usr/bin/env bash
# N12 launch: PREREG_N12.md low-memory confirmatory arm at M = 5,000
# (retained state ~52-58 MiB; the only change vs the N10 provenance is the
# lift width).
#
#   scripts/n12_launch.sh [--dry-run] [--out-dir DIR] [--jobs PATH]
#                         [--max-parallel N] [--cells DATASET:ORDER:SEED[,...]]
#
#   Grid: 5 datasets x orders 0-4 x seeds 0-4 = 125 cells, the identical
#   pinned provenance as N10 (PREREG_N10 / D41): --blocks 1 (the unchanged
#   single-lift N5 primal path), --solver primal --g-input n4
#   --lambda-guard n5b, rule R3 w=0.75, identical device policy.  Only
#   --m 5000 differs.  Queue order follows N10 confirm: wisdm, grabmyo,
#   dailysports, har, uwave; prio pins it.  Out dir
#   <out-dir>/m5000/<dataset>_o<order>_s<seed>/.
#
#   --dry-run          write the job list, print the cell count, the
#                      skip-existing breakdown and the first 12 queued jobs;
#                      start nothing (no GPU probe, no RAM wait, no
#                      supervisor).
#   --out-dir DIR      output tree, default results/raw_n12.
#   --jobs PATH        job-list path, default <out-dir>/jobs_n12.json.
#   --max-parallel N   max concurrent workers (default: number of free GPUs).
#   --cells SPEC       materialize only these cells (repeatable / comma
#                      separated DATASET:ORDER:SEED).  A smoke-test and
#                      recovery aid only: the bare launcher is the grid.
#
# Seed-0 N5-curve reuse is NOT active -- provenance mismatch, decided here
# from the records, not from the PREREG prose:
#   results/raw_n5_prereg/m5000/<dataset>_o<order>_s0/metrics.json has
#   lambda_guard ABSENT for all 25 cells (n5_run only writes the field when
#   it is not "none", so absent == "none"), while PREREG_N12 pins the N10
#   method with --lambda-guard n5b.  The curve was also produced at
#   git a01b21f (N10 at 663bd93).  PREREG_N12 authorizes reuse only for
#   "the identical code path", so the reused cells would not be N12
#   provenance and all 125 cells (seed 0 included) run.  This is also
#   mechanically enforced: src.n5_run.is_done compares lambda_guard, so
#   queueing seed-0 jobs against the raw_n5_prereg tree (option a) would
#   NOT skip them, and copying those dirs into raw_n12 (option b) would
#   leave them re-run anyway.
#
# Device policy (unchanged from scripts/n10_launch.sh -> src/n5_run.py):
# skip-existing on every job dimension (dataset, order, seed, m, blocks,
# solver, g_input, lambda_guard); GPU by UUID with the per-device
# nvidia-smi probe (the global query is broken on this host), one worker per
# free card with < 500 MiB used and 0% util, each worker on its own card as
# cuda:0, CPU fallback + one retry, RAM guard (24 GiB in src/n5_run.py),
# nohup supervisor with bounded restarts, per-run pid files in
# experiments/pids/, nothing ever killed.  Features come from the x25 cache
# when present.
#
# Ledger: each completed run appends ONE line to experiments/results.jsonl
# (existing schema, via src.n5_run.append_results_jsonl with
# record_results) tagged exp_id "n12".  The N5/N10 launchers never wrote the
# ledger from a worker, so there is no second append path.  For smoke runs
# (--cells) override N12_RECORD_EXP_ID / N12_RECORD_NOTES so the line is
# visibly non-confirmatory (notes "dry_run", the x10 convention).
#
# Environment: N12_RAM_MIN_GIB (default 28), N12_RAM_WAIT_S (default 1800),
# N12_RESTART_MAX (default 20), N12_RESTART_SLEEP (default 30), N12_TAG
# (default n12) names the log/pid files: experiments/logs/<tag>_launch.log
# and the supervisor pid experiments/pids/<tag>.pid (default
# experiments/pids/n12.pid).  N12_RECORD_EXP_ID (default n12) and
# N12_RECORD_NOTES (default the N12 provenance line).
set -uo pipefail
cd "$(dirname "$0")/.."

usage() {
    echo "usage: scripts/n12_launch.sh [--dry-run] [--out-dir DIR] [--jobs PATH]" \
         "[--max-parallel N] [--cells DATASET:ORDER:SEED[,...]]" >&2
}

DRY=0
OUTDIR_FLAG=""
JOBS_FLAG=""
MAXPAR_FLAG=""
CELLS=""
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run)          DRY=1; shift ;;
        --out-dir)          OUTDIR_FLAG="${2:-}"; shift 2 ;;
        --out-dir=*)        OUTDIR_FLAG="${1#*=}"; shift ;;
        --jobs)             JOBS_FLAG="${2:-}"; shift 2 ;;
        --jobs=*)           JOBS_FLAG="${1#*=}"; shift ;;
        --max-parallel)     MAXPAR_FLAG="${2:-}"; shift 2 ;;
        --max-parallel=*)   MAXPAR_FLAG="${1#*=}"; shift ;;
        --cells)            CELLS="${CELLS:+$CELLS,}${2:-}"; shift 2 ;;
        --cells=*)          CELLS="${CELLS:+$CELLS,}${1#*=}"; shift ;;
        -h|--help)          usage; exit 0 ;;
        -*)                 echo "[n12] ERROR unknown option $1" >&2; usage; exit 2 ;;
        *)                  echo "[n12] ERROR unexpected argument $1" >&2; usage; exit 2 ;;
    esac
done

M=5000                      # PREREG_N12 (a priori; not a flag)
OUTDIR="${OUTDIR_FLAG:-results/raw_n12}"
JOBLIST="${JOBS_FLAG:-$OUTDIR/jobs_n12.json}"
MAXPAR="${MAXPAR_FLAG:-auto}"
RAM_MIN="${N12_RAM_MIN_GIB:-28}"
RAM_WAIT="${N12_RAM_WAIT_S:-1800}"
RESTART_MAX="${N12_RESTART_MAX:-20}"
RESTART_SLEEP="${N12_RESTART_SLEEP:-30}"
TAG="${N12_TAG:-n12}"
REC_EXP_ID="${N12_RECORD_EXP_ID:-n12}"
REC_NOTES="${N12_RECORD_NOTES:-n12 low-memory confirmatory (PREREG_N12): N10 path (R3, primal, g_input n4, guard n5b, w=0.75) at M=5000}"
LOG="experiments/logs/${TAG}_launch.log"

command -v uv >/dev/null || { echo "[n12] ERROR uv not on PATH" >&2; exit 1; }

# Materialize the N12 queue.  The grid is pinned HERE, launcher-only (the
# N10 pattern): src/ stays at the reviewed commit and its grid helpers are
# not used; only the reviewed src.n5_run job schema and supervisor run the
# queue, so this launcher cannot silently run another provenance.
# --out-dir only moves the tree.  Only the job list's parent is created here,
# so a --jobs PATH outside the repo leaves the repo untouched.
mkdir -p "$(dirname "$JOBLIST")"
echo "[n12] writing job list -> $JOBLIST"
uv run python - "$JOBLIST" "$OUTDIR" "$M" "$CELLS" "$REC_EXP_ID" "$REC_NOTES" <<'PYGEN' || exit $?
import json
import sys
from pathlib import Path

from src import n5_run

m = int(sys.argv[3])
base = Path(sys.argv[2])
cells = [c.strip() for c in str(sys.argv[4]).split(",") if c.strip()]
rec_exp = str(sys.argv[5])
rec_notes = str(sys.argv[6])

# N10 confirm queue order (PREREG_N10 Step 2); pinned with prio.
order_of_datasets = ("wisdm", "grabmyo", "dailysports", "har", "uwave")
if cells:
    keys = []
    for spec in cells:
        parts = spec.replace("/", ":").split(":")
        assert len(parts) == 3, f"bad --cells spec {spec!r}"
        dataset, order, seed = parts[0], int(parts[1]), int(parts[2])
        assert dataset in order_of_datasets, dataset
        assert 0 <= order <= 4 and 0 <= seed <= 4, spec
        keys.append((dataset, order, seed))
    assert len(set(keys)) == len(keys), "duplicate --cells cell"
    print(f"[n12] WARNING subset mode: {len(keys)} cell(s), not the 125-cell grid",
          flush=True)
else:
    keys = [(d, o, s) for d in order_of_datasets
            for o in range(5) for s in range(5)]
    assert len(keys) == 125, len(keys)

jobs = []
for dataset, order, seed in keys:
    jobs.append({
        "dataset": dataset, "order": int(order),
        "seed": int(seed), "m": m, "blocks": 1,
        "solver": "primal", "g_input": "n4",
        "lambda_guard": "n5b", "rules": list(n5_run.RULES),
        "prio": len(jobs), "out_dir": str(base / f"m{m}"),
        "record_results": True, "record_exp_id": rec_exp,
        "record_notes": rec_notes,
    })

if not cells:
    keyset = {(j["dataset"], j["order"], j["seed"], j["m"], j["blocks"])
              for j in jobs}
    assert len(keyset) == 125, "duplicate grid cell"
    assert {j["dataset"] for j in jobs} == set(order_of_datasets)
    for d in order_of_datasets:
        assert {j["seed"] for j in jobs if j["dataset"] == d} == set(range(5)), d
        assert {j["order"] for j in jobs if j["dataset"] == d} == set(range(5)), d
    label = "N12 confirm grid (M=5000)"
else:
    label = "N12 subset (M=5000)"

path = Path(sys.argv[1])
path.write_text(json.dumps({"jobs": jobs}, indent=1) + "\n")
n5_run._preview(jobs, f"{label} {path}")
PYGEN

# --dry-run: show the queue and stop.  Nothing is launched, probed or waited
# for; only the (already materialized) job list was written.  The
# skip-existing breakdown goes through the reviewed is_done.
if [ "$DRY" = 1 ]; then
    uv run python -m src.n5_run --print-jobs "$JOBLIST" \
        --m "$M" --g-input n4 --lambda-guard n5b --blocks 1 || exit $?
    uv run python - "$JOBLIST" <<'PYDRY' || exit $?
import sys

from src import n5_run

jobs = n5_run._queue_order(n5_run.read_job_list(sys.argv[1]))
done = [j for j in jobs if n5_run.is_done(j)]
todo = [j for j in jobs if not n5_run.is_done(j)]
print(f"[n12] dry-run: {len(jobs)} cells, {len(done)} done "
      f"(skipped, not rerun), {len(todo)} to run", flush=True)
for j in done:
    print(f"[n12]   skip {n5_run.job_summary(j)}", flush=True)
PYDRY
    echo "[n12] dry-run: nothing launched (would write $OUTDIR/m$M, log $LOG)"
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
# before starting the supervisor, as n5_launch.sh / n10_launch.sh do.
waited=0
avail=$(ram_avail_gib)
while [ "$avail" -lt "$RAM_MIN" ]; do
    if [ "$waited" -ge "$RAM_WAIT" ]; then
        echo "[n12] ERROR only ${avail} GiB available (< ${RAM_MIN} GiB) after ${waited}s; not launching" >&2
        exit 1
    fi
    echo "[n12] waiting for RAM: ${avail} GiB < ${RAM_MIN} GiB (${waited}/${RAM_WAIT}s)"
    sleep 30
    waited=$((waited + 30))
    avail=$(ram_avail_gib)
done

n_gpu=$(free_gpu_uuids | wc -l)
if [ "$MAXPAR" = "auto" ]; then
    MAXPAR=$(( n_gpu > 0 ? n_gpu : 1 ))
fi

echo "[n12] out=${OUTDIR} jobs=${JOBLIST} M=${M} ram=${avail}GiB free_gpus=${n_gpu} max_parallel=${MAXPAR}"

(
    PIDFILE="experiments/pids/${TAG}.pid"
    trap 'rm -f "$PIDFILE"' EXIT
    for attempt in $(seq 1 "$RESTART_MAX"); do
        echo "[n12] supervisor attempt ${attempt}/${RESTART_MAX} $(date -Is)"
        # --m/--blocks/--g-input/--lambda-guard are only fill defaults:
        # every queued job carries its own m / blocks / out_dir; the
        # supervisor pidfile inside the driver is n5_dispatch_m5000.pid
        # (no N5 dispatch runs at that width).
        if uv run python -m src.n5_run --job-list "$JOBLIST" --m "$M" \
                --blocks 1 --g-input n4 --lambda-guard n5b \
                --out-dir "$OUTDIR" --max-parallel "$MAXPAR" --verbose; then
            echo "[n12] supervisor finished cleanly $(date -Is)"
            exit 0
        else
            rc=$?
        fi
        echo "[n12] WARNING supervisor exited ${rc}; restarting in ${RESTART_SLEEP}s" >&2
        sleep "$RESTART_SLEEP"
    done
    echo "[n12] ERROR supervisor restarts exhausted" >&2
    exit 1
) >"$LOG" 2>&1 &
sup=$!
echo "$sup" > "experiments/pids/${TAG}.pid"
echo "launcher pid ${sup} (out ${OUTDIR}/m${M}, log ${LOG}, pid experiments/pids/${TAG}.pid)"
