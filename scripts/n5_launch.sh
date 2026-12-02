#!/usr/bin/env bash
# N5 launch: lift-width sweep of the N4 method (rule R3, w = 0.75 fixed) with
# the state-only (primal) branch-R solver.
#
#   scripts/n5_launch.sh --g-input n4 [<M> <job-list> [out-dir] [max-parallel]]
#   scripts/n5_launch.sh --g-input n4 --grid [--dry-run] [out-dir]
#
#   --g-input {n4|AB}  branch-G input arm; REQUIRED, as an argument or through
#                      N5_G_INPUT. The launcher refuses to start without it
#                      (PREREG_N5 / D21 pin n4 for the 225-run sweep; the
#                      driver default is AB, which would silently run the
#                      wrong branch-G arm).
#   --grid             generate the pre-registered PREREG_N5 grid and run it --
#                      ONE launcher call for the whole sweep: M = 15 000 x
#                      (5 datasets x orders 0-4 x seeds 0-4) plus M in
#                      {2500, 5000, 10000, 20000} x (5 datasets x orders 0-4 x
#                      seed 0), all --g-input n4, solver primal (225 jobs).
#                      Queue order: M = 10 000 wisdm+grabmyo orders 0-4 seed 0
#                      first, then the M = 15 000 confirmatory cells, then the
#                      remaining curve cells. Each job lands in
#                      <out-dir>/m<M>/<dataset>_o<o>_s<s>/.
#   --dry-run          print the job count and the first 12 queued jobs and
#                      start nothing (no GPU probe, no RAM wait, no supervisor).
#   --out-dir DIR      output tree: default results/raw_n5/m<M> (positional
#                      mode) or results/raw_n5_prereg (--grid); each run goes
#                      to <out-dir>/<dataset>_o<o>_s<s>/ (an optional out_dir
#                      on a text job line overrides it per job).
#   --max-parallel N   max concurrent workers (default: number of free GPUs).
#   M, job-list        positional mode, as before: lift width and a text file
#                      of "dataset order seed [solver] [out_dir]" lines
#                      ("#" comments allowed), or a JSON list / {"jobs":[...]}.
#
# Environment: N5_G_INPUT is the fallback for --g-input; N5_TAG names the
# log/pid files (default m<M>_<out-dir>), so a check like E1 can write
# experiments/logs/n5_e1_*.log.
#
# What the launcher does (see src/n5_run.py for the implementation):
#   * skip-existing - every (dataset, order, seed, M, solver, g_input) whose
#     metrics.json is already complete is skipped, so a relaunch only runs what
#     is missing;
#   * GPU by UUID   - the per-device probe is used because the global
#     nvidia-smi query fails on this host (one dead card); each worker gets one
#     card with < 500 MiB used and 0% utilization, else falls back to a CPU slot;
#   * RAM guard     - two levels: this script waits up to N5_RAM_WAIT_S
#     (default 1800 s) for MemAvailable >= N5_RAM_MIN_GIB (default 28 GiB,
#     flat) before starting the supervisor, and the supervisor itself never
#     spawns a run below RAM_MIN_GIB = 24 GiB (GrabMyo 40 GiB, src/n5_run.py),
#     waiting for RAM to free up instead;
#   * nohup         - everything runs detached; logs in experiments/logs/,
#     per-run pid files in experiments/pids/, supervisor pid in
#     experiments/pids/n5_<tag>.pid;
#   * restarts      - a supervisor that dies is restarted (bounded) and resumes
#     from the skip-existing state; nothing is ever killed.
set -uo pipefail
cd "$(dirname "$0")/.."

usage() {
    echo "usage: N5_G_INPUT=n4 scripts/n5_launch.sh --g-input n4 [--grid] [--dry-run]" \
         "[--out-dir DIR] [--max-parallel N] [<M> <job-list> [out-dir] [max-parallel]]" >&2
}

G_INPUT="${N5_G_INPUT:-}"
GRID=0
DRY=0
OUTDIR_FLAG=""
MAXPAR_FLAG=""
POS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --g-input)        G_INPUT="${2:-}"; shift 2 ;;
        --g-input=*)      G_INPUT="${1#*=}"; shift ;;
        --grid)           GRID=1; shift ;;
        --dry-run)        DRY=1; shift ;;
        --out-dir)        OUTDIR_FLAG="${2:-}"; shift 2 ;;
        --out-dir=*)      OUTDIR_FLAG="${1#*=}"; shift ;;
        --max-parallel)   MAXPAR_FLAG="${2:-}"; shift 2 ;;
        --max-parallel=*) MAXPAR_FLAG="${1#*=}"; shift ;;
        -h|--help)        usage; exit 0 ;;
        --)               shift; while [ $# -gt 0 ]; do POS+=("$1"); shift; done ;;
        -*)               echo "[n5] ERROR unknown option $1" >&2; usage; exit 2 ;;
        *)                POS+=("$1"); shift ;;
    esac
done

# The branch-G arm must be explicit: the driver default (AB, PREREG_N7) is not
# PREREG_N5's arm and a silent default is exactly how the sweep would run wrong.
if [ -z "$G_INPUT" ]; then
    echo "[n5] ERROR branch-G input arm not given: pass --g-input {n4|AB}" \
         "or set N5_G_INPUT (PREREG_N5/D21: --g-input n4)" >&2
    usage
    exit 2
fi
case "$G_INPUT" in
    n4|AB) ;;
    *) echo "[n5] ERROR --g-input must be n4 or AB (got '$G_INPUT')" >&2; exit 2 ;;
esac

if [ "$GRID" = 1 ]; then
    M="${POS[0]:-15000}"
    OUTDIR="${OUTDIR_FLAG:-${POS[1]:-results/raw_n5_prereg}}"
    JOBLIST="${POS[2]:-$OUTDIR/jobs_n5_prereg.json}"
else
    M="${POS[0]:-}"
    JOBLIST="${POS[1]:-}"
    OUTDIR="${OUTDIR_FLAG:-${POS[2]:-results/raw_n5/m${M}}}"
fi
MAXPAR="${MAXPAR_FLAG:-${POS[3]:-auto}}"
RAM_MIN="${N5_RAM_MIN_GIB:-28}"
RAM_WAIT="${N5_RAM_WAIT_S:-1800}"
RESTART_MAX="${N5_RESTART_MAX:-20}"
RESTART_SLEEP="${N5_RESTART_SLEEP:-30}"

command -v uv >/dev/null || { echo "[n5] ERROR uv not on PATH" >&2; exit 1; }
case "$M" in ''|*[!0-9]*) echo "[n5] ERROR M must be a positive integer" >&2; usage; exit 1;; esac
[ "$M" -gt 0 ] || { echo "[n5] ERROR M must be positive" >&2; exit 1; }
if [ "$GRID" != 1 ]; then
    [ -n "$JOBLIST" ] || { echo "[n5] ERROR no job list given" >&2; usage; exit 1; }
    [ -r "$JOBLIST" ] || { echo "[n5] ERROR job list $JOBLIST not readable" >&2; exit 1; }
fi

TAG="${N5_TAG:-m${M}_$(basename "$OUTDIR")}"
LOG="experiments/logs/n5_${TAG}_launch.log"

# --grid: materialize the pre-registered 225-job queue, then dispatch it below.
if [ "$GRID" = 1 ]; then
    mkdir -p experiments/logs experiments/pids "$OUTDIR"
    echo "[n5] grid: writing pre-registered job list -> $JOBLIST (g_input ${G_INPUT})"
    uv run python -m src.n5_run --gen-grid "$JOBLIST" \
        --g-input "$G_INPUT" --out-dir "$OUTDIR" --m "$M" || exit $?
fi

# --dry-run: show the queue and stop. Nothing is launched, probed or written
# outside the (already materialized) job list.
if [ "$DRY" = 1 ]; then
    uv run python -m src.n5_run --print-jobs "$JOBLIST" \
        --m "$M" --g-input "$G_INPUT" || exit $?
    echo "[n5] dry-run: nothing launched (would write $OUTDIR, log $LOG)"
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

# RAM guard: wait for the host to have room for the workers we are about to
# start (shared 251 GB node; other users' jobs matter).
waited=0
avail=$(ram_avail_gib)
while [ "$avail" -lt "$RAM_MIN" ]; do
    if [ "$waited" -ge "$RAM_WAIT" ]; then
        echo "[n5] ERROR only ${avail} GiB available (< ${RAM_MIN} GiB) after ${waited}s; not launching" >&2
        exit 1
    fi
    echo "[n5] waiting for RAM: ${avail} GiB < ${RAM_MIN} GiB (${waited}/${RAM_WAIT}s)"
    sleep 30
    waited=$((waited + 30))
    avail=$(ram_avail_gib)
done

n_gpu=$(free_gpu_uuids | wc -l)
if [ "$MAXPAR" = "auto" ]; then
    MAXPAR=$(( n_gpu > 0 ? n_gpu : 1 ))
fi

echo "[n5] M=${M} out=${OUTDIR} jobs=${JOBLIST} g_input=${G_INPUT} ram=${avail}GiB free_gpus=${n_gpu} max_parallel=${MAXPAR}"

(
    PIDFILE="experiments/pids/n5_${TAG}.pid"
    trap 'rm -f "$PIDFILE"' EXIT
    for attempt in $(seq 1 "$RESTART_MAX"); do
        echo "[n5] supervisor attempt ${attempt}/${RESTART_MAX} $(date -Is)"
        if uv run python -m src.n5_run --job-list "$JOBLIST" --m "$M" \
                --g-input "$G_INPUT" \
                --out-dir "$OUTDIR" --max-parallel "$MAXPAR" --verbose; then
            echo "[n5] supervisor finished cleanly $(date -Is)"
            exit 0
        else
            rc=$?
        fi
        echo "[n5] WARNING supervisor exited ${rc}; restarting in ${RESTART_SLEEP}s" >&2
        sleep "$RESTART_SLEEP"
    done
    echo "[n5] ERROR supervisor restarts exhausted" >&2
    exit 1
) >"$LOG" 2>&1 &
sup=$!
echo "$sup" > "experiments/pids/n5_${TAG}.pid"
echo "launcher pid ${sup} (M=${M}, log ${LOG}, pid experiments/pids/n5_${TAG}.pid)"
