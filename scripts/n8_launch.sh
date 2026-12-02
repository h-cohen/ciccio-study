#!/usr/bin/env bash
# N8 launch: sketched branch-R Gram (FD / RFD) on the N4 method (D24 pilot).
# One run evaluates every arm (exact + fd/rfd at every l) from one feature
# pass, so a "job" is just a (dataset, order, seed).
#
#   scripts/n8_launch.sh <job-list> [M] [out-dir] [ls] [max-parallel]
#
#   job-list     text file of "dataset order seed" lines ("#" comments, blank
#                lines and a trailing 4th column are ignored)
#   M            lift width (default 40000)
#   out-dir      output tree; each run goes to <out-dir>/<dataset>_o<o>_s<s>/
#                (default results/raw_n8/m<M>)
#   ls           sketch sizes, comma separated (default 256,512,1024,2048)
#   max-parallel max concurrent workers (default: number of free GPUs)
#
# Flags (may appear anywhere; they do not count as positionals):
#   --no-exact   drop the exact arm (the D24 pilot grid); the same via
#                N8_NO_EXACT=1.  Without it every run carries the exact arm's
#                packed (M+1)^2 fp32 Gram and its ~2 (M+1)^2 fp64 eigh.
#   --print-cmd  print the per-run command line and exit (no probe, no launch).
#
# Environment: N8_TAG names the log/pid files (default m<M>_<basename out-dir>),
# N8_RAM_MIN_GIB (28), N8_RAM_WAIT_S (1800), N8_RESTART_MAX (20),
# N8_RESTART_SLEEP (30), N8_THREADS (8), N8_NO_EXACT (0).
#
# What the launcher does (see scripts/n8_run.py for one run):
#   * skip-existing - every (dataset, order, seed) whose metrics.json is
#     complete is skipped, so a relaunch only runs what is missing;
#   * GPU by UUID   - the per-device probe is used because the global
#     nvidia-smi query fails on this host (one dead card); each worker gets one
#     card with < 500 MiB used and 0 % utilisation;
#   * GrabMyo on CPU - a grabmyo job always runs on the host CPU (~37 GiB RAM,
#     ~3-4 h/run: the lift dominates); every other dataset goes to a GPU;
#   * large M on CPU - a job with M > N8_GPU_MAX_M (20000) always runs on the
#     host CPU: branch R holds one shared (d_raw x M) lift matrix, every sketch
#     state and the exact arm's packed (M+1)^2 fp32 Gram, ~7.5 GiB at M = 40k,
#     which an 11 GiB card cannot take on top of the cached branch-G arm
#     (scripts/n8_run.py applies the same guard itself and records it);
#   * RAM guard     - this script waits up to N8_RAM_WAIT_S for
#     MemAvailable >= N8_RAM_MIN_GIB before starting, and a worker is only
#     spawned when its own need (24 GiB, GrabMyo 40 GiB) is available;
#   * nohup         - the supervisor is detached (HUP ignored) with logs in
#     experiments/logs/, per-run pid files in experiments/pids/n8_<tag>.pid and
#     its own pid in experiments/pids/n8_<TAG>.pid;
#   * retries       - a failed GPU run is retried once on the CPU (flagged
#     cpu_fallback in metrics.json); nothing is ever killed.
set -uo pipefail
cd "$(dirname "$0")/.."

usage() {
    echo "usage: scripts/n8_launch.sh [--no-exact] [--print-cmd] <job-list> [M] [out-dir] [ls] [max-parallel]" >&2
}

NO_EXACT="${N8_NO_EXACT:-0}"
PRINT_CMD=0
POS_CS=()
for a in "$@"; do
    case "$a" in
        --no-exact)  NO_EXACT=1 ;;
        --print-cmd) PRINT_CMD=1 ;;
        --) ;;
        *)           POS_CS+=("$a") ;;
    esac
done
case "$NO_EXACT" in
    1|true|yes|on)      NO_EXACT=1; NO_EXACT_ARG="--no-exact" ;;
    0|false|no|off|'')  NO_EXACT=0; NO_EXACT_ARG="" ;;
    *) echo "[n8] ERROR N8_NO_EXACT must be 1 or 0 (got '$NO_EXACT')" >&2; exit 2 ;;
esac

JOBLIST="${POS_CS[0]:-}"
M="${POS_CS[1]:-40000}"
OUTDIR="${POS_CS[2]:-results/raw_n8/m${M}}"
LS="${POS_CS[3]:-256,512,1024,2048}"
MAXPAR="${POS_CS[4]:-auto}"
RAM_MIN="${N8_RAM_MIN_GIB:-28}"
RAM_WAIT="${N8_RAM_WAIT_S:-1800}"
RESTART_MAX="${N8_RESTART_MAX:-20}"
RESTART_SLEEP="${N8_RESTART_SLEEP:-30}"
THREADS="${N8_THREADS:-8}"
GPU_MAX_M="${N8_GPU_MAX_M:-20000}"

command -v uv >/dev/null || { echo "[n8] ERROR uv not on PATH" >&2; exit 1; }

if [ "$PRINT_CMD" = 1 ]; then
    echo "[n8] print-cmd: M=${M} ls=${LS} out=${OUTDIR} jobs=${JOBLIST:-<none>} no_exact=${NO_EXACT}"
    echo "[n8]   uv run python scripts/n8_run.py --dataset <ds> --order <o> --seed <s> --m ${M} --ls ${LS} --out-dir ${OUTDIR} --verbose ${NO_EXACT_ARG}"
    exit 0
fi

[ -n "$JOBLIST" ] || { usage; exit 2; }
[ -r "$JOBLIST" ] || { echo "[n8] ERROR job list $JOBLIST not readable" >&2; exit 1; }
case "$M" in ''|*[!0-9]*) echo "[n8] ERROR M must be a positive integer" >&2; exit 1;; esac
[ "$M" -gt 0 ] || { echo "[n8] ERROR M must be positive" >&2; exit 1; }
[ -x gpu/.venv/bin/python ] || { echo "[n8] ERROR gpu/.venv python missing" >&2; exit 1; }

TAG="${N8_TAG:-m${M}_$(basename "$OUTDIR")}"
mkdir -p experiments/logs experiments/pids "$OUTDIR"
LOG="experiments/logs/n8_${TAG}_launch.log"

ram_avail_gib() { awk '/MemAvailable/{printf "%d", $2/1048576}' /proc/meminfo; }

# host RAM a worker needs: the exact arm keeps the packed (M+1)^2 fp32 Gram and
# makes a ~2 x (M+1)^2 fp64 copy for scipy eigh (as src/n5_primal.solve), plus
# the sketch states (~l M fp32 each), the F2 blocks and 8 GiB headroom.
ram_need_gib() {
    local d=$(( M + 1 ))
    local eigh_gib=$(( (d * d * 20) / 1073741824 ))
    if [ "$1" = "grabmyo" ]; then
        local need=$(( eigh_gib + 14 ))
        [ "$need" -lt 40 ] && need=40
        echo "$need"
    else
        local need=$(( eigh_gib + 8 ))
        [ "$need" -lt 24 ] && need=24
        echo "$need"
    fi
}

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

# a finished run is a complete metrics.json (written last, atomically)
is_done() {
    local f="$OUTDIR/${1}_o${2}_s${3}/metrics.json"
    [ -f "$f" ] && grep -q '"status": "ok"' "$f"
}

# RAM guard before the supervisor starts (shared 251 GB node)
waited=0
avail=$(ram_avail_gib)
while [ "$avail" -lt "$RAM_MIN" ]; do
    if [ "$waited" -ge "$RAM_WAIT" ]; then
        echo "[n8] ERROR only ${avail} GiB available (< ${RAM_MIN} GiB) after ${waited}s; not launching" >&2
        exit 1
    fi
    echo "[n8] waiting for RAM: ${avail} GiB < ${RAM_MIN} GiB (${waited}/${RAM_WAIT}s)"
    sleep 30
    waited=$((waited + 30))
    avail=$(ram_avail_gib)
done

n_gpu=$(free_gpu_uuids | wc -l)
if [ "$MAXPAR" = "auto" ]; then
    MAXPAR=$(( n_gpu > 0 ? n_gpu : 1 ))
fi

echo "[n8] M=${M} ls=${LS} out=${OUTDIR} jobs=${JOBLIST} no_exact=${NO_EXACT} ram=${avail}GiB free_gpus=${n_gpu} max_parallel=${MAXPAR}"

(
    trap '' HUP
    SUP_PIDFILE="experiments/pids/n8_${TAG}.pid"
    trap 'rm -f "$SUP_PIDFILE"' EXIT
    export OMP_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS"
    export MKL_NUM_THREADS="$THREADS" NUMEXPR_NUM_THREADS="$THREADS"
    export X26_THREADS="$THREADS"

    launch() {   # dataset order seed uuid|cpu try
        local ds="$1" o="$2" s="$3" where="$4" try="$5"
        local tag="n8_${ds}_o${o}_s${s}"
        local log="experiments/logs/${tag}.log"
        local pidfile="experiments/pids/${tag}.pid"
        local -a args=(--dataset "$ds" --order "$o" --seed "$s" --m "$M"
                       --ls "$LS" --out-dir "$OUTDIR" --verbose)
        [ -n "$NO_EXACT_ARG" ] && args+=("$NO_EXACT_ARG")
        if [ "$where" = "cpu" ]; then
            CUDA_VISIBLE_DEVICES="" X26_DEVICE="cpu" \
              nohup uv run python scripts/n8_run.py "${args[@]}" \
              >>"$log" 2>&1 &
        else
            CUDA_VISIBLE_DEVICES="$where" X26_DEVICE="cuda:0" \
              PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
              nohup gpu/.venv/bin/python scripts/n8_run.py "${args[@]}" \
              >>"$log" 2>&1 &
        fi
        local pid=$!
        echo "$pid" >"$pidfile"
        RUN_PID+=("$pid"); RUN_JOB+=("$ds $o $s")
        RUN_GPU+=("$where"); RUN_TRY+=("$try")
        echo "[n8] launch ${ds} o${o} s${s} on ${where} pid=${pid} try=${try} (log ${log##*/})"
    }

    busy_gpus() {   # uuids already assigned to a live worker
        local g
        for g in "${RUN_GPU[@]}"; do
            [ "$g" != "cpu" ] && echo "$g"
        done
        return 0
    }

    for attempt in $(seq 1 "$RESTART_MAX"); do
        echo "[n8] supervisor attempt ${attempt}/${RESTART_MAX} $(date -Is)"
        PEND=(); RUN_PID=(); RUN_JOB=(); RUN_GPU=(); RUN_TRY=()
        while read -r ds o s _rest; do
            case "$ds" in
                ''|'#'*) continue;;
                har|uwave|dailysports|wisdm|grabmyo) ;;
                *) echo "[n8] WARNING skip unknown dataset '$ds' in job list"; continue;;
            esac
            if is_done "$ds" "$o" "$s"; then
                echo "[n8] skip ${ds} o${o} s${s}: already complete"
                continue
            fi
            PEND+=("$ds $o $s")
        done <"$JOBLIST"
        echo "[n8] $(date -Is) ${#PEND[@]} job(s) queued"

        while :; do
            # ---- launch what fits ------------------------------------- #
            busy=" $(busy_gpus | tr '\n' ' ') "
            while [ "${#PEND[@]}" -gt 0 ] && [ "${#RUN_PID[@]}" -lt "$MAXPAR" ]; do
                job="${PEND[0]}"
                read -r ds o s <<<"$job"
                need=$(ram_need_gib "$ds")
                avail=$(ram_avail_gib)
                if [ "$avail" -lt "$need" ]; then
                    echo "[n8] waiting: ${avail} GiB available, ${ds} needs ${need} GiB"
                    break
                fi
                if [ "$ds" = "grabmyo" ] || [ "$M" -gt "$GPU_MAX_M" ]; then
                    launch "$ds" "$o" "$s" "cpu" 1
                else
                    gpu=""
                    for u in $(free_gpu_uuids); do
                        case "$busy" in *" $u "*) continue;; esac
                        gpu="$u"; break
                    done
                    if [ -z "$gpu" ]; then
                        echo "[n8] waiting: no free GPU for ${ds} o${o} s${s} (${#PEND[@]} queued)"
                        break
                    fi
                    launch "$ds" "$o" "$s" "$gpu" 1
                fi
                busy="$busy "
                PEND=("${PEND[@]:1}")
            done

            # ---- poll ------------------------------------------------ #
            NEW_PID=(); NEW_JOB=(); NEW_GPU=(); NEW_TRY=()
            for i in "${!RUN_PID[@]}"; do
                pid="${RUN_PID[$i]}"
                if kill -0 "$pid" 2>/dev/null; then
                    NEW_PID+=("$pid"); NEW_JOB+=("${RUN_JOB[$i]}")
                    NEW_GPU+=("${RUN_GPU[$i]}"); NEW_TRY+=("${RUN_TRY[$i]}")
                    continue
                fi
                read -r ds o s <<<"${RUN_JOB[$i]}"
                rm -f "experiments/pids/n8_${ds}_o${o}_s${s}.pid"
                if is_done "$ds" "$o" "$s"; then
                    echo "[n8] done ${ds} o${o} s${s} $(date -Is)"
                elif [ "${RUN_TRY[$i]}" -lt 2 ] && [ "${RUN_GPU[$i]}" != "cpu" ]; then
                    echo "[n8] WARNING ${ds} o${o} s${s} failed on ${RUN_GPU[$i]}; retry once on CPU" >&2
                    PEND+=("$ds $o $s")
                else
                    echo "[n8] ERROR ${ds} o${o} s${s} failed (try ${RUN_TRY[$i]})" >&2
                fi
            done
            RUN_PID=("${NEW_PID[@]}"); RUN_JOB=("${NEW_JOB[@]}")
            RUN_GPU=("${NEW_GPU[@]}"); RUN_TRY=("${NEW_TRY[@]}")

            if [ "${#PEND[@]}" -eq 0 ] && [ "${#RUN_PID[@]}" -eq 0 ]; then
                echo "[n8] all jobs finished $(date -Is)"
                exit 0
            fi
            sleep 20
        done
    done
    echo "[n8] ERROR supervisor restarts exhausted" >&2
    exit 1
) >"$LOG" 2>&1 &
sup=$!
echo "$sup" > "experiments/pids/n8_${TAG}.pid"
echo "launcher pid ${sup} (M=${M}, ls=${LS}, log ${LOG}, pid experiments/pids/n8_${TAG}.pid)"
