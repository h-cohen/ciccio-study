"""N4 confirmatory driver: rule R3 of ``src/x26_*`` on all five datasets.

Protocol (``PREREG_N4.md``, commit d6bd50c): HAR, UWave, DailySports, WISDM,
GrabMyo x class orders 0-4 (``RandomState(1234 + o)``) x seeds 0-4 = 125 runs.
Rule R3 is the dual-head fusion of the two x26 branches

    f(c) = w * z(s_G)(c) + (1 - w) * z(s_R)(c),

with ``w`` in {0, 0.25, 0.5, 0.75, 1} chosen once per run on the task-0 VAL
rows and frozen.  Nothing about the branches or the rules is changed here: this
module only schedules jobs, calls the unchanged ``src.x26_run.run_job`` (which
computes each branch's score matrix exactly once and evaluates every rule from
those scores) and writes the per-run records under ``results/raw_n4``.

The five existing order-0 seed-0 x26 runs are reused as-is (copied from
``results/raw_x26`` and marked as reused, seed 0), per PREREG_N4 (the
exploration runs are regular runs of the fixed method and are included).

Branch R runs on a GPU, mapped by UUID, only on a device with < 500 MiB used
and 0 % utilisation, one run per GPU (per-device ``nvidia-smi -i`` probe,
``free_gpus_n4``; the global ``nvidia-smi`` query fails on this host).  Branch
G is computed in the same process (on the same GPU); it may run on CPU, so
nothing depends on GPU availability for it.  A failed run is retried once on a
free GPU, then once on CPU, and every failure is reported; nothing is ever
killed.

Every run saves its branch score matrices (``scores.npz``, float32
``G_t*`` / ``R_t*``) so that all rules can be recomputed later without
re-running either branch: ``--stage fuse`` does exactly that from the cache
plus ``metrics.json`` and checks the recomputation against the stored numbers.

    uv run python -m src.n4_run --dry-run          # tiny-data plumbing check
    bash scripts/n4_launch.sh                        # 120 runs, nohup
    uv run python -m src.n4_run --stage report

A relaunch skips every (dataset, order, seed) whose ``metrics.json`` already
holds a finite R3 result, so it computes only the missing runs; an in-flight
worker keeps a per-run flock under ``experiments/locks/`` and is not
launched twice.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_ID = "n4"
N4_DIR = REPO_ROOT / "results" / "raw_n4"
N4_DRY_DIR = REPO_ROOT / "results" / "raw_n4_dry"
X26_DIR = REPO_ROOT / "results" / "raw_x26"
JSONL = REPO_ROOT / "experiments" / "results.jsonl"
REPORT = REPO_ROOT / "experiments" / "reports" / "n4_report.md"
LOG_DIR = REPO_ROOT / "experiments" / "logs"
PID_DIR = REPO_ROOT / "experiments" / "pids"
PIDFILE = PID_DIR / "n4.pid"
LOCK_DIR = REPO_ROOT / "experiments" / "locks"

DATASETS = ("har", "uwave", "dailysports", "wisdm", "grabmyo")
ORDERS = tuple(range(5))
SEEDS = tuple(range(5))
RULES = ("R0a", "R0b", "R1", "R2", "R3", "R4", "R5")
RULE = "R3"
GPU_MAX_USED_MIB = 500
GPU_PYTHON = REPO_ROOT / "gpu" / ".venv" / "bin" / "python"
THREADS = 8
ATTEMPTS = 3
T_CRIT_DF4 = 2.7764451051977987          # two-sided 95 %, df = 4

# GPU probing: plain ``nvidia-smi`` (no -i) can fail on this host
# ("Unable to determine the device handle for GPU0000:61:00.0"), so every
# query below is per-device and individually guarded.  Indices 0..7 are
# probed; dead/fallen-off-bus devices are skipped, never fatal.
GPU_INDEX_CANDIDATES = tuple(range(8))
GPU_PROBE_TIMEOUT_S = 10.0
DISPATCH_POLL_S = 10.0
DISPATCH_IDLE_S = 20.0

TRACE = {"har": 90.06, "uwave": 93.22, "dailysports": 98.52,
         "wisdm": 80.02, "grabmyo": 82.46}
TRACE_5 = 88.85
TSACL_5 = 84.61


# --------------------------------------------------------------------------- #
# paths / records
# --------------------------------------------------------------------------- #
def run_id(dataset: str, order: int, seed: int, dry: bool = False) -> str:
    return f"{dataset}_o{int(order)}_s{int(seed)}" + ("_dry" if dry else "")


def run_dir(dataset: str, order: int, seed: int, dry: bool = False) -> Path:
    root = N4_DRY_DIR if dry else N4_DIR
    return root / run_id(dataset, order, seed, dry)


def all_jobs(dry: bool = False) -> list[dict]:
    if dry:
        return [{"dataset": "har", "order": 0, "seed": 0, "dry": True,
                 "rules": list(RULES), "branches": ["G", "R"]}]
    return [{"dataset": d, "order": o, "seed": s, "dry": False,
             "rules": list(RULES), "branches": ["G", "R"]}
            for d in DATASETS for o in ORDERS for s in SEEDS]


def load_metrics(dry: bool = False) -> list[dict]:
    root = N4_DRY_DIR if dry else N4_DIR
    rows = []
    if not root.is_dir():
        return rows
    for f in sorted(root.glob("*/metrics.json")):
        try:
            r = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if r.get("status", "ok") == "ok" and bool(r.get("dry")) == bool(dry):
            rows.append(r)
    return rows


def _n4_block(out: dict) -> dict:
    r3 = out["rules"][RULE]
    sel = (out.get("selection") or {}).get(RULE) or {}
    return {
        "rule": RULE,
        "final_A_T": float(r3["final_acc"]),
        "chosen_w": float(sel.get("w", float("nan"))),
        "val_acc_w": float(sel.get("val_acc", float("nan"))),
        "avg_inc_acc": float(r3["avg_inc_acc"]),
        "forgetting": float(r3["forgetting"]),
        "retained_mib": (None if r3.get("retained_mib") is None
                         else float(r3["retained_mib"])),
        "time_sec": float(out["time_sec"]),
        "device": out.get("device"),
    }


def _rewrite_with_n4(path: Path, out: dict,
                     extra: dict | None = None) -> dict:
    """Add the N4 block, write ``path`` and return the rewritten record."""
    out = dict(out)
    out["n4"] = _n4_block(out)
    if extra:
        out.update(extra)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2) + "\n")
    tmp.replace(path)
    return out


# --------------------------------------------------------------------------- #
# reuse the five order-0 seed-0 x26 runs
# --------------------------------------------------------------------------- #
def prepare_reuse(verbose: bool = True) -> int:
    n = 0
    for dataset in DATASETS:
        src = X26_DIR / run_id(dataset, 0, 0)
        dst = run_dir(dataset, 0, 0)
        if not (src / "metrics.json").is_file():
            continue
        with open(src / "metrics.json") as fh:
            out = json.load(fh)
        if int(out.get("order", -1)) != 0 or int(out.get("seed", -1)) != 0:
            continue
        # A relaunch must leave an already-reused run untouched.
        if (dst / "metrics.json").is_file():
            try:
                cur = json.loads((dst / "metrics.json").read_text())
            except (OSError, ValueError):
                cur = {}
            if (cur.get("status") == "ok" and "n4" in cur
                    and cur.get("source") == "x26_reuse"):
                continue
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / "scores.npz", dst / "scores.npz")
        _rewrite_with_n4(dst / "metrics.json", out, {
            "exp_id": EXP_ID, "source": "x26_reuse",
            "reused_from": str(src.relative_to(REPO_ROOT)),
            "reused_note": "existing x26 order-0 seed-0 run, copied as-is "
                           "(PREREG_N4: exploration runs are included)",
        })
        n += 1
        if verbose:
            print(f"[n4] reuse {run_id(dataset, 0, 0)} from {src}", flush=True)
    return n


# --------------------------------------------------------------------------- #
# one job (worker process)
# --------------------------------------------------------------------------- #
def run_job_n4(job: dict, verbose: bool = True) -> dict:
    """Run one (dataset, order, seed) cell with the unchanged x26 driver."""
    from src import x26_run as x26

    dry = bool(job.get("dry"))
    dataset, order, seed = str(job["dataset"]), int(job["order"]), int(job["seed"])
    device = os.environ.get("X26_DEVICE", "cpu")

    # GrabMyo B-R: the unchanged x25 solve needs ~13 GiB of video memory
    # (phi + test_phi + K + eigh workspace + U.double()); swap in the
    # memory-safe solve of src/n4_gpu.py, which returns identical quantities.
    if dataset == "grabmyo" and str(device).startswith("cuda"):
        from src import n4_gpu
        n4_gpu.install_memory_safe_solve()
        print(f"[n4] GrabMyo B-R: memory-safe solve installed "
              f"({device})", flush=True)

    # Redirect the x26 driver's outputs to the N4 tree; nothing else changes.
    x26.EXP_ID = EXP_ID
    x26.RESULTS_DIR = N4_DIR
    x26.DRY_RESULTS_DIR = N4_DRY_DIR
    x26.JSONL = JSONL

    payload = {"dataset": dataset, "order": order, "seed": seed,
               "dry": dry, "rules": list(job.get("rules") or RULES),
               "branches": list(job.get("branches") or ("G", "R"))}
    if verbose:
        print(f"[n4] start {run_id(dataset, order, seed, dry)} on {device}",
              flush=True)
    out = x26.run_job(payload, verbose=verbose)
    assert out["status"] == "ok" and RULE in out["rules"], out["status"]
    path = run_dir(dataset, order, seed, dry) / "metrics.json"
    out = _rewrite_with_n4(path, out)
    if verbose:
        b = out["n4"]
        print(f"[n4] done {out['run_id']}: A_T={b['final_A_T']:.2f} "
              f"w={b['chosen_w']:g} time={b['time_sec']:.0f}s", flush=True)
    return out


# --------------------------------------------------------------------------- #
# scheduler (GPU by UUID, one run per GPU)
# --------------------------------------------------------------------------- #
def _lock_path(key: str) -> Path:
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    return LOCK_DIR / f"n4_{key}.lock"


def _try_lock(key: str):
    """Non-blocking exclusive flock; None when another process holds it.

    The fd is inherited by the worker (``pass_fds``), so a restarted
    dispatcher sees an orphaned in-flight run as locked and does not launch a
    duplicate; the lock frees when the worker exits.
    """
    fh = open(_lock_path(key), "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    return fh


def free_gpus_n4(max_used_mib: int = GPU_MAX_USED_MIB,
                 indices: tuple[int, ...] = GPU_INDEX_CANDIDATES,
                 timeout: float = GPU_PROBE_TIMEOUT_S) -> list[tuple[int, str]]:
    """Free GPUs as (index, uuid), probing each device individually.

    The global ``nvidia-smi`` query is broken on this host (dead devices make
    it exit 255), so only ``nvidia-smi -i <idx>`` is used; any per-device
    failure (dead / fallen-off-bus / driver error / timeout) skips that index
    instead of raising.
    """
    out: list[tuple[int, str]] = []
    for idx in indices:
        try:
            txt = subprocess.run(
                ["nvidia-smi", "-i", str(int(idx)),
                 "--query-gpu=uuid,memory.used,utilization.gpu",
                 "--format=csv,noheader,nounits"],
                check=True, capture_output=True, text=True,
                timeout=float(timeout)).stdout.strip()
            if not txt:
                continue
            uuid, used, util = [v.strip()
                                for v in txt.splitlines()[0].split(",")]
            used, util = int(used), int(util)
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            continue
        if uuid.startswith("GPU-") and used < int(max_used_mib) and util == 0:
            out.append((int(idx), uuid))
    return out


def _spawn(job: dict, gpu_uuid: str | None, verbose: bool) -> dict | None:
    key = run_id(job["dataset"], job["order"], job["seed"],
                 bool(job.get("dry")))
    lockfh = _try_lock(key)
    if lockfh is None:
        if verbose:
            print(f"[n4] skip {key}: run lock held (already in flight)",
                  flush=True)
        return None
    path = None
    try:
        fd, path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w") as fh:
            json.dump(job, fh)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "X26_THREADS"):
            env[v] = str(THREADS)
        python = sys.executable
        if gpu_uuid:
            env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
            env["X26_DEVICE"] = "cuda:0"
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            if GPU_PYTHON.is_file():
                python = str(GPU_PYTHON)
        else:
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["X26_DEVICE"] = "cpu"
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log = LOG_DIR / f"n4_{key}.log"
        logfh = open(log, "a")
        try:
            proc = subprocess.Popen(
                [python, "-m", "src.n4_run", "--job-file", path],
                cwd=str(REPO_ROOT), env=env, stdout=logfh,
                stderr=subprocess.STDOUT, pass_fds=(lockfh.fileno(),))
        except BaseException:
            logfh.close()
            raise
    except BaseException:
        lockfh.close()
        if path is not None:
            try:
                Path(path).unlink()
            except OSError:
                pass
        raise
    if verbose:
        tag = gpu_uuid[:18] if gpu_uuid else "cpu"
        print(f"[n4] launch {key} on {tag} pid={proc.pid} (log {log.name})",
              flush=True)
    return {"proc": proc, "uuid": gpu_uuid, "payload": job, "key": key,
            "logfh": logfh, "tmp": path, "lockfh": lockfh}


def _close(rec: dict) -> None:
    try:
        rec["logfh"].close()
    finally:
        try:
            Path(rec["tmp"]).unlink()
        except OSError:
            pass
        try:
            rec["lockfh"].close()
        except OSError:
            pass


def _install_signal_handlers(verbose: bool = True) -> None:
    """Keep the dispatcher alive on SIGHUP/SIGTERM so workers finish.

    ``nohup`` covers SIGHUP at launch, but a reaped process group or a stray
    ``kill`` must not take the scheduler down before retries fire.  A hard
    SIGKILL still wins; the launcher script restarts the dispatcher and the
    per-run locks prevent duplicate workers.
    """
    import signal

    def _note(signum, _frame):
        if verbose:
            print(f"[n4] WARNING dispatcher got signal {signum}; ignoring "
                  f"(workers unaffected)", flush=True)

    for name in ("SIGHUP", "SIGTERM"):
        sig = getattr(signal, name, None)
        if sig is not None:
            signal.signal(sig, _note)


def _dispatch_loop(jobs: list[dict], verbose: bool = True) -> None:
    # GrabMyo has the largest state and must not wait behind everyone else.
    prio = {d: i for i, d in enumerate(
        ("grabmyo", "wisdm", "dailysports", "uwave", "har"))}
    jobs = sorted(jobs, key=lambda j: (prio.get(j["dataset"], 9),
                                       int(j["order"]), int(j["seed"])))
    pending = [j for j in jobs if not is_done(j)]
    if verbose:
        print(f"[n4] {len(jobs)} jobs, {len(jobs) - len(pending)} done, "
              f"{len(pending)} queued", flush=True)
    running: list[dict] = []
    tries: dict[str, int] = {}
    idle_polls = 0
    while pending or running:
        try:
            # CPU-only retries go first and do not take a GPU slot.
            for job in [j for j in pending if j.get("_cpu_only")]:
                if is_done(job):
                    pending.remove(job)
                    continue
                rec = _spawn(job, gpu_uuid=None, verbose=verbose)
                if rec is None:
                    continue                    # locked: in flight elsewhere
                pending.remove(job)
                running.append(rec)
            try:
                gpus = free_gpus_n4(GPU_MAX_USED_MIB)
            except Exception as exc:            # never fatal
                print(f"[n4] WARNING gpu probe failed: {exc!r}", flush=True)
                gpus = []
            busy = {r["uuid"] for r in running if r["uuid"]}
            free = [g for g in gpus if g[1] not in busy]
            for gpu in free:
                idx = next((i for i, j in enumerate(pending)
                            if not j.get("_cpu_only")), None)
                if idx is None:
                    break
                job = pending.pop(idx)
                if is_done(job):
                    continue
                try:
                    rec = _spawn(job, gpu_uuid=gpu[1], verbose=verbose)
                except Exception as exc:            # keep the job queued
                    print(f"[n4] WARNING spawn {job['dataset']}_o"
                          f"{job['order']}_s{job['seed']} failed: {exc!r}",
                          flush=True)
                    pending.append(job)
                    continue
                if rec is None:
                    pending.append(job)             # locked: in flight
                else:
                    running.append(rec)
            if not running and pending:
                idle_polls += 1
                if verbose and (idle_polls == 1 or idle_polls % 15 == 0):
                    print(f"[n4] no runnable free GPU, {len(pending)} pending",
                          flush=True)
                time.sleep(DISPATCH_IDLE_S)
                continue
            idle_polls = 0
            time.sleep(DISPATCH_POLL_S)
            still = []
            for rec in running:
                code = rec["proc"].poll()
                if code is None:
                    still.append(rec)
                    continue
                _close(rec)
                key = rec["key"]
                tries[key] = tries.get(key, 0) + 1
                if code == 0:
                    print(f"[n4] done {key}", flush=True)
                elif tries[key] < ATTEMPTS:
                    job = dict(rec["payload"])
                    if rec["uuid"]:
                        print(f"[n4] WARNING {key} exited {code} on GPU; "
                              f"retry", flush=True)
                    else:
                        print(f"[n4] WARNING {key} exited {code} on CPU; "
                              f"retry", flush=True)
                    if tries[key] >= 2:
                        job["_cpu_only"] = True
                    pending.insert(0, job)
                else:
                    print(f"[n4] ERROR {key} failed {code} "
                          f"({tries[key]} attempts)", flush=True)
            running = still
        except Exception as exc:
            # A scheduler bug or a transient OS/subprocess error must not end
            # the sweep; log it and keep polling the workers we already have.
            print(f"[n4] WARNING dispatcher loop error {exc!r}; continuing",
                  flush=True)
            time.sleep(DISPATCH_POLL_S)


EXIT_LOCK_HELD = 75          # EX_TEMPFAIL: another dispatcher owns the lock


def dispatch(jobs: list[dict], verbose: bool = True) -> int:
    """Run the sweep under a singleton dispatcher lock.

    Returns ``EXIT_LOCK_HELD`` when another dispatcher is already running, so
    a second supervisor exits cleanly instead of entering a restart storm.
    """
    lockfh = _try_lock("dispatcher")
    if lockfh is None:
        print("[n4] WARNING another dispatcher owns the lock; this one exits",
              flush=True)
        return EXIT_LOCK_HELD
    try:
        _dispatch_loop(jobs, verbose=verbose)
    finally:
        lockfh.close()
    return 0


def is_done(job: dict) -> bool:
    p = run_dir(job["dataset"], job["order"], job["seed"],
                bool(job.get("dry"))) / "metrics.json"
    if not p.is_file():
        return False
    try:
        r = json.loads(p.read_text())
    except (OSError, ValueError):
        return False
    return (r.get("status") == "ok" and "n4" in r
            and np.isfinite(r["n4"].get("final_A_T", float("nan"))))


# --------------------------------------------------------------------------- #
# fuse: recompute all rules from the cached branch scores
# --------------------------------------------------------------------------- #
def fuse(verify: bool = True, verbose: bool = True) -> dict:
    """Recompute every rule for every stored run from ``scores.npz`` alone.

    Uses only the cached branch scores, the frozen per-run choices recorded in
    ``metrics.json`` (``w``, ``tau``, R1 branch) and the dataset test labels.
    This is the audit path: it demonstrates that the cache is sufficient to
    recompute all rules without re-running either branch.
    """
    from src import featcache
    from src import n2_method as n2
    from src import x26_rules as rules

    stats = {"runs": 0, "checked": 0, "max_delta": 0.0, "mismatch": 0}
    for r in load_metrics(dry=False):
        dataset, order, seed = (str(r["dataset"]), int(r["order"]),
                                int(r["seed"]))
        d = run_dir(dataset, order, seed)
        z = np.load(d / "scores.npz")
        blocks = featcache.dev_split(dataset, seed, dry=False)
        y_tst = np.asarray(blocks["y_tst"], dtype=np.int64)
        _order, tasks = n2.dataset_tasks(dataset, order)
        T = len(tasks)
        seen_steps = [np.sort(np.asarray(sum(tasks[:t + 1], []),
                                         dtype=np.int64)) for t in range(T)]
        test_idx = [np.flatnonzero(np.isin(y_tst, t)) for t in tasks]
        G = [z[f"G_t{t}"].astype(np.float64) for t in range(T)]
        R = [z[f"R_t{t}"].astype(np.float64) for t in range(T)]
        sel = r.get("selection") or {}
        w = float((sel.get(RULE) or {}).get("w", 0.5))
        tau = r.get("tau")
        branch = (sel.get("R1") or {}).get("branch")
        fresh = {}
        for rule in RULES:
            preds = rules.rule_predictions(rule, G, R, seen_steps, w=w,
                                           tau=tau, branch=branch)
            summ = rules.summarize(preds, seen_steps, test_idx, y_tst)
            fresh[rule] = summ
        stats["runs"] += 1
        if verify:
            delta = 0.0
            for rule in RULES:
                old = r["rules"].get(rule, {}).get("final_acc")
                if old is None:
                    continue
                delta = max(delta, abs(float(old) - fresh[rule]["final_acc"]))
            stats["checked"] += 1
            stats["max_delta"] = max(stats["max_delta"], delta)
            if delta > 1e-9:
                stats["mismatch"] += 1
                if verbose:
                    print(f"[n4] fuse MISMATCH {r['run_id']} delta={delta:.3g}",
                          flush=True)
    if verbose:
        print(f"[n4] fuse {stats['runs']} runs, {stats['checked']} verified, "
              f"max |delta| = {stats['max_delta']:.3g}, "
              f"{stats['mismatch']} mismatches", flush=True)
    return stats


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def _mean(v):
    v = [float(x) for x in v if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def _sd(v):
    v = [float(x) for x in v if x is not None and np.isfinite(x)]
    return float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")


def _ci95_over_orders(order_means) -> tuple[float, float, float]:
    """Mean and t-based 95 % CI over the five order-level means (df = 4)."""
    m = _mean(order_means)
    half = T_CRIT_DF4 * _sd(order_means) / np.sqrt(len(order_means))
    return m, m - half, m + half


def _verdict(lo: float, hi: float, ref: float) -> str:
    if lo > ref:
        return "WIN"
    if lo <= ref <= hi:
        return "TIE"
    return "LOSS"


def build_report() -> Path:
    rows = load_metrics(dry=False)
    by: dict[str, dict[tuple[int, int], dict]] = {d: {} for d in DATASETS}
    for r in rows:
        d, o, s = str(r["dataset"]), int(r["order"]), int(r["seed"])
        if d in by:
            by[d][(o, s)] = r

    def a_t(rec):
        if rec is None:
            return float("nan")
        if "n4" in rec:
            return float(rec["n4"]["final_A_T"])
        return float(rec["rules"][RULE]["final_acc"])

    def field(rec, name):
        if rec is None:
            return float("nan")
        if "n4" in rec:
            return float(rec["n4"][name])
        return float(rec["rules"][RULE][name])

    complete = {d: all((o, s) in by[d] for o in ORDERS for s in SEEDS)
                for d in DATASETS}
    lines = [
        "# N4 confirmatory report — one training-free, exemplar-free method "
        "for all five TSCIL datasets (rule R3)",
        "",
        f"Pre-registration: `PREREG_N4.md` (commit d6bd50c). Method: dual-head "
        f"fusion R3 of `src/x26_*` (`f(c) = w z(s_G)(c) + (1 - w) z(s_R)(c)`, "
        f"`w` chosen once per run on task-0 VAL rows from "
        f"{{0, 0.25, 0.5, 0.75, 1}} and frozen). No SGD, no backprop, no "
        f"stored exemplars. Branch G = PREREG_N2 variant A (whitened "
        f"MiniRocket 10k + task-0 PCA-64 + per-class full-covariance GMM "
        f"K = 32); branch R = PREREG_N3_WISDM F2+H3 (MiniRocket 10k PPV+MPV "
        f"+ EMG + covariance tangent features, 40 000-wide ReLU lift, exact "
        f"recursive ridge with per-task GCV lambda).",
        "",
        f"Protocol: 5 datasets x class orders 0-4 (`RandomState(1234+o)`) x "
        f"seeds 0-4 = 25 runs per dataset (125 total), 2 classes per task, "
        f"final TSCIL `A_T`. The five order-0 seed-0 x26 runs are the "
        f"pre-registered exploration runs, reused as-is and included in the "
        f"means. 95 % CI: t distribution, df = 4, over the five order-level "
        f"means. Verdict vs TRACE: WIN if the CI lower bound > reference, "
        f"TIE if the CI contains it, LOSS otherwise.",
        "",
        "## Per dataset (25 runs: orders 0-4 x seeds 0-4)",
        "",
        "| dataset | runs | mean A_T | SD | 95 % CI | TRACE | verdict | "
        "mean avg inc | mean forgetting | MiB | mean time s |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    order_means_all: dict[str, list[float]] = {}
    for d in DATASETS:
        recs = [by[d].get((o, s)) for o in ORDERS for s in SEEDS]
        vals = [a_t(r) for r in recs]
        order_means = [_mean([a_t(by[d].get((o, s))) for s in SEEDS])
                       for o in ORDERS]
        order_means_all[d] = order_means
        m, lo, hi = _ci95_over_orders(order_means)
        tr = TRACE[d]
        lines.append(
            f"| {d} | {sum(np.isfinite(vals))}/25 | {_mean(vals):.2f} | "
            f"{_sd(vals):.2f} | [{lo:.2f}, {hi:.2f}] | {tr:.2f} | "
            f"**{_verdict(lo, hi, tr)}** | "
            f"{_mean([field(r, 'avg_inc_acc') for r in recs]):.2f} | "
            f"{_mean([field(r, 'forgetting') for r in recs]):.2f} | "
            f"{_mean([field(r, 'retained_mib') for r in recs]):.1f} | "
            f"{_mean([field(r, 'time_sec') for r in recs]):.0f} |")

    # ---- 24-run robustness (excluding the reused order-0 seed-0 cells) --- #
    lines += [
        "",
        "## Robustness: 24-run means excluding order 0, seed 0",
        "",
        "| dataset | mean A_T (24 runs) | SD | 95 % CI | TRACE | verdict | "
        "delta vs 25-run mean |",
        "|---|---|---|---|---|---|---|",
    ]
    for d in DATASETS:
        recs = [by[d].get((o, s)) for o in ORDERS for s in SEEDS
                if (o, s) != (0, 0)]
        vals = [a_t(r) for r in recs]
        # CI over order-level means; the o0 level then has seeds 1-4 only.
        om = [_mean([a_t(by[d].get((o, s))) for s in SEEDS
                     if (o, s) != (0, 0)]) for o in ORDERS]
        m, lo, hi = _ci95_over_orders(om)
        m25, _lo25, _hi25 = _ci95_over_orders(order_means_all[d])
        lines.append(f"| {d} | {_mean(vals):.2f} | {_sd(vals):.2f} | "
                     f"[{lo:.2f}, {hi:.2f}] | {TRACE[d]:.2f} | "
                     f"**{_verdict(lo, hi, TRACE[d])}** | "
                     f"{_mean(vals) - m25:+.2f} |")

    # ---- five-dataset mean ------------------------------------------------ #
    order_vals = {d: order_means_all[d] for d in DATASETS}
    five = [_mean([order_vals[d][o] for d in DATASETS]) for o in ORDERS]
    m5, lo5, hi5 = _ci95_over_orders(five)
    lines += [
        "",
        "## Five-dataset mean (rule R3)",
        "",
        "Mean over the five per-dataset order-level means; CI over the five "
        "order-level 5-dataset values (t, df = 4).",
        "",
        "| comparison | reference | mean A_T | 95 % CI | delta | verdict |",
        "|---|---|---|---|---|---|",
        f"| 5-dataset vs TRACE | {TRACE_5:.2f} | {m5:.2f} | "
        f"[{lo5:.2f}, {hi5:.2f}] | {m5 - TRACE_5:+.2f} | "
        f"**{_verdict(lo5, hi5, TRACE_5)}** |",
        f"| 5-dataset vs TS-ACL | {TSACL_5:.2f} | {m5:.2f} | "
        f"[{lo5:.2f}, {hi5:.2f}] | {m5 - TSACL_5:+.2f} | "
        f"**{_verdict(lo5, hi5, TSACL_5)}** |",
        "",
        "Per-order 5-dataset means: "
        + ", ".join(f"o{o} {five[o]:.2f}" for o in ORDERS) + ".",
        "",
        "Per-dataset order-level means:",
        "",
        "| dataset | o0 | o1 | o2 | o3 | o4 | mean |",
        "|---|---|---|---|---|---|---|",
    ]
    for d in DATASETS:
        om = order_vals[d]
        lines.append(f"| {d} | " + " | ".join(f"{v:.2f}" for v in om)
                     + f" | {_mean(om):.2f} |")

    # ---- chosen w --------------------------------------------------------- #
    ws = (0.0, 0.25, 0.5, 0.75, 1.0)
    lines += [
        "",
        "## Distribution of the chosen fusion weight `w` (R3)",
        "",
        "Counts over the 25 runs per dataset (chosen on task-0 VAL rows, then "
        "frozen).",
        "",
        "| dataset | " + " | ".join(f"w = {w:g}" for w in ws)
        + " | modal w |",
        "|---|---|---|---|---|---|---|",
    ]
    for d in DATASETS:
        vals = [field(by[d].get((o, s)), "chosen_w")
                for o in ORDERS for s in SEEDS]
        counts = [sum(1 for v in vals if np.isfinite(v) and abs(v - w) < 1e-9)
                  for w in ws]
        modal = ws[int(np.argmax(counts))] if sum(counts) else float("nan")
        lines.append(f"| {d} | " + " | ".join(str(c) for c in counts)
                     + f" | {modal:g} |")

    lines += [
        "",
        "## Notes",
        "",
        f"- {sum(1 for d in DATASETS if complete[d])}/5 datasets complete "
        f"({len(rows)}/125 run records).",
        "- Branch scores are cached per run in "
        "`results/raw_n4/<run>/scores.npz` (`G_t*`, `R_t*`, float32); "
        "`uv run python -m src.n4_run --stage fuse` recomputes every rule "
        "from that cache and the frozen per-run choices, and checks the "
        "recomputation against the stored numbers.",
        "- Branch R ran on a GPU (mapped by UUID, < 500 MiB used, one run per "
        "GPU); branch G was computed in the same process. GrabMyo's B-R uses "
        "~9 GiB of VRAM (20 622 x 40 001 lift buffer in fp32), which fits "
        "the 11 GiB cards; x26 had pinned it to CPU, N4 does not.",
        "- The five order-0 seed-0 records are copied unchanged from "
        "`results/raw_x26` (`source: x26_reuse`), including the GrabMyo one "
        "that x26 ran on CPU.",
        f"- Report generated {time.strftime('%Y-%m-%dT%H:%M:%S')} with "
        f"{len(rows)} run records.",
        "",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    tmp = REPORT.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(REPORT)
    return REPORT


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="N4 confirmatory driver (R3)")
    ap.add_argument("--stage", default="run",
                    choices=["run", "smoke", "reuse", "fuse", "report"])
    ap.add_argument("--dry-run", action="store_true",
                    help="tiny-data smoke run (same as --stage smoke)")
    ap.add_argument("--job-file", default="")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    if args.dry_run:
        args.stage = "smoke"

    if args.job_file:
        run_job_n4(json.loads(Path(args.job_file).read_text()))
        return 0

    if args.stage == "report":
        print(f"[n4] report -> {build_report()}", flush=True)
        return 0
    if args.stage == "fuse":
        fuse(verify=True)
        return 0
    if args.stage == "reuse":
        print(f"[n4] reused {prepare_reuse()} runs", flush=True)
        return 0

    dry = args.stage == "smoke"
    jobs = all_jobs(dry=dry)
    if dry:
        # one smoke job of the full (tiny) pipeline; GPU only if this
        # interpreter has working CUDA, else CPU
        if "X26_DEVICE" not in os.environ:
            import torch
            os.environ["X26_DEVICE"] = ("cuda:0" if torch.cuda.is_available()
                                        else "cpu")
        run_job_n4(jobs[0], verbose=True)
        print("[n4] dry-run ok ->", run_dir("har", 0, 0, True) / "metrics.json",
              flush=True)
        return 0

    prepare_reuse(verbose=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    PIDFILE.write_text(f"{os.getpid()}\n")
    _install_signal_handlers(verbose=True)
    rc = 0
    try:
        rc = dispatch(jobs, verbose=True)
    finally:
        build_report()
        print(f"[n4] report -> {REPORT}", flush=True)
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
