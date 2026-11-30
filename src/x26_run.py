"""Spec x26_dualhead driver: both branches once per run, all rules from scores.

One job = one (dataset, class order, seed).  The job computes each branch's
per-sample score matrix exactly once (B-G via ``src.x26_bg``, B-R via
``src.x26_br``), then evaluates every combination rule on those scores
(``src.x26_rules``) and writes ``results/raw_x26/<dataset>_o<order>_s<seed>/
metrics.json`` plus the score matrices as float32 ``.npz`` for auditing.

    uv run --project gpu python -m src.x26_run --orders 0 --seed 0 \
        --datasets all --parallel
    uv run python -m src.x26_run --stage report

Protocol (spec x26_dualhead): all five datasets, class order 0, seed 0,
incremental (2 classes per task, A_T), then the 5-dataset mean per rule.  If
two rules lie within 0.5 of the best 5-dataset mean, orders 1-4 seed 0 are
also run for those rules (``--stage tiebreak`` does this automatically from
the metrics on disk) and the choice is made on the mean over orders 0-4.

Job placement: any GPU below 500 MiB used and 0 % utilisation, mapped by UUID
(``src.n2_run.free_gpus``), otherwise a CPU slot.  Only subprocesses started
here are waited for; nothing is ever killed.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_ID = "x26"
RESULTS_DIR = REPO_ROOT / "results" / "raw_x26"
DRY_RESULTS_DIR = REPO_ROOT / "results" / "raw_x26_dry"
JSONL = REPO_ROOT / "experiments" / "results.jsonl"
REPORT = REPO_ROOT / "experiments" / "reports" / "x26_report.md"
LOG_DIR = REPO_ROOT / "experiments" / "logs"
PID_DIR = REPO_ROOT / "experiments" / "pids"

DATASETS = ("har", "uwave", "dailysports", "wisdm", "grabmyo")
RULES = ("R0a", "R0b", "R1", "R2", "R3", "R4", "R5")
GPU_MAX_USED_MIB = 500
GPU_PYTHON = REPO_ROOT / "gpu" / ".venv" / "bin" / "python"
CPU_WORKERS = 5
# GrabMyo's 40k lift needs ~16 GiB of VRAM on top of the host Gram, which the
# 11 GiB cards here cannot hold: its jobs always take a CPU slot (documented).
CPU_ONLY_DATASETS = ("grabmyo",)
THREADS = 8
ATTEMPTS = 2
TIE_MARGIN = 0.5
DRY_KERNELS = 600
DRY_M = 400
DRY_P = 32

# Reference numbers the spec requires this implementation to reproduce.
REFERENCE = {
    ("grabmyo", "BG", 0, 0): 88.31,   # PREREG_N2 variant A, N2 report
    ("wisdm", "BR", 0, 0): 82.57,     # PREREG_N3_WISDM F2+H3, N3 report
}


# --------------------------------------------------------------------------- #
# paths
# --------------------------------------------------------------------------- #
def run_id(dataset: str, order: int, seed: int, dry: bool = False) -> str:
    return f"{dataset}_o{int(order)}_s{int(seed)}" + ("_dry" if dry else "")


def run_dir(dataset: str, order: int, seed: int, dry: bool = False) -> Path:
    root = DRY_RESULTS_DIR if dry else RESULTS_DIR
    return root / run_id(dataset, order, seed, dry)


def load_metrics(dry: bool = False) -> list[dict]:
    root = DRY_RESULTS_DIR if dry else RESULTS_DIR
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


# --------------------------------------------------------------------------- #
# GPUs (by UUID; broken / busy devices are skipped)
# --------------------------------------------------------------------------- #
def free_gpus(max_used_mib: int = GPU_MAX_USED_MIB) -> list[tuple[int, str]]:
    from src.n2_run import free_gpus as _free

    return _free(max_used_mib)


# --------------------------------------------------------------------------- #
# one job
# --------------------------------------------------------------------------- #
def val_rows_for(dataset: str, order: int, seed: int) -> np.ndarray:
    """Shared task-0 VAL rows: the N2 dev-split val rows of the task-0 classes."""
    from src import featcache
    from src import n2_method as n2

    blocks = featcache.dev_split(dataset, int(seed), dry=False)
    _order, tasks = n2.dataset_tasks(dataset, int(order))
    y_val = np.asarray(blocks["y_val"], dtype=np.int64)
    rows = np.flatnonzero(np.isin(y_val, np.asarray(tasks[0], dtype=np.int64)))
    assert rows.size > 1
    return rows


def _save_scores(path: Path, bg: dict | None, br: dict | None) -> None:
    arrs = {}
    if bg is not None:
        for t, S in enumerate(bg["scores"]):
            arrs[f"G_t{t}"] = np.asarray(S, dtype=np.float32)
    if br is not None:
        for t, S in enumerate(br["scores"]):
            arrs[f"R_t{t}"] = np.asarray(S, dtype=np.float32)
    np.savez_compressed(path, **arrs)


def run_job(job: dict, verbose: bool = True) -> dict:
    import torch

    from src import n2_method as n2
    from src import x26_bg as bgmod
    from src import x26_br as brmod
    from src import x26_rules as rules

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(int(os.environ.get("X26_THREADS", THREADS)))
    dataset = str(job["dataset"])
    order, seed = int(job["order"]), int(job["seed"])
    dry = bool(job.get("dry"))
    device = os.environ.get("X26_DEVICE", "cpu")
    want = tuple(job.get("rules") or RULES)
    branches = tuple(job.get("branches") or ("G", "R"))
    assert all(r in RULES for r in want), want
    need_g = any(r in ("R0a", "R1", "R2", "R3", "R4", "R5") for r in want)
    need_r = any(r in ("R0b", "R1", "R2", "R3", "R4", "R5") for r in want)
    need_g = need_g and "G" in branches
    need_r = need_r and "R" in branches
    assert need_g or need_r, (want, branches)

    t_all = time.perf_counter()
    n_kernels = DRY_KERNELS if dry else n2.N_KERNELS
    p_bg = DRY_P if dry else n2.P_PCA
    m_br = DRY_M if dry else brmod.BRANCH_M
    val_rows = val_rows_for(dataset, order, seed)

    bg = None
    if need_g:
        bg = bgmod.run_bg(dataset, order, seed, device=device,
                          n_kernels=n_kernels, p=p_bg, verbose=verbose)
        assert np.array_equal(bg["val_rows"], val_rows), "VAL row mismatch"
    br = None
    if need_r:
        br = brmod.run_br(dataset, order, seed, device=device, m=m_br,
                          n_kernels=n_kernels, val_rows=val_rows,
                          verbose=verbose)
        assert np.array_equal(br["val_seen"], bg["val_seen"] if bg else
                              br["val_seen"])

    tasks = (bg or br)["tasks"]
    y_test = (bg or br)["y_test"]
    seen_steps = [np.asarray(s, dtype=np.int64) for s in (bg or br)["seen_steps"]]
    test_idx = [np.flatnonzero(np.isin(y_test, t)) for t in tasks]
    T = len(tasks)
    n_classes = int((bg or br)["n_classes"])
    assert len(test_idx) == T
    for t, idx in enumerate(test_idx):
        assert idx.size > 0 and np.isin(y_test[idx], tasks[t]).all()
    assert np.unique(np.concatenate(test_idx)).size == y_test.size

    scores_g = bg["scores"] if bg is not None else [None] * T
    scores_r = br["scores"] if br is not None else [None] * T
    val_g = bg["val_scores"] if bg is not None else None
    val_r = br["val_scores"] if br is not None else None
    val_seen = np.asarray((bg or br)["val_seen"], dtype=np.int64)
    y_val = np.asarray(bg["val_labels"] if bg is not None
                       else br["val_labels"], dtype=np.int64)
    tau = float(br["tau"]) if br is not None else None

    # ---- selection rules on the shared task-0 VAL set -------------------- #
    sel_branch = None
    if val_g is not None and val_r is not None:
        sel_branch = rules.select_branch(val_g, val_r, val_seen, y_val)
        sel_weight = rules.select_weight(val_g, val_r, val_seen, y_val)
    else:
        sel_weight = None

    w_r3 = float(sel_weight["w"]) if sel_weight is not None else 0.5
    branch_r1 = sel_branch["branch"] if sel_branch is not None else None

    mib = {"R0a": float(bg["retained_mib"]) if bg else None,
           "R0b": float(br["retained_mib"]) if br else None,
           "R1": (float(bg["retained_mib"]) if branch_r1 == "G" else
                  float(br["retained_mib"])) if branch_r1 else None,
           "R2": float((bg["retained_mib"] if bg else 0.0)
                       + (br["retained_mib"] if br else 0.0)),
           "R3": float((bg["retained_mib"] if bg else 0.0)
                       + (br["retained_mib"] if br else 0.0)),
           "R4": float((bg["retained_mib"] if bg else 0.0)
                       + (br["retained_mib"] if br else 0.0)),
           "R5": float((bg["retained_mib"] if bg else 0.0)
                       + (br["retained_mib"] if br else 0.0))}
    notes = {"R0a": "B-G only", "R0b": "B-R only",
             "R1": f"selected {branch_r1}" if branch_r1 else "selected -",
             "R2": "w = 0.5", "R3": f"w = {w_r3:g}",
             "R4": "rank sum", "R5": f"tau = {tau:.4g}" if tau else "tau -"}

    rule_metrics = {}
    for rule in want:
        if rule == "R0a" and bg is None:
            continue
        if rule == "R0b" and br is None:
            continue
        if rule in ("R1", "R2", "R3", "R4", "R5") and (bg is None or br is None):
            continue
        preds = rules.rule_predictions(rule, scores_g, scores_r, seen_steps,
                                       w=w_r3, tau=tau, branch=branch_r1)
        summ = rules.summarize(preds, seen_steps, test_idx, y_test)
        rule_metrics[rule] = {
            "final_acc": summ["final_acc"],
            "avg_inc_acc": summ["avg_inc_acc"],
            "forgetting": summ["forgetting"],
            "per_task_final": summ["per_task_final"],
            "acc_matrix": summ["acc_matrix"],
            "pooled_steps": summ["pooled_steps"],
            "retained_mib": mib[rule],
            "note": notes[rule],
        }
        if verbose:
            print(f"[x26] {dataset} o{order} s{seed} {rule}: "
                  f"A_T={summ['final_acc']:.2f} "
                  f"inc={summ['avg_inc_acc']:.2f} "
                  f"forget={summ['forgetting']:.2f} "
                  f"mib={mib[rule]:.1f}", flush=True)

    out = {
        "run_id": run_id(dataset, order, seed, dry), "exp_id": EXP_ID,
        "dataset": dataset, "order": order, "seed": seed, "dry": dry,
        "device": device, "status": "ok",
        "git_hash": _git_hash(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_kernels": int(n_kernels), "p_bg": int(p_bg), "m_br": int(m_br),
        "n_classes": n_classes, "n_tasks": T,
        "class_order": [int(c) for c in np.asarray(tasks).ravel()],
        "tasks": [[int(c) for c in t] for t in tasks],
        "n_test": int(y_test.size),
        "val_rows": int(val_rows.size),
        "val_seen": [int(c) for c in val_seen],
        "val_labels": [int(v) for v in y_val],
        "selection": {
            "R1": sel_branch,
            "R3": sel_weight,
        },
        "tau": tau,
        "rules": rule_metrics,
        "branches": {
            "B-G": None if bg is None else {
                "branch": "B-G", "A_T": _branch_at(bg, rules, test_idx,
                                                   y_test, seen_steps, "R0a"),
                "d_raw": bg["d_raw"], "n_kernels": bg["n_kernels"],
                "n_dilations": bg["n_dilations"],
                "retained_mib": bg["retained_mib"],
                "K_mean": bg["K_mean"], "n_fit": bg["n_fit"],
                "n_tst": bg["n_tst"], "n_task0_fit": bg["n_task0_fit"],
                "time_feat_sec": bg["time_feat_sec"],
                "time_head_sec": bg["time_head_sec"],
                "time_sec": bg["time_sec"],
            },
            "B-R": None if br is None else {
                "branch": "B-R", "A_T": _branch_at(br, rules, test_idx,
                                                   y_test, seen_steps, "R0b"),
                "d_raw": br["d_raw"], "feature": br["feature"], "m": br["m"],
                "lambdas": br["lambdas"], "tau": br["tau"],
                "retained_mib": br["retained_mib"],
                "n_fit": br["n_fit"], "n_tst": br["n_tst"],
                "n_task0_fit": br["n_task0_fit"],
                "cache_hit": br["cache_hit"],
                "g_accumulated": br["g_accumulated"],
                "time_feat_sec": br["time_feat_sec"],
                "time_head_sec": br["time_head_sec"],
                "time_sec": br["time_sec"],
            },
        },
        "time_sec": float(time.perf_counter() - t_all),
    }
    d = run_dir(dataset, order, seed, dry)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "metrics.json.tmp"
    tmp.write_text(json.dumps(out, indent=2) + "\n")
    tmp.replace(d / "metrics.json")
    _save_scores(d / "scores.npz", bg, br)
    if not dry:
        _append_jsonl(out)
    return out


def _branch_at(branch: dict, rules, test_idx, y_test, seen_steps, rule) -> dict:
    T = len(seen_steps)
    if rule == "R0a":
        preds = rules.rule_predictions("R0a", branch["scores"], [None] * T,
                                       seen_steps)
    else:
        preds = rules.rule_predictions("R0b", [None] * T, branch["scores"],
                                       seen_steps)
    summ = rules.summarize(preds, seen_steps, test_idx, y_test)
    return {"final_acc": summ["final_acc"],
            "avg_inc_acc": summ["avg_inc_acc"],
            "forgetting": summ["forgetting"]}


def _append_jsonl(out: dict) -> None:
    with open(JSONL, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(json.dumps({
                "run_id": out["run_id"], "exp_id": EXP_ID,
                "timestamp": out["timestamp"], "gpu": out["device"],
                "models": {"impl": "opencode-go/deepseek-v4.1-flash#high",
                           "review": None},
                "params": {"dataset": out["dataset"], "order": out["order"],
                           "seed": out["seed"],
                           "n_kernels": out["n_kernels"], "p_bg": out["p_bg"],
                           "m_br": out["m_br"]},
                "metrics": {
                    "A_T": {r: v["final_acc"]
                            for r, v in out["rules"].items()},
                    "B_G_A_T": (out["branches"]["B-G"] or {}).get(
                        "final_acc"),
                    "B_R_A_T": (out["branches"]["B-R"] or {}).get(
                        "final_acc"),
                },
                "duration_sec": out["time_sec"],
                "status": "ok",
                "notes": "x26_dualhead",
            }) + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _git_hash() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse",
                               "HEAD"], check=True, capture_output=True,
                              text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# --------------------------------------------------------------------------- #
# scheduler
# --------------------------------------------------------------------------- #
def is_done(job: dict) -> bool:
    return (run_dir(job["dataset"], job["order"], job["seed"],
                    bool(job.get("dry"))) / "metrics.json").is_file()


def job_id(job: dict) -> str:
    return run_id(job["dataset"], job["order"], job["seed"],
                  bool(job.get("dry")))


def _spawn(job: dict, gpu_uuid: str | None, verbose: bool) -> dict:
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as fh:
        json.dump(job, fh)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["X26_THREADS"] = str(THREADS)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        env[v] = str(THREADS)
    python = sys.executable
    if gpu_uuid:
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
        env["X26_DEVICE"] = "cuda:0"
        gpu_py = Path(os.environ.get("X26_GPU_PYTHON",
                                     str(GPU_PYTHON)))
        if gpu_py.is_file():
            python = str(gpu_py)
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["X26_DEVICE"] = "cpu"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = LOG_DIR / f"x26_{job_id(job)}.log"
    logfh = open(log, "a")
    proc = subprocess.Popen([python, "-m", "src.x26_run",
                             "--job-file", path], cwd=str(REPO_ROOT), env=env,
                            stdout=logfh, stderr=subprocess.STDOUT)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    pidfile = PID_DIR / f"x26_{job_id(job)}.pid"
    pidfile.write_text(f"{proc.pid}\n")
    tag = gpu_uuid[:18] if gpu_uuid else "cpu"
    if verbose:
        print(f"[x26] launch {job_id(job)} on {tag} pid={proc.pid} "
              f"(log {log.name})", flush=True)
    return {"proc": proc, "uuid": gpu_uuid, "job": str(job), "payload": job,
            "key": job_id(job), "logfh": logfh, "tmp": path,
            "pidfile": pidfile, "tries": 1}


def _close(rec: dict) -> None:
    try:
        rec["logfh"].close()
    finally:
        for p in (Path(rec["tmp"]), rec["pidfile"]):
            try:
                p.unlink()
            except OSError:
                pass


def dispatch(jobs: list[dict], cpu_workers: int = CPU_WORKERS,
             gpu_max_used_mib: int = GPU_MAX_USED_MIB,
             use_gpu: bool = True, attempts: int = ATTEMPTS,
             verbose: bool = True) -> None:
    # Longest job first: GrabMyo (28 channels, 16 classes, 40k fit rows) costs
    # several times a WISDM/HAR run, so it must not wait for a free slot.
    prio = {d: i for i, d in enumerate(
        ("grabmyo", "wisdm", "dailysports", "uwave", "har"))}
    jobs = sorted(jobs, key=lambda j: (prio.get(j["dataset"], 9),
                                       int(j["order"]), int(j["seed"])))
    pending = [j for j in jobs if not is_done(j)]
    if verbose:
        print(f"[x26] {len(jobs)} jobs, {len(jobs) - len(pending)} done, "
              f"{len(pending)} queued", flush=True)
    running: list[dict] = []
    tries: dict[str, int] = {}
    while pending or running:
        gpus = free_gpus(gpu_max_used_mib) if use_gpu else []
        busy = {r["uuid"] for r in running if r.get("uuid")}
        free = [g for g in gpus if g[1] not in busy]
        cpu_running = sum(1 for r in running if not r.get("uuid"))
        while pending and free:
            j = next((k for k in pending
                      if not k.get("_force_cpu")
                      and k["dataset"] not in CPU_ONLY_DATASETS), None)
            if j is None:
                break
            pending.remove(j)
            gpu_uuid = free.pop(0)[1]
            rec = _spawn(j, gpu_uuid=gpu_uuid, verbose=verbose)
            running.append(rec)
            cpu_running = sum(1 for r in running if not r.get("uuid"))
        while pending and cpu_running < int(cpu_workers):
            running.append(_spawn(pending.pop(0), gpu_uuid=None,
                                  verbose=verbose))
            cpu_running += 1
        if not running and pending:
            if verbose:
                print(f"[x26] no GPU free and CPU slots busy, "
                      f"{len(pending)} pending", flush=True)
            time.sleep(20)
            continue
        time.sleep(5)
        still = []
        for rec in running:
            code = rec["proc"].poll()
            if code is None:
                still.append(rec)
                continue
            _close(rec)
            key = rec["key"]
            tries[key] = tries.get(key, 0) + 1
            if code != 0:
                job = rec["payload"]
                if rec["uuid"] and tries[key] < attempts:
                    retry = dict(job)
                    retry["_force_cpu"] = True
                    print(f"[x26] WARNING {key} exited {code} on GPU; "
                          f"retry on CPU", flush=True)
                    pending.insert(0, retry)
                elif tries[key] < attempts:
                    print(f"[x26] WARNING {key} exited {code} "
                          f"(attempt {tries[key]}/{attempts})", flush=True)
                    pending.insert(0, job)
                else:
                    print(f"[x26] ERROR {key} failed {code} "
                          f"({tries[key]} attempts)", flush=True)
            else:
                print(f"[x26] done {key}", flush=True)
        running = still
        render_report(verbose=False)
    render_report(verbose=True)


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def _mean(vals) -> float:
    vals = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def group_runs(rows: list[dict]) -> dict:
    """{(order, seed): {dataset: metrics}} for the finished runs."""
    out: dict = {}
    for r in rows:
        out.setdefault((int(r["order"]), int(r["seed"])), {})[
            str(r["dataset"])] = r
    return out


def rule_means(order_runs: dict, rules=RULES) -> dict:
    """5-dataset mean per rule at one (order, seed) cell."""
    means = {}
    for rule in rules:
        vals = [(ds, rec["rules"][rule]["final_acc"])
                for ds, rec in order_runs.items() if rule in rec["rules"]]
        if len(vals) == len(DATASETS):
            means[rule] = {"mean": _mean([v for _d, v in vals]),
                           "per_dataset": {d: v for d, v in vals}}
    return means


def tie_set(means: dict, margin: float = TIE_MARGIN) -> dict:
    if not means:
        return {"best": None, "tied": []}
    best = max(means, key=lambda r: means[r]["mean"])
    best_val = means[best]["mean"]
    tied = [r for r in RULES if r in means
            and means[r]["mean"] >= best_val - float(margin)]
    return {"best": best, "best_mean": best_val, "tied": tied}


def branch_needs(rules) -> list[str]:
    needs = set()
    for r in rules:
        if r == "R0a":
            needs.add("G")
        elif r == "R0b":
            needs.add("R")
        else:
            needs |= {"G", "R"}
    return sorted(needs)


def render_report(verbose: bool = False) -> Path:
    rows = load_metrics(dry=False)
    groups = group_runs(rows)
    lines = [
        "# x26_dualhead — one training-free rule for all five datasets "
        "(exploratory)",
        "",
        "Spec: `experiments/specs/x26_dualhead.md`. Two fixed, training-free "
        "branches are computed once per run and every combination rule is "
        "evaluated from their per-sample scores; no SGD, no backprop, no "
        "stored exemplars.",
        "",
        "- **B-G** = PREREG_N2 variant A: whitened channels "
        "`[x_w, |x|, MA(|x|, 8)]` (task-0 fit rows only), aeon MiniRocket "
        "10k fixed kernels, bias-free MPV0, task-0 standardiser + PCA-64, "
        "per-class full-covariance GMM (K = 32, cap `floor(n_c/10)`), "
        "`s_G(c)` = mixture log-likelihood.",
        "- **B-R** = PREREG_N3_WISDM: MiniRocket 10k PPV+MPV at the task-0 "
        "biases + classic EMG + covariance tangent features, task-0 "
        "standardisation, ReLU lift M = 40 000, exact recursive ridge with "
        "per-task GCV lambda, `s_R(c)` = ridge output.",
        "- Input normalisation per dataset: TSCIL norm, GrabMyo identity "
        "(as in both pre-registrations).",
        "",
        "Rules: R0a B-G only; R0b B-R only; R1 task-0 VAL head selection "
        "(tie -> B-R); R2 `0.5 z(s_G) + 0.5 z(s_R)`; R3 R2 with `w` in "
        "{0, .25, .5, .75, 1} chosen on task-0 VAL and frozen; R4 "
        "`-(rank_G + rank_R)` with ties broken by `s_R`; R5 "
        "`log softmax(s_G) + log softmax(s_R / tau)` with `tau` = SD of "
        "`s_R` over the task-0 fit rows (frozen). `z` standardises each "
        "sample's score vector across the seen classes (no fitted state).",
        "",
        "Protocol: all five datasets, class order 0, seed 0, 2 classes per "
        "task, `A_T` = mean final per-task test accuracy; avg inc = mean "
        "pooled seen-class accuracy; forgetting = mean (best post-arrival - "
        "final) (the x17 definition, applied identically to every rule and "
        "branch). MiB: B-G = fp32 mixtures + PCA + standardiser; B-R = the "
        "`(M+1)^2` fp32 Gram state; a fusion rule reports both. Class order "
        "0, seed 0 for every dataset.",
        "",
        "## Per dataset and rule (order 0, seed 0)",
        "",
    ]
    base = groups.get((0, 0), {})
    devs = {d: base[d].get("device", "?") for d in DATASETS if d in base}
    if devs:
        lines += ["Branch computations run on: "
                  + ", ".join(f"{d} `{v}`" for d, v in devs.items())
                  + " (GrabMyo's 40k lift needs ~16 GiB of VRAM, more than "
                  "the 11 GiB cards here, so it runs on CPU).", ""]
    lines += [
        "| dataset | rule | A_T | avg inc | forgetting | MiB | note |",
        "|---|---|---|---|---|---|---|",
    ]
    for dataset in DATASETS:
        rec = base.get(dataset)
        if rec is None:
            for rule in RULES:
                lines.append(f"| {dataset} | {rule} | pending | - | - | - | - |")
            continue
        for rule in RULES:
            m = rec["rules"].get(rule)
            if m is None:
                lines.append(f"| {dataset} | {rule} | - | - | - | - | "
                             f"not computed |")
                continue
            mib = m.get("retained_mib")
            lines.append(
                f"| {dataset} | {rule} | {m['final_acc']:.2f} | "
                f"{m['avg_inc_acc']:.2f} | {m['forgetting']:.2f} | "
                f"{mib:.1f} | {m.get('note', '')} |")
        lines.append(f"| {dataset} | *(B-G branch)* | "
                     f"{((rec['branches'].get('B-G') or {}).get('A_T') or {}).get('final_acc', float('nan')):.2f} | "
                     f"- | - | - | - |")
        lines.append(f"| {dataset} | *(B-R branch)* | "
                     f"{((rec['branches'].get('B-R') or {}).get('A_T') or {}).get('final_acc', float('nan')):.2f} | "
                     f"- | - | - | - |")

    lines += ["", "## Branch reproduction check (spec requirement, +-0.05)", "",
              "| branch | dataset | order | seed | A_T this run | reference | "
              "delta |", "|---|---|---|---|---|---|---|"]
    for (dataset, branch, order, seed), ref in REFERENCE.items():
        rec = groups.get((order, seed), {}).get(dataset)
        got = None
        if rec is not None:
            b = rec["branches"].get("B-G" if branch == "BG" else "B-R")
            got = None if b is None else (
                (b.get("A_T") or {}).get("final_acc"))
        if got is None:
            lines.append(f"| {branch} | {dataset} | {order} | {seed} | "
                         f"pending | {ref:.2f} | - |")
        else:
            lines.append(f"| {branch} | {dataset} | {order} | {seed} | "
                         f"{got:.2f} | {ref:.2f} | {got - ref:+.2f} |")

    # ---- device sensitivity (CPU counterparts kept on disk) ------------- #
    cpu_dir = REPO_ROOT / "results" / "raw_x26_cpu_o0"
    cpu_rows = {}
    if cpu_dir.is_dir():
        for p in sorted(cpu_dir.glob("*_o0_s0_metrics.json")):
            try:
                rec = json.loads(p.read_text())
            except ValueError:
                continue
            cpu_rows[str(rec["dataset"])] = rec
    if cpu_rows:
        lines += ["", "## Device sensitivity (order 0, CPU counterparts)", "",
                  "The same code on CPU (`torch 2.15.0+cpu`, kept in "
                  "`results/raw_x26_cpu_o0/`) vs the GPU runs used in the "
                  "tables above. The scores are the same up to float32 "
                  "rounding, but the fp32 eigensolver picks different GCV "
                  "lambdas when the GCV curve is near-tied, so the B-R branch "
                  "and the fusion rules move by up to ~0.7 on WISDM. The x25 "
                  "reference implementation reproduces the CPU numbers on CPU "
                  "(same lambdas), so this is the device, not the code.", "",
                  "| dataset | rule | CPU A_T | GPU A_T | delta |",
                  "|---|---|---|---|---|"]
        for dataset in DATASETS:
            rec_cpu = cpu_rows.get(dataset)
            rec_gpu = base.get(dataset)
            if rec_cpu is None or rec_gpu is None:
                continue
            for rule in RULES:
                a = rec_cpu["rules"].get(rule)
                b = rec_gpu["rules"].get(rule)
                if a is None or b is None:
                    continue
                lines.append(f"| {dataset} | {rule} | {a['final_acc']:.2f} | "
                             f"{b['final_acc']:.2f} | "
                             f"{b['final_acc'] - a['final_acc']:+.2f} |")

    lines += ["", "## Branch details", "",
              "| dataset | branch | device | d_raw | state MiB | time s | "
              "detail |",
              "|---|---|---|---|---|---|---|"]
    for dataset in DATASETS:
        rec = base.get(dataset)
        if rec is None:
            lines.append(f"| {dataset} | - | - | - | - | - | pending |")
            continue
        bg = rec["branches"].get("B-G")
        br = rec["branches"].get("B-R")
        dev = rec.get("device", "-")
        if bg:
            lines.append(f"| {dataset} | B-G | {dev} | {bg['d_raw']} | "
                         f"{bg['retained_mib']:.1f} | {bg['time_sec']:.0f} | "
                         f"K_mean={bg['K_mean']:.1f}, "
                         f"{bg['n_dilations']} dilations |")
        if br:
            lam = ", ".join(f"{v:g}" for v in br["lambdas"])
            lines.append(f"| {dataset} | B-R | {dev} | {br['d_raw']} | "
                         f"{br['retained_mib']:.0f} | {br['time_sec']:.0f} | "
                         f"lambda={lam}, G accum="
                         f"{'yes' if br['g_accumulated'] else 'no'} |")

    means0 = rule_means(base)
    lines += ["", "## Five-dataset mean per rule (order 0, seed 0)", "",
              "Mean of the five per-dataset A_T values (all 5 datasets of the "
              "spec).", "",
              "| rule | 5-dataset mean A_T | mean avg inc | mean forgetting | "
              "MiB (both branches) | per dataset A_T |",
              "|---|---|---|---|---|---|"]
    for rule in RULES:
        if rule not in means0:
            lines.append(f"| {rule} | pending | - | - | - | - |")
            continue
        vals = [base[d]["rules"][rule] for d in DATASETS
                if rule in base[d]["rules"]]
        mibs = [v.get("retained_mib") for v in vals]
        per = ", ".join(f"{d[:3]} {base[d]['rules'][rule]['final_acc']:.2f}"
                        for d in DATASETS if rule in base[d]["rules"])
        lines.append(f"| {rule} | {means0[rule]['mean']:.2f} | "
                     f"{_mean([v['avg_inc_acc'] for v in vals]):.2f} | "
                     f"{_mean([v['forgetting'] for v in vals]):.2f} | "
                     f"{_mean(mibs):.1f} | {per} |")

    tie = tie_set(means0)
    lines += ["", "## Tie condition (spec: two rules within 0.5 of the best)", ""]
    if tie["best"] is None:
        lines.append("pending (order-0 runs incomplete)")
    else:
        lines.append(f"Best order-0 mean: **{tie['best']}** at "
                     f"{tie['best_mean']:.2f}. Rules within 0.5: "
                     + ", ".join(f"**{r}** ({means0[r]['mean']:.2f})"
                                 for r in tie["tied"])
                     + ".")
        if len(tie["tied"]) >= 2:
            lines.append("Tie condition TRIGGERED: orders 1-4, seed 0 are run "
                         "for these rules and the choice is made on the mean "
                         "over orders 0-4.")
        else:
            lines.append("Tie condition NOT triggered: no second rule lies "
                         "within 0.5, so no orders 1-4 are run and order 0 "
                         "alone decides.")

    # ---- orders 1-4 ---------------------------------------------------- #
    extra = [r for r in rows if int(r["order"]) in (1, 2, 3, 4)]
    triggered = len(tie["tied"]) >= 2
    if triggered or extra:
        heading = ("## Orders 1-4 seed 0 for the tied rules (tie-break)"
                   if triggered else
                   "## Supplementary: orders 1-4 seed 0 (pre-launched; the "
                   "tie rule did NOT fire)")
        lines += ["", heading, ""]
        if not triggered:
            lines.append(
                "The spec's tie condition did not fire (no second rule is "
                "within 0.5 of the best order-0 mean), so the protocol stops "
                "at order 0 and the rule below is the one the spec freezes. "
                "These orders had been pre-launched while GrabMyo was still "
                "running (its 40k lift is CPU-only here) in anticipation of a "
                "tie; they are reported for robustness only and do not enter "
                "the choice.")
        per_rule_orders = {}
        for rule in RULES:
            per_order = {}
            for o in range(5):
                g = groups.get((o, 0), {})
                vals = [g[d]["rules"][rule]["final_acc"] for d in DATASETS
                        if d in g and rule in g[d]["rules"]]
                if len(vals) == len(DATASETS):
                    per_order[o] = _mean(vals)
            if len(per_order) == 5:
                per_rule_orders[rule] = per_order
        if not per_rule_orders:
            lines.append("pending (four-dataset coverage only so far)")
        else:
            lines += ["| rule | o0 | o1 | o2 | o3 | o4 | 5-dataset mean over "
                      "orders 0-4 |", "|---|---|---|---|---|---|---|"]
            for rule, po in per_rule_orders.items():
                lines.append(f"| {rule} | " + " | ".join(
                    f"{po[o]:.2f}" for o in range(5))
                    + f" | {_mean([po[o] for o in range(5)]):.2f} |")
            if triggered:
                best = max(per_rule_orders,
                           key=lambda r: _mean(list(per_rule_orders[r].values())))
                lines += ["", f"Chosen rule on the mean over orders 0-4: "
                              f"**{best}** at "
                              f"{_mean(list(per_rule_orders[best].values())):.2f}."]
            else:
                lines += ["", "Order-0 choice (the spec's protocol): "
                              f"**{tie['best']}** at {tie['best_mean']:.2f}."]

        focus = tie["tied"] if triggered else list(per_rule_orders)
        lines += ["", "Per-dataset mean over orders 0-4", "",
                  "| rule | " + " | ".join(DATASETS) + " | 5-dataset mean |",
                  "|---|---|---|---|---|---|---|"]
        for rule in focus:
            cells = []
            vals = []
            for d in DATASETS:
                got = []
                for o in range(5):
                    rec = groups.get((o, 0), {}).get(d)
                    if rec is not None and rule in rec["rules"]:
                        got.append(rec["rules"][rule]["final_acc"])
                if len(got) == 5:
                    cells.append(f"{_mean(got):.2f}")
                    vals.append(_mean(got))
                else:
                    cells.append(f"pending ({len(got)}/5)")
            lines.append(f"| {rule} | " + " | ".join(cells)
                         + (f" | {_mean(vals):.2f} |" if len(vals) == 5
                            else " | pending |"))

    lines += [
        "",
        "## Notes and deviations recorded",
        "",
        "- Both branches are imported unchanged from `src/n2_method` and "
        "`src/x25_*`; only the score extraction and the combination rules are "
        "new (`src/x26_*.py`).",
        "- The MiniRocket convolution is computed by `src/x26_rocket.py` with "
        "one `conv1d` per dilation (weights `-1` everywhere, `+2` at the "
        "kernel's three alpha positions, i.e. aeon's `-sum_all + 3 "
        "sum_alpha`, zero padding `4d`). It is mathematically the same "
        "convolution as `x22_rocket.k1_conv_biasfree` / "
        "`x13_minirocket.transform_poolings` and matches them to ~1e-6 "
        "(poolings compared in `tests/test_x26.py`); only the float32 "
        "addition order differs. This was needed because the reference "
        "index_select path is memory-bound on CPU (no GPU was free).",
        "- R1 and R3 are selected on a single shared task-0 VAL set (the N2 "
        "dev-split val rows of the task-0 classes), on which both branches "
        "are scored; the rule is therefore identical for every dataset. "
        "Ties in the R3 weight grid go to the smaller `w`.",
        "- B-R's exact-recursive Gram `G` is materialised in fp32 per task "
        "(`add_task`) unless a run is flagged otherwise; the reported MiB is "
        "`K (M+1)^2 * 4` as in the N3 report.",
        f"- Report regenerated {time.strftime('%Y-%m-%dT%H:%M:%S')}; "
        f"{len(rows)} run records.",
        "",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT.with_suffix(".md.lock"), "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            tmp = REPORT.with_suffix(".md.tmp")
            tmp.write_text("\n".join(lines) + "\n")
            tmp.replace(REPORT)
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    if verbose:
        print(f"[x26] report -> {REPORT}", flush=True)
    return REPORT


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_int_list(spec: str) -> list[int]:
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def tiebreak_jobs(seeds=(0,)) -> list[dict]:
    """Order 1-4 jobs for the rules inside 0.5 of the best order-0 mean."""
    base = group_runs(load_metrics()).get((0, 0), {})
    tie = tie_set(rule_means(base))
    if len(tie["tied"]) < 2:
        return []
    branches = branch_needs(tie["tied"])
    jobs = []
    for dataset in DATASETS:
        for order in (1, 2, 3, 4):
            for seed in seeds:
                jobs.append({"dataset": dataset, "order": int(order),
                             "seed": int(seed), "rules": list(tie["tied"]),
                             "branches": branches, "dry": False})
    return jobs


def build_jobs(datasets, orders, seeds, rules, dry: bool) -> list[dict]:
    branches = branch_needs(rules)
    return [{"dataset": d, "order": int(o), "seed": int(s),
             "rules": list(rules), "branches": branches, "dry": bool(dry)}
            for d in datasets for o in orders for s in seeds]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="x26_dualhead driver")
    ap.add_argument("--stage", default="run",
                    choices=["run", "report", "tiebreak"])
    ap.add_argument("--job-file", default="")
    ap.add_argument("--datasets", default="all")
    ap.add_argument("--orders", default="0")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--rules", default=",".join(RULES))
    ap.add_argument("--cpu-workers", type=int, default=CPU_WORKERS)
    ap.add_argument("--gpu-max-used-mib", type=int, default=GPU_MAX_USED_MIB)
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.job_file:
        job = json.loads(Path(args.job_file).read_text())
        run_job(job)
        return 0
    if args.stage == "report":
        render_report(verbose=True)
        return 0

    datasets = list(DATASETS) if args.datasets == "all" \
        else [d.strip() for d in args.datasets.split(",") if d.strip()]
    assert all(d in DATASETS for d in datasets), datasets
    rules = tuple(r.strip() for r in args.rules.split(",") if r.strip())
    assert all(r in RULES for r in rules), rules

    if args.stage == "tiebreak":
        jobs = tiebreak_jobs(seeds=parse_int_list(args.seeds))
        if not jobs:
            print("[x26] tie condition not triggered; no orders 1-4 to run",
                  flush=True)
            render_report(verbose=True)
            return 0
        print(f"[x26] tie-break: {len(jobs)} jobs for rules "
              f"{sorted({tuple(j['rules']) for j in jobs})}", flush=True)
    else:
        dry = bool(args.dry_run)
        orders = [0] if dry else parse_int_list(args.orders)
        seeds = [0] if dry else parse_int_list(args.seeds)
        jobs = build_jobs(datasets, orders, seeds, rules, dry)
        if dry:
            for j in jobs:
                j["dry"] = True

    PID_DIR.mkdir(parents=True, exist_ok=True)
    tag = "dry" if args.dry_run else args.stage
    (PID_DIR / f"x26_{tag}.pid").write_text(f"{os.getpid()}\n")
    try:
        dispatch(jobs, cpu_workers=args.cpu_workers,
                 gpu_max_used_mib=args.gpu_max_used_mib,
                 use_gpu=not args.no_gpu)
    finally:
        try:
            (PID_DIR / f"x26_{tag}.pid").unlink()
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
