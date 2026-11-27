"""Driver for PREREG_N2: dry run, confirmatory runs, statistics report.

    uv run --project gpu python -m src.n2_run --stage dry
    nohup uv run --project gpu python -m src.n2_run --stage confirm \
        > experiments/logs/n2_confirm.out 2>&1 &
    uv run python -m src.n2_run --stage report

One job = one (dataset, order, seed): the features are built once and both
variants are fitted on them, because the seed fixes the 80/10/10 split, the
PCA and the GMM inits, not the kernel bank identity.  Every run writes
``results/raw_n2/<dataset>_<variant>_o<o>_s<s>/metrics.json``.

The scheduler places a job on any GPU whose used memory is below
``--gpu-max-used-mib`` (default 500) and whose utilisation is 0, mapping the
device by UUID, and otherwise on a CPU slot.  It only ever waits for the
subprocesses it started; nothing is killed.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_ID = "n2"
RESULTS_DIR = REPO_ROOT / "results" / "raw_n2"
DRY_RESULTS_DIR = REPO_ROOT / "results" / "raw_n2_dry"
JSONL = REPO_ROOT / "experiments" / "results.jsonl"
REPORT = REPO_ROOT / "experiments" / "reports" / "n2_report.md"
LOG_DIR = REPO_ROOT / "experiments" / "logs"
PID_DIR = REPO_ROOT / "experiments" / "pids"

DRY_KERNELS = 168          # 84 fixed MiniRocket kernels x 2 dilations
DRY_P = 32
DRY_FIT_ROWS = 1200
DRY_OTHER_ROWS = 400
GPU_MAX_USED_MIB = 500
CPU_WORKERS = 6
TORCH_THREADS = 2
ATTEMPTS = 2


# --------------------------------------------------------------------------- #
# job identity / paths
# --------------------------------------------------------------------------- #
def run_id(dataset: str, variant: str, order: int, seed: int) -> str:
    return f"{dataset}_{variant}_o{int(order)}_s{int(seed)}"


def job_id(job: dict) -> str:
    return f"{job['dataset']}_o{int(job['order'])}_s{int(job['seed'])}"


def metrics_path(dataset: str, variant: str, order: int, seed: int,
                 dry: bool = False) -> Path:
    root = DRY_RESULTS_DIR if dry else RESULTS_DIR
    return root / run_id(dataset, variant, order, seed) / "metrics.json"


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
# GPUs (by UUID; broken devices are skipped)
# --------------------------------------------------------------------------- #
def list_gpus() -> list[tuple[int, str]]:
    out = subprocess.run(["nvidia-smi", "-L"], check=False,
                         capture_output=True, text=True).stdout
    gpus = []
    for line in out.splitlines():
        m = re.match(r"GPU (\d+): .*\(UUID: (GPU-[0-9a-fA-F-]+)\)", line)
        if m:
            gpus.append((int(m.group(1)), m.group(2)))
    return gpus


def free_gpus(max_used_mib: int = GPU_MAX_USED_MIB) -> list[tuple[int, str]]:
    """GPUs below ``max_used_mib`` used and 0 % utilisation, as (idx, uuid)."""
    out = []
    for idx, uuid in list_gpus():
        try:
            txt = subprocess.run(
                ["nvidia-smi", "-i", str(idx),
                 "--query-gpu=memory.used,utilization.gpu",
                 "--format=csv,noheader,nounits"], check=True,
                capture_output=True, text=True).stdout.strip()
            used, util = [int(v.strip())
                          for v in txt.splitlines()[0].split(",")]
        except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
            continue
        if used < int(max_used_mib) and util == 0:
            out.append((int(idx), uuid))
    return out


# --------------------------------------------------------------------------- #
# one job (worker process)
# --------------------------------------------------------------------------- #
def _subsample(blocks: dict, seed: int) -> dict:
    rng = np.random.default_rng(int(seed))

    def pick(n, k):
        return np.sort(rng.choice(n, size=min(int(k), int(n)),
                                  replace=False))

    for split, k in (("fit", DRY_FIT_ROWS), ("val", DRY_OTHER_ROWS),
                     ("tst", DRY_OTHER_ROWS)):
        idx = pick(blocks[f"X_{split}"].shape[0], k)
        blocks[f"X_{split}"] = blocks[f"X_{split}"][idx]
        blocks[f"y_{split}"] = blocks[f"y_{split}"][idx]
    return blocks


def write_metrics(row: dict, dry: bool) -> Path:
    path = metrics_path(row["dataset"], row["variant"], row["order"],
                        row["seed"], dry=dry)
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = not path.is_file()
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(row, indent=2) + "\n")
    tmp.replace(path)
    if dry or not fresh:
        return path
    with open(JSONL, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(json.dumps({
                "run_id": row["run_id"], "exp_id": EXP_ID,
                "timestamp": row["timestamp"], "gpu": row["device"],
                "models": {"impl": "opencode-go/deepseek-v4.1-flash#high",
                           "review": None},
                "params": {"dataset": row["dataset"],
                           "variant": row["variant"],
                           "order": row["order"], "seed": row["seed"],
                           "n_kernels": row["n_kernels"], "p": row["p"],
                           "K_fixed": row["K_fixed"],
                           "cap": "floor(n_c/10)"},
                "metrics": {"final_acc": row["final_acc"],
                            "avg_inc_acc": row["avg_inc_acc"],
                            "forgetting": row["forgetting"],
                            "retained_mib": row["retained_mib"]},
                "duration_sec": row["time_sec"],
                "status": "ok",
                "notes": "prereg_n2" + ("_exploration_seen"
                                        if row["exploration_seen"] else ""),
            }) + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    return path


def run_job(job: dict) -> list[dict]:
    import torch

    from src import featcache
    from src import n2_method as n2

    torch.set_num_threads(int(os.environ.get("N2_THREADS", TORCH_THREADS)))
    dataset = str(job["dataset"])
    order, seed = int(job["order"]), int(job["seed"])
    dry = bool(job.get("dry"))
    n_kernels = int(job.get("n_kernels", n2.N_KERNELS))
    p = int(job.get("p", n2.P_PCA))
    device = os.environ.get("N2_DEVICE", "cpu")
    variants = tuple(job.get("variants") or n2.VARIANTS)
    assert dataset in n2.DATASETS and variants

    t_all = time.perf_counter()
    blocks = featcache.dev_split(dataset, seed, dry=False)
    if dry:
        blocks = _subsample(blocks, seed)
    feats = n2.build_features(blocks, dataset, order, seed, n_kernels=n_kernels,
                              p=p, device=device)
    y_fit = np.asarray(blocks["y_fit"], dtype=np.int64)
    y_tst = np.asarray(blocks["y_tst"], dtype=np.int64)
    n_classes = int(blocks["n_classes"])
    assert np.unique(y_fit).size == n_classes, (dataset, n_classes)

    rows = []
    for variant in variants:
        t0 = time.perf_counter()
        out = n2.run_incremental(feats["Z"], y_fit, y_tst, dataset, order,
                                 variant, seed, n_classes, device="cpu")
        head_sec = time.perf_counter() - t0
        row = {
            "run_id": run_id(dataset, variant, order, seed),
            "exp_id": EXP_ID, "dataset": dataset, "variant": variant,
            "order": order, "seed": seed,
            "n_kernels": n_kernels, "p": p,
            "K_fixed": n2.K_FIXED,
            "K_grid": list(n2.K_GRID_BIC),
            "cap_div": n2.CAP_DIV,
            "d_raw": int(feats["d_raw"]),
            "n_classes": n_classes,
            "n_fit": int(y_fit.size), "n_tst": int(y_tst.size),
            "n_task0_fit": int(feats["n_task0_fit"]),
            "class_order": [int(c) for c in feats["class_order"]],
            "task_classes": [[int(c) for c in t] for t in feats["tasks"]],
            "final_acc": float(out["final_acc"]),
            "avg_inc_acc": float(out["avg_inc_acc"]),
            "pooled_acc": float(out["pooled_acc"]),
            "forgetting": float(out["forgetting"]),
            "per_task_final": [float(v) for v in out["per_task_final"]],
            "per_task_best": [float(v) for v in out["per_task_best"]],
            "K_per_class": out["K_per_class"],
            "K_selection": out["K_selection"],
            "K_mean": float(np.mean(list(out["K_per_class"].values()))),
            "bic": out["bic"],
            "retained_mib": n2.retained_mib(out, feats["frozen"]),
            "time_feat_sec": float(feats["sec_feat"]),
            "time_head_sec": float(head_sec),
            "time_sec": float(time.perf_counter() - t_all),
            "device": device,
            "git_hash": n2.git_hash(),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "exploration_seen": n2.is_exploration_seen(dataset, order, seed),
            "status": "ok", "dry": dry,
        }
        assert np.isfinite([row["final_acc"], row["avg_inc_acc"],
                            row["forgetting"], row["retained_mib"]]).all()
        write_metrics(row, dry=dry)
        rows.append(row)
        print(f"[n2] {row['run_id']} A_T={row['final_acc']:.2f} "
              f"avg_inc={row['avg_inc_acc']:.2f} "
              f"forget={row['forgetting']:.2f} "
              f"mib={row['retained_mib']:.1f} "
              f"K={row['K_mean']:.1f} t={row['time_sec']:.0f}s "
              f"dev={device}", flush=True)
    return rows


# --------------------------------------------------------------------------- #
# scheduler
# --------------------------------------------------------------------------- #
def is_done(job: dict) -> bool:
    dry = bool(job.get("dry"))
    variants = tuple(job.get("variants") or ("A", "B"))
    return all(metrics_path(job["dataset"], v, job["order"], job["seed"],
                            dry=dry).is_file() for v in variants)


def dispatch(jobs: list[dict], cpu_workers: int = CPU_WORKERS,
             gpu_max_used_mib: int = GPU_MAX_USED_MIB,
             attempts: int = ATTEMPTS, verbose: bool = True) -> None:
    pending = [j for j in jobs if not is_done(j)]
    skipped = len(jobs) - len(pending)
    if verbose:
        print(f"[n2] {len(jobs)} jobs, {skipped} already done, "
              f"{len(pending)} queued", flush=True)
    running: list[dict] = []
    failed: dict[str, int] = {}
    while pending or running:
        gpus = free_gpus(gpu_max_used_mib)
        busy = {r["uuid"] for r in running if r.get("uuid")}
        free = [g for g in gpus if g[1] not in busy]
        cpu_running = sum(1 for r in running if not r.get("uuid"))
        while pending and free:
            j = pending.pop(0)
            gpu_uuid = free.pop(0)[1]
            running.append(_spawn(j, gpu_uuid=gpu_uuid, verbose=verbose))
            cpu_running = sum(1 for r in running if not r.get("uuid"))
        while pending and cpu_running < int(cpu_workers):
            j = pending.pop(0)
            running.append(_spawn(j, gpu_uuid=None, verbose=verbose))
            cpu_running += 1
        if not running and pending:
            if verbose:
                print(f"[n2] no free GPU, cpu slots occupied, "
                      f"{len(pending)} pending", flush=True)
            time.sleep(30)
            continue
        time.sleep(5)
        still = []
        for rec in running:
            code = rec["proc"].poll()
            if code is None:
                still.append(rec)
                continue
            _close(rec)
            if code != 0:
                key = rec["job"]
                failed[key] = failed.get(key, 0) + 1
                print(f"[n2] WARNING {key} exited {code} "
                      f"(attempt {failed[key]}/{attempts})", flush=True)
                if failed[key] < attempts:
                    time.sleep(30)
                    pending.insert(0, rec["payload"])
            else:
                print(f"[n2] done {rec['key']}", flush=True)
        running = still
        render_report(verbose=False)
    render_report(verbose=True)


def _spawn(job: dict, gpu_uuid: str | None, verbose: bool) -> dict:
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as fh:
        json.dump(job, fh)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["N2_THREADS"] = str(TORCH_THREADS)
    env["OMP_NUM_THREADS"] = str(TORCH_THREADS)
    env["OPENBLAS_NUM_THREADS"] = str(TORCH_THREADS)
    env["MKL_NUM_THREADS"] = str(TORCH_THREADS)
    if gpu_uuid:
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
        env["N2_DEVICE"] = "cuda:0"
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["N2_DEVICE"] = "cpu"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = LOG_DIR / f"n2_{job_id(job)}.log"
    logfh = open(log, "a")
    proc = subprocess.Popen(
        [sys.executable, "-m", "src.n2_run", "--job-file", path],
        cwd=str(REPO_ROOT), env=env, stdout=logfh,
        stderr=subprocess.STDOUT)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    pidfile = PID_DIR / f"n2_{job_id(job)}.pid"
    pidfile.write_text(f"{proc.pid}\n")
    tag = gpu_uuid[:18] if gpu_uuid else "cpu"
    if verbose:
        print(f"[n2] launch {job_id(job)} on {tag} pid={proc.pid} "
              f"(log {log.name})", flush=True)
    return {"proc": proc, "uuid": gpu_uuid, "job": str(job), "payload": job,
            "key": job_id(job), "logfh": logfh, "tmp": path,
            "pidfile": pidfile}


def _close(rec: dict) -> None:
    try:
        rec["logfh"].close()
    finally:
        for p in (Path(rec["tmp"]), rec["pidfile"]):
            try:
                p.unlink()
            except OSError:
                pass


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def ci95_order_means(order_means: dict) -> dict:
    """Mean, SD and 95 % CI over the 5 order-level means (t, df = n - 1)."""
    from scipy import stats

    vals = np.asarray([order_means[o] for o in sorted(order_means)],
                      dtype=np.float64)
    n = int(vals.size)
    assert n > 1
    mean = float(vals.mean())
    sd = float(vals.std(ddof=1))
    se = sd / np.sqrt(n)
    tcrit = float(stats.t.ppf(0.975, n - 1))
    return {"n_orders": n, "mean": mean, "sd": sd, "se": float(se),
            "ci_lo": mean - tcrit * se, "ci_hi": mean + tcrit * se,
            "vals": [float(v) for v in vals]}


def verdict(ci: dict, ref: float) -> str:
    if ci["ci_lo"] > ref:
        return "WIN"
    if ci["ci_lo"] <= ref <= ci["ci_hi"]:
        return "TIE"
    return "LOSS"


def dataset_stats(rows: list[dict]) -> dict:
    """Per (dataset, variant) statistics from the confirmatory rows."""
    from src import n2_method as n2

    out = {}
    for dataset in n2.DATASETS:
        for variant in n2.VARIANTS:
            # Amendment 1: the exploration-seen run (GrabMyo o0 s0) is a
            # regular run of the fixed configuration and stays in the
            # primary means; the mean excluding it is reported alongside.
            sel = [r for r in rows if r["dataset"] == dataset
                   and r["variant"] == variant]
            if not sel:
                continue
            vals = np.asarray([r["final_acc"] for r in sel], dtype=np.float64)
            per_order = {}
            for r in sel:
                per_order.setdefault(int(r["order"]), []).append(
                    float(r["final_acc"]))
            order_means = {o: float(np.mean(v)) for o, v in per_order.items()}
            # A partial sweep on disk may hold fewer than 2 orders for a
            # cell; ci95_order_means asserts n > 1 and render_report runs
            # from the scheduler after every job, so such cells are
            # reported as pending instead of raising.
            ci = ci95_order_means(order_means) if len(order_means) > 1 else None
            rec = {
                "dataset": dataset, "variant": variant,
                "n_runs": len(sel), "mean": float(vals.mean()),
                "sd": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
                "ci": ci, "order_means": order_means,
                "order_counts": {o: len(v) for o, v in per_order.items()},
                "avg_inc": float(np.mean([r["avg_inc_acc"] for r in sel])),
                "avg_inc_sd": float(np.std([r["avg_inc_acc"] for r in sel],
                                           ddof=1)) if len(sel) > 1 else 0.0,
                "forgetting": float(np.mean([r["forgetting"] for r in sel])),
                "forgetting_sd": float(np.std([r["forgetting"] for r in sel],
                                              ddof=1)) if len(sel) > 1 else 0.0,
                "mib": float(np.mean([r["retained_mib"] for r in sel])),
                "mib_sd": float(np.std([r["retained_mib"] for r in sel],
                                       ddof=1)) if len(sel) > 1 else 0.0,
                "time": float(np.mean([r["time_sec"] for r in sel])),
                "time_sd": float(np.std([r["time_sec"] for r in sel],
                                        ddof=1)) if len(sel) > 1 else 0.0,
                "k_mean": float(np.mean([r["K_mean"] for r in sel])),
                "trace": float(n2.TRACE[dataset]),
                "gap": float(np.mean(vals) - n2.TRACE[dataset]),
            }
            rec["verdict"] = verdict(ci, rec["trace"]) if ci is not None \
                else "pending"
            excl = [r for r in sel if not r["exploration_seen"]]
            if len(excl) != len(sel):
                vals_excl = np.asarray([r["final_acc"] for r in excl],
                                       dtype=np.float64)
                rec["excl_exploration"] = {
                    "n_runs": int(vals_excl.size),
                    "mean": (float(vals_excl.mean()) if vals_excl.size
                             else float("nan")),
                    "sd": (float(vals_excl.std(ddof=1))
                           if vals_excl.size > 1 else 0.0),
                } if vals_excl.size else {"n_runs": 0}
            out[(dataset, variant)] = rec
    return out


def five_dataset_stats(stats: dict, variant: str) -> dict | None:
    """Cross-dataset mean with the same order-level CI construction."""
    from src import n2_method as n2

    recs = [stats[(d, variant)] for d in n2.DATASETS if (d, variant) in stats]
    if len(recs) < len(n2.DATASETS):
        return None
    orders = sorted(set.intersection(*[set(r["order_means"])
                                       for r in recs]))
    if len(orders) < 2:
        return None
    cross = {o: float(np.mean([r["order_means"][o] for r in recs]))
             for o in orders}
    ci = ci95_order_means(cross)
    ds_means = np.asarray([r["mean"] for r in recs], dtype=np.float64)
    return {
        "variant": variant, "n_datasets": len(recs),
        "mean": ci["mean"], "sd": ci["sd"], "ci": ci,
        "mean_of_dataset_means": float(ds_means.mean()),
        "sd_of_dataset_means": float(ds_means.std(ddof=1)),
        "order_means": cross,
        "trace": float(n2.TRACE_MEAN), "tsacl": float(n2.TSACL_MEAN),
        "verdict": verdict(ci, n2.TRACE_MEAN),
    }


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def render_report(verbose: bool = False) -> Path:
    from src import n2_method as n2

    rows = load_metrics(dry=False)
    stats = dataset_stats(rows)
    expl = [r for r in rows if r["exploration_seen"]]
    lines = [
        "# N2 (confirmatory) - whitened bias-free MiniRocket MPV0 + per-class "
        "GMM (no SGD)",
        "",
        "Pre-registration: `PREREG_N2.md` (commit f9e07b7). Method: TSCIL "
        "input preprocessing; channels `[x_w, |x|, MA(|x|, 8)]` with "
        "`x_w = W x`, `W = (Sigma_0 + s I)^(-1/2)` from the task-0 **fit** "
        "rows only (Ledoit-Wolf shrinkage, the x24 `wx` setting); MiniRocket "
        "84 fixed kernels (length 9, weights {-1, 2}, aeon dilations, padding "
        "as MiniRocket), threshold 0, MPV0; per-feature standardiser + PCA to "
        "p = 64 fitted on the task-0 fit rows only and frozen; head = per "
        "class one full-covariance GMM with Ledoit-Wolf-shrunk EM (seeded, "
        "max_iter 10), fitted once when the class arrives on that class's fit "
        "rows and never updated; prediction = argmax over seen classes of the "
        "mixture log-likelihood (equal class priors). Variant A: K = 32, "
        "capped at `floor(n_c/10)`. Variant B: K per class by BIC over "
        "{4, 8, 16, 32, 64}, same cap. No gradient, no optimiser, no stored "
        "exemplars.",
        "",
        "Protocol: TSCIL classes, 2 classes per task, class order "
        "`RandomState(1234+o).permutation`, seeds 0-4 control the 80/10/10 "
        "split, the PCA and the GMM.-means init. 25 runs per dataset "
        "(orders 0-4 x seeds 0-4). Amendment 1 (fixed in the "
        "pre-registration before any confirmatory result): GrabMyo "
        "(order 0, seed 0), which was seen during exploration, is a regular "
        "run of the fixed configuration and is included in the primary "
        "means; the 24-run mean excluding it is reported alongside as a "
        "robustness check. A_T = mean final per-task test accuracy; "
        "avg inc = mean pooled seen-class test accuracy over steps; "
        "forgetting = mean (best post-arrival - final); MiB = fp32 retained "
        "state (per-class mixtures + PCA + standardiser).",
        "",
        "Decision rule (fixed in the pre-registration): WIN if the 95 % CI "
        "lower bound > reference, TIE if the CI contains the reference, LOSS "
        "otherwise; CI from the 5 order-level means (t, df = 4).",
        "",
        "## Per dataset and variant",
        "",
        "| dataset | variant | n_runs | mean A_T | SD | 95 % CI | TRACE | "
        "gap | verdict |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for dataset in n2.DATASETS:
        for variant in n2.VARIANTS:
            rec = stats.get((dataset, variant))
            if rec is None:
                lines.append(f"| {dataset} | {variant} | 0 | - | - | - | "
                             f"{n2.TRACE[dataset]:.2f} | - | pending |")
                continue
            if rec["ci"] is None:
                lines.append(
                    f"| {dataset} | {variant} | {rec['n_runs']} | "
                    f"{rec['mean']:.2f} | {rec['sd']:.2f} | pending "
                    f"({len(rec['order_means'])}/5 orders) | "
                    f"{rec['trace']:.2f} | {rec['gap']:+.2f} | pending |")
                continue
            lines.append(
                f"| {dataset} | {variant} | {rec['n_runs']} | "
                f"{rec['mean']:.2f} | {rec['sd']:.2f} | "
                f"[{rec['ci']['ci_lo']:.2f}, {rec['ci']['ci_hi']:.2f}] | "
                f"{rec['trace']:.2f} | {rec['gap']:+.2f} | "
                f"{rec['verdict']} |")

    lines += ["", "## Five-dataset mean", "",
              "Cross-dataset mean of the per-order dataset means, CI over the "
              "5 order-level values (t, df = 4).", "",
              "| variant | 5-dataset mean | SD | 95 % CI | vs TRACE "
              f"{n2.TRACE_MEAN:.2f} | vs TS-ACL {n2.TSACL_MEAN:.2f} |",
              "|---|---|---|---|---|---|"]
    for variant in n2.VARIANTS:
        rec = five_dataset_stats(stats, variant)
        if rec is None:
            lines.append(f"| {variant} | pending | - | - | - | - |")
            continue
        lines.append(
            f"| {variant} | {rec['mean']:.2f} | "
            f"{rec['sd_of_dataset_means']:.2f} | "
            f"[{rec['ci']['ci_lo']:.2f}, {rec['ci']['ci_hi']:.2f}] | "
            f"{rec['mean'] - rec['trace']:+.2f} ({rec['verdict']}) | "
            f"{rec['mean'] - rec['tsacl']:+.2f} |")

    lines += ["", "## Secondary metrics (mean over runs; SD)", "",
              "| dataset | variant | avg inc | forgetting | MiB | time s | "
              "mean K |",
              "|---|---|---|---|---|---|---|"]
    for dataset in n2.DATASETS:
        for variant in n2.VARIANTS:
            rec = stats.get((dataset, variant))
            if rec is None:
                lines.append(f"| {dataset} | {variant} | - | - | - | - | - |")
                continue
            lines.append(
                f"| {dataset} | {variant} | {rec['avg_inc']:.2f} +- "
                f"{rec['avg_inc_sd']:.2f} | {rec['forgetting']:.2f} +- "
                f"{rec['forgetting_sd']:.2f} | {rec['mib']:.1f} +- "
                f"{rec['mib_sd']:.1f} | {rec['time']:.0f} +- "
                f"{rec['time_sd']:.0f} | {rec['k_mean']:.1f} |")

    lines += ["", "## Per-order means (A_T)", "",
              "| dataset | variant | "
              + " | ".join(f"o{o}" for o in range(5)) + " |",
              "|---|---|---|---|---|---|---|"]
    for dataset in n2.DATASETS:
        for variant in n2.VARIANTS:
            rec = stats.get((dataset, variant))
            if rec is None:
                continue
            cells = []
            for o in range(5):
                om = rec["order_means"].get(o)
                cells.append("-" if om is None
                             else f"{om:.2f} (n={rec['order_counts'][o]})")
            lines.append(f"| {dataset} | {variant} | " + " | ".join(cells)
                         + " |")

    lines += ["", "## GrabMyo robustness (Amendment 1: 24-run mean "
              "excluding order 0, seed 0)", "",
              "The excluded run is the one seen during exploration; the "
              "primary means above keep it in (25 runs).", "",
              "| variant | n_runs | mean A_T | SD |",
              "|---|---|---|---|"]
    for variant in n2.VARIANTS:
        rec = stats.get(("grabmyo", variant))
        ex = (rec or {}).get("excl_exploration")
        if ex is None:
            lines.append(f"| {variant} | - | - | - |")
            continue
        if ex["n_runs"] == 0:
            lines.append(f"| {variant} | 0 | - | - |")
            continue
        lines.append(f"| {variant} | {ex['n_runs']} | {ex['mean']:.2f} | "
                     f"{ex['sd']:.2f} |")

    lines += ["", "## Exploration-seen run (included in the means; "
              "Amendment 1)", ""]
    if expl:
        lines += ["| dataset | variant | order | seed | A_T | avg inc | "
                  "forget | MiB |", "|---|---|---|---|---|---|---|---|"]
        for r in sorted(expl, key=lambda r: (r["dataset"], r["variant"])):
            lines.append(
                f"| {r['dataset']} | {r['variant']} | {r['order']} | "
                f"{r['seed']} | {r['final_acc']:.2f} | "
                f"{r['avg_inc_acc']:.2f} | {r['forgetting']:.2f} | "
                f"{r['retained_mib']:.1f} |")
    else:
        lines.append("pending")

    lines += [
        "",
        "## Notes and deviations recorded",
        "",
        "- The per-class mixture head and the PCA basis run in float64 "
        "NumPy on the CPU for every run, so a run's numbers do not depend "
        "on whether its feature pass happened to land on a GPU or a CPU "
        "slot; only the kernel conv may run on either (recorded per run "
        "in `metrics.json`).",
        "- Standardiser, PCA and every whitening statistic are refitted per "
        "(dataset, order, seed) on that run's task-0 fit rows only; their "
        "guards assert the task-0 labels.",
        "- Amendment 1: GrabMyo (order 0, seed 0), the exploration run of "
        "x24, is a regular run of the fixed configuration and is included "
        "in the primary means; the 24-run mean excluding it is reported as "
        "a robustness check (decision rules unchanged).",
        "- PCA deviation: the 200 runs of the first sweep (HAR, UWave, "
        "DailySports, WISDM) fitted the PCA basis with torch's CPU float32 "
        "eigh (`x22_features.fit_pca`); all 50 GrabMyo runs crashed there "
        "(oneMKL `SSYEVD` rejects the LWORK torch 2.5.1 passes for "
        "symmetric matrices with n >= 2895; GrabMyo task-0 Grams have "
        "n ~ 3210-3611). Every run after the fix, including all 50 "
        "GrabMyo runs, fits the same basis through the N2-owned float64 "
        "CPU twin `src/n2_pca.fit_pca_cpu64` (identical route: Gram of the "
        "standardised task-0 rows, top-p eigenpairs, p = 64, plus NaN/Inf "
        "guards), which reproduces the float32 torch basis to <= 4e-06 on "
        "small matrices (`tests/test_n2.py`, GPU and CPU references). No "
        "hyperparameter of `PREREG_N2.md` changed.",
        "- Realised memory is the fp32 size of the fitted per-class mixtures "
        "plus the PCA basis and standardiser, as in x24.",
        "",
        f"_Report regenerated {time.strftime('%Y-%m-%dT%H:%M:%S')}; "
        f"{len(rows)} confirmatory run records._",
        "",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT.with_suffix(".md.lock"), "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            tmp = REPORT.with_suffix(".md.tmp")
            tmp.write_text("\n".join(lines))
            tmp.replace(REPORT)
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    if verbose:
        print(f"[n2] report -> {REPORT}", flush=True)
    return REPORT


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_int_list(spec: str) -> list[int]:
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def build_jobs(datasets, orders, seeds, variants, dry: bool) -> list[dict]:
    from src import n2_method as n2

    jobs = []
    for dataset in datasets:
        for order in orders:
            for seed in seeds:
                jobs.append({
                    "dataset": dataset, "order": int(order), "seed": int(seed),
                    "variants": list(variants), "dry": bool(dry),
                    "n_kernels": DRY_KERNELS if dry else n2.N_KERNELS,
                    "p": DRY_P if dry else n2.P_PCA,
                })
    return jobs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="n2 confirmatory driver")
    ap.add_argument("--stage", default="report",
                    choices=["dry", "confirm", "report"])
    ap.add_argument("--job-file", default="")
    ap.add_argument("--datasets", default="all")
    ap.add_argument("--orders", default="0-4")
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--variants", default="A,B")
    ap.add_argument("--cpu-workers", type=int, default=CPU_WORKERS)
    ap.add_argument("--gpu-max-used-mib", type=int, default=GPU_MAX_USED_MIB)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    from src import n2_method as n2

    if args.job_file:
        payload = json.loads(Path(args.job_file).read_text())
        rows = run_job(payload)
        print(f"[n2] worker done {job_id(payload)}: "
              f"{[round(r['final_acc'], 2) for r in rows]}", flush=True)
        return 0

    if args.stage == "report":
        render_report(verbose=True)
        return 0

    dry = bool(args.dry_run) or args.stage == "dry"
    datasets = list(n2.DATASETS) if args.datasets == "all" \
        else [d.strip() for d in args.datasets.split(",") if d.strip()]
    assert all(d in n2.DATASETS for d in datasets), datasets
    variants = tuple(v.strip().upper()
                     for v in args.variants.split(",") if v.strip())
    assert set(variants) <= set(n2.VARIANTS), variants
    orders = [0] if dry else parse_int_list(args.orders)
    seeds = [0] if dry else parse_int_list(args.seeds)
    jobs = build_jobs(datasets, orders, seeds, variants, dry=dry)

    PID_DIR.mkdir(parents=True, exist_ok=True)
    tag = "dry" if dry else "confirm"
    (PID_DIR / f"n2_{tag}.pid").write_text(f"{os.getpid()}\n")
    try:
        dispatch(jobs, cpu_workers=args.cpu_workers,
                 gpu_max_used_mib=args.gpu_max_used_mib)
        if dry:
            rows = load_metrics(dry=True)
            assert rows, "dry run produced no metrics"
            got = {(r["dataset"], r["variant"]) for r in rows}
            want = {(d, v) for d in datasets for v in variants}
            missing = want - got
            print(f"[n2] dry: {len(rows)} records, "
                  f"{len(got)}/{len(want)} dataset x variant cells", flush=True)
            for r in sorted(rows, key=lambda r: (r["dataset"], r["variant"])):
                print(f"[n2] dry {r['run_id']}: A_T={r['final_acc']:.2f} "
                      f"avg_inc={r['avg_inc_acc']:.2f} "
                      f"forget={r['forgetting']:.2f} "
                      f"mib={r['retained_mib']:.1f} "
                      f"K={r['K_per_class']}", flush=True)
            assert not missing, f"dry run missing {sorted(missing)}"
        else:
            missing = [j for j in jobs if not is_done(j)]
            print(f"[n2] confirm finished: {len(jobs) - len(missing)}/"
                  f"{len(jobs)} jobs complete", flush=True)
    finally:
        render_report(verbose=False)
        try:
            (PID_DIR / f"n2_{tag}.pid").unlink()
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
