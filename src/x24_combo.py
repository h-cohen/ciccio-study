"""Spec x24_combo: x21 ZCA whitening + x22 bias-free pooling + GMM (GrabMyo).

Two training-free gains are combined:

    x21 probe A  ZCA spatial whitening of the raw 28-channel windows.  The
                 channel covariance is estimated with Ledoit-Wolf shrinkage on
                 the task-0 *fit* rows only and frozen (``x21_feats``).
    x22 N1       bias-free pooling of MiniRocket fixed kernels (K1) or
                 ROCKET-style random zero-sum kernels (K2), threshold 0,
                 MPV0 = mean(C * 1[C > 0]) (+ MAX for V2), then a frozen
                 standardiser + PCA fitted on the task-0 fit rows only
                 (``x22_rocket`` / ``x22_features``).

Head: per-class full-covariance GMM (K = 16, PCA-128) fitted when a class
arrives, never updated (x14/x17/x18 code).  No gradient, no optimiser.

Input modes
    wall  [x_w, |x_w|, env(|x_w|)]   whitening applied before the transform
    wx    [x_w, |x|, env(|x|)]       only x whitened; amplitude from raw x

Variants (selected on task-0 VAL only, all reported)
    V1  K1 + MPV0                       (GMM K=16, PCA-128)
    V2  K1 + MPV0 + MAX                 (GMM K=16, PCA-128)
    V3  K2 + MPV0                       (GMM K=16, PCA-128)
    V4  V1 with GMM K in {8, 32} and PCA in {64, 256}

Protocol: GrabMyo dev split (per-class 80/10/10, seed), class order
``RandomState(1234 + order)``, 2 classes per task, A_T / avg-inc / forgetting /
MiB.  Test rows are reporting only.

CLI
    uv run --project gpu python -m src.x24_combo --stage order0
    uv run --project gpu python -m src.x24_combo --stage gate
    uv run --project gpu python -m src.x24_combo --stage report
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
EXP_ID = "x24_combo"
DATASET = "grabmyo"
SEED = 0
N_KERNELS = 10_000
P_PCA = 128
GMM_K = 16
MAX_ITER = 10
ENV_WINDOW = 8
TRACE = 82.46
GATE_ORDERS = 80.0
GATE_SEEDS = 81.0
# x22 required < 500 MiB used and 0 % utilisation.  This shared node is
# usually fully booked, so a combination job (<= 2 GiB with the batches below)
# is placed on the GPU with the most free memory as long as it keeps >= 4 GiB
# free for the jobs already there.  Only subprocesses started here are
# tracked; nothing is ever killed.
MIN_FREE_MIB = 4000
K1_BATCH = 128
K2_BATCH = 32
RESULTS_DIR = REPO_ROOT / "results" / "raw_x24"
JSONL = REPO_ROOT / "experiments" / "results.jsonl"
REPORT = REPO_ROOT / "experiments" / "reports" / "x24_report.md"

MODES = ("wall", "wx")
DRY_KERNELS = 240
DRY_P = 32
DRY_FIT_ROWS = 4000
DRY_OTHER_ROWS = 800
DRY_K = 8

def cfg_name(cfg) -> str:
    variant, mode, _kernel, _pools, k, p = cfg
    return f"{variant}_{mode}_K{k}_p{p}"


# (variant, mode, kernel, pools, GMM K, PCA p) -- V4 = V1 over K x p
CONFIGS = tuple(
    [("V1", m, "K1", ("p1",), 16, 128) for m in MODES]
    + [("V2", m, "K1", ("p1", "p2"), 16, 128) for m in MODES]
    + [("V3", m, "K2", ("p1",), 16, 128) for m in MODES]
    + [("V4", m, "K1", ("p1",), k, p) for m in MODES
       for k in (8, 32) for p in (64, 256)]
)
ALL_CONFIGS = {cfg_name(c): c for c in CONFIGS}


# --------------------------------------------------------------------------- #
# GPUs (x22 code, by UUID)
# --------------------------------------------------------------------------- #
def _smi():
    from src.x22_run import _smi as smi

    return smi()


def free_gpus(min_free_mib: int = MIN_FREE_MIB):
    """GPUs with at least ``min_free_mib`` free, as (index, uuid, free)."""
    out = []
    for idx, uuid in _smi():
        try:
            txt = subprocess.run(
                ["nvidia-smi", "-i", str(idx),
                 "--query-gpu=memory.used,memory.total,utilization.gpu",
                 "--format=csv,noheader,nounits"], check=True,
                capture_output=True, text=True).stdout.strip()
            used, total, _util = [
                int(v.strip()) for v in txt.splitlines()[0].split(",")]
        except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
            continue
        free = int(total) - int(used)
        if free >= int(min_free_mib):
            out.append((int(idx), uuid, free))
    return out


def run_id_for(dataset: str, cfg, order: int, seed: int) -> str:
    return (f"{dataset}_{cfg[0]}_{cfg[1]}_{cfg[2]}_"
            f"K{cfg_k(cfg)}_p{cfg_p(cfg)}_o{int(order)}_s{int(seed)}")


def _job_id(job: dict) -> str:
    if "config" in job:
        return (run_id_for(job["dataset"], job["config"], job["order"],
                           job["seed"])
                + ("_dry" if job.get("dry") else ""))
    return (f"{job['dataset']}_{job['mode']}_{job['kernel']}_"
            f"o{job['order']}_s{job['seed']}"
            + ("_dry" if job.get("dry") else ""))


def is_dry(job: dict) -> bool:
    return bool(job.get("dry") or int(job.get("n_kernels", N_KERNELS))
                != N_KERNELS)


# --------------------------------------------------------------------------- #
# leakage guard + input construction
# --------------------------------------------------------------------------- #
def _rows_task0(y_fit, tasks0):
    from src import x21_feats as f21

    rows0 = np.flatnonzero(np.isin(np.asarray(y_fit), tasks0))
    return f21.assert_task0_rows(y_fit, rows0, tasks0)


def whitened_channels(blocks, W, mu, mode: str) -> dict:
    """Channels of every split for one input mode (x21 ZCA reused)."""
    from src import x2_probe as x2
    from src import x21_feats as f21
    from src import x4_grabmyo as x4

    assert mode in MODES, mode
    out = {}
    for split in ("fit", "val", "tst"):
        X = np.asarray(blocks[f"X_{split}"], dtype=np.float32)
        Xw = f21.apply_zca(X, W, mu)
        if mode == "wall":
            A = x4.emg_channels(Xw, window=ENV_WINDOW)
        else:
            amp, env = x2.envelope_channels(X, window=ENV_WINDOW)
            A = np.concatenate([Xw, amp, env], axis=1)
            A = np.ascontiguousarray(A, dtype=np.float32)
        assert A.shape == (X.shape[0], 3 * X.shape[1], X.shape[2])
        assert np.isfinite(A).all()
        out[split] = A
    return out


def fit_whitening(X_fit, y_fit, rows0, tasks0):
    from src import x21_feats as f21

    return f21.fit_zca_task0(np.asarray(X_fit, dtype=np.float32), y_fit,
                             rows0, tasks0)


# --------------------------------------------------------------------------- #
# bias-free pooling (x22 code, only the requested poolings are kept)
# --------------------------------------------------------------------------- #
def pool_blocks(bank, X: np.ndarray, pools, batch: int):
    """Pool only ``pools`` from one KernelBank pass (no fitted state)."""
    import torch

    from src import x22_rocket as rk

    X = np.asarray(X, dtype=np.float32)
    assert X.ndim == 3 and X.shape[1] == bank.n_channels
    out: dict[str, list[np.ndarray]] = {p: [] for p in pools}
    for i0 in range(0, X.shape[0], int(batch)):
        i1 = min(i0 + int(batch), X.shape[0])
        xb = torch.from_numpy(np.ascontiguousarray(X[i0:i1])).to(bank.device)
        if bank.kernel == "K1":
            C = torch.cat(rk.k1_conv_biasfree(xb, bank.params, bank.device),
                          dim=1)
        else:
            C = rk.k2_conv_biasfree(xb, bank.params, bank.device)
        assert C.shape[1] == bank.n_features
        flat = rk.flatten_pools(rk.pool_sets(C))
        for p in pools:
            out[p].append(flat[p].to(torch.float32).cpu().numpy())
        del xb, C, flat
    res = {p: np.concatenate(out[p], axis=0) for p in pools}
    for p in pools:
        assert res[p].shape[0] == X.shape[0]
        assert np.isfinite(res[p]).all()
    return res


def stack_pools(blocks: dict, pools) -> np.ndarray:
    """Concatenate the raw pooling blocks in the requested column order."""
    mats = [np.asarray(blocks[p], dtype=np.float32) for p in pools]
    assert all(m.shape[0] == mats[0].shape[0] for m in mats)
    out = np.ascontiguousarray(np.hstack(mats), dtype=np.float32)
    assert np.isfinite(out).all()
    return out


# --------------------------------------------------------------------------- #
# frozen standardiser + PCA (task-0 rows only; x22 code)
# --------------------------------------------------------------------------- #
def fit_frozen(P0: np.ndarray, rows0: np.ndarray, p: int, device="cpu"):
    """Standardiser + PCA fitted on the task-0 fit rows only.

    Only ``P0[rows0]`` is read; the caller asserts that ``rows0`` carry task-0
    labels (``_rows_task0``).
    """
    from src import x22_features as xf

    rows0 = np.asarray(rows0, dtype=np.int64)
    assert rows0.ndim == 1 and rows0.size > int(p) > 0
    assert np.unique(rows0).size == rows0.size
    P0 = np.asarray(P0, dtype=np.float32)
    assert rows0.min() >= 0 and rows0.max() < P0.shape[0]
    mean, std = xf.fit_standardizer(P0[rows0])
    Z0 = xf.apply_standardizer(P0[rows0], mean, std)
    V = xf.fit_pca(Z0, int(p), device=device)
    return mean, std, V


def apply_frozen(P: np.ndarray, mean, std, V, device="cpu") -> np.ndarray:
    from src import x22_features as xf

    Z = xf.project(np.asarray(P, dtype=np.float32), mean, std, V,
                   device=device)
    assert Z.shape == (P.shape[0], V.shape[1])
    return Z


def project_blocks(raw: dict, rows0, p: int, device="cpu"):
    mean, std, V = fit_frozen(raw["fit"], rows0, p, device=device)
    Z = {s: apply_frozen(raw[s], mean, std, V, device=device)
         for s in ("fit", "val", "tst")}
    return Z, (mean, std, V)


# --------------------------------------------------------------------------- #
# task-0 VAL selection score and incremental GMM
# --------------------------------------------------------------------------- #
def task0_val_acc(Z: dict, y_fit, y_val, rows0, val_rows0, tasks0,
                  n_classes: int, K: int, seed: int, device="cpu") -> float:
    """GMM fitted on task-0 fit rows only; accuracy on task-0 val rows."""
    from src import x14_heads as x14

    y_fit = np.asarray(y_fit, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)
    rows0 = np.asarray(rows0, dtype=np.int64)
    val_rows0 = np.asarray(val_rows0, dtype=np.int64)
    assert np.isin(y_fit[rows0], tasks0).all()
    assert np.isin(y_val[val_rows0], tasks0).all()
    head = x14.GMMHead(int(n_classes), "full", int(K), seed=int(seed),
                       max_iter=MAX_ITER, device=device)
    for c in tasks0:
        sel = y_fit[rows0] == int(c)
        assert sel.sum() > int(K), (c, int(sel.sum()))
        head.fit_class(int(c), Z["fit"][rows0][sel])
    pred = np.asarray(head.fitted)[
        head.scores(Z["val"][val_rows0]).argmax(axis=1)]
    del head
    return float(100.0 * np.mean(pred == y_val[val_rows0]))


def run_incremental(Z: dict, y_fit, y_tst, p: int, K: int, order_idx: int,
                    seed: int, n_classes: int, device="cpu", max_iter=MAX_ITER):
    """One incremental run: per-class GMM fitted when the class arrives."""
    from src import x14_heads as x14
    from src import x17_gmm_incr as x17
    from src.tscil_data import class_order, task_classes

    order = class_order(DATASET, int(order_idx))
    tasks = task_classes(DATASET, order, "all")
    assert len(tasks) * len(tasks[0]) == int(n_classes)
    y_fit = np.asarray(y_fit, dtype=np.int64)
    y_tst = np.asarray(y_tst, dtype=np.int64)
    rows0 = np.flatnonzero(np.isin(y_fit, tasks[0]))
    assert rows0.size > int(p) > 0

    head = x14.GMMHead(int(n_classes), "full", int(K), seed=int(seed),
                       max_iter=int(max_iter), device=device)
    task_idx = [np.flatnonzero(np.isin(y_tst, tcs)) for tcs in tasks]
    T = len(tasks)
    a = np.full((T, T), np.nan, dtype=np.float64)
    pooled_steps: list[float] = []
    seen: list[int] = []
    t0 = time.perf_counter()
    for t, tcs in enumerate(tasks):
        for c in tcs:
            sel = y_fit == int(c)
            assert sel.sum() > int(K), (c, int(sel.sum()))
            head.fit_class(int(c), Z["fit"][sel])
            seen.append(int(c))
        assert head.fitted == sorted(seen)
        scores = head.scores(Z["tst"])
        pred = np.asarray(head.fitted)[scores.argmax(axis=1)]
        del scores
        for s in range(t + 1):
            idx = task_idx[s]
            a[t, s] = x14.accuracy(pred[idx], y_tst[idx])
        mask = np.isin(y_tst, seen)
        pooled_steps.append(x14.accuracy(pred[mask], y_tst[mask]))
    sec = time.perf_counter() - t0
    out = x17.summarize(a, pooled_steps)
    out.update({"n_classes": int(n_classes), "n_tasks": int(T),
                "n_fit": int(y_fit.size), "n_task0_fit": int(rows0.size),
                "class_order": [int(c) for c in order],
                "task_classes": [[int(c) for c in tcs] for tcs in tasks],
                "per_task_final": [float(v) for v in out["per_task_final"]],
                "head_sec": float(sec)})
    return out


# --------------------------------------------------------------------------- #
# one job: build features for one (order, seed, mode, kernel) and run configs
# --------------------------------------------------------------------------- #
def _subsample(blocks, seed: int):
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


def run_job(job: dict) -> dict:
    from src import featcache
    from src import x22_rocket as rk
    from src.tscil_data import class_order, task_classes

    dataset, order_idx, seed = job["dataset"], int(job["order"]), int(job["seed"])
    mode, kernel = job["mode"], job["kernel"]
    assert all(c[1] == mode and c[2] == kernel for c in job["configs"])
    dry = is_dry(job)
    n_kernels = int(job.get("n_kernels", N_KERNELS))
    device = os.environ.get("X24_DEVICE", "cpu")
    torch_threads = int(os.environ.get("X24_THREADS", "4"))
    import torch

    torch.set_num_threads(torch_threads)
    t_all = time.perf_counter()

    blocks = featcache.dev_split(dataset, seed, dry=False)
    if dry:
        blocks = _subsample(blocks, seed)
    y_fit = np.asarray(blocks["y_fit"], dtype=np.int64)
    y_val = np.asarray(blocks["y_val"], dtype=np.int64)
    n_classes = int(blocks["n_classes"])
    tasks = task_classes(dataset, class_order(dataset, order_idx), "all")
    tasks0 = tasks[0]
    rows0 = _rows_task0(y_fit, tasks0)
    val_rows0 = np.flatnonzero(np.isin(y_val, tasks0))
    assert val_rows0.size > 1
    assert rows0.size > max(int(cfg_p(c)) for c in job["configs"])

    W, mu = fit_whitening(blocks["X_fit"], y_fit, rows0, tasks0)
    chans = whitened_channels(blocks, W, mu, mode)
    del W, mu
    fit_rows = chans["fit"][rows0] if kernel == "K1" else None
    bank = rk.KernelBank(kernel, chans["fit"].shape[1],
                         chans["fit"].shape[2], n_kernels, seed, device,
                         fit_rows=fit_rows)
    del fit_rows

    pools = sorted({p for c in job["configs"] for p in c[3]})
    bs = int(job.get("batch") or (K1_BATCH if kernel == "K1" else K2_BATCH))
    raw = {}
    for split in ("fit", "val", "tst"):
        got = pool_blocks(bank, chans[split], tuple(pools), batch=bs)
        raw[split] = {p: got[p] for p in pools}
        del got
    del chans, bank
    t_feat = time.perf_counter() - t_all

    rows = []
    for cfg in job["configs"]:
        Praw = {s: stack_pools(raw[s], cfg[3]) for s in raw}
        d = int(Praw["fit"].shape[1])
        Z, (mean, std, V) = project_blocks(
            Praw, rows0, int(cfg_p(cfg)), device=device)
        del Praw
        val = task0_val_acc(Z, y_fit, y_val, rows0, val_rows0, tasks0,
                            n_classes, int(cfg_k(cfg)), seed, device=device)
        out = run_incremental(Z, y_fit, blocks["y_tst"], int(cfg_p(cfg)),
                              int(cfg_k(cfg)), order_idx, seed, n_classes,
                              device=device)
        del Z
        mem = (head_state_bytes(n_classes, int(cfg_k(cfg)), int(cfg_p(cfg)))
               + V.size * 4 + (mean.size + std.size) * 4) / 2 ** 20
        row = {
            "run_id": run_id_for(dataset, cfg, order_idx, seed)
            + ("_dry" if dry else ""),
            "config": cfg_name(cfg),
            "exp_id": EXP_ID, "dataset": dataset, "variant": cfg[0],
            "mode": cfg[1], "kernel": cfg[2], "pools": list(cfg[3]),
            "K": int(cfg_k(cfg)), "p": int(cfg_p(cfg)), "d": d,
            "order": int(order_idx), "seed": seed,
            "n_kernels": int(n_kernels),
            "task0_val_acc": float(val),
            "retained_mib": float(mem),
            "time_feat_sec": float(t_feat),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "cpu"),
            "dry": bool(dry), **out,
        }
        write_metrics(row)
        rows.append(row)
        print(f"[x24] {row['run_id']} val={val:.2f} A_T={out['final_acc']:.2f} "
              f"avg_inc={out['avg_inc_acc']:.2f} "
              f"forget={out['forgetting']:.2f} "
              f"({out['time_sec'] if 'time_sec' in out else 0:.0f}s)",
              flush=True)
    return {"rows": rows, "seconds": float(time.perf_counter() - t_all)}


def cfg_k(cfg) -> int:
    return int(cfg[4])


def cfg_p(cfg) -> int:
    return int(cfg[5])


def head_state_bytes(n_classes: int, K: int, p: int) -> int:
    """fp32 GMM state: weights + means + full-cov Cholesky per class."""
    per_class = K * (1 + p + p * p)
    return int(n_classes * per_class * 4)


def write_metrics(row: dict) -> None:
    run_dir = RESULTS_DIR / row["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(row, indent=2) + "\n")
    if row.get("dry"):
        return
    with open(JSONL, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(json.dumps({
                "run_id": row["run_id"], "exp_id": EXP_ID,
                "timestamp": row["timestamp"], "gpu": row["gpu"],
                "models": {"impl": "opencode-go/deepseek-v4.1-flash#high",
                           "review": None},
                "params": {"dataset": row["dataset"],
                           "variant": row["variant"], "mode": row["mode"],
                           "kernel": row["kernel"], "pools": row["pools"],
                           "K": row["K"], "p": row["p"],
                           "order": row["order"], "seed": row["seed"],
                           "n_kernels": row["n_kernels"]},
                "metrics": {"final_acc": row["final_acc"],
                            "pooled_acc": row["pooled_acc"],
                            "avg_inc_acc": row["avg_inc_acc"],
                            "forgetting": row["forgetting"],
                            "task0_val_acc": row["task0_val_acc"],
                            "retained_mib": row["retained_mib"]},
                "duration_sec": row["time_feat_sec"] + row["head_sec"],
                "status": "ok",
                "notes": "x21_zca_then_x22_biasfree_pooling",
            }) + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


# --------------------------------------------------------------------------- #
# job construction / scheduler
# --------------------------------------------------------------------------- #
def order_jobs(order: int, seed: int, configs, n_kernels: int,
               dry: bool, batch=None) -> list[dict]:
    """One job per (mode, kernel); all its configs share the feature build."""
    jobs = []
    for mode in MODES:
        for kernel in ("K1", "K2"):
            sel = [c for c in configs if c[1] == mode and c[2] == kernel]
            if not sel:
                continue
            jobs.append({"dataset": DATASET, "order": int(order),
                         "seed": int(seed), "mode": mode,
                         "kernel": kernel, "configs": sel,
                         "n_kernels": int(n_kernels), "dry": bool(dry),
                         "batch": batch})
    return jobs


def dispatch(jobs: list[dict], workers: int | None = None,
             verbose: bool = True, attempts: int = 3,
             retry_wait: int = 90) -> None:
    """Run jobs on free GPUs by UUID; only subprocesses started here."""
    if not jobs:
        return
    pending = list(jobs)
    failed: dict[str, int] = {}
    running: list[tuple[subprocess.Popen, str, dict]] = []
    if verbose:
        print(f"[x24] {len(jobs)} jobs queued", flush=True)
    while pending or running:
        gpus = free_gpus()
        cap = len(gpus) if not workers else min(int(workers), len(gpus))
        free = {g[1]: g[2] for g in gpus}
        load = {g[1]: 0 for g in gpus}
        for _p, u, _j in running:
            load[u] = load.get(u, 0) + 1
        while pending and len(running) < cap:
            j = pending.pop(0)
            slots = [u for u in load if load[u] == 0]
            if not slots:
                break
            gpu_uuid = max(slots, key=lambda u: free[u])
            fd, path = tempfile.mkstemp(suffix=".json")
            with os.fdopen(fd, "w") as fh:
                json.dump(j, fh)
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
            env["X24_DEVICE"] = "cuda:0"
            env["X24_THREADS"] = env.get("OMP_NUM_THREADS", "4")
            env["PYTHONPATH"] = str(REPO_ROOT)
            log = REPO_ROOT / "experiments" / "logs" / f"x24_{_job_id(j)}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            logfh = open(log, "a")
            cmd = [sys.executable, "-m", "src.x24_combo", "--job-file", path]
            proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env,
                                    stdout=logfh, stderr=subprocess.STDOUT)
            running.append((proc, gpu_uuid, j))
            load[gpu_uuid] = 1
            if verbose:
                print(f"[x24] launch {_job_id(j)} on {gpu_uuid} "
                      f"(log {log.name})", flush=True)
        if not running and not pending:
            break
        if not running:
            if verbose:
                print(f"[x24] waiting for a free GPU "
                      f"({len(pending)} jobs pending)", flush=True)
            time.sleep(60)
            continue
        time.sleep(5)
        still = []
        for proc, gpu_uuid, job in running:
            code = proc.poll()
            if code is None:
                still.append((proc, gpu_uuid, job))
                continue
            if code == 0:
                continue
            key = _job_id(job)
            failed[key] = failed.get(key, 0) + 1
            print(f"[x24] WARNING {key} exited {code} "
                  f"(attempt {failed[key]}/{attempts})", flush=True)
            if failed[key] < attempts:
                time.sleep(retry_wait)
                pending.insert(0, job)
        running = still
        try:
            render_report(verbose=False)
        except Exception as exc:  # noqa: BLE001 - never kill the scheduler
            print(f"[x24] report warning: {exc}", flush=True)


# --------------------------------------------------------------------------- #
# selection + report
# --------------------------------------------------------------------------- #
def load_rows(dry: bool = False) -> list[dict]:
    root = RESULTS_DIR
    rows = []
    if not root.is_dir():
        return rows
    for f in sorted(root.glob("*/metrics.json")):
        try:
            r = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if "final_acc" in r and bool(r.get("dry")) == bool(dry):
            rows.append(r)
    return rows


def _config_rank(name: str) -> int:
    for i, c in enumerate(CONFIGS):
        if cfg_name(c) == name:
            return i
    return 10_000


def select_config(rows: list[dict]) -> tuple[str | None, dict]:
    """Config with the best task-0 val accuracy at order 0, seed 0."""
    cand = [r for r in rows if r["order"] == 0 and r["seed"] == 0]
    if not cand:
        return None, {}
    scores = {r["config"]: r["task0_val_acc"] for r in cand}
    best = max(cand, key=lambda r: (r["task0_val_acc"],
                                    -_config_rank(r["config"])))
    return best["config"], scores


def _fmt_row(r: dict) -> str:
    pools = "+".join(r["pools"])
    return (f"| {r['variant']} | {r['mode']} | {r['kernel']} | {pools} | "
            f"{r['K']} | {r['p']} | {r['d']} | {r['task0_val_acc']:.2f} | "
            f"{r['final_acc']:.2f} | {r['avg_inc_acc']:.2f} | "
            f"{r['forgetting']:.2f} | {r['retained_mib']:.1f} |")


def _ci95(vals) -> dict:
    from scipy import stats

    v = np.asarray(vals, dtype=np.float64)
    n = int(v.size)
    assert n > 1
    mean = float(v.mean())
    sd = float(v.std(ddof=1))
    se = sd / np.sqrt(n)
    tcrit = float(stats.t.ppf(0.975, n - 1))
    tstat = (mean - TRACE) / se if se > 0 else float("inf")
    pval = float(2.0 * stats.t.sf(abs(tstat), n - 1))
    return {"n": n, "mean": mean, "sd": sd, "ci_lo": mean - tcrit * se,
            "ci_hi": mean + tcrit * se, "t": float(tstat), "p": pval}


def render_report(verbose: bool = True) -> Path:
    rows = load_rows(dry=False)
    o0 = [r for r in rows if r["order"] == 0 and r["seed"] == 0]
    o0.sort(key=lambda r: (-r["task0_val_acc"], _config_rank(r["run_id"])))
    selected, scores = select_config(rows)
    lines = [
        "# x24_combo — x21 ZCA whitening + x22 bias-free pooling + GMM "
        "(EXPLORATORY, training free, no SGD)",
        "",
        "Combines two training-free gains on GrabMyo: (a) x21 probe-A spatial "
        "ZCA whitening (channel covariance with Ledoit-Wolf shrinkage, fitted "
        "on the task-0 **fit** rows only, frozen) applied to the input before "
        "the transform, and (b) x22 bias-free pooling on MiniRocket fixed "
        "kernels (K1) or ROCKET-style random zero-sum kernels (K2), threshold "
        "0, MPV0 = mean(C*1[C>0]) (+ MAX for V2). Head: per-class "
        "full-covariance GMM (K=16, PCA-128 unless stated), fitted when the "
        "class arrives, never updated. Input "
        "`[x_w, |x_w|, env(8)]` (`wall`) or `[x_w, |x|, env(|x|)]` (`wx`, "
        "only x whitened). Standardiser and PCA are fitted on the task-0 fit "
        "rows only; nothing is fitted on val or test rows.",
        "",
        "Protocol: GrabMyo dev split (per-class 80/10/10, `default_rng(seed)`), "
        "class order `RandomState(1234+order)`, 2 classes/task, 8 tasks, seed "
        "0. A_T = mean final per-task test accuracy; avg inc = mean pooled "
        "seen-class test accuracy over steps; forgetting = mean (best "
        "post-arrival - final); MiB = fp32 retained state (GMM + PCA + "
        f"standardiser). References: x22 K1/MPV0 raw-input GMM **80.04**, x18 "
        f"leak-free MiniRocket V2 GMM 73.95, TRACE GrabMyo **{TRACE:.2f}**.",
        "",
        "## Order 0, seed 0 — every configuration (selection on task-0 VAL only)",
        "",
        "| variant | input | kernel | pooling | K | PCA | d | task-0 val | "
        "A_T | avg inc | forget | MiB |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    lines += [_fmt_row(r) for r in o0]
    if not o0:
        lines += ["| — | — | — | — | — | — | — | — | — | — | — | — |"]
    if selected is not None:
        sel = next(r for r in o0 if r["config"] == selected)
        lines += [
            "",
            f"VAL-selected configuration: **`{selected}`** "
            f"(task-0 val {sel['task0_val_acc']:.2f}).",
        ]
        best_test = max(o0, key=lambda r: r["final_acc"])
        if best_test["config"] != selected:
            lines += [
                f"Selection note (the rule is task-0 VAL only and is not "
                f"changed): the highest order-0 A_T in this table is "
                f"`{best_test['config']}` at **{best_test['final_acc']:.2f}** "
                f"(task-0 val {best_test['task0_val_acc']:.2f}); the "
                f"val-selected configuration leads it by "
                f"{sel['task0_val_acc'] - best_test['task0_val_acc']:+.2f} pt "
                f"on task-0 val.",
            ]
    else:
        lines += ["", "VAL-selected configuration: pending."]

    # gate
    lines += ["", "## Gate", "",
              f"Gate: selected order-0 A_T > {GATE_ORDERS:.0f} -> orders 0-4 "
              f"seed 0; mean A_T > {GATE_SEEDS:.0f} -> seeds 1-4 (25 runs).", ""]
    sel_rows = []
    if selected is not None:
        sel_rows = [r for r in rows if r["config"] == selected]
        sel_rows.sort(key=lambda r: (r["order"], r["seed"]))
        o0_sel = [r for r in sel_rows if r["order"] == 0 and r["seed"] == 0][0]
        lines.append(f"- Selected order-0 A_T = **{o0_sel['final_acc']:.2f}** "
                     f"-> orders 0-4: "
                     f"**{'YES' if o0_sel['final_acc'] > GATE_ORDERS else 'NO'}**")
        seed0 = [r for r in sel_rows if r["seed"] == 0]
        if len(seed0) == 5:
            st = _ci95([r["final_acc"] for r in seed0])
            lines.append(
                f"- Orders 0-4, seed 0: mean **{st['mean']:.2f}**, "
                f"SD {st['sd']:.2f}, 95% CI [{st['ci_lo']:.2f}, "
                f"{st['ci_hi']:.2f}] (t, df=4); vs TRACE {TRACE:.2f}: "
                f"t={st['t']:+.2f}, p={st['p']:.4f} -> seeds 1-4: "
                f"**{'YES' if st['mean'] > GATE_SEEDS else 'NO'}**")
        else:
            lines.append(f"- Orders 0-4 seed 0: {len(seed0)}/5 runs done.")
        seeds14 = [r for r in sel_rows if r["seed"] > 0]
        if len(seeds14) >= 2:
            st = _ci95([r["final_acc"] for r in seeds14])
            lines.append(
                f"- Seeds 1-4 (orders 0-4), {st['n']}/20 runs: mean "
                f"**{st['mean']:.2f}**, SD {st['sd']:.2f}, 95% CI "
                f"[{st['ci_lo']:.2f}, {st['ci_hi']:.2f}] (t, df={st['n'] - 1}); "
                f"vs TRACE {TRACE:.2f}: t={st['t']:+.2f}, p={st['p']:.4f}.")
        elif len(seeds14) == 1:
            lines.append("- Seeds 1-4: 1/20 runs done.")
        else:
            lines.append("- Seeds 1-4: pending.")

    # multi-order table
    if sel_rows:
        lines += ["", "## Selected configuration — per-run results", "",
                  "| order | seed | A_T | avg inc | forget | MiB | time s |",
                  "|---|---|---|---|---|---|---|"]
        for r in sel_rows:
            lines.append(
                f"| {r['order']} | {r['seed']} | {r['final_acc']:.2f} | "
                f"{r['avg_inc_acc']:.2f} | {r['forgetting']:.2f} | "
                f"{r['retained_mib']:.1f} | "
                f"{r['time_feat_sec'] + r['head_sec']:.0f} |")
        per_order = {}
        for r in sel_rows:
            per_order.setdefault(int(r["seed"]), []).append(r["final_acc"])
        if all(len(v) == 5 for v in per_order.values()):
            lines += ["", "Per-seed mean over orders 0-4:", "",
                      "| seed | mean A_T |", "|---|---|"]
            for s in sorted(per_order):
                lines.append(f"| {s} | {np.mean(per_order[s]):.2f} |")
        allv = [r["final_acc"] for r in sel_rows]
        if len(allv) > 1:
            st = _ci95(allv)
            lines += ["",
                      f"All {st['n']} runs: mean **{st['mean']:.2f}**, SD "
                      f"{st['sd']:.2f}, 95% CI [{st['ci_lo']:.2f}, "
                      f"{st['ci_hi']:.2f}] (t, df={st['n'] - 1})."]

    lines += [
        "",
        "## Deviations recorded",
        "",
        "- ZCA is refitted per class order on that order's task-0 fit rows "
        "(the first task differs across orders); the standardiser/PCA are "
        "likewise refitted per order on that order's task-0 fit rows.",
        "- V3 (K2) uses the 10k ROCKET-style random kernels of x22, which are "
        "data free; K1's MiniRocket dilations/channel combinations are the "
        "x22 K1 parameters fitted on the task-0 fit rows (biases unused).",
        "- Realised memory of the GMM state is reported as the analytic fp32 "
        "size of weights + means + full-covariance Cholesky factors.",
        "",
        f"_Report regenerated {time.strftime('%Y-%m-%dT%H:%M:%S')}._",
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
        print(f"[x24] report -> {REPORT}", flush=True)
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


def _configs_for(name: str):
    if not name:
        return None
    return [ALL_CONFIGS[n] for n in name.split(",") if n]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="x24_combo driver")
    ap.add_argument("--stage", default="report",
                    choices=["order0", "gate", "extended", "report", "all"])
    ap.add_argument("--orders", default="0")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--configs", default="")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--job-file", default="")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.job_file:
        job = json.loads(Path(args.job_file).read_text())
        out = run_job(job)
        print(f"[x24] done {_job_id(job)}: {json.dumps(out)[:300]}",
              flush=True)
        return 0

    if args.stage == "report":
        render_report()
        return 0

    dry = bool(args.dry_run)
    n_kernels = DRY_KERNELS if dry else N_KERNELS
    configs = _configs_for(args.configs)
    if dry and configs is None:
        configs = [c for c in CONFIGS
                   if c[0] in ("V1", "V2", "V3")]
    if dry:
        configs = [(c[0], c[1], c[2], c[3], min(int(c[4]), DRY_K),
                    min(int(c[5]), DRY_P)) for c in configs]

    if args.stage in ("order0", "all"):
        dispatch(order_jobs(0, 0, configs or list(CONFIGS), n_kernels, dry),
                 workers=args.workers)
        render_report()

    if args.stage in ("gate", "all"):
        rows = load_rows(dry=False)
        selected, _ = select_config(rows)
        if selected is None:
            print("[x24] gate: no order-0 runs yet", flush=True)
        else:
            sel_rows = [r for r in rows if r["config"] == selected]
            o0 = next(r for r in sel_rows
                      if r["order"] == 0 and r["seed"] == 0)
            print(f"[x24] gate: selected {selected} A_T={o0['final_acc']:.2f}",
                  flush=True)
            if o0["final_acc"] > GATE_ORDERS:
                cfg = [c for c in CONFIGS if cfg_name(c) == selected]
                assert len(cfg) == 1, selected
                cfg = cfg[0]
                jobs = []
                for o in range(5):
                    if any(r["order"] == o and r["seed"] == 0
                           for r in sel_rows):
                        continue
                    jobs += order_jobs(o, 0, [cfg], n_kernels, dry=False)
                dispatch(jobs, workers=args.workers)
                render_report()
                rows = load_rows(dry=False)
                seed0 = [r for r in rows if r["config"] == selected
                         and r["seed"] == 0]
                if len(seed0) == 5:
                    mean = float(np.mean([r["final_acc"] for r in seed0]))
                    print(f"[x24] gate: orders 0-4 seed 0 mean {mean:.2f}",
                          flush=True)
                    if mean > GATE_SEEDS:
                        done = {(r["order"], r["seed"]) for r in rows
                                if r["config"] == selected}
                        jobs = []
                        for s in range(1, 5):
                            for o in range(5):
                                if (o, s) in done:
                                    continue
                                jobs += order_jobs(o, s, [cfg], n_kernels,
                                                   dry=False)
                        dispatch(jobs, workers=args.workers)
                        render_report()

    if args.stage == "extended":
        configs = configs or []
        assert configs, "--configs required"
        jobs = []
        for s in parse_int_list(args.seeds):
            for o in parse_int_list(args.orders):
                jobs += order_jobs(o, s, configs, n_kernels, dry=dry)
        dispatch(jobs, workers=args.workers)
        render_report()
    render_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
