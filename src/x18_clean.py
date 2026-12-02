"""Spec x18_clean: leak-free task-incremental per-class GMM heads.

Goal
    Repeat the x17 incremental run (2 classes/task, class order
    ``RandomState(1234 + o)``, seed 0, per-class full-covariance GMM with
    K=16 and the x14 Ledoit-Wolf EM, PCA at p=128/256, equal class priors)
    on feature pipelines where **nothing but task-0 fit rows informs any
    fitted statistic**.

Feature variants (both on the [x, |x|, env(window 8)] channels after the
dataset input normalisation: identity for GrabMyo, TSCIL LayerNorm for WISDM,
via ``src.features.normalize_input``):

    V1  original ROCKET (aeon, ``normalise=False``, n_kernels=10000,
        random_state=0), PPV columns only (even columns, see x11).  The kernel
        parameter draw is data free; the transform is built once per dataset.
    V2  MiniRocket 10k on the same channels.  ``MiniRocket.fit`` is called
        **only on the task-0 fit rows of that class order**, so the features
        are recomputed per order (the aeon parameter draw is shape-only, but
        the protocol is honoured literally and asserted).

Both variants append the data-free per-channel EMG block
(``x4.classic_emg_features``) and the channel-covariance log-map block
(``x4.cov_tangent_features``).  Unlike ``x10_mrh.add_extras``, those blocks
are *not* standardised with all-fit statistics here: the raw blocks are
concatenated and a single standardiser + PCA is fitted on task-0 fit rows and
frozen.  There is no global (all-class) z-score.

Head
    Reused unchanged from x14/x17: one full-covariance GMM per class fitted
    when its task arrives, never updated; prediction is the argmax of the
    per-class log-likelihood over the classes seen so far (equal priors).

Metrics (per run)
    A_T      mean over tasks of that task's test accuracy at the end;
    pooled   accuracy over all test samples at the end;
    avg_inc  mean over steps of the seen-class pooled test accuracy;
    forget   mean over tasks of (best post-arrival accuracy - final);
    mem      fp32 retained state: standardiser mean/std + PCA mean/basis +
             GMM weights/means/Cholesky factors.

CLI
    uv run python -m src.x18_clean \\
        --datasets grabmyo,wisdm --variants V1,V2 --p 128,256 \\
        --orders 0,1,2,3,4 --threads 8 [--cpu] [--dry-run]
    uv run python -m src.x18_clean --report-only
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
)


def _preparse_threads(argv):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--threads", type=int, default=None)
    known, _ = p.parse_known_args(argv)
    return known.threads


_THREADS = _preparse_threads(sys.argv[1:])
if _THREADS is not None:
    for _v in THREAD_ENV_VARS:
        os.environ[_v] = str(int(_THREADS))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_ID = "x18_clean"
REPORT = REPO_ROOT / "experiments" / "reports" / "x18_report.md"
RESULTS_DIR = REPO_ROOT / "results"
DATASETS = ("grabmyo", "wisdm")
VARIANTS = ("V1", "V2")
TRACE = {"grabmyo": 82.46, "wisdm": 80.02}
# x17 per-class GMM reference on its (leaky) x4q3 cache, pca128.
X17_REF = {"grabmyo": 82.21}
SEED = 0
N_KERNELS = 10_000
ENV_WINDOW = 8
DEFAULT_K = 16
DEFAULT_MAX_ITER = 10
T975_DF4 = 2.7764451051977987          # scipy.stats.t.ppf(0.975, 4)

DRY_KERNELS = 200
DRY_FIT_ROWS = 800
DRY_P = 16


# --------------------------------------------------------------------------- #
# device: one free GPU by UUID, else CPU
# --------------------------------------------------------------------------- #
def _smi_gpus() -> list[tuple[int, str]]:
    out = subprocess.run(["nvidia-smi", "-L"], check=False,
                         capture_output=True, text=True).stdout
    gpus = []
    for line in out.splitlines():
        m = re.match(r"GPU (\d+): .*\(UUID: (GPU-[0-9a-fA-F-]+)\)", line)
        if m:
            gpus.append((int(m.group(1)), m.group(2)))
    return gpus


def pick_free_gpu(max_used_mib: int = 500) -> str | None:
    """First idle GPU (<= max_used_mib, 0% util) as a CUDA UUID string."""
    best = None
    for smi, _uuid in _smi_gpus():
        try:
            out = subprocess.run(
                ["nvidia-smi", "-i", str(int(smi)),
                 "--query-gpu=uuid,memory.used,utilization.gpu",
                 "--format=csv,noheader,nounits"],
                check=True, capture_output=True, text=True).stdout.strip()
            uuid, used, util = [v.strip() for v in out.splitlines()[0].split(",")]
            used, util = int(used), int(util)
        except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
            continue
        if used <= max_used_mib and util == 0:
            if best is None or used < best[0]:
                best = (used, uuid, smi)
    return None if best is None else best[1]


def select_device(cpu: bool, gpu_uuid: str | None, max_used_mib: int = 500):
    if cpu:
        return "cpu", {"device": "cpu"}
    try:
        uuid = gpu_uuid or pick_free_gpu(max_used_mib)
    except OSError:
        uuid = None
    if uuid is None:
        return "cpu", {"device": "cpu", "note": "no free GPU; CPU"}
    uuid = uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    try:
        import torch

        if not torch.cuda.is_available():
            return "cpu", {"device": "cpu", "note": "torch sees no CUDA; CPU"}
        got = str(torch.cuda.get_device_properties(0).uuid)
        assert got.replace("GPU-", "") == uuid.replace("GPU-", "")
    except Exception:                      # noqa: BLE001
        return "cpu", {"device": "cpu", "note": "CUDA probe failed; CPU"}
    return "cuda:0", {"device": "cuda:0", "uuid": uuid}


# --------------------------------------------------------------------------- #
# data-free feature blocks
# --------------------------------------------------------------------------- #
def normalized_channels(blocks: dict, dataset: str):
    """Dataset-normalised ``(N, C, L)`` blocks and their [x, |x|, env(8)] form."""
    from src import features
    from src import x4_grabmyo as x4

    Xn, A = [], []
    for key in ("X_fit", "X_val", "X_tst"):
        x = features.normalize_input(blocks[key], dataset)
        Xn.append(x)
        A.append(x4.emg_channels(x, window=ENV_WINDOW))
    return tuple(Xn), tuple(A)


def extras_raw(X: np.ndarray) -> np.ndarray:
    """Data-free per-sample classic EMG + covariance log-map features."""
    from threadpoolctl import threadpool_limits

    from src import x4_grabmyo as x4

    # many tiny 28x28 eigendecompositions: threaded BLAS is ~150x slower here
    with threadpool_limits(limits=1):
        classic = x4.classic_emg_features(X)
        cov = x4.cov_tangent_features(X)
    out = np.hstack([classic, cov]).astype(np.float32)
    assert out.shape[0] == X.shape[0] and np.isfinite(out).all()
    return out


def _concat(kern: np.ndarray, extra: np.ndarray) -> np.ndarray:
    """Concatenate raw kernel features and raw extras into one float32 block."""
    assert kern.shape[0] == extra.shape[0]
    n, dk = kern.shape
    de = extra.shape[1]
    out = np.empty((n, dk + de), dtype=np.float32)
    out[:, :dk] = kern
    out[:, dk:] = extra
    assert np.isfinite(out).all()
    return out


def rocket_ppv(A: tuple, n_kernels: int, seed: int, threads: int):
    """ROCKET (normalise=False) PPV columns; parameters are data free.

    aeon's ``Rocket.fit`` only reads ``X.shape``; it is fitted on two rows so
    that no data value can influence the kernel draw.  The transform is built
    once per dataset and reused for every order.
    """
    from aeon.transformations.collection.convolution_based import Rocket
    from src import features

    tr = Rocket(n_kernels=int(n_kernels), normalise=False, n_jobs=int(threads),
                random_state=int(seed))
    fit_rows = np.ascontiguousarray(np.asarray(A[0][:2], dtype=np.float32))
    features.fit_transform(tr, fit_rows)
    raw = [features.transform(tr, X) for X in A]
    d_full = 2 * int(n_kernels)
    assert raw[0].shape[1] == d_full, (raw[0].shape, n_kernels)
    ppv = [np.asarray(z[:, 0::2], dtype=np.float32).copy() for z in raw]
    assert ppv[0].shape[1] == int(n_kernels)
    assert all(float(z.min()) >= 0.0 and float(z.max()) <= 1.0 for z in ppv)
    del raw
    return tuple(ppv)


def build_minirocket_v2(X_fit: np.ndarray, y_fit: np.ndarray, splits: tuple,
                        task0_rows, task0_classes, n_kernels: int,
                        seed: int, threads: int = 1) -> tuple:
    """MiniRocket fitted ONLY on the task-0 fit rows, then applied to every split.

    Guards the leak-free contract with assertions on the rows handed to
    ``fit``: they must be exactly the task-0 row indices and every label among
    them must belong to the task-0 classes.
    """
    from aeon.transformations.collection.convolution_based import MiniRocket
    from src import features

    rows = np.asarray(task0_rows, dtype=np.int64)
    assert rows.ndim == 1 and rows.size > 1
    assert rows.min() >= 0 and rows.max() < X_fit.shape[0]
    t0 = np.sort(np.unique(np.asarray(task0_classes, dtype=np.int64)))
    seen = np.unique(np.asarray(y_fit, dtype=np.int64)[rows])
    assert np.isin(seen, t0).all(), (seen, t0)
    assert seen.size == t0.size, (seen, t0)

    tr = MiniRocket(n_kernels=int(n_kernels), n_jobs=int(threads),
                    random_state=int(seed))
    tr.fit(np.ascontiguousarray(np.asarray(X_fit[rows], dtype=np.float32)))
    assert tr.n_kernels == int(n_kernels)
    Z = [features.transform(tr, X) for X in splits]
    assert Z[0].shape[0] == X_fit.shape[0] and Z[0].shape[1] > 0
    d = int(Z[0].shape[1])
    assert all(z.shape[1] == d for z in Z)
    return tuple(np.asarray(z, dtype=np.float32) for z in Z)


# --------------------------------------------------------------------------- #
# frozen standardiser + PCA (task-0 rows only)
# --------------------------------------------------------------------------- #
def fit_frozen_task0(Pf: np.ndarray, task0_rows, p: int, seed: int, device="cpu"):
    """Standardiser and PCA fitted on ``Pf[task0_rows]`` only; frozen.

    Returns ``(mean, std, projector)``.  Nothing else is read.
    """
    from src import x14_heads as x14

    rows = np.asarray(task0_rows, dtype=np.int64)
    assert rows.ndim == 1 and rows.size > 2
    assert rows.min() >= 0 and rows.max() < Pf.shape[0]
    mean, std = x14.fit_standardizer(Pf[rows])
    Z0 = x14.apply_standardizer(Pf[rows], mean, std)
    proj = x14.Projector("pca", int(p), seed=int(seed), device=device).fit(Z0)
    return mean, std, proj


# --------------------------------------------------------------------------- #
# one incremental run (variant, order, projection width)
# --------------------------------------------------------------------------- #
def make_head(n_classes: int, K: int, seed: int, max_iter: int, device="cpu"):
    """Full-covariance per-class GMM (x14 H3-full), unchanged from x17."""
    from src import x14_heads as x14

    return x14.GMMHead(n_classes, "full", int(K), seed=int(seed),
                       max_iter=int(max_iter), device=device)


def run_one(dataset: str, variant: str, P: dict, y_fit, y_tst, p: int,
            order_idx: int, seed: int, device, K: int, max_iter: int,
            n_classes: int) -> dict:
    from src import x14_heads as x14
    from src.tscil_data import class_order, task_classes

    order = class_order(dataset, order_idx)
    assert order == list(np.random.RandomState(1234 + order_idx)
                         .permutation(int(n_classes)))
    tasks = task_classes(dataset, order, "all")
    assert len(tasks) * len(tasks[0]) == n_classes

    rows0 = np.flatnonzero(np.isin(y_fit, tasks[0]))
    assert rows0.size > p > 0
    mean, std, proj = fit_frozen_task0(P["fit"], rows0, p, seed, device=device)
    Zf = x14.apply_standardizer(P["fit"], mean, std)
    Zv = x14.apply_standardizer(P["val"], mean, std)
    Zt = x14.apply_standardizer(P["test"], mean, std)
    Zpf, Zpv, Zpt = (proj.transform(Z) for Z in (Zf, Zv, Zt))
    del Zf, Zv, Zt

    t0 = time.perf_counter()
    head = make_head(n_classes, K, seed, max_iter, device)
    task_idx = [np.flatnonzero(np.isin(y_tst, tcs)) for tcs in tasks]
    T = len(tasks)
    a = np.full((T, T), np.nan, dtype=np.float64)
    pooled_steps: list[float] = []
    seen: list[int] = []
    for t, tcs in enumerate(tasks):
        for c in tcs:
            sel = y_fit == int(c)
            assert sel.sum() > K, (c, int(sel.sum()))
            head.fit_class(int(c), Zpf[sel])
            seen.append(int(c))
        assert head.fitted == sorted(seen)
        scores = head.scores(Zpt)
        pred = np.asarray(head.fitted)[scores.argmax(axis=1)]
        for s in range(t + 1):
            idx = task_idx[s]
            a[t, s] = x14.accuracy(pred[idx], y_tst[idx])
        mask = np.isin(y_tst, seen)
        pooled_steps.append(x14.accuracy(pred[mask], y_tst[mask]))
    sec = time.perf_counter() - t0

    from src import x17_gmm_incr as x17

    out = x17.summarize(a, pooled_steps)
    d = int(P["fit"].shape[1])
    mem = (head.state_bytes() + proj.state_bytes() + 2 * d * 4) / 2 ** 20
    out.update({
        "run_id": (f"{dataset}_{variant}_pca{p}_h3full_K{K}_"
                   f"inc_o{order_idx}_s{seed}"),
        "exp_id": EXP_ID, "mode": "incremental", "dataset": dataset,
        "variant": variant, "features": variant, "proj": "pca", "p": int(p),
        "family": "inc", "head_tag": f"H3-full-K{K}",
        "spec": {"kind": "h3", "cov": "full", "K": int(K),
                 "seed": int(seed), "max_iter": int(max_iter)},
        "order": int(order_idx), "seed": int(seed),
        "class_order": [int(c) for c in order],
        "task_classes": [[int(c) for c in tcs] for tcs in tasks],
        "n_classes": int(n_classes), "n_tasks": T, "d": d,
        "n_fit": int(y_fit.size), "n_task0_fit": int(rows0.size),
        "retained_mib": float(mem),
        "time_sec": float(sec),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    return out


# --------------------------------------------------------------------------- #
# bookkeeping
# --------------------------------------------------------------------------- #
def write_metrics(row: dict, dry: bool = False) -> Path:
    run_dir = RESULTS_DIR / ("raw_x18_dry" if dry else "raw_x18") / row["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(row, indent=2) + "\n")
    if dry:
        return run_dir
    path = REPO_ROOT / "experiments" / "results.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(json.dumps({
                "run_id": row["run_id"], "exp_id": EXP_ID,
                "timestamp": row["timestamp"],
                "gpu": row.get("gpu", {}) or -1,
                "models": {"impl": "opencode-go/deepseek-v4.1-flash#high",
                           "review": None},
                "params": {"dataset": row["dataset"],
                           "variant": row["variant"],
                           "proj": row["proj"], "p": row["p"],
                           "head": row["head_tag"], "order": row["order"],
                           "spec": row["spec"], "seed": row["seed"],
                           "n_kernels": row.get("n_kernels")},
                "metrics": {"final_acc": row["final_acc"],
                            "pooled_acc": row["pooled_acc"],
                            "avg_inc_acc": row["avg_inc_acc"],
                            "forgetting": row["forgetting"],
                            "retained_mib": row["retained_mib"]},
                "duration_sec": row["time_sec"], "status": "ok",
                "notes": "leak_free_incremental",
            }) + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    return run_dir


def load_rows() -> list[dict]:
    root = RESULTS_DIR / "raw_x18"
    rows = []
    if not root.is_dir():
        return rows
    for f in sorted(root.glob("*/metrics.json")):
        try:
            rows.append(json.loads(f.read_text()))
        except (OSError, ValueError):
            continue
    return rows


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def _agg(vals):
    v = np.asarray(vals, dtype=np.float64)
    sd = float(v.std(ddof=1)) if v.size > 1 else 0.0
    return float(v.mean()), sd


def _ci95(vals):
    """Mean, SD, and half-width of the 95% t CI (df = n - 1)."""
    v = np.asarray(vals, dtype=np.float64)
    m, sd = _agg(v)
    n = v.size
    if n < 2:
        return m, sd, 0.0
    from scipy.stats import t

    half = float(t.ppf(0.975, n - 1)) * sd / np.sqrt(n)
    return m, sd, half


def _sig(delta: float, half: float) -> str:
    if half <= 0.0:
        return "n/a"
    return "yes" if abs(delta) > half else "no"


def render_report(rows: list[dict]) -> str:
    rows = sorted(rows, key=lambda r: (r["dataset"], r["variant"], r["p"],
                                       r["order"]))
    lines = [
        "# x18_clean — leak-free task-incremental per-class GMM",
        "",
        "Protocol: GrabMyo (16 classes, 8 tasks) and WISDM (18 classes, 9 "
        "tasks); 2 classes/task, class order `RandomState(1234+o)`, o=0..4; "
        "seed 0; per-class full-covariance GMM (K=16, max_iter=10, x14 "
        "Ledoit-Wolf EM) fitted when the class arrives and never updated; "
        "argmax class log-likelihood over seen classes with equal priors; "
        "PCA p=128/256 with p=256 dropped when it exceeds the task-0 row "
        "count.",
        "",
        "Leak-free contract: the standardiser (mean/std per feature) and PCA "
        "are fitted on task-0 fit rows only and frozen; there is no all-class "
        "z-score. V1 ROCKET (n_kernels=10000, normalise=False, "
        "random_state=0, PPV columns) is data free and built once per "
        "dataset. V2 MiniRocket (10k) is fitted only on task-0 fit rows of "
        "each order and recomputed per order. Both share the data-free "
        "[x, |x|, env(8)] channels (identity norm for GrabMyo, TSCIL "
        "LayerNorm for WISDM) plus raw per-channel EMG and channel-covariance "
        "log-map features.",
        "",
        "| dataset | variant | p | order | A_T | pooled | avg inc | "
        "forgetting | d | mem MiB |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['dataset']} | {r['variant']} | {r['p']} | {r['order']} | "
            f"{r['final_acc']:.2f} | {r['pooled_acc']:.2f} | "
            f"{r['avg_inc_acc']:.2f} | {r['forgetting']:.2f} | "
            f"{r['d']} | {r['retained_mib']:.1f} |")

    lines += [
        "",
        "## Per (dataset, variant, p) summary over the 5 orders",
        "",
        "Mean ± SD over orders; 95% CI = t(0.975, 4) · SD / √5 on the mean. "
        "Δ columns are A_T − reference with the 95% CI half-width; "
        "`sig` = the CI excludes 0. TRACE: GrabMyo 82.46, WISDM 80.02. "
        "x17 reference is GrabMyo p=128 = 82.21 (x17 has no WISDM target in "
        "the task statement).",
        "",
        "| dataset | variant | p | A_T (mean ± SD) | 95% CI | "
        "Δ TRACE | Δ CI | sig | Δ x17 | Δ CI | sig | pooled | avg inc | "
        "forget | mem MiB |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for dataset in DATASETS:
        for variant in VARIANTS:
            ps = sorted({r["p"] for r in rows
                         if r["dataset"] == dataset and r["variant"] == variant})
            for p in ps:
                sub = [r for r in rows if r["dataset"] == dataset
                       and r["variant"] == variant and r["p"] == p]
                if not sub:
                    continue
                m, sd, half = _ci95([r["final_acc"] for r in sub])
                d_tr = m - TRACE[dataset]
                cells = [
                    f"{m:.2f} ± {sd:.2f}",
                    f"[{m - half:.2f}, {m + half:.2f}]",
                    f"{d_tr:+.2f}", f"±{half:.2f}", _sig(d_tr, half),
                ]
                if dataset in X17_REF:
                    d17 = m - X17_REF[dataset]
                    cells += [f"{d17:+.2f}", f"±{half:.2f}", _sig(d17, half)]
                else:
                    cells += ["n/a", "n/a", "n/a"]
                for key in ("pooled_acc", "avg_inc_acc", "forgetting",
                            "retained_mib"):
                    mm, ss = _agg([r[key] for r in sub])
                    fmt = "{:.1f} ± {:.1f}" if key == "retained_mib" \
                        else "{:.2f} ± {:.2f}"
                    cells.append(fmt.format(mm, ss))
                lines.append(f"| {dataset} | {variant} | {p} | "
                             + " | ".join(cells) + " |")

    lines += [
        "",
        "A_T = mean over tasks of task-test accuracy after the final task; "
        "pooled = accuracy over all test samples at the end; avg inc = mean "
        "over steps of seen-class pooled accuracy; forgetting = mean over "
        "tasks of (best post-arrival accuracy − final accuracy); mem = fp32 "
        "standardiser mean/std + PCA mean/basis + GMM "
        "weights/means/Cholesky factors.",
        "Every fitted statistic (standardiser, PCA, GMM components) reads only "
        "task-0 fit rows or the arriving class's own fit rows; test data is "
        "used for reporting only.",
    ]
    return "\n".join(lines) + "\n"


def write_report() -> Path:
    rows = load_rows()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    text = render_report(rows)
    tmp = REPORT.with_suffix(".md.tmp")
    tmp.write_text(text)
    tmp.replace(REPORT)
    print(f"[x18] report {REPORT} ({len(rows)} runs)", flush=True)
    return REPORT


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--datasets", default="grabmyo,wisdm")
    p.add_argument("--variants", default="V1,V2")
    p.add_argument("--p", default="128,256")
    p.add_argument("--orders", default="0,1,2,3,4")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--K", type=int, default=DEFAULT_K)
    p.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--gpu-uuid", default=None,
                   help="CUDA UUID of the GPU to use (default: first idle)")
    p.add_argument("--max-gpu-used-mib", type=int, default=500)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--no-report", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.report_only:
        write_report()
        return 0
    for var in THREAD_ENV_VARS:
        os.environ[var] = str(int(args.threads))

    from src import featcache

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    variants = [v.strip().upper() for v in args.variants.split(",") if v.strip()]
    ps = [int(v) for v in str(args.p).split(",")]
    orders = [int(v) for v in str(args.orders).split(",")]
    for d in datasets:
        assert d in DATASETS, d
    for v in variants:
        assert v in VARIANTS, v

    dry = bool(args.dry_run)
    n_kernels = DRY_KERNELS if dry else N_KERNELS
    K = 4 if dry else int(args.K)
    max_iter = 5 if dry else int(args.max_iter)
    if dry:
        ps = sorted({min(p, DRY_P) for p in ps})
        orders = orders[:1]
    device, ginfo = select_device(bool(args.cpu) or dry, args.gpu_uuid,
                                  int(args.max_gpu_used_mib))
    print(f"[x18] device={device} {ginfo} threads={args.threads} "
          f"variants={variants} p={ps} orders={orders} kernels={n_kernels}",
          flush=True)
    if device == "cpu":
        import torch

        torch.set_num_threads(int(args.threads))

    for dataset in datasets:
        blocks = featcache.dev_split(dataset, int(args.seed), dry)
        if dry:
            rng = np.random.default_rng(args.seed)

            def _sub(idx, n, rng=rng):
                return np.sort(rng.choice(idx, size=min(n, idx.size),
                                          replace=False))

            n = blocks["X_fit"].shape[0]
            keep = _sub(np.arange(n), DRY_FIT_ROWS)
            blocks["X_fit"] = blocks["X_fit"][keep]
            blocks["y_fit"] = blocks["y_fit"][keep]
            for k in ("val", "tst"):
                idx = _sub(np.arange(blocks[f"X_{k}"].shape[0]),
                           DRY_FIT_ROWS // 2)
                blocks[f"X_{k}"] = blocks[f"X_{k}"][idx]
                blocks[f"y_{k}"] = blocks[f"y_{k}"][idx]
            assert blocks["X_fit"].shape[0] == keep.size
        y_fit, y_tst = blocks["y_fit"], blocks["y_tst"]
        n_classes = int(blocks["n_classes"])

        A = normalized_channels(blocks, dataset)
        Xn, A = A[0], A[1]
        E = tuple(extras_raw(X) for X in Xn)
        Pv1 = None
        if "V1" in variants:
            k1 = rocket_ppv(A, n_kernels, int(args.seed), int(args.threads))
            Pv1 = {"fit": _concat(k1[0], E[0]),
                   "val": _concat(k1[1], E[1]),
                   "test": _concat(k1[2], E[2])}
            del k1
        print(f"[x18] {dataset}: d_v1="
              f"{(1 if Pv1 is None else Pv1['fit'].shape[1])} "
              f"extras={E[0].shape[1]} n={y_fit.size}/"
              f"{A[1].shape[0]}/{A[2].shape[0]}", flush=True)
        del A, Xn

        for order_idx in orders:
            from src.tscil_data import class_order, task_classes

            order = class_order(dataset, order_idx)
            tasks = task_classes(dataset, order, "all")
            rows0 = np.flatnonzero(np.isin(y_fit, tasks[0]))
            Pv2 = None
            if "V2" in variants:
                blocks_n = normalized_channels(blocks, dataset)[1]
                k2 = build_minirocket_v2(
                    blocks_n[0], y_fit, blocks_n, rows0, tasks[0],
                    n_kernels, int(args.seed), int(args.threads))
                Pv2 = {"fit": _concat(k2[0], E[0]),
                       "val": _concat(k2[1], E[1]),
                       "test": _concat(k2[2], E[2])}
                del blocks_n, k2
                print(f"[x18] {dataset} V2 o{order_idx}: task0 rows="
                      f"{rows0.size} d={Pv2['fit'].shape[1]}", flush=True)
            for variant in variants:
                P = Pv1 if variant == "V1" else Pv2
                assert P is not None
                for p in ps:
                    if p >= rows0.size:
                        print(f"[x18] skip {dataset}/{variant}/o{order_idx} "
                              f"p={p}: only {rows0.size} task-0 rows",
                              flush=True)
                        continue
                    row = run_one(dataset, variant, P, y_fit, y_tst, p,
                                  order_idx, int(args.seed), device,
                                  K, max_iter, n_classes)
                    row["gpu"] = ginfo
                    row["n_kernels"] = int(n_kernels)
                    write_metrics(row, dry=dry)
                    print(f"[x18] {row['run_id']} A_T={row['final_acc']:.2f} "
                          f"pooled={row['pooled_acc']:.2f} "
                          f"avg_inc={row['avg_inc_acc']:.2f} "
                          f"forget={row['forgetting']:.2f} "
                          f"mem={row['retained_mib']:.1f}MiB "
                          f"({row['time_sec']:.0f}s)", flush=True)
            del Pv2
        del Pv1, E
    if not dry and not args.no_report:
        write_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
