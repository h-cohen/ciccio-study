"""Spec x7_kernel_ceiling: exact kernel ridge ceilings (EXPLORATORY, offline).

Evidence: the GrabMyo ReLU-lift width scaling (x3: 20k -> 69.18, 40k -> 71.31;
x4 Q3 lift 20k -> 73.11) is a random-feature approximation of the arc-cosine
(order 1) kernel.  Its M -> infinity limit is exact kernel ridge with that
kernel; this module measures that ceiling plus an RBF ridge ceiling.

Protocol (spec x7_kernel_ceiling):
    * offline joint fit, seed 0, per-class 80/10/10 split as in x1/x2/x3/x4,
      held-out test used for reporting only;
    * feature inputs standardized with fit statistics: GrabMyo = x4 Q3
      (MiniRocket 10k on [x, |x|, env] + per-channel EMG + covariance tangent),
      WISDM = x2 P4 (MiniRocket 10k on [x, |x|, env]);
    * dual kernel ridge ``alpha = (K + lambda I)^-1 Y`` on one-hot targets,
      one eigendecomposition of K on the fit data, all 21 lambdas of
      ``logspace(-3, 7, 21)`` from that decomposition, lambda chosen on val;
    * kernels
        K1 arc-cosine order 1:
           k(a, b) = (|a| |b| / (2 pi d)) (sin t + (pi - t) cos t),
           t = angle(a, b) = arccos(a.b / (|a| |b|));
        K2 RBF: k = exp(-gamma |a - b|^2), gamma = g / median(|a - b|^2) on a
           2,000-sample subset of the fit data, g in {0.25, 0.5, 1, 2, 4};
           g and lambda chosen jointly on val;
    * float64 throughout, max 16 threads.

The arc-cosine kernel is the exact infinite-width limit of the ReLU lift
``relu(Z R)`` with R ~ N(0, 1/d) used by x2 P1 / x3 / x4 Q4.  The kernel scale
is absorbed by lambda (the closed form above keeps the spec's 1/(2 pi d)
factor; multiplying the kernel by a constant only rescales lambda).

Every kernel is a function of the feature inner products ``Z_a Z_b^T``, so the
three inner-product matrices (fit-fit, val-fit, test-fit) are computed once per
dataset and transformed per kernel; that is the only sharing between kernels.

Outputs
    results/raw_x7/<run_id>/metrics.json + config.json
    experiments/reports/x7_report.md  (rewritten after every kernel)
    one line per run in experiments/results.jsonl (flock-protected)

CLI
    uv run python -m src.x7_kernel_ceiling --datasets grabmyo,wisdm \\
        --threads 16 [--dry-run]

Thread caps must be set before numpy/LAPACK/numba are imported, so only stdlib
is imported at module level and ``--threads`` is pre-parsed from sys.argv.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def _preparse_threads(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--threads", type=int, default=None)
    known, _ = parser.parse_known_args(argv)
    return known.threads


_THREADS_ARG = _preparse_threads(sys.argv[1:])
if _THREADS_ARG is not None:
    for _var in THREAD_ENV_VARS:
        os.environ[_var] = str(_THREADS_ARG)

import numpy as np  # noqa: E402
import scipy.linalg as sla  # noqa: E402

from src import x1_offline as x1  # noqa: E402
from src import x2_probe as x2  # noqa: E402
from src import x4_grabmyo as x4  # noqa: E402
from src.head import standardize_apply  # noqa: E402
from src.run_n1 import split_indices  # noqa: E402
from src.tscil_data import DATASETS, load_dataset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

EXP_ID = "x7_kernel_ceiling"
SEED = 0
LAMBDA_GRID = np.asarray(x1.GRID_EXT, dtype=np.float64)   # logspace(-3, 7, 21)
GAMMA_G = (0.25, 0.5, 1.0, 2.0, 4.0)
MEDIAN_SUBSET = 2_000
KERNELS = ("k1", "k2")
KERNEL_LABEL = {"k1": "K1 arc-cosine", "k2": "K2 RBF"}
FEATURE_SOURCE = {"grabmyo": "x4 Q3", "wisdm": "x2 P4"}
MINI_KERNELS = 10_000
MC_M = 200_000

SCALE_DRY = {"mini": 600, "lift_m": 800}
SCALE_FULL = {"mini": MINI_KERNELS, "lift_m": x4.LIFT_M}

# Approximate ReLU-lift references on the same dataset (x3, seed 0, 40k width).
# Sanity (spec): K1 test accuracy must be >= the 40k lift result.
LIFT_40K_REF = {"grabmyo": 71.31, "wisdm": 80.04}

FEATURE_CACHE_VERSION = 1


# --------------------------------------------------------------------------- #
# kernels
# --------------------------------------------------------------------------- #
def sq_norms(A: np.ndarray) -> np.ndarray:
    """Squared row norms of A (float64)."""
    A = np.asarray(A, dtype=np.float64)
    assert A.ndim == 2
    out = np.einsum("ij,ij->i", A, A)
    assert out.shape == (A.shape[0],) and np.isfinite(out).all()
    return out


def arc_cosine_from_inner(S: np.ndarray, n2_a: np.ndarray, n2_b: np.ndarray,
                          d: int) -> np.ndarray:
    """K1 applied to an inner-product matrix S = A B^T.

    k(a, b) = (|a| |b| / (2 pi d)) (sin t + (pi - t) cos t), t = angle(a, b).
    ``d`` is the feature dimension of the closed form.
    """
    S = np.asarray(S, dtype=np.float64)
    n2_a = np.asarray(n2_a, dtype=np.float64).reshape(-1)
    n2_b = np.asarray(n2_b, dtype=np.float64).reshape(-1)
    assert S.ndim == 2 and S.shape == (n2_a.size, n2_b.size)
    assert int(d) > 0 and (n2_a > 0).all() and (n2_b > 0).all()

    na = np.sqrt(n2_a)
    nb = np.sqrt(n2_b)
    C = np.array(S, dtype=np.float64, copy=True)
    C *= (1.0 / na)[:, None]
    C *= (1.0 / nb)[None, :]
    np.clip(C, -1.0, 1.0, out=C)

    T = np.arccos(C)                                   # t
    sin_t = np.sqrt(np.maximum(1.0 - C * C, 0.0))      # t in [0, pi] -> sin >= 0
    T -= np.pi                                         # t - pi
    T *= -C                                            # (pi - t) cos t
    T += sin_t
    del sin_t
    T *= (na / (2.0 * np.pi * float(d)))[:, None]
    T *= nb[None, :]
    assert np.isfinite(T).all()
    return T


def rbf_from_inner(S: np.ndarray, n2_a: np.ndarray, n2_b: np.ndarray,
                   gamma: float) -> np.ndarray:
    """K2 applied to an inner-product matrix S = A B^T (float64, in place-ish)."""
    S = np.asarray(S, dtype=np.float64)
    n2_a = np.asarray(n2_a, dtype=np.float64).reshape(-1)
    n2_b = np.asarray(n2_b, dtype=np.float64).reshape(-1)
    assert S.ndim == 2 and S.shape == (n2_a.size, n2_b.size)
    assert float(gamma) > 0.0
    D = np.array(S, dtype=np.float64, copy=True)
    D *= -2.0
    D += n2_a[:, None]
    D += n2_b[None, :]
    np.maximum(D, 0.0, out=D)                          # round-off guard
    D *= -float(gamma)
    np.exp(D, out=D)
    assert np.isfinite(D).all()
    return D


def arc_cosine_kernel(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """K1 between rows of A and rows of B (test / small-data entry point)."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    assert A.ndim == 2 and B.ndim == 2 and A.shape[1] == B.shape[1]
    return arc_cosine_from_inner(A @ B.T, sq_norms(A), sq_norms(B), A.shape[1])


def rbf_kernel(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    """K2 between rows of A and rows of B (test / small-data entry point)."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    assert A.ndim == 2 and B.ndim == 2 and A.shape[1] == B.shape[1]
    return rbf_from_inner(A @ B.T, sq_norms(A), sq_norms(B), gamma)


def relu_kernel_mc(A: np.ndarray, B: np.ndarray, m: int = MC_M,
                   seed: int = SEED) -> np.ndarray:
    """Monte-Carlo ReLU random-feature kernel: (relu(A W)^T relu(B W)) / m.

    W ~ N(0, 1/d) exactly as x2.random_projection; its M -> infinity mean is K1.
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    assert A.ndim == 2 and B.ndim == 2 and A.shape[1] == B.shape[1]
    assert int(m) > 0
    W = x2.random_projection(A.shape[1], int(m), seed)
    FA = np.maximum(A @ W, 0.0)
    FB = np.maximum(B @ W, 0.0)
    K = (FA @ FB.T) / float(m)
    assert K.shape == (A.shape[0], B.shape[0]) and np.isfinite(K).all()
    return K


def median_sqdist(A: np.ndarray, n_sub: int = MEDIAN_SUBSET,
                  seed: int = SEED) -> float:
    """Median pairwise squared distance on an ``n_sub``-sample subset of A."""
    A = np.asarray(A, dtype=np.float64)
    assert A.ndim == 2 and A.shape[0] > 1
    n = A.shape[0]
    rng = np.random.default_rng(int(seed))
    if n > int(n_sub):
        idx = np.sort(rng.choice(n, size=int(n_sub), replace=False))
    else:
        idx = np.arange(n)
    B = A[idx]
    n2 = sq_norms(B)
    D = B @ B.T
    D *= -2.0
    D += n2[:, None]
    D += n2[None, :]
    np.maximum(D, 0.0, out=D)
    iu = np.triu_indices(B.shape[0], k=1)
    med = float(np.median(D[iu]))
    assert np.isfinite(med) and med > 0.0
    return med


# --------------------------------------------------------------------------- #
# dual kernel ridge
# --------------------------------------------------------------------------- #
def _eigh(K: np.ndarray):
    """One symmetric eigendecomposition (float64, LAPACK divide-and-conquer).

    ``K`` is consumed (overwrite_a).  All lambdas of the grid are solved from
    this single decomposition, as the spec requires.
    """
    K = np.asarray(K, dtype=np.float64)
    assert K.ndim == 2 and K.shape[0] == K.shape[1]
    w, U = sla.eigh(K, driver="evd", overwrite_a=True, check_finite=False)
    scale = max(1.0, float(np.abs(w).max()))
    assert w.min() >= -1e-8 * scale, f"kernel not PSD: min eig {w.min():.3e}"
    assert U.shape == K.shape and np.isfinite(U).all()
    return w, U


def dual_ridge_scores(K_fit: np.ndarray, Y: np.ndarray, K_test: np.ndarray,
                      lam: float) -> np.ndarray:
    """Scores K_test (K_fit + lambda I)^-1 Y via one eigendecomposition."""
    K_fit = np.asarray(K_fit, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    K_test = np.asarray(K_test, dtype=np.float64)
    assert K_fit.shape[0] == K_fit.shape[1] == Y.shape[0]
    assert K_test.shape[1] == K_fit.shape[0]
    assert float(lam) > 0.0
    w, U = np.linalg.eigh(K_fit)
    alpha = U @ ((U.T @ Y) / (w + float(lam))[:, None])
    assert alpha.shape == Y.shape
    return K_test @ alpha


def primal_ridge_scores(X_fit: np.ndarray, Y: np.ndarray, X_test: np.ndarray,
                        lam: float) -> np.ndarray:
    """Primal ridge scores X_test (X_fit^T X_fit + lambda I)^-1 X_fit^T Y."""
    X_fit = np.asarray(X_fit, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    X_test = np.asarray(X_test, dtype=np.float64)
    assert X_fit.ndim == Y.ndim == X_test.ndim == 2
    assert X_fit.shape[0] == Y.shape[0] and X_fit.shape[1] == X_test.shape[1]
    d = X_fit.shape[1]
    W = np.linalg.solve(X_fit.T @ X_fit + float(lam) * np.eye(d), X_fit.T @ Y)
    return X_test @ W


def fit_kernel_grid(K_fit: np.ndarray, Y: np.ndarray, K_val: np.ndarray,
                    y_val: np.ndarray, K_tst: np.ndarray, y_tst: np.ndarray,
                    lambdas=LAMBDA_GRID):
    """One eigendecomposition of K_fit; val acc for every lambda; test for best.

    Ties in val accuracy go to the larger lambda (x1.select_lambda convention).
    """
    K_fit = np.asarray(K_fit, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    lambdas = np.asarray(lambdas, dtype=np.float64)
    assert K_fit.shape == (Y.shape[0], Y.shape[0])
    assert K_val.shape == (len(y_val), Y.shape[0])
    assert K_tst.shape == (len(y_tst), Y.shape[0])
    assert lambdas.ndim == 1 and (lambdas > 0).all()

    t0 = time.perf_counter()
    w, U = _eigh(K_fit)
    t_eigh = time.perf_counter() - t0
    del K_fit

    t0 = time.perf_counter()
    P = U.T @ Y
    val_accs, alphas = [], {}
    for lam in lambdas:
        alpha = U @ (P / (w + lam)[:, None])
        val_accs.append(x1.accuracy(np.argmax(K_val @ alpha, axis=1), y_val))
        alphas[float(lam)] = alpha
    t_grid = time.perf_counter() - t0

    idx = x1.select_lambda(val_accs, lambdas)
    lam = float(lambdas[idx])
    t0 = time.perf_counter()
    alpha = alphas[lam]
    pred = np.argmax(K_tst @ alpha, axis=1)
    out = {
        "lambda": lam,
        "lambda_idx": int(idx),
        "edge": bool(x1.on_grid_edge(idx, lambdas)),
        "val_acc": float(val_accs[idx]),
        "test_acc": x1.accuracy_pooled(pred, y_tst),
        "macro_test": x1.accuracy_macro(pred, y_tst),
        "val_accs": [float(a) for a in val_accs],
        "time_sec": {"eigh": float(t_eigh), "grid": float(t_grid),
                     "test": float(time.perf_counter() - t0)},
        "min_eig": float(w.min()),
        "max_eig": float(w.max()),
    }
    return out


# --------------------------------------------------------------------------- #
# feature inputs
# --------------------------------------------------------------------------- #
def build_features(dataset: str, X_fit, X_val, X_tst, seed: int, cfg: dict):
    """Standardized feature blocks (fit, val, test) for one dataset (spec)."""
    assert dataset in ("grabmyo", "wisdm"), dataset
    if dataset == "grabmyo":
        Pf, Pv, Pt, meta = x4.probe_features("Q3", dataset, X_fit, X_val, X_tst,
                                             seed, cfg)
    else:
        Pf, Pv, Pt, meta = x2.probe_features("P4", dataset, X_fit, X_val, X_tst,
                                             seed, cfg)
    d = int(Pf.shape[1])
    assert Pv.shape[1] == Pt.shape[1] == d
    mean, std = x1.standardize_all(Pf)
    Z_fit = standardize_apply(Pf, mean, std)
    Z_val = standardize_apply(Pv, mean, std)
    Z_tst = standardize_apply(Pt, mean, std)
    del Pf, Pv, Pt
    assert Z_fit.shape == (X_fit.shape[0], d)
    assert Z_val.shape[0] == X_val.shape[0] and Z_tst.shape[0] == X_tst.shape[0]
    assert np.isfinite(Z_fit).all() and np.isfinite(Z_val).all() \
        and np.isfinite(Z_tst).all()
    info = {"source": FEATURE_SOURCE[dataset], "d": d}
    return Z_fit, Z_val, Z_tst, info


def _cache_dir(dataset: str, seed: int, cfg: dict) -> Path:
    tag = "_dry" if cfg["dry_run"] else ""
    return (Path(cfg["results_dir"]) / "raw_x7" / "_featcache"
            / f"{dataset}_s{int(seed)}{tag}")


def load_or_build_features(dataset: str, X_fit, X_val, X_tst, seed: int,
                           cfg: dict):
    """Feature blocks with a validated on-disk cache (npy, float64)."""
    cdir = _cache_dir(dataset, seed, cfg)
    expected = {
        "version": FEATURE_CACHE_VERSION,
        "dataset": dataset,
        "seed": int(seed),
        "dry_run": bool(cfg["dry_run"]),
        "source": FEATURE_SOURCE[dataset],
        "n_mini": int(cfg["scale"]["mini"]),
        "n_fit": int(X_fit.shape[0]),
        "n_val": int(X_val.shape[0]),
        "n_test": int(X_tst.shape[0]),
        "aeon_version": cfg["aeon_version"],
    }
    meta_path = cdir / "meta.json"
    if meta_path.is_file():
        try:
            got = json.loads(meta_path.read_text())
            if got == expected:
                Z = [np.load(cdir / f"{split}.npy") for split in
                     ("fit", "val", "test")]
                if (Z[0].shape == (expected["n_fit"], got.get("d"))
                        and Z[1].shape[0] == expected["n_val"]
                        and Z[2].shape[0] == expected["n_test"]
                        and np.isfinite(Z[0]).all()):
                    print(f"[x7] feature cache hit: {cdir}", flush=True)
                    return Z[0], Z[1], Z[2], {"source": got["source"],
                                              "d": int(got["d"]),
                                              "cache": "hit"}
        except (OSError, ValueError, KeyError):
            pass

    t0 = time.perf_counter()
    Z_fit, Z_val, Z_tst, info = build_features(dataset, X_fit, X_val, X_tst,
                                               seed, cfg)
    t_feat = time.perf_counter() - t0
    cdir.mkdir(parents=True, exist_ok=True)
    for name, Z in zip(("fit", "val", "test"), (Z_fit, Z_val, Z_tst)):
        np.save(cdir / f"{name}.npy", Z)
    meta_path.write_text(json.dumps({**expected, "d": int(info["d"])},
                                    indent=2) + "\n")
    info = {**info, "cache": "built", "time_sec": float(t_feat)}
    return Z_fit, Z_val, Z_tst, info


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #
def _run_id(dataset: str, kernel: str, seed: int, dry: bool,
            g: float | None = None) -> str:
    assert kernel in KERNELS
    label = kernel if g is None else f"{kernel}_g{g:g}"
    return f"{dataset}_{label}_s{int(seed)}" + ("_dry" if dry else "")


def _append_results_jsonl(metrics: dict) -> None:
    """One JSON line per run in experiments/results.jsonl (flock-protected)."""
    import fcntl

    path = REPO_ROOT / "experiments" / "results.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({
        "run_id": metrics["run_id"],
        "exp_id": EXP_ID,
        "timestamp": metrics["timestamp"],
        "gpu": None,
        "models": {"impl": "opencode-go/deepseek-v4.1-flash#high", "review": None},
        "params": {"dataset": metrics["dataset"], "kernel": metrics["kernel"],
                   "g": metrics["g"], "gamma": metrics["gamma"],
                   "seed": metrics["seed"], "d": metrics["d"],
                   "n_fit": metrics["n_fit"], "threads": metrics["threads"]},
        "metrics": {"val_acc": metrics["val_acc"],
                    "test_acc": metrics["test_acc"],
                    "macro_test": metrics["macro_test"],
                    "lambda": metrics["lambda"], "edge": metrics["edge"]},
        "duration_sec": metrics["time_sec"]["total"],
        "status": "ok",
        "notes": "dry_run" if metrics["dry_run"]
                 else f"{metrics['kernel']} g={metrics['g']}",
    })
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(line + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def run_kernel(dataset: str, kernel: str, g: float | None, gamma: float | None,
               S_fit, S_val, S_tst, n2_fit, n2_val, n2_tst, d: int,
               Y: np.ndarray, y_val, y_tst, seed: int, cfg: dict,
               extra_time: float = 0.0) -> dict:
    """One (dataset, kernel[, g]) cell; writes raw_x7/<run_id>/metrics.json."""
    t_start = time.perf_counter()
    dry = bool(cfg["dry_run"])
    run_id = _run_id(dataset, kernel, seed, dry, g)
    run_dir = Path(cfg["results_dir"]) / "raw_x7" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.json"
    if metrics_path.is_file():
        prev = json.loads(metrics_path.read_text())
        if (prev.get("run_id") == run_id
                and prev.get("dataset") == dataset
                and prev.get("kernel") == kernel
                and prev.get("g") == g
                and bool(prev.get("dry_run")) == dry):
            print(f"[x7] resume {run_id} (metrics.json present)", flush=True)
            return prev

    t0 = time.perf_counter()
    if kernel == "k1":
        K_fit = arc_cosine_from_inner(S_fit, n2_fit, n2_fit, d)
        K_val = arc_cosine_from_inner(S_val, n2_val, n2_fit, d)
        K_tst = arc_cosine_from_inner(S_tst, n2_tst, n2_fit, d)
    elif kernel == "k2":
        assert gamma is not None and float(gamma) > 0.0
        K_fit = rbf_from_inner(S_fit, n2_fit, n2_fit, float(gamma))
        K_val = rbf_from_inner(S_val, n2_val, n2_fit, float(gamma))
        K_tst = rbf_from_inner(S_tst, n2_tst, n2_fit, float(gamma))
    else:
        raise ValueError(f"unknown kernel {kernel!r}")
    t_build = time.perf_counter() - t0

    ev = fit_kernel_grid(K_fit, Y, K_val, y_val, K_tst, y_tst)
    del K_fit, K_val, K_tst

    total = time.perf_counter() - t_start + float(extra_time)
    ref = LIFT_40K_REF.get(dataset)
    sanity_ok = None if ref is None else bool(ev["test_acc"] >= ref - 1e-9)
    metrics = {
        "run_id": run_id,
        "exp_id": EXP_ID,
        "dataset": dataset,
        "kernel": kernel,
        "g": g,
        "gamma": gamma,
        "seed": int(seed),
        "dry_run": dry,
        "d": int(d),
        "feature_source": cfg["feature_info"]["source"],
        "n_classes": int(Y.shape[1]),
        "n_fit": int(Y.shape[0]),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_tst)),
        "lambda": ev["lambda"],
        "lambda_idx": ev["lambda_idx"],
        "edge": ev["edge"],
        "val_acc": ev["val_acc"],
        "test_acc": ev["test_acc"],
        "macro_test": ev["macro_test"],
        "val_accs": ev["val_accs"],
        "grid": [float(x) for x in LAMBDA_GRID],
        "min_eig": ev["min_eig"],
        "max_eig": ev["max_eig"],
        "lift_40k_ref": ref,
        "sanity_k1_ge_40k_lift": sanity_ok,
        "solver": "dual",
        "float_dtype": "float64",
        "time_sec": {
            "kernel_build": float(t_build),
            "eigh": ev["time_sec"]["eigh"],
            "grid": ev["time_sec"]["grid"],
            "test_eval": ev["time_sec"]["test"],
            "shared_inner_products": float(extra_time),
            "total": float(total),
        },
        "threads": int(cfg["threads"]),
        "threads_env": os.environ.get("OMP_NUM_THREADS"),
        "aeon_version": cfg["aeon_version"],
        "numpy_version": np.__version__,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "test_used_for_reporting_only": True,
    }
    assert np.isfinite([metrics["val_acc"], metrics["test_acc"],
                        metrics["macro_test"]]).all()
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    (run_dir / "config.json").write_text(json.dumps({
        "run_id": run_id, "dataset": dataset, "kernel": kernel, "g": g,
        "gamma": gamma, "seed": int(seed), "dry_run": dry,
        "threads": int(cfg["threads"]), "d": int(d),
        "feature_source": cfg["feature_info"]["source"],
        "lambda_grid": "logspace(-3, 7, 21)",
        "split": "per-class 80/10/10, np.random.default_rng(seed), all classes",
        "solvers": "dual kernel ridge, one eigendecomposition of K on fit data",
    }, indent=2) + "\n")
    _append_results_jsonl(metrics)
    return metrics


def _gram(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """A B^T in float64 (BLAS; no temporaries beyond the output)."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    assert A.ndim == 2 and B.ndim == 2 and A.shape[1] == B.shape[1]
    out = A @ B.T
    assert out.shape == (A.shape[0], B.shape[0]) and np.isfinite(out).all()
    return out


def run_dataset(dataset: str, seed: int, cfg: dict) -> list[dict]:
    """All kernels for one dataset, GrabMyo first (spec), report after each."""
    assert dataset in DATASETS
    X_tr, y_tr, X_te, y_te = load_dataset(dataset)
    n_classes = int(DATASETS[dataset]["n_classes"])

    rng_split = np.random.default_rng(int(seed))
    fit_idx, early_idx, val_idx = split_indices(y_tr, list(range(n_classes)),
                                                rng_split)
    dry = bool(cfg["dry_run"])
    if dry:
        rng_sub = np.random.default_rng(int(seed))

        def _sub(idx, n):
            return np.sort(rng_sub.choice(idx, size=min(n, idx.size),
                                          replace=False))

        fit_idx, val_idx = _sub(fit_idx, 400), _sub(val_idx, 400)
        mask = np.isin(y_te, np.arange(n_classes))
        test_idx = np.flatnonzero(mask)
        test_idx = np.sort(rng_sub.choice(test_idx,
                                          size=min(1000, test_idx.size),
                                          replace=False))
    else:
        test_idx = np.arange(y_te.size)

    X_fit, X_val, X_tst = X_tr[fit_idx], X_tr[val_idx], X_te[test_idx]
    y_fit, y_val, y_tst = y_tr[fit_idx], y_tr[val_idx], y_te[test_idx]
    del X_tr, X_te

    t0 = time.perf_counter()
    Z_fit, Z_val, Z_tst, finfo = load_or_build_features(
        dataset, X_fit, X_val, X_tst, seed, cfg)
    cfg["feature_info"] = finfo
    t_feat = time.perf_counter() - t0
    del X_fit, X_val, X_tst

    d = int(Z_fit.shape[1])
    assert Z_val.shape[1] == Z_tst.shape[1] == d
    Y = np.zeros((Z_fit.shape[0], n_classes), dtype=np.float64)
    Y[np.arange(Z_fit.shape[0]), y_fit] = 1.0

    # all kernels are functions of these three inner-product matrices
    t0 = time.perf_counter()
    n2_fit, n2_val, n2_tst = sq_norms(Z_fit), sq_norms(Z_val), sq_norms(Z_tst)
    S_fit = _gram(Z_fit, Z_fit)
    S_val = _gram(Z_val, Z_fit)
    S_tst = _gram(Z_tst, Z_fit)
    med_sq = median_sqdist(Z_fit, MEDIAN_SUBSET, seed)
    del Z_val, Z_tst
    t_inner = time.perf_counter() - t0
    print(f"[x7] {dataset}: d={d} n_fit={S_fit.shape[0]} "
          f"n_val={S_val.shape[0]} n_test={S_tst.shape[0]} "
          f"median|a-b|^2={med_sq:.4g} features={finfo['source']} "
          f"feat_time={t_feat:.0f}s inner_time={t_inner:.0f}s", flush=True)

    rows: list[dict] = []
    kernels = [k for k in KERNELS if k in cfg["kernels"]]
    extra = float(t_inner)   # shared inner products are charged to the first row
    for kernel in kernels:
        if kernel == "k1":
            m = run_kernel(dataset, "k1", None, None, S_fit, S_val, S_tst,
                           n2_fit, n2_val, n2_tst, d, Y, y_val, y_tst,
                           seed, cfg, extra_time=extra)
            extra = 0.0
            rows.append(m)
            _log_row(m, cfg)
            if not dry:
                cfg["report_writer"](cfg)
        else:
            for g in GAMMA_G:
                m = run_kernel(dataset, "k2", float(g), float(g) / med_sq,
                               S_fit, S_val, S_tst, n2_fit, n2_val, n2_tst, d,
                               Y, y_val, y_tst, seed, cfg, extra_time=extra)
                extra = 0.0
                rows.append(m)
                _log_row(m, cfg)
                if not dry:
                    cfg["report_writer"](cfg)
    del S_fit, S_val, S_tst
    print(f"[x7] {dataset}: done ({len(rows)} kernel rows)", flush=True)
    return rows


def _log_row(m: dict, cfg: dict) -> None:
    g = "" if m["g"] is None else f" g={m['g']:g}"
    sanity = "" if m["sanity_k1_ge_40k_lift"] is None else (
        f" sanity={'ok' if m['sanity_k1_ge_40k_lift'] else 'FAIL'}"
        f" (ref {m['lift_40k_ref']:.2f})" if m["kernel"] == "k1" else "")
    print(f"[x7] {m['run_id']}: val={m['val_acc']:.2f} "
          f"test={m['test_acc']:.2f} macro={m['macro_test']:.2f} "
          f"lambda={m['lambda']:.4g}{'*' if m['edge'] else ''}{g} "
          f"total={m['time_sec']['total']:.0f}s{sanity}", flush=True)


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def _table_rows(results_dir: str | Path) -> list[dict]:
    raw = Path(results_dir) / "raw_x7"
    rows: dict[tuple, dict] = {}
    if raw.is_dir():
        for mp in sorted(raw.glob("*/metrics.json")):
            m = json.loads(mp.read_text())
            if m.get("dry_run"):
                continue
            rows[(m["dataset"], m["kernel"], m["g"])] = m
    ds_order = {"grabmyo": 0, "wisdm": 1}
    g_order = {None: 0, **{float(g): i + 1 for i, g in enumerate(GAMMA_G)}}
    return sorted(rows.values(),
                  key=lambda m: (ds_order.get(m["dataset"], 9),
                                 KERNELS.index(m["kernel"]),
                                 g_order.get(m["g"], 99)))


def write_report(results_dir: str | Path, path: str | Path) -> Path:
    """Rewrite the markdown report from all raw_x7 metrics (<= 15 lines)."""
    rows = _table_rows(results_dir)
    lines = [
        "# x7_kernel_ceiling — exact kernel ridge ceilings (EXPLORATORY); spec "
        "experiments/specs/x7_kernel_ceiling.md; seed 0; float64; dual ridge, "
        "lambda on val over logspace(-3,7,21); test reporting only; `*` = grid edge.",
        "| dataset | kernel | g | lambda | val acc | test acc | time |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in rows:
        g = "—" if m["g"] is None else f"{m['g']:g}"
        lam = f"{m['lambda']:.4g}" + ("*" if m["edge"] else "")
        lines.append(
            f"| {m['dataset']} | {KERNEL_LABEL[m['kernel']]} | {g} | {lam} | "
            f"{m['val_acc']:.2f} | {m['test_acc']:.2f} | "
            f"{m['time_sec']['total']:.0f}s |"
        )
    assert len(lines) <= 15, f"report too long: {len(lines)} lines"
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_kernels(spec: str) -> list[str]:
    out = [p.strip().lower() for p in str(spec).split(",") if p.strip()]
    bad = [p for p in out if p not in KERNELS]
    if not out or bad:
        raise ValueError(f"bad kernel list {spec!r} (bad: {bad})")
    return [k for k in KERNELS if k in out]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--datasets", default="grabmyo,wisdm")
    p.add_argument("--kernels", default="k1,k2")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    p.add_argument("--report", default=str(REPO_ROOT / "experiments" / "reports"
                                            / "x7_report.md"))
    p.add_argument("--dry-run", action="store_true",
                   help="tiny kernels, 400 fit / 400 val / 1000 test samples")
    return p


def main(argv=None) -> list[dict]:
    args = build_parser().parse_args(argv)
    if args.threads < 1 or args.threads > 16:
        raise SystemExit("--threads must be in 1..16 (spec x7 cap)")
    if args.seed != SEED:
        raise SystemExit(f"spec x7_kernel_ceiling fixes seed {SEED}")
    for var in THREAD_ENV_VARS:
        os.environ[var] = str(args.threads)

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    for d in datasets:
        if d not in DATASETS:
            raise SystemExit(f"unknown dataset {d!r}")
        if d not in FEATURE_SOURCE:
            raise SystemExit(f"no feature set defined for {d!r}")
    kernels = parse_kernels(args.kernels)

    import aeon

    cfg = {
        "dry_run": bool(args.dry_run),
        "threads": int(args.threads),
        "kernels": kernels,
        "results_dir": str(Path(args.results_dir).resolve()),
        "report": str(Path(args.report).resolve()),
        "scale": dict(SCALE_DRY if args.dry_run else SCALE_FULL),
        "aeon_version": getattr(aeon, "__version__", "unknown"),
        "feature_info": {},
    }
    cfg["report_writer"] = lambda c: write_report(c["results_dir"], c["report"])
    print(f"[x7] datasets={datasets} kernels={kernels} seed={args.seed} "
          f"threads={args.threads} dry_run={args.dry_run} "
          f"aeon={cfg['aeon_version']}", flush=True)

    results: list[dict] = []
    for dataset in datasets:
        results.extend(run_dataset(dataset, args.seed, cfg))
    if not args.dry_run:
        path = write_report(cfg["results_dir"], cfg["report"])
        print(f"[x7] wrote {path}", flush=True)
    print("[x7] all done", flush=True)
    return results


if __name__ == "__main__":
    main()
