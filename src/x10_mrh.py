"""Spec x10_multirocket_hydra: honest MultiRocket / Hydra with the x2-x9 fixes.

EXPLORATORY.  x1 handicapped MultiRocket (cut to ~10k features) and Hydra
(default 5,120 features) and gave them none of the later fixes; this module
redoes both properly and adds the MultiRocket-Hydra combination.

Feature extractors (aeon, fitted on the fit split; reported ``d`` is the actual
transform width, which depends on the aeon version):

    MR    aeon MultiRocket at its DEFAULT configuration (n_kernels=6250 in
          aeon 1.6.0 -> 49,728 features for any C, L: 4 pooling operators on
          the raw and first-difference series).
    HY128 HydraTransformer(n_kernels=8, n_groups=128)   (aeon extracts the base
          and first-difference features natively; d = n_dilations*2*8*g).
    HY256 the same with n_groups=256.
    MRH   MR + Hydra(best n_groups by VAL) concatenated (Dempster et al.'s
          MultiRocket-Hydra combination; aeon's MultiRocketHydraClassifier
          concatenates the two transforms in exactly this way).

Fixes (as in x2-x9):
    * input normalisation TSCIL per-sample norm vs identity, chosen on VAL;
    * extra channels [x, |x|, env] (env = moving average of |x|, window 8),
      on/off chosen on VAL (``src/x4_grabmyo.emg_channels``);
    * data-free extras: per-channel classic EMG features + channel covariance
      log-map (x4 Q2+Q3), appended as separately standardised blocks;
    * Head A: exact ridge directly on the standardised features, solved
      offline.  The cheap side of the exact identity is used: the dual
      (n x n, ``DualRidge``) when n < d+1 and the primal (d x d) otherwise;
      both give the same solution in float64 (tested);
    * Head B: standardised features -> fixed Gaussian ReLU lift M=20,000 ->
      ridge (x4 Q4 convention: the lifted block is standardised again by the
      head); M=40,000 additionally for the best config of each dataset;
    * lambda on val over ``np.logspace(-6, 7, 27)``; test for reporting only.

Stage 1 is the offline probe (seed 0, all-class fit/val split as x1/x2/x4),
GrabMyo first then WISDM.  Stage 2 is the x9 incremental protocol (extractor
fitted on task-0 fit data only, task-0 standardisation frozen, exact recursive
ridge, lambda per task by exact GCV from the fit sufficient statistics, orders
0-4, seed 0), importing ``src/x9_gcv.py``; it runs only for Stage-1 configs
whose VAL accuracy beats the MiniRocket recipe baseline (GrabMyo x4 Q4, WISDM
x2 P6).

Parallelism: the driver runs independent runs in forked worker processes, one
BLAS/numba thread each; ``--workers * --threads`` is capped at 16.  Each run is
deterministic (fixed seeds) regardless of scheduling.  New file only; earlier
modules are imported, not modified.

CLI:
    uv run python -m src.x10_mrh --stage 1 --datasets grabmyo,wisdm \\
        --workers 4 --threads 1 [--dry-run]

Thread caps must be set before numpy/LAPACK/numba are imported, so only stdlib
is imported at module level and ``--threads`` is pre-parsed from sys.argv.
"""

from __future__ import annotations

import argparse
import fcntl
import gc
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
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

from src import features  # noqa: E402
from src import x1_offline as x1  # noqa: E402
from src import x3_wide_lift as x3  # noqa: E402
from src import x4_grabmyo as x4  # noqa: E402
from src import x6_incremental as x6  # noqa: E402
from src import x9_gcv as x9  # noqa: E402
from src.head import (  # noqa: E402
    RecursiveRidge,
    accuracy,
    select_lambda,
    standardize_apply,
    standardize_fit,
)
from src.run_n1 import split_indices  # noqa: E402
from src.tscil_data import (  # noqa: E402
    DATASETS,
    class_order,
    load_dataset,
    task_classes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

EXP_ID = "x10_mrh"
SEED = 0
GRID = np.logspace(-6, 7, 27)
EXTRACTORS = ("MR", "HY128", "HY256", "MRH")
NORMS = ("tscil", "identity")
ENV_OPTS = (False, True)
# variant tie-break order: tscil/env-off, tscil/env-on, identity/env-off, identity/env-on
PICK_ORDER = tuple((n, e) for n in NORMS for e in ENV_OPTS)
HEADS = ("A", "B20k", "B40k")
AEON_MR_KERNELS_DEFAULT = 6250  # aeon 1.6.0 MultiRocket default n_kernels
HYDRA_KERNELS = 8
LIFT_M = 20_000
LIFT_M_BEST = 40_000
LIFT_BLOCK = 2048  # lift columns generated per block (memory bounded, seeded)
N_CLASSES_PER_TASK = 2
BASELINE_VAL = {"grabmyo": 72.76982378854625, "wisdm": 81.11353711790393}
BASELINE_TEST = {"grabmyo": 73.11, "wisdm": 81.59}
TRACE_REF = {"wisdm": 80.02, "grabmyo": 82.46}

SCALE_FULL = {
    "mr_kernels": AEON_MR_KERNELS_DEFAULT,
    "hydra_kernels": HYDRA_KERNELS,
    "hydra_groups": {"HY128": 128, "HY256": 256},
    "lift_m": LIFT_M,
    "lift_m_best": LIFT_M_BEST,
}
SCALE_DRY = {
    "mr_kernels": 200,
    "hydra_kernels": 2,
    "hydra_groups": {"HY128": 8, "HY256": 16},
    "lift_m": 400,
    "lift_m_best": 600,
}
DRY_FIT, DRY_VAL, DRY_TEST = 500, 200, 400

# dataset cache shared with forked workers (COW; looked up lazily by run_one)
_DATA: dict[str, tuple] = {}


# --------------------------------------------------------------------------- #
# feature extractors (aeon MultiRocket / Hydra, reused x4 extras)
# --------------------------------------------------------------------------- #
def make_extractors(name: str, seed: int, scale: dict, mrh_groups: str = "HY128"):
    """Unfitted aeon transformers for one extractor; MRH returns [MR, Hydra]."""
    from aeon.transformations.collection.convolution_based import (
        HydraTransformer,
        MultiRocket,
    )

    assert name in EXTRACTORS, f"unknown extractor {name!r}"
    assert mrh_groups in ("HY128", "HY256")

    def mr():
        # aeon defaults otherwise: max_dilations_per_kernel=32,
        # n_features_per_kernel=4, normalise=False
        return MultiRocket(
            n_kernels=int(scale["mr_kernels"]), n_jobs=1, random_state=int(seed)
        )

    def hy(group_name):
        return HydraTransformer(
            n_kernels=int(scale["hydra_kernels"]),
            n_groups=int(scale["hydra_groups"][group_name]),
            n_jobs=1,
            random_state=int(seed),
            output_type="numpy",
        )

    if name == "MR":
        return [mr()]
    if name == "HY128":
        return [hy("HY128")]
    if name == "HY256":
        return [hy("HY256")]
    return [mr(), hy(mrh_groups)]


def _fit_extractors(trs, X_fit: np.ndarray) -> None:
    for tr in trs:
        features.fit_transform(tr, X_fit)


def _extract_with(trs, X: np.ndarray) -> np.ndarray:
    """Concatenated float64 transform output for one (already prepared) block."""
    return x1.featurize(trs, X)


def hydra_group_of(extractor: str, mrh_groups: str) -> str:
    if extractor == "HY256":
        return "HY256"
    if extractor == "MRH":
        return mrh_groups
    return "HY128"


def extract_blocks(name: str, X_fit, X_val, X_tst, dataset: str, norm: str,
                   env: bool, seed: int, scale: dict,
                   mrh_groups: str = "HY128") -> tuple[list[np.ndarray], dict]:
    """Fit one extractor on ``X_fit``; raw feature blocks for fit / val / test.

    ``norm`` is the TSCIL per-sample normalisation or identity; ``env`` adds
    ``[x, |x|, env]`` channels after the normalisation (x4 convention).
    """
    assert norm in NORMS and isinstance(env, (bool, np.bool_))
    A = [x3._input_norm(norm, X, dataset) for X in (X_fit, X_val, X_tst)]
    if env:
        A = [x4.emg_channels(X) for X in A]
    trs = make_extractors(name, seed, scale, mrh_groups)
    _fit_extractors(trs, A[0])
    per_tr = []
    dims = []
    for tr in trs:
        Ztr = [features.transform(tr, X) for X in A]
        dims.append(int(Ztr[0].shape[1]))
        per_tr.append(Ztr)
    n_d = int(sum(dims))
    Z = [np.empty((A[i].shape[0], n_d), dtype=np.float64) for i in range(3)]
    off = 0
    for k, Ztr in enumerate(per_tr):
        for i in range(3):
            Z[i][:, off:off + dims[k]] = Ztr[i]
        off += dims[k]
    del per_tr
    for i in range(3):
        assert Z[i].shape == (A[i].shape[0], n_d) and np.isfinite(Z[i]).all()
    meta = {
        "d": n_d,
        "d_per_extractor": dims,
        "n_input_channels": int(A[0].shape[1]),
        "n_transformers": len(trs),
    }
    return Z, meta


def extras_stats(A_norm: np.ndarray) -> dict:
    """Fit per-block standardisation statistics for the x4 Q2+Q3 extras."""
    stats = {}
    for label, fn in (("classic", x4.classic_emg_features),
                      ("cov", x4.cov_tangent_features)):
        P = fn(A_norm)
        mean, std = x1.standardize_all(P)
        stats[label] = (fn, mean, std)
        del P
    return stats


def extras_apply(A_norm: np.ndarray, stats: dict) -> np.ndarray:
    """Standardised classic + covariance block with frozen statistics."""
    parts = []
    for label in ("classic", "cov"):
        fn, mean, std = stats[label]
        parts.append(standardize_apply(fn(A_norm), mean, std))
    out = np.hstack(parts)
    assert out.shape[1] == sum(p.shape[1] for p in parts)
    assert np.isfinite(out).all()
    return out


def add_extras(Z: list[np.ndarray], A_norm) -> tuple[list[np.ndarray], dict]:
    """Append the standardised classic + covariance blocks to a feature set."""
    assert len(Z) == 3 and len(A_norm) == 3
    stats = extras_stats(A_norm[0])  # statistics from the fit block only
    extra = [extras_apply(A_norm[i], stats) for i in range(3)]
    n_d = int(Z[0].shape[1] + extra[0].shape[1])
    out = [np.empty((Z[i].shape[0], n_d), dtype=np.float64) for i in range(3)]
    for i in range(3):
        out[i][:, :Z[i].shape[1]] = Z[i]
        out[i][:, Z[i].shape[1]:] = extra[i]
    del extra
    for i in range(3):
        assert out[i].shape[1] == n_d and np.isfinite(out[i]).all()
    return out, {"extractor": int(Z[0].shape[1]),
                 "extras": int(n_d - Z[0].shape[1])}


def standardize_blocks(P: list[np.ndarray]):
    """Standardise a block list in place with the fit-block statistics."""
    mean, std = x1.standardize_all(P[0])
    for i in range(len(P)):
        P[i] -= mean
        P[i] /= std
    assert np.isfinite(P[0]).all() and np.isfinite(P[-1]).all()
    return P, mean, std


def lift_blocks(Z: list[np.ndarray], m: int, seed: int) -> list[np.ndarray]:
    """Fixed Gaussian ReLU lift ``relu(Z R)``, columns generated in blocks.

    ``R`` has iid N(0, 1/d) entries; each column block is drawn from a
    deterministic seed derived from ``(seed, block offset)`` so that R never
    has to exist as one d x m float64 array (MR has d ~ 50k: m=40k would be
    ~16 GB).  This differs from ``x2.random_projection``'s single draw but is
    still a valid seeded fixed projection (documented in the report).
    """
    d = int(Z[0].shape[1])
    m = int(m)
    assert d > 0 and m > 0 and 1 <= len(Z) <= 3
    outs: list[list[np.ndarray]] = [[] for _ in Z]
    for j0 in range(0, m, LIFT_BLOCK):
        b = min(LIFT_BLOCK, m - j0)
        rng = np.random.default_rng([int(seed), int(j0)])
        R = rng.standard_normal((d, b)) / np.sqrt(float(d))
        for i in range(len(Z)):
            outs[i].append(np.maximum(Z[i] @ R, 0.0))
        del R
    L = [np.hstack(o) if len(o) > 1 else o[0] for o in outs]
    for i, X in enumerate(Z):
        assert L[i].shape == (X.shape[0], m)
        assert np.isfinite(L[i]).all() and (L[i] >= 0.0).all()
    return L


# --------------------------------------------------------------------------- #
# exact offline ridge heads
# --------------------------------------------------------------------------- #
class DualRidge:
    """Exact ridge on ``Zb = [Z, 1]`` from the n x n dual Gram.

    ``K = Zb Zb^T = Z Z^T + 1 1^T`` is built in row blocks (no (n, d+1) copy),
    so the state is one n x n matrix plus Z (kept for weights/predictions).
    ``W(lambda) = Zb^T U diag(1/(s+lambda)) U^T Y`` with ``K = U diag(s) U^T``.
    """

    def __init__(self, Z: np.ndarray, Y: np.ndarray):
        Z = np.asarray(Z, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        assert Z.ndim == 2 and Y.ndim == 2 and Z.shape[0] == Y.shape[0] > 1
        assert np.isfinite(Z).all() and np.isfinite(Y).all()
        self.Z, self.Y = Z, Y
        self.n, self.d = Z.shape
        n = self.n
        K = np.zeros((n, n), dtype=np.float64)
        b = max(1, min(n, int(4_000_000 // max(1, n))))
        for i in range(0, n, b):
            j = min(n, i + b)
            K[i:j, :] = Z[i:j] @ Z.T
        K += 1.0
        t0 = time.perf_counter()
        S, U = sla.eigh(K, overwrite_a=True, check_finite=False)
        self.eigh_sec = float(time.perf_counter() - t0)
        assert S.shape == (n,) and U.shape == (n, n) and np.isfinite(S).all()
        self.S, self.U = S, U
        self.Gv = U.T @ Y
        assert self.Gv.shape == (n, Y.shape[1])

    def weights(self, lam: float) -> np.ndarray:
        """Ridge weights ``(d+1, k)`` including the bias row."""
        lam = float(lam)
        assert lam > 0
        Q = self.U @ (self.Gv / (self.S + lam)[:, None])
        W = np.empty((self.d + 1, Q.shape[1]), dtype=np.float64)
        W[:self.d] = self.Z.T @ Q
        W[self.d] = Q.sum(axis=0)
        assert W.shape == (self.d + 1, self.Gv.shape[1]) and np.isfinite(W).all()
        return W


def offline_solve(Z_fit, Y_fit, Z_val, y_val, Z_tst, y_tst, grid=GRID):
    """Exact offline ridge on standardised features; lambda chosen on val.

    Uses the dual (n x n) solver when ``n < d + 1`` and the primal (d x d)
    solver otherwise; the two are the same estimator in float64.
    """
    Z_fit = np.asarray(Z_fit, dtype=np.float64)
    Z_val = np.asarray(Z_val, dtype=np.float64)
    Z_tst = np.asarray(Z_tst, dtype=np.float64)
    y_val = np.asarray(y_val).reshape(-1)
    y_tst = np.asarray(y_tst).reshape(-1)
    assert Z_fit.ndim == 2 and Z_val.shape[1] == Z_tst.shape[1] == Z_fit.shape[1]
    assert y_val.size == Z_val.shape[0] and y_tst.size == Z_tst.shape[0]
    grid = np.asarray(grid, dtype=np.float64).reshape(-1)
    n, d = Z_fit.shape
    t0 = time.perf_counter()
    if n < d + 1:
        mode = "dual"
        ridge = DualRidge(Z_fit, Y_fit)
        accs = []
        for lam in grid:
            W = ridge.weights(float(lam))
            pred = np.argmax(Z_val @ W[:d] + W[d], axis=1)
            accs.append(accuracy(pred, y_val))
        idx = select_lambda(accs, grid)
        lam = float(grid[idx])
        W = ridge.weights(lam)
        pred_tst = np.argmax(Z_tst @ W[:d] + W[d], axis=1)
        eigh_sec = ridge.eigh_sec
        del ridge
    else:
        mode = "primal"
        ridge = x1.OfflineRidge(Z_fit, Y_fit, max_primal_d=d + 1)
        assert ridge.mode == "primal"
        Ws = ridge.solve_all([float(x) for x in grid])
        accs = [accuracy(x1.predict(Z_val, W_lam), y_val) for W_lam in Ws]
        idx = select_lambda(accs, grid)
        lam = float(grid[idx])
        W = Ws[idx]
        pred_tst = x1.predict(Z_tst, W)
        eigh_sec = float("nan")
        del ridge, Ws
    gc.collect()
    out = {
        "solver": mode,
        "d": int(d),
        "n_fit": int(n),
        "lambda": lam,
        "lambda_idx": int(idx),
        "edge": bool(idx == 0 or idx == len(grid) - 1),
        "val_acc": float(accs[idx]),
        "val_accs": [float(a) for a in accs],
        "test_acc": float(accuracy(pred_tst, y_tst)),
        "head_sec": float(time.perf_counter() - t0),
        "eigh_sec": eigh_sec,
    }
    assert np.isfinite([out["val_acc"], out["test_acc"]]).all()
    return out


# --------------------------------------------------------------------------- #
# Stage 1: offline probe
# --------------------------------------------------------------------------- #
def _sub(idx: np.ndarray, n: int, rng) -> np.ndarray:
    return np.sort(rng.choice(idx, size=min(int(n), idx.size), replace=False))


def _one_hot(y: np.ndarray, n_classes: int) -> np.ndarray:
    return x6.one_hot(np.asarray(y, dtype=np.int64), int(n_classes))


def stage1_run_id(dataset, extractor, norm, env, extras, head) -> str:
    return (f"{dataset}__{extractor}__{norm}__env{int(bool(env))}__"
            f"{'ex' if extras else 'pl'}__{head}")


def stage1_spec(cfg: dict, dataset: str, extractor: str, norm: str, env: bool,
                extras: bool, head: str, mrh_groups: str = "HY128") -> dict:
    return {
        "stage": 1,
        "dataset": dataset,
        "extractor": extractor,
        "norm": norm,
        "env": bool(env),
        "extras": bool(extras),
        "head": head,
        "mrh_groups": mrh_groups,
        "seed": SEED,
        "cfg": cfg,
    }


def _scale_key(scale: dict) -> str:
    g = scale["hydra_groups"]
    return (f"mr{int(scale['mr_kernels'])}_hyk{int(scale['hydra_kernels'])}_"
            f"g{int(g['HY128'])}/{int(g['HY256'])}_m{int(scale['lift_m'])}/"
            f"{int(scale['lift_m_best'])}")


def run_stage1(spec: dict, data=None) -> dict:
    """One offline (dataset, extractor, norm, env, extras, head) cell."""
    t_start = time.perf_counter()
    cfg = spec["cfg"]
    dry = bool(cfg["dry_run"])
    scale = cfg["scale"]
    dataset = spec["dataset"]
    extractor = spec["extractor"]
    norm = spec["norm"]
    env = bool(spec["env"])
    extras = bool(spec["extras"])
    head = spec["head"]
    seed = int(spec["seed"])
    assert dataset in DATASETS and extractor in EXTRACTORS
    assert norm in NORMS and head in HEADS

    run_id = stage1_run_id(dataset, extractor, norm, env, extras, head)
    run_dir = Path(cfg["results_dir"]) / "raw_x10" / "stage1" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.json"
    if data is None and metrics_path.is_file():
        prev = json.loads(metrics_path.read_text())
        if (prev.get("run_id") == run_id and bool(prev.get("dry_run")) == dry
                and prev.get("scale_key") == _scale_key(scale)):
            print(f"[x10] resume {run_id}", flush=True)
            return prev

    if data is None:
        data = _DATA.get(dataset)
    X_tr, y_tr, X_te, y_te = data if data is not None else load_dataset(dataset)
    n_classes = int(DATASETS[dataset]["n_classes"])

    rng_split = np.random.default_rng(seed)
    fit_idx, _early, val_idx = split_indices(
        y_tr, list(range(n_classes)), rng_split)
    if dry:
        rng_sub = np.random.default_rng(seed)
        fit_idx = _sub(fit_idx, DRY_FIT, rng_sub)
        val_idx = _sub(val_idx, DRY_VAL, rng_sub)
        test_idx = _sub(np.arange(y_te.size), DRY_TEST, rng_sub)
    else:
        test_idx = np.arange(y_te.size)
    y_fit, y_val, y_tst = y_tr[fit_idx], y_tr[val_idx], y_te[test_idx]

    t_x = time.perf_counter()
    A_norm = [x3._input_norm(norm, X, dataset)
              for X in (X_tr[fit_idx], X_tr[val_idx], X_te[test_idx])]
    Z, meta = extract_blocks(extractor, X_tr[fit_idx], X_tr[val_idx],
                             X_te[test_idx], dataset, norm, env, seed, scale,
                             spec["mrh_groups"])
    if extras:
        Z, ex_dims = add_extras(Z, A_norm)
        meta["extras_dims"] = ex_dims
    del A_norm
    d_pre = int(Z[0].shape[1])
    Z, _, _ = standardize_blocks(Z)
    if head in ("B20k", "B40k"):
        m = int(scale["lift_m"] if head == "B20k" else scale["lift_m_best"])
        L = lift_blocks(Z, m, seed)
        del Z
        gc.collect()
        Z, _, _ = standardize_blocks(L)  # x4 Q4: the head standardises the lift
        del L
        d = int(Z[0].shape[1])
        assert d == m
    else:
        d = d_pre
    t_xform = time.perf_counter() - t_x

    res = offline_solve(Z[0], _one_hot(y_fit, n_classes), Z[1], y_val,
                        Z[2], y_tst)
    del Z
    gc.collect()

    total = time.perf_counter() - t_start
    metrics = {
        "stage": 1,
        "run_id": run_id,
        "dataset": dataset,
        "extractor": extractor,
        "norm": norm,
        "env": env,
        "extras": extras,
        "head": head,
        "mrh_groups": spec["mrh_groups"],
        "seed": seed,
        "dry_run": dry,
        "scale_key": _scale_key(scale),
        "d": int(res["d"]),
        "d_pre": d_pre,
        "d_per_extractor": meta.get("d_per_extractor"),
        "n_input_channels": meta.get("n_input_channels"),
        "solver": res["solver"],
        "lambda": res["lambda"],
        "lambda_idx": res["lambda_idx"],
        "edge": res["edge"],
        "lambda_grid": [float(x) for x in GRID],
        "val_acc": res["val_acc"],
        "test_acc": res["test_acc"],
        "val_accs": res["val_accs"],
        "n_classes": n_classes,
        "n_fit": int(fit_idx.size),
        "n_val": int(val_idx.size),
        "n_test": int(test_idx.size),
        "mr_kernels": int(scale["mr_kernels"]),
        "hydra_kernels": int(scale["hydra_kernels"]),
        "hydra_groups": int(scale["hydra_groups"][
            hydra_group_of(extractor, spec["mrh_groups"])]),
        "time_sec": {
            "transform": float(t_xform),
            "head": float(res["head_sec"]),
            "eigh": float(res["eigh_sec"]),
            "total": float(total),
        },
        "threads": int(cfg["threads"]),
        "workers": int(cfg.get("workers", 1)),
        "aeon_version": cfg["aeon_version"],
        "numpy_version": np.__version__,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "test_used_for_reporting_only": True,
    }
    assert np.isfinite([metrics["val_acc"], metrics["test_acc"],
                        metrics["lambda"]]).all()
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    (run_dir / "config.json").write_text(json.dumps({
        "run_id": run_id,
        "stage": 1,
        "dataset": dataset,
        "extractor": extractor,
        "norm": norm,
        "env": env,
        "extras": extras,
        "head": head,
        "mrh_groups": spec["mrh_groups"],
        "seed": seed,
        "dry_run": dry,
        "scale": scale,
        "lambda_grid": [float(x) for x in GRID],
        "split": "per-class 80/10/10, np.random.default_rng(seed), all classes "
                 "(x1/x2/x4 offline split)",
        "threads": int(cfg["threads"]),
        "workers": int(cfg.get("workers", 1)),
        "aeon_version": cfg["aeon_version"],
        "git_hash": cfg.get("git_hash"),
        "git_dirty": cfg.get("git_dirty"),
        "timestamp": metrics["timestamp"],
    }, indent=2) + "\n")
    _append_results_jsonl(metrics)
    print(f"[x10] {run_id}: d={metrics['d']} solver={metrics['solver']} "
          f"val={metrics['val_acc']:.2f} test={metrics['test_acc']:.2f} "
          f"lam={metrics['lambda']:.4g}{'*' if metrics['edge'] else ''} "
          f"total={metrics['time_sec']['total']:.0f}s", flush=True)
    return metrics


# --------------------------------------------------------------------------- #
# Stage 2: x9 incremental protocol with the x10 pipeline
# --------------------------------------------------------------------------- #
def stage2_run_id(dataset, extractor, norm, env, extras, head, order_idx,
                  seed) -> str:
    return (f"{dataset}__{extractor}__{norm}__env{int(bool(env))}__"
            f"{'ex' if extras else 'pl'}__{head}__o{order_idx}_s{seed}")


def stage2_spec(cfg: dict, base: dict, order_idx: int) -> dict:
    return {**base, "stage": 2, "order_idx": int(order_idx),
            "seed": int(base.get("seed", SEED)), "cfg": cfg}


def _dual_gcv(Phi: np.ndarray, labels: np.ndarray, n_classes_seen: int,
              grid):
    """Exact dual GCV from the sample Gram (x9 formulas), memory-lean.

    ``Phi`` already carries the bias column.  ``K = Phi Phi^T`` is built block
    by block (upper triangle mirrored); one eigendecomposition gives RSS/df/GCV
    for every lambda through ``x9._curves_from_spectrum``; the returned weights
    ``W = Phi^T U diag(1/(s+lambda)) U^T Y`` are (d', k) including the bias row.
    """
    Phi = np.asarray(Phi, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    grid = np.asarray(grid, dtype=np.float64).reshape(-1)
    n, d = Phi.shape
    assert Phi.ndim == 2 and labels.shape == (n,) and n > 1
    assert labels.min() >= 0 and labels.max() < n_classes_seen
    Y = x6.one_hot(labels, int(n_classes_seen))

    t0 = time.perf_counter()
    K = np.zeros((n, n), dtype=np.float64)
    b = max(1, min(n, int(4_000_000 // max(1, n))))
    for i in range(0, n, b):
        j = min(n, i + b)
        for k in range(i, n, b):
            l = min(n, k + b)
            blk = Phi[i:j] @ Phi[k:l].T
            K[i:j, k:l] = blk
            if k != i:
                K[k:l, i:j] = blk.T
    t_gram = time.perf_counter() - t0
    t0 = time.perf_counter()
    s, V = sla.eigh(K, overwrite_a=True, check_finite=False)
    del K
    assert s.shape == (n,) and V.shape == (n, n) and np.isfinite(s).all()
    smax = float(s.max())
    assert smax > 0.0
    pos = s > smax * 1e-10
    if bool(pos.all()):
        Sp, Vp = s, V  # no copy: full numerical rank
    else:
        Sp = np.asarray(s[pos], dtype=np.float64)
        Vp = np.ascontiguousarray(V[:, pos])
        del V
    Gv = Vp.T @ Y
    B = np.sqrt(Sp)[:, None] * Gv
    cur = x9._curves_from_spectrum(Sp, B, n, grid)
    idx = int(np.argmin(cur["gcv"]))
    lam = float(grid[idx])
    Q = Vp @ (Gv / (Sp + lam)[:, None])
    W = _phi_t_q(Phi, Q)
    t_eig = time.perf_counter() - t0
    diag = {
        "lambda": lam,
        "lambda_idx": idx,
        "gcv_min": float(cur["gcv"][idx]),
        "rss": float(cur["rss"][idx]),
        "df": float(cur["df"][idx]),
        "n": int(n),
        "n_seen": int(n_classes_seen),
        "rank": int(Sp.size),
        "estimator": "dual",
        "gram_sec": float(t_gram),
        "eigh_sec": float(t_eig),
    }
    return lam, W, diag, {"Sp": Sp, "Vp": Vp, "Gv": Gv}


def _phi_t_q(Phi: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """``Phi.T Q`` in row chunks (Phi already carries the bias column)."""
    n, d = Phi.shape
    W = np.zeros((d, Q.shape[1]), dtype=np.float64)
    b = max(1, min(n, int(8_000_000 // max(1, d))))
    for i in range(0, n, b):
        j = min(n, i + b)
        W += Phi[i:j].T @ Q[i:j]
    assert W.shape == (d, Q.shape[1]) and np.isfinite(W).all()
    return W


def _dual_weights(decomp: dict, Phi: np.ndarray, lam: float) -> np.ndarray:
    Sp, Vp, Gv = decomp["Sp"], decomp["Vp"], decomp["Gv"]
    Q = Vp @ (Gv / (Sp + float(lam))[:, None])
    return _phi_t_q(Phi, Q)


def _scores(Zb: np.ndarray, W: np.ndarray) -> np.ndarray:
    """``Zb @ W`` in float64 chunks (query blocks are stored float32)."""
    Zb = np.asarray(Zb)
    assert Zb.ndim == 2 and Zb.shape[1] == W.shape[0]
    out = np.empty((Zb.shape[0], W.shape[1]), dtype=np.float64)
    b = max(1, min(Zb.shape[0], int(8_000_000 // max(1, W.shape[0]))))
    for i in range(0, Zb.shape[0], b):
        j = min(Zb.shape[0], i + b)
        out[i:j] = Zb[i:j].astype(np.float64) @ W
    assert np.isfinite(out).all()
    return out


def _add_bias32(Z: np.ndarray) -> np.ndarray:
    """Bias column appended while storing float32 (no float64 copy)."""
    Z = np.asarray(Z)
    out = np.empty((Z.shape[0], Z.shape[1] + 1), dtype=np.float32)
    out[:, :-1] = Z
    out[:, -1] = 1.0
    assert np.isfinite(out).all()
    return out


def run_incremental(spec: dict, data=None) -> dict:
    """One (config, order, seed) incremental cell under the x9 protocol."""
    t_start = time.perf_counter()
    cfg = spec["cfg"]
    dry = bool(cfg["dry_run"])
    scale = cfg["scale"]
    dataset = spec["dataset"]
    extractor = spec["extractor"]
    norm = spec["norm"]
    env = bool(spec["env"])
    extras = bool(spec["extras"])
    head_kind = spec["head"]
    order_idx = int(spec["order_idx"])
    seed = int(spec["seed"])
    assert dataset in DATASETS and extractor in EXTRACTORS
    assert norm in NORMS and head_kind in HEADS

    run_id = stage2_run_id(dataset, extractor, norm, env, extras, head_kind,
                           order_idx, seed)
    run_dir = Path(cfg["results_dir"]) / "raw_x10" / "stage2" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.json"
    if data is None and metrics_path.is_file():
        prev = json.loads(metrics_path.read_text())
        if (prev.get("run_id") == run_id and bool(prev.get("dry_run")) == dry
                and prev.get("scale_key") == _scale_key(scale)):
            print(f"[x10] resume {run_id}", flush=True)
            return prev

    if data is None:
        data = _DATA.get(dataset)
    X_tr, y_tr, X_te, y_te = data if data is not None else load_dataset(dataset)
    info = DATASETS[dataset]
    n_classes = int(info["n_classes"])
    order = class_order(dataset, order_idx)
    tasks = task_classes(dataset, order, "all")
    assert len(tasks) == info["n_tasks"]
    assert all(len(t) == N_CLASSES_PER_TASK for t in tasks)
    pos_of_class = np.full(n_classes, -1, dtype=np.int64)
    for i, c in enumerate(order):
        pos_of_class[c] = i
    n_seen = list(np.cumsum([len(t) for t in tasks]))
    assert n_seen[-1] == n_classes

    rng_split = np.random.default_rng(seed)
    fit_idx, _early, val_idx = [], [], []
    for classes in tasks:
        f, e, v = split_indices(y_tr, classes, rng_split)
        fit_idx.append(f)
        _early.append(e)
        val_idx.append(v)
    rng_sub = np.random.default_rng(seed)
    if dry:
        fit_idx = [_sub(f, DRY_FIT, rng_sub) for f in fit_idx]
        val_idx = [_sub(v, DRY_VAL, rng_sub) for v in val_idx]

    grid = np.asarray(x9.GCV_GRID, dtype=np.float64)
    n_fit_cum = [int(np.sum([f.size for f in fit_idx[:t + 1]]))
                 for t in range(len(tasks))]

    # ---------- pipeline frozen at task 0 (data free / task-0 fit only) ----
    t0 = time.perf_counter()
    A0_norm = x3._input_norm(norm, X_tr[fit_idx[0]], dataset)
    A0_fit = x4.emg_channels(A0_norm) if env else A0_norm
    trs = make_extractors(extractor, seed, scale, spec["mrh_groups"])
    _fit_extractors(trs, A0_fit)
    P0 = _extract_with(trs, A0_fit)
    ex_stats = extras_stats(A0_norm) if extras else None
    if extras:
        P0 = np.hstack([P0, extras_apply(A0_norm, ex_stats)])
    mean, std = standardize_fit(P0)
    d_raw = int(P0.shape[1])
    del P0, A0_fit, A0_norm
    m = None
    if head_kind in ("B20k", "B40k"):
        m = int(scale["lift_m"] if head_kind == "B20k" else scale["lift_m_best"])
    d = int(m) if m is not None else int(d_raw)
    d_prime = d + 1
    t_setup = time.perf_counter() - t0

    def build(idx, X):
        A = x3._input_norm(norm, X[idx], dataset)
        A_feat = x4.emg_channels(A) if env else A
        P = _extract_with(trs, A_feat)
        if extras:
            P = np.hstack([P, extras_apply(A, ex_stats)])
        Z = standardize_apply(P, mean, std)
        del P
        if m is not None:
            Z = lift_blocks([Z], m, seed)[0]  # x6/x9: no post-lift scaling
        out = _add_bias32(Z)
        del A, A_feat, Z
        return out

    n_dual_max = max([n for n in n_fit_cum if n <= d_prime], default=0)
    need_primal = n_dual_max < n_fit_cum[-1]
    Phi_dual = (np.empty((n_dual_max, d_prime), dtype=np.float32)
                if n_dual_max > 0 else None)
    labels_dual = (np.empty(n_dual_max, dtype=np.int64)
                   if n_dual_max > 0 else None)
    head = RecursiveRidge(d_prime, n_classes) if need_primal else None
    print(f"[x10] {run_id}: d={d} d'={d_prime} norm={norm} env={env} "
          f"extras={extras} dual-up-to-n={n_dual_max} primal={need_primal}",
          flush=True)

    z_val: list[np.ndarray] = []
    z_test: list[np.ndarray] = []
    test_global: list[np.ndarray] = []
    acc_matrix = [[None] * len(tasks) for _ in tasks]
    acc_per_task: list[float] = []
    lambdas_per_task: list[float] = []
    gcv_per_task: list[dict] = []
    decomp = None
    Phi_final = None
    W_final = None
    t_xform = float(t_setup)
    t_head = 0.0
    t_gcv = 0.0

    for t, classes in enumerate(tasks):
        t0 = time.perf_counter()
        mask = np.isin(y_te, classes)
        tst_idx = np.flatnonzero(mask)
        if dry:
            tst_idx = _sub(tst_idx, DRY_TEST, rng_sub)
        Z_fit = build(fit_idx[t], X_tr)
        Z_val_t = build(val_idx[t], X_tr)
        Z_tst = build(tst_idx, X_te)
        labels = pos_of_class[y_tr[fit_idx[t]]]
        z_val.append(Z_val_t)
        z_test.append(Z_tst)
        test_global.append(pos_of_class[y_te[tst_idx]])
        t_xform += time.perf_counter() - t0
        n_cum = n_fit_cum[t]

        if need_primal:
            t0 = time.perf_counter()
            head.update(Z_fit.astype(np.float64), labels,
                        n_seen_after=n_seen[t])
            t_head += time.perf_counter() - t0

        t0 = time.perf_counter()
        last = t == len(tasks) - 1
        if n_cum <= d_prime:
            assert Phi_dual is not None and labels_dual is not None
            start = n_fit_cum[t - 1] if t > 0 else 0
            assert Z_fit.shape[0] == n_cum - start
            Phi_dual[start:n_cum] = Z_fit
            labels_dual[start:n_cum] = labels
            lam, W, diag, dcomp = _dual_gcv(
                Phi_dual[:n_cum], labels_dual[:n_cum], n_seen[t], grid)
        else:
            assert head is not None
            lam, W, diag, decomp_t = x9.gcv_solve(
                head, grid, keep_decomp=last)
            diag = {k: v for k, v in diag.items()
                    if k in ("lambda", "lambda_idx", "gcv_min", "rss", "df",
                             "n", "n_seen", "estimator")}
            dcomp = None
        if last:
            decomp = (dcomp if dcomp is not None
                      else {"kind": "primal"})
            if dcomp is not None:
                decomp["kind"] = "dual"
            Phi_final = Phi_dual[:n_cum] if dcomp is not None else None
            W_final = W
        t_gcv += time.perf_counter() - t0
        lambdas_per_task.append(float(lam))
        gcv_per_task.append(diag)
        del Z_fit

        t0 = time.perf_counter()
        preds, targets = [], []
        for j in range(t + 1):
            preds.append(np.argmax(_scores(z_test[j], W), axis=1))
            targets.append(test_global[j])
        predictions = np.concatenate(preds)
        target = np.concatenate(targets)
        offset = 0
        for j in range(t + 1):
            n_j = test_global[j].size
            acc_matrix[t][j] = accuracy(predictions[offset:offset + n_j],
                                        target[offset:offset + n_j])
            offset += n_j
        acc_per_task.append(accuracy(predictions, target))
        t_head += time.perf_counter() - t0
        print(f"[x10] {run_id} t{t + 1}/{len(tasks)}: seen={n_seen[t]} "
              f"lambda={lam:.4g} acc={acc_per_task[-1]:.2f} "
              f"final-mean={float(np.mean(acc_matrix[t][:t + 1])):.2f} "
              f"({time.perf_counter() - t0:.1f}s)", flush=True)

    # ---------- informational ORACLE lambda (x6 grid, all-task val) --------
    t0 = time.perf_counter()
    assert W_final is not None and decomp is not None
    Phi_val_all = np.vstack(z_val)
    y_val_all = np.concatenate([pos_of_class[y_tr[v]] for v in val_idx])

    def weights_at(lam: float) -> np.ndarray:
        if decomp.get("kind") == "dual":
            return _dual_weights(decomp, Phi_final, float(lam))
        return head.solve_all([float(lam)])[0]

    Ws = [weights_at(float(l)) for l in x9.ORACLE_GRID]
    accs = [accuracy(np.argmax(_scores(Phi_val_all, W), axis=1), y_val_all)
            for W in Ws]
    oracle_idx = select_lambda(accs, x9.ORACLE_GRID)
    oracle_lambda = float(x9.ORACLE_GRID[oracle_idx])
    W_oracle = Ws[oracle_idx]
    oracle_task_accs = [
        accuracy(np.argmax(_scores(z_test[j], W_oracle), axis=1), test_global[j])
        for j in range(len(tasks))]
    oracle_final_acc = float(np.mean(oracle_task_accs))
    val_final = float(accuracy(
        np.argmax(_scores(Phi_val_all, W_final), axis=1), y_val_all))
    del Phi_val_all, Ws, W_oracle, Phi_final, decomp
    gc.collect()
    t_head += time.perf_counter() - t0

    last_row = acc_matrix[-1]
    final_acc = float(np.mean(last_row))
    forgetting = [
        max(acc_matrix[t][j] for t in range(j, len(tasks) - 1)) - last_row[j]
        for j in range(len(tasks) - 1)
    ]
    total = time.perf_counter() - t_start
    metrics = {
        "stage": 2,
        "run_id": run_id,
        "dataset": dataset,
        "extractor": extractor,
        "norm": norm,
        "env": env,
        "extras": extras,
        "head": head_kind,
        "mrh_groups": spec["mrh_groups"],
        "order_idx": order_idx,
        "class_order": order,
        "seed": seed,
        "dry_run": dry,
        "scale_key": _scale_key(scale),
        "d": int(d),
        "d_raw": int(d_raw),
        "d_prime": int(d_prime),
        "lambda_grid": [float(x) for x in grid],
        "lambdas_per_task": [float(x) for x in lambdas_per_task],
        "lambda_final": float(lambdas_per_task[-1]),
        "gcv_per_task": gcv_per_task,
        "acc_per_task": [float(x) for x in acc_per_task],
        "acc_matrix": acc_matrix,
        "final_acc": final_acc,
        "avg_inc_acc": float(np.mean(acc_per_task)),
        "avg_forgetting": float(np.mean(forgetting)),
        "val_acc_final": val_final,
        "oracle_lambda": oracle_lambda,
        "oracle_lambda_grid": [float(x) for x in x9.ORACLE_GRID],
        "oracle_final_acc": oracle_final_acc,
        "n_classes": n_classes,
        "n_tasks": len(tasks),
        "n_fit": [int(f.size) for f in fit_idx],
        "n_val": [int(v.size) for v in val_idx],
        "n_test": [int(g.size) for g in test_global],
        "gcv_estimator_per_task": [d["estimator"] for d in gcv_per_task],
        "time_sec": {
            "transform": float(t_xform),
            "head_updates": float(t_head),
            "gcv": float(t_gcv),
            "total": float(total),
        },
        "threads": int(cfg["threads"]),
        "workers": int(cfg.get("workers", 1)),
        "aeon_version": cfg["aeon_version"],
        "numpy_version": np.__version__,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "test_used_for_reporting_only": True,
        "gcv_from": "fit statistics only (G, C, n); no val/test",
    }
    assert np.isfinite([final_acc, metrics["avg_inc_acc"],
                        metrics["avg_forgetting"], oracle_final_acc,
                        val_final]).all()
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    (run_dir / "config.json").write_text(json.dumps({
        "run_id": run_id,
        "stage": 2,
        "dataset": dataset,
        "extractor": extractor,
        "norm": norm,
        "env": env,
        "extras": extras,
        "head": head_kind,
        "mrh_groups": spec["mrh_groups"],
        "order_idx": order_idx,
        "seed": seed,
        "dry_run": dry,
        "scale": scale,
        "lambda_grid": [float(x) for x in grid],
        "split": "per-task stratified 80/10/10 (n1_main), early unused",
        "threads": int(cfg["threads"]),
        "workers": int(cfg.get("workers", 1)),
        "aeon_version": cfg["aeon_version"],
        "git_hash": cfg.get("git_hash"),
        "git_dirty": cfg.get("git_dirty"),
        "timestamp": metrics["timestamp"],
    }, indent=2) + "\n")
    _append_results_jsonl(metrics)
    print(f"[x10] {run_id}: final={final_acc:.2f} avg_inc="
          f"{metrics['avg_inc_acc']:.2f} forget={metrics['avg_forgetting']:.2f} "
          f"oracle={oracle_final_acc:.2f} total={total:.0f}s", flush=True)
    return metrics


# --------------------------------------------------------------------------- #
# results log
# --------------------------------------------------------------------------- #
def _append_results_jsonl(metrics: dict) -> None:
    """One JSON line per run in experiments/results.jsonl (flock-protected)."""
    path = REPO_ROOT / "experiments" / "results.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if metrics["stage"] == 1:
        params = {"dataset": metrics["dataset"], "extractor": metrics["extractor"],
                  "norm": metrics["norm"], "env": metrics["env"],
                  "extras": metrics["extras"], "head": metrics["head"],
                  "d": metrics["d"], "lambda": metrics["lambda"],
                  "threads": metrics["threads"], "workers": metrics["workers"]}
        mets = {"val_acc": metrics["val_acc"], "test_acc": metrics["test_acc"],
                "solver": metrics["solver"],
                "lambda": metrics["lambda"], "edge": metrics["edge"]}
        notes = "stage1"
    else:
        params = {"dataset": metrics["dataset"], "extractor": metrics["extractor"],
                  "norm": metrics["norm"], "env": metrics["env"],
                  "extras": metrics["extras"], "head": metrics["head"],
                  "order_idx": metrics["order_idx"], "d": metrics["d"],
                  "threads": metrics["threads"], "workers": metrics["workers"]}
        mets = {"final_acc": metrics["final_acc"],
                "avg_inc_acc": metrics["avg_inc_acc"],
                "avg_forgetting": metrics["avg_forgetting"],
                "lambdas_per_task": metrics["lambdas_per_task"],
                "oracle_lambda": metrics["oracle_lambda"],
                "oracle_final_acc": metrics["oracle_final_acc"]}
        notes = "stage2"
    line = json.dumps({
        "run_id": metrics["run_id"],
        "exp_id": EXP_ID,
        "timestamp": metrics["timestamp"],
        "gpu": None,
        "models": {"impl": "opencode-go/deepseek-v4.1-flash#high", "review": None},
        "params": params,
        "metrics": mets,
        "duration_sec": metrics["time_sec"]["total"],
        "status": "ok",
        "notes": "dry_run" if metrics["dry_run"] else notes,
    })
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(line + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


# --------------------------------------------------------------------------- #
# selection and report
# --------------------------------------------------------------------------- #
def load_stage(results_dir, stage: int, dry: bool = False) -> list[dict]:
    raw = Path(results_dir) / "raw_x10" / f"stage{stage}"
    rows = []
    if raw.is_dir():
        for mp in sorted(raw.glob("*/metrics.json")):
            m = json.loads(mp.read_text())
            if bool(m.get("dry_run")) == bool(dry):
                rows.append(m)
    return rows


def pick_variant(rows: list[dict], dataset: str, extractor: str) -> dict:
    """Best norm x env Head-A variant by VAL accuracy (ties: PICK_ORDER)."""
    cands = [m for m in rows if m.get("stage") == 1
             and m["dataset"] == dataset and m["extractor"] == extractor
             and not m["extras"] and m["head"] == "A"]
    if not cands:
        raise ValueError(f"no Head-A variants for {dataset}/{extractor}")
    rank = {k: i for i, k in enumerate(PICK_ORDER)}
    return max(cands, key=lambda m: (m["val_acc"],
                                     -rank[(m["norm"], bool(m["env"]))]))


def pick_best(rows: list[dict], dataset: str) -> dict:
    """Best Stage-1 row of a dataset by VAL accuracy (ties: extractor order)."""
    cands = [m for m in rows if m.get("stage") == 1 and m["dataset"] == dataset]
    if not cands:
        raise ValueError(f"no Stage-1 rows for {dataset}")
    ex_rank = {e: i for i, e in enumerate(EXTRACTORS)}
    return max(cands, key=lambda m: (m["val_acc"], -ex_rank[m["extractor"]]))


def _best_rows_by_extractor(rows: list[dict], dataset: str) -> list[dict]:
    out = []
    for extractor in EXTRACTORS:
        cands = [m for m in rows if m.get("stage") == 1
                 and m["dataset"] == dataset and m["extractor"] == extractor]
        if cands:
            out.append(max(cands, key=lambda m: m["val_acc"]))
    return out


def qualifying_configs(rows: list[dict], datasets) -> list[dict]:
    """Best Stage-1 config per (dataset, extractor) beating the baseline on VAL."""
    out = []
    for dataset in datasets:
        base = BASELINE_VAL[dataset]
        for extractor in EXTRACTORS:
            cands = [m for m in rows if m.get("stage") == 1
                     and m["dataset"] == dataset
                     and m["extractor"] == extractor
                     and m["val_acc"] > base]
            if not cands:
                continue
            best = max(cands, key=lambda m: m["val_acc"])
            out.append({
                "dataset": dataset, "extractor": extractor,
                "norm": best["norm"], "env": best["env"],
                "extras": best["extras"], "head": best["head"],
                "mrh_groups": best["mrh_groups"], "val_acc": best["val_acc"],
            })
    return out


def _fmt_lam(m: dict) -> str:
    lam = f"{m['lambda']:.4g}"
    return lam + ("*" if m.get("edge") else "")


def write_report(results_dir, path, dry: bool = False) -> Path:
    """Rewrite the compact x10 markdown report from all raw_x10 metrics."""
    rows1 = load_stage(results_dir, 1, dry=dry)
    rows2 = load_stage(results_dir, 2, dry=dry)
    ds_order = {"grabmyo": 0, "wisdm": 1}
    datasets = sorted({m["dataset"] for m in rows1},
                      key=lambda d: ds_order.get(d, 9))
    lines = [
        "# x10_mrh — honest MultiRocket / Hydra + x2-x9 fixes (EXPLORATORY)",
        "Spec: experiments/specs/x10_multirocket_hydra.md. aeon 1.6.0: "
        "MultiRocket(n_kernels=6250, max_dilations_per_kernel=32, "
        "n_features_per_kernel=4, normalise=False) d=49728 (any C,L); "
        "HydraTransformer(n_kernels=8, n_groups=g, max_num_channels=8, "
        "output_type=numpy) d=10240/20480 (L=200), 8192/16384 (L=128) for "
        "g=128/256; Hydra extracts base+diff natively; MRH = MR + HY(best g).",
        "Offline seed 0, lambda on VAL (logspace(-6,7,27)), test reporting "
        "only; Head A = exact ridge (dual n<d, primal otherwise); Head B = "
        "standardised -> block-seeded Gaussian ReLU lift -> ridge. Baselines "
        "(val/test): GrabMyo 72.77/73.11 (x4 Q4); WISDM 81.11/81.59 (x2 P6). "
        "Stage 2 = x9 protocol (task-0 fit, frozen standardisation, per-task "
        "exact GCV, orders 0-4, seed 0) for Stage-1 configs above baseline "
        "VAL; val = final-head val, test = mean final acc over orders.",
        "",
        "Stage 1 (best config per extractor by VAL):",
        "| stage | dataset | extractor | norm | env | extras | head | d | val | test | lambda (edge) | time |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for dataset in datasets:
        for m in _best_rows_by_extractor(rows1, dataset):
            lines.append(
                f"| 1 | {m['dataset']} | {m['extractor']} | {m['norm']} | "
                f"{int(bool(m['env']))} | {int(bool(m['extras']))} | "
                f"{m['head']} | {m['d']} | {m['val_acc']:.2f} | "
                f"{m['test_acc']:.2f} | {_fmt_lam(m)} | "
                f"{m['time_sec']['total']:.0f}s |")
    for dataset in datasets:
        parts = []
        for extractor in EXTRACTORS:
            vals = []
            for norm in NORMS:
                for env in ENV_OPTS:
                    hit = [m for m in rows1 if m["dataset"] == dataset
                           and m["extractor"] == extractor and not m["extras"]
                           and m["head"] == "A" and m["norm"] == norm
                           and bool(m["env"]) == env]
                    vals.append(f"{hit[0]['val_acc']:.1f}" if hit else "-")
            parts.append(f"{extractor} " + "/".join(vals))
        lines.append(f"VAL sweep {dataset} (tscil-off/tscil-on/ident-off/"
                     f"ident-on, Head A): " + "; ".join(parts) + ".")
    lines.append("")
    if rows2:
        lines.append("Stage 2 (incremental, per-task GCV lambda):")
        lines.append("| stage | dataset | extractor | norm | env | extras | head | d | val | test | lambda (edge) | time |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        keys = []
        for m in rows2:
            k = (m["dataset"], m["extractor"], m["norm"], m["env"],
                 m["extras"], m["head"])
            if k not in keys:
                keys.append(k)
        for k in keys:
            grp = [m for m in rows2 if (m["dataset"], m["extractor"], m["norm"],
                                        m["env"], m["extras"], m["head"]) == k]
            fin = np.array([m["final_acc"] for m in grp])
            val = np.array([m.get("val_acc_final", np.nan) for m in grp])
            lams = [x for m in grp for x in m["lambdas_per_task"]]
            lines.append(
                f"| 2 | {k[0]} | {k[1]} | {k[2]} | {int(bool(k[3]))} | "
                f"{int(bool(k[4]))} | {k[5]} | {grp[0]['d']} | "
                f"{np.nanmean(val):.2f} | {fin.mean():.2f} | "
                f"GCV {min(lams):.0e}-{max(lams):.0e} | "
                f"{np.sum([m['time_sec']['total'] for m in grp]) / max(1, grp[0]['workers']):.0f}s |")
        means = {}
        for m in rows2:
            means.setdefault(m["dataset"], []).append(m["final_acc"])
        lines.append("Stage-2 dataset means: " + "; ".join(
            f"{d} {np.mean(v):.2f}" for d, v in means.items()) +
            f" (TRACE grabmyo {TRACE_REF['grabmyo']:.2f}, "
            f"wisdm {TRACE_REF['wisdm']:.2f}).")
    else:
        lines.append("Stage 2: pending (runs only for Stage-1 configs above "
                     "the baseline VAL).")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return out


# --------------------------------------------------------------------------- #
# CLI / driver
# --------------------------------------------------------------------------- #
def parse_int_list(spec: str) -> list[int]:
    out: list[int] = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    if not out:
        raise ValueError(f"empty integer list {spec!r}")
    return sorted(set(out))


def _git_hash() -> tuple[str, bool]:
    import subprocess

    try:
        sha = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                             capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                               capture_output=True, text=True,
                               check=True).stdout.strip() != ""
        return sha, dirty
    except Exception:
        return "unknown", True


def _workers_for(dataset: str, extractor: str, cfg: dict) -> int:
    """Concurrency guard: MR/MRH on GrabMyo hold ~15-25 GB per worker."""
    n = int(cfg.get("workers", 1))
    if extractor in ("MR", "MRH"):
        return max(1, min(n, 5))
    return max(1, n)


def run_one(spec: dict, data=None) -> dict:
    if spec["stage"] == 1:
        return run_stage1(spec, data=data)
    return run_incremental(spec, data=data)


def _run_batch(specs, cfg, data=None, on_done=None):
    """Run a batch (forked workers for >1 non-dry spec); return metrics rows.

    ``on_done`` is called after every completed run so the caller can refresh
    the report after each run (spec x10: report updated after each run).
    """
    if not specs:
        return []
    if cfg["dry_run"] or len(specs) == 1:
        out = []
        for s in specs:
            try:
                out.append(run_one(s, data))
            except Exception:
                traceback.print_exc()
                print(f"[x10] FAILED {s.get('run_id', '')}", flush=True)
            if on_done is not None:
                on_done()
        return out
    workers = min(len(specs), int(cfg["workers"]))
    ctx = mp.get_context("fork")
    out = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        futs = {ex.submit(run_one, s, None): s for s in specs}
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                out.append(fut.result())
            except Exception:
                traceback.print_exc()
                print(f"[x10] FAILED stage{s['stage']} {s.get('dataset')}/"
                      f"{s.get('extractor')} {s.get('norm')}/env{s.get('env')}/"
                      f"{s.get('head')}/o{s.get('order_idx')}", flush=True)
            if on_done is not None:
                on_done()
    return out


def run_stage1_driver(cfg: dict, datasets, extractors, report: str | None):
    """Stage 1: GrabMyo first, then WISDM; per extractor the norm x env sweep."""
    for dataset in datasets:
        print(f"[x10] stage1 {dataset}: loading data", flush=True)
        _DATA[dataset] = load_dataset(dataset)
        for extractor in extractors:
            mrh_groups = "HY128"
            if extractor == "MRH":
                hy = [m for m in load_stage(cfg["results_dir"], 1, cfg["dry_run"])
                      if m["dataset"] == dataset
                      and m["extractor"] in ("HY128", "HY256")]
                if hy:
                    hy.sort(key=lambda m: (m["val_acc"],
                                           m["extractor"] == "HY256"))
                    mrh_groups = hy[-1]["extractor"]
                    print(f"[x10] {dataset}: MRH uses best Hydra groups = "
                          f"{mrh_groups} (val)", flush=True)
                else:
                    print(f"[x10] {dataset}: no HY results yet, MRH uses "
                          f"HY128", flush=True)
            specs = [stage1_spec(cfg, dataset, extractor, norm, env, False, "A",
                                 mrh_groups)
                     for norm in NORMS for env in ENV_OPTS]
            w = _workers_for(dataset, extractor, cfg)
            print(f"[x10] stage1 {dataset}/{extractor}: {len(specs)} Head-A "
                  f"variants, workers={w}", flush=True)
            _run_batch(specs, {**cfg, "workers": w}, _DATA[dataset],
                       on_done=(lambda: write_report(cfg["results_dir"], report,
                                                     dry=cfg["dry_run"]))
                       if report else None)
            rows = [m for m in load_stage(cfg["results_dir"], 1, cfg["dry_run"])
                    if m["dataset"] == dataset]
            try:
                best = pick_variant(rows, dataset, extractor)
            except ValueError:
                continue
            ex_specs = [stage1_spec(cfg, dataset, extractor, best["norm"],
                                    best["env"], True, h, mrh_groups)
                        for h in ("A", "B20k")]
            print(f"[x10] stage1 {dataset}/{extractor}: picked "
                  f"{best['norm']}/env{int(best['env'])} "
                  f"val={best['val_acc']:.2f} -> extras A + B20k", flush=True)
            _run_batch(ex_specs, {**cfg, "workers": 2}, _DATA[dataset],
                       on_done=(lambda: write_report(cfg["results_dir"], report,
                                                     dry=cfg["dry_run"]))
                       if report else None)
        rows = [m for m in load_stage(cfg["results_dir"], 1, cfg["dry_run"])
                if m["dataset"] == dataset]
        if rows:
            best = pick_best(rows, dataset)
            spec40 = stage1_spec(cfg, dataset, best["extractor"], best["norm"],
                                 best["env"], best["extras"], "B40k",
                                 best["mrh_groups"])
            print(f"[x10] stage1 {dataset}: best config = {best['extractor']}/"
                  f"{best['norm']}/env{int(best['env'])}/extras"
                  f"{int(best['extras'])}/{best['head']} val={best['val_acc']:.2f}"
                  f" -> B40k", flush=True)
            _run_batch([spec40], {**cfg, "workers": 1}, _DATA[dataset],
                       on_done=(lambda: write_report(cfg["results_dir"], report,
                                                     dry=cfg["dry_run"]))
                       if report else None)
        del _DATA[dataset]
        gc.collect()


def run_stage2_driver(cfg: dict, datasets, orders, report: str | None,
                      only: list[str] | None, max_configs: int):
    """Stage 2: qualifying configs, orders in parallel (one config at a time)."""
    rows1 = load_stage(cfg["results_dir"], 1, cfg["dry_run"])
    configs = qualifying_configs(rows1, datasets)
    if cfg["dry_run"] or not configs:
        # smoke mode / nothing qualifies: one config per dataset, best by val
        if cfg["dry_run"]:
            configs = []
            for dataset in datasets:
                best = pick_best(rows1, dataset)
                configs.append({
                    "dataset": dataset, "extractor": best["extractor"],
                    "norm": best["norm"], "env": best["env"],
                    "extras": best["extras"], "head": best["head"],
                    "mrh_groups": best["mrh_groups"],
                    "val_acc": best["val_acc"]})
    if only:
        allowed = set(only)
        configs = [c for c in configs
                   if stage1_run_id(c["dataset"], c["extractor"], c["norm"],
                                    c["env"], c["extras"], c["head"]) in allowed]
    configs.sort(key=lambda c: {"grabmyo": 0, "wisdm": 1}.get(c["dataset"], 9))
    configs = configs[:max_configs]
    print(f"[x10] stage2 configs ({len(configs)}): "
          + ", ".join(stage1_run_id(c["dataset"], c["extractor"], c["norm"],
                                     c["env"], c["extras"], c["head"])
                      for c in configs), flush=True)
    for c in configs:
        dataset = c["dataset"]
        if dataset not in _DATA:
            print(f"[x10] stage2 {dataset}: loading data", flush=True)
            _DATA[dataset] = load_dataset(dataset)
        specs = [stage2_spec(cfg, c, o) for o in orders]
        _run_batch(specs, {**cfg, "workers": _workers_for(
            dataset, c["extractor"], cfg)}, _DATA[dataset],
            on_done=(lambda: write_report(cfg["results_dir"], report,
                                          dry=cfg["dry_run"]))
            if report else None)
        del _DATA[dataset]
        gc.collect()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stage", choices=("1", "2", "all"), default="all")
    p.add_argument("--datasets", default="grabmyo,wisdm",
                   help="order matters: GrabMyo first (spec)")
    p.add_argument("--extractors", default=",".join(EXTRACTORS))
    p.add_argument("--workers", type=int, default=4,
                   help="concurrent independent runs (processes)")
    p.add_argument("--threads", type=int, default=1,
                   help="BLAS/numba threads per worker (workers*threads <= 16)")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--orders", default="0-4", help="Stage-2 orders")
    p.add_argument("--stage2-only", default=None,
                   help="comma-separated Stage-1 config ids to run in Stage 2")
    p.add_argument("--stage2-max-configs", type=int, default=8)
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    p.add_argument("--report", default=str(REPO_ROOT / "experiments" / "reports"
                                            / "x10_report.md"))
    p.add_argument("--dry-run", action="store_true",
                   help="tiny kernels/lift, subsampled data, order 0")
    return p


def main(argv=None) -> list[dict]:
    args = build_parser().parse_args(argv)
    if args.threads < 1 or args.workers < 1:
        raise SystemExit("--threads and --workers must be >= 1")
    if args.workers * args.threads > 16:
        raise SystemExit("workers*threads must be <= 16 (spec x10 cap)")
    if args.seed != SEED:
        raise SystemExit(f"spec x10_multirocket_hydra fixes seed {SEED}")
    for var in THREAD_ENV_VARS:
        os.environ[var] = str(args.threads)

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    for d in datasets:
        if d not in DATASETS:
            raise SystemExit(f"unknown dataset {d!r}")
    extractors = [e.strip() for e in args.extractors.split(",") if e.strip()]
    for e in extractors:
        if e not in EXTRACTORS:
            raise SystemExit(f"unknown extractor {e!r}")

    import aeon

    cfg = {
        "dry_run": bool(args.dry_run),
        "threads": int(args.threads),
        "workers": int(args.workers),
        "results_dir": str(Path(args.results_dir).resolve()),
        "scale": dict(SCALE_DRY if args.dry_run else SCALE_FULL),
        "aeon_version": getattr(aeon, "__version__", "unknown"),
        "git_hash": _git_hash()[0],
        "git_dirty": _git_hash()[1],
    }
    orders = [0] if args.dry_run else parse_int_list(args.orders)
    print(f"[x10] stage={args.stage} datasets={datasets} extractors={extractors} "
          f"workers={args.workers} threads={args.threads} dry_run={args.dry_run} "
          f"scale={cfg['scale']} aeon={cfg['aeon_version']}", flush=True)

    if args.stage in ("1", "all"):
        run_stage1_driver(cfg, datasets, extractors,
                          None if args.dry_run else args.report)
    if args.stage in ("2", "all"):
        run_stage2_driver(cfg, datasets, orders,
                          None if args.dry_run else args.report,
                          None if not args.stage2_only
                          else [s.strip() for s in args.stage2_only.split(",")],
                          args.stage2_max_configs)
    print("[x10] done", flush=True)
    return []


if __name__ == "__main__":
    main()
