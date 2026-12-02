"""Spec x9_gcv: exemplar-free lambda re-selection by exact GCV (EXPLORATORY).

Method identical to x6's EnvCov-Lift (imported from ``src/x6_incremental.py``:
same features, task-0 input-norm choice, task-0 standardisation, seeded
Gaussian ReLU lift, exact recursive ridge) except that the ridge lambda is
re-chosen after **every** task by generalised cross-validation computed exactly
from the recursive sufficient statistics, with no stored data:

    G = sum phi phi^T   (d' x d', d' = M + 1 bias column)
    C = sum phi y^T     (d' x K_seen)
    n = number of fit samples, tr(S) = n for one-hot targets

With ``G = U diag(s) U^T`` and ``B = U^T C``:

    W(lambda)  = U diag(1 / (s + lambda)) B
    RSS(lambda) = tr(S) - sum_ik B_ik^2 (2/(s_i+lambda) - s_i/(s_i+lambda)^2)
    df(lambda)  = sum_i s_i / (s_i + lambda)
    GCV(lambda) = n * RSS(lambda) / (n - df(lambda))^2

``lambda_t = argmin GCV`` over ``logspace(-3, 7, 41)``.  Because the cut-off
depends on the task index but the solve uses all data seen so far, the head
after task t is still exactly the joint ridge solution on all data seen so far
at that lambda (verified in tests/test_x9.py): no parameter overwriting and
therefore no forgetting introduced by the lambda schedule.  Only fit statistics
enter the criterion (no val, no test).

In addition to the x6 method ("lift"), spec x9 asks for an informational C1
head (n1_main MiniRocket features fitted on task-0 fit data) with the same GCV
lambda schedule, on the same datasets/orders.

CLI:
    uv run python -m src.x9_gcv --datasets wisdm,grabmyo --methods lift,c1 \
        --orders 0-4 --seed 0 --threads 8 [--dry-run]

Thread caps must be set before numpy/LAPACK/numba are imported, so only stdlib
is imported at module level and ``--threads`` is pre-parsed from sys.argv.
"""

from __future__ import annotations

import argparse
import fcntl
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

from src import features  # noqa: E402
from src import x2_probe as x2  # noqa: E402
from src import x3_wide_lift as x3  # noqa: E402
from src import x6_incremental as x6  # noqa: E402
from src.head import (  # noqa: E402
    RecursiveRidge,
    accuracy,
    add_bias,
    select_lambda,
    standardize_apply,
    standardize_fit,
)
from src.run_n1 import memory_mib, split_indices  # noqa: E402
from src.tscil_data import (  # noqa: E402
    DATASETS,
    class_order,
    load_dataset,
    task_classes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

EXP_ID = "x9_gcv"
SEED = 0
MINI_KERNELS = 10_000
LIFT_M = 20_000
METHODS = ("lift", "c1")
GCV_GRID = np.logspace(-3, 7, 41)
# x6's grid, kept for the informational ORACLE lambda so x6/x9 are comparable
ORACLE_GRID = np.logspace(-3, 7, 21)
N_CLASSES_PER_TASK = 2
TRACE_REF = {"wisdm": 80.02, "grabmyo": 82.46}

SCALE_DRY = {"mini": 600, "lift_m": 800}
SCALE_FULL = {"mini": MINI_KERNELS, "lift_m": LIFT_M}
DRY_FIT, DRY_VAL, DRY_TEST = 200, 100, 200


# --------------------------------------------------------------------------- #
# exact GCV from the recursive sufficient statistics
# --------------------------------------------------------------------------- #
def gcv_curves(head: RecursiveRidge, grid) -> dict:
    r"""RSS, df and GCV for every lambda from one eigendecomposition of G.

    ``head`` carries ``G = sum phi phi^T``, ``C = sum phi y^T`` and the number
    of fit samples ``n``; ``tr(S) = n`` for one-hot targets, so RSS is computed
    in closed form without storing any data.

    The spec's formula is evaluated in its algebraically identical, numerically
    stable form.  With ``s_i > 0``, ``B = U^T C`` and ``<u_i, y_k>^2 = B_ik^2/s_i``:

        RSS(lambda) = RSS_0 + sum_ik B_ik^2 lambda^2 / (s_i (s_i+lambda)^2)
        n - df(lambda) = (n - rank) + sum_i lambda / (s_i + lambda)

    where ``RSS_0 = n - sum_ik B_ik^2/s_i`` is the residual outside the feature
    span (>= 0, clipped for round-off) and ``rank = #\{s_i > 0\}``.  Writing
    ``tr(S) - sum_ik B_ik^2 (2/(s_i+lambda) - s_i/(s_i+lambda)^2)`` directly
    subtracts two O(n) quantities to get an O(n * lambda^2 / s^2) residual, so
    in float64 its result at small lambda is round-off (this produces spurious
    GCV minima at the grid edge when n < d and the fit interpolates).
    """
    grid = np.asarray(grid, dtype=np.float64).reshape(-1)
    n = int(head.n_samples)
    assert grid.size > 0 and (grid > 0).all(), "bad lambda grid"
    assert n > 1 and head.n_seen > 0 and head.G.shape == (head.d, head.d)

    S, U = np.linalg.eigh(head.G)
    assert S.shape == (head.d,) and U.shape == (head.d, head.d)
    B = U.T @ head.C
    curves = _curves_from_spectrum(S, B, n, grid)
    return {"S": S, "U": U, "B": B, **curves, "n": n}


def _curves_from_spectrum(S: np.ndarray, B: np.ndarray, n: int,
                         grid) -> dict:
    r"""Stable RSS / df / GCV from any eigensystem of ``G`` (primal or dual).

    ``S`` are the eigenvalues of ``G`` and ``B = U^T C``.  See
    :func:`gcv_curves` for the algebra.
    """
    grid = np.asarray(grid, dtype=np.float64).reshape(-1)
    assert S.ndim == 1 and B.ndim == 2 and B.shape[0] == S.size
    assert n > 1 and grid.size > 0 and (grid > 0).all()
    B2 = B * B

    smax = float(S.max())
    assert smax > 0.0
    pos = S > smax * 1e-10  # numerical null space (round-off eigenvalues)
    Sp = np.asarray(S[pos], dtype=np.float64)
    B2p = B2[pos]
    rank = int(Sp.size)
    assert rank > 0

    # residual outside the (numerical) feature span, accumulated in longdouble
    off = np.longdouble(n) - np.sum(
        B2p.astype(np.longdouble) / Sp.astype(np.longdouble)[:, None])
    rss0 = max(float(off), 0.0)

    rss = np.empty(grid.size, dtype=np.float64)
    gap = np.empty(grid.size, dtype=np.float64)  # n - df
    for i, lam in enumerate(grid):
        inv = 1.0 / (Sp + lam)
        scale = (lam * lam * inv * inv / Sp)[:, None]
        rss[i] = rss0 + float(np.sum(B2p * scale))
        gap[i] = float(n - rank) + float(np.sum(lam * inv))
    assert np.isfinite(rss).all() and (rss >= 0.0).all()
    assert np.isfinite(gap).all() and (gap > 0.0).all()
    df = float(n) - gap
    gcv = float(n) * rss / gap ** 2
    assert np.isfinite(gcv).all()
    return {"rss": rss, "df": df, "gcv": gcv}


def solve_from_decomp(S: np.ndarray, U: np.ndarray, B: np.ndarray,
                      lam: float) -> np.ndarray:
    """``W = U diag(1/(s+lam)) B`` from a retained eigendecomposition."""
    lam = float(lam)
    assert lam > 0 and S.shape == (U.shape[0],) and B.shape[0] == U.shape[0]
    W = U @ (B / (S + lam)[:, None])
    assert W.shape == (U.shape[0], B.shape[1]) and np.isfinite(W).all()
    return W


def gcv_solve(head: RecursiveRidge, grid, keep_decomp: bool = False):
    """Choose lambda by GCV and solve; optionally retain (S, U, B)."""
    cur = gcv_curves(head, grid)
    idx = int(np.argmin(cur["gcv"]))
    lam = float(np.asarray(grid, dtype=np.float64)[idx])
    W = solve_from_decomp(cur["S"], cur["U"], cur["B"], lam)
    diag = {
        "lambda": lam,
        "lambda_idx": idx,
        "gcv_min": float(cur["gcv"][idx]),
        "rss": float(cur["rss"][idx]),
        "df": float(cur["df"][idx]),
        "n": int(cur["n"]),
        "n_seen": int(head.n_seen),
        "estimator": "primal",
    }
    decomp = ({"kind": "primal", "S": cur["S"], "U": cur["U"],
               "B": cur["B"]} if keep_decomp else None)
    return lam, W, diag, decomp


def dual_curves(Phi: np.ndarray, labels: np.ndarray, n_classes_seen: int,
                grid) -> dict:
    """RSS / df / GCV from the n x n sample-space eigensystem (``n <= d``).

    ``G = Phi^T Phi`` (d x d) and ``K = Phi Phi^T`` (n x n) share the nonzero
    spectrum ``s``; with ``K = V diag(s) V^T`` and ``U = Phi^T V diag(s)^-1/2``
    (rows of ``Phi`` in the span of ``V``), one-hot targets give

        B = U^T C = diag(s)^1/2 V^T Y,
        W(lambda) = U diag(1/(s+lambda)) B
                  = Phi^T V diag(1/(s+lambda)) V^T Y,

    i.e. the same RSS / df / GCV as :func:`gcv_curves`, computed from an
    ``n x n`` instead of a ``d x d`` eigendecomposition.  For d = 20001 and
    n < d this is the dominant cost saving of a run (identical arithmetic
    result up to float64 rounding; tested in tests/test_x9.py).
    """
    Phi = np.asarray(Phi, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    grid = np.asarray(grid, dtype=np.float64).reshape(-1)
    n, d = Phi.shape
    assert Phi.ndim == 2 and labels.shape == (n,) and n > 1 and n <= d
    assert labels.min() >= 0 and labels.max() < n_classes_seen
    Y = x6.one_hot(labels, int(n_classes_seen))

    K = Phi @ Phi.T
    s, V = np.linalg.eigh(K)
    assert s.shape == (n,) and V.shape == (n, n)
    smax = float(s.max())
    assert smax > 0.0
    pos = s > smax * 1e-10
    Sp = np.asarray(s[pos], dtype=np.float64)
    Vp = np.asarray(V[:, pos], dtype=np.float64)
    Gv = Vp.T @ Y                      # (rank x K)
    B = np.sqrt(Sp)[:, None] * Gv      # U^T C, (rank x K)
    curves = _curves_from_spectrum(Sp, B, n, grid)
    return {**curves, "Sp": Sp, "Vp": Vp, "Gv": Gv, "n": n,
            "rank": int(Sp.size)}


def gcv_from_samples(Phi: np.ndarray, labels: np.ndarray, n_classes_seen: int,
                     grid, keep_decomp: bool = False):
    """Choose lambda by GCV from the dual eigensystem and solve."""
    grid = np.asarray(grid, dtype=np.float64).reshape(-1)
    cur = dual_curves(Phi, labels, n_classes_seen, grid)
    idx = int(np.argmin(cur["gcv"]))
    lam = float(grid[idx])
    Phi = np.asarray(Phi, dtype=np.float64)
    W = _solve_dual(Phi, cur["Vp"], cur["Gv"], cur["Sp"], lam)
    diag = {
        "lambda": lam,
        "lambda_idx": idx,
        "gcv_min": float(cur["gcv"][idx]),
        "rss": float(cur["rss"][idx]),
        "df": float(cur["df"][idx]),
        "n": int(cur["n"]),
        "n_seen": int(n_classes_seen),
        "estimator": "dual",
        "rank": int(cur["rank"]),
    }
    decomp = ({"kind": "dual", "Phi": Phi, "Vp": cur["Vp"],
               "Gv": cur["Gv"], "Sp": cur["Sp"]} if keep_decomp else None)
    return lam, W, diag, decomp


def _solve_dual(Phi: np.ndarray, Vp: np.ndarray, Gv: np.ndarray,
                Sp: np.ndarray, lam: float) -> np.ndarray:
    """``Phi^T V diag(1/(s+lam)) V^T Y`` from a retained dual decomposition."""
    lam = float(lam)
    assert lam > 0 and Sp.shape == (Vp.shape[1],) and Gv.shape[0] == Sp.size
    coef = Vp @ (Gv / (Sp + lam)[:, None])
    W = Phi.T @ coef
    assert W.shape == (Phi.shape[1], Gv.shape[1]) and np.isfinite(W).all()
    return W


def solution_from_decomp(decomp: dict, lam: float) -> np.ndarray:
    """``W(lambda)`` from a retained primal or dual decomposition."""
    kind = decomp["kind"]
    if kind == "primal":
        return solve_from_decomp(decomp["S"], decomp["U"], decomp["B"], lam)
    assert kind == "dual"
    return _solve_dual(decomp["Phi"], decomp["Vp"], decomp["Gv"],
                       decomp["Sp"], lam)


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #
def _append_results_jsonl(metrics: dict) -> None:
    """One JSON line per run in experiments/results.jsonl (flock-protected)."""
    path = REPO_ROOT / "experiments" / "results.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({
        "run_id": metrics["run_id"],
        "exp_id": EXP_ID,
        "timestamp": metrics["timestamp"],
        "gpu": None,
        "models": {"impl": "opencode-go/deepseek-v4.1-flash#high", "review": None},
        "params": {"dataset": metrics["dataset"], "method": metrics["method"],
                   "order_idx": metrics["order_idx"], "seed": metrics["seed"],
                   "input_norm": metrics["input_norm"], "m": metrics["m"],
                   "n_kernels": metrics["n_kernels"],
                   "threads": metrics["threads"]},
        "metrics": {"final_acc": metrics["final_acc"],
                    "avg_inc_acc": metrics["avg_inc_acc"],
                    "avg_forgetting": metrics["avg_forgetting"],
                    "lambdas_per_task": metrics["lambdas_per_task"],
                    "oracle_lambda": metrics["oracle_lambda"],
                    "oracle_final_acc": metrics["oracle_final_acc"]},
        "duration_sec": metrics["time_sec"]["total"],
        "status": "ok",
        "notes": "dry_run" if metrics["dry_run"] else "x9_gcv",
    })
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(line + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _c1_blocks(tr, mean, std, X_fit, X_val, X_tst):
    """Pre-bias n1_main C1 features standardised with the frozen task-0 stats."""
    P_fit = features.transform(tr, X_fit)
    P_val = features.transform(tr, X_val)
    P_tst = features.transform(tr, X_tst)
    return (standardize_apply(P_fit, mean, std),
            standardize_apply(P_val, mean, std),
            standardize_apply(P_tst, mean, std))


def run_protocol(dataset: str, order_idx: int, seed: int, cfg: dict,
                 method: str = "lift", data=None) -> tuple[dict, dict]:
    """One (dataset, method, order, seed) cell; lambda re-chosen per task by GCV.

    Returns ``(metrics, debug)``; with ``cfg["debug"]`` the stacked lifted fit
    blocks and the final weights are returned for the joint-equivalence test.
    """
    t_start = time.perf_counter()
    dry = bool(cfg["dry_run"])
    m = int(cfg["scale"]["lift_m"])
    n_kernels = int(cfg["scale"]["mini"])
    assert method in METHODS and dataset in DATASETS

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

    # per-task stratified 80/10/10 split, identical rng consumption to n1_main / x6
    rng_split = np.random.default_rng(seed)
    fit_idx, early_idx, val_idx = [], [], []
    for classes in tasks:
        f, e, v = split_indices(y_tr, classes, rng_split)
        fit_idx.append(f)
        early_idx.append(e)
        val_idx.append(v)
    rng_sub = np.random.default_rng(seed)
    if dry:
        fit_idx = [x6._subsample(f, DRY_FIT, rng_sub) for f in fit_idx]
        val_idx = [x6._subsample(v, DRY_VAL, rng_sub) for v in val_idx]

    t_xform = 0.0
    norm_rows: list[dict] = []
    if method == "lift":
        # task-0 input-norm choice exactly as x6 (on task-0 val accuracy)
        pos_fit0 = pos_of_class[y_tr[fit_idx[0]]]
        pos_val0 = pos_of_class[y_tr[val_idx[0]]]
        best, norm_rows = x6.select_input_norm(
            dataset, X_tr[fit_idx[0]], X_tr[val_idx[0]], pos_fit0, pos_val0,
            n_seen[0], seed, cfg)
        norm = best["norm"]
        tr = best["tr"]
        mean, std = best["mean"], best["std"]
        d_raw = int(best["d_raw"])
        d = int(m)
        t_xform += float(sum(r["select_sec"] for r in norm_rows))
        print(f"[x9] {dataset} {method} o{order_idx} s{seed}: input_norm={norm} "
              f"d_raw={d_raw}", flush=True)
    else:
        # C1: n1_main fixed TSCIL input normalisation, MiniRocket on task-0 fit
        t0 = time.perf_counter()
        norm = "tscil"
        tr = features.make_transform("C1", seed, n_kernels, n_jobs=1)
        A0 = features.normalize_input(X_tr[fit_idx[0]], dataset)
        features.fit_transform(tr, A0)
        P0 = features.transform(tr, A0)
        mean, std = standardize_fit(P0)
        d = d_raw = int(P0.shape[1])
        t_xform += time.perf_counter() - t0
        print(f"[x9] {dataset} {method} o{order_idx} s{seed}: input_norm={norm} "
              f"d_raw={d_raw}", flush=True)

    d_prime = int(d) + 1
    head = RecursiveRidge(d_prime, n_classes)
    z_val: list[np.ndarray] = []
    z_test: list[np.ndarray] = []
    test_global: list[np.ndarray] = []
    acc_matrix = [[None] * len(tasks) for _ in tasks]
    acc_per_task: list[float] = []
    lambdas_per_task: list[float] = []
    gcv_per_task: list[dict] = []
    keep_blocks = bool(cfg.get("debug", False))
    fit_blocks: list[tuple[np.ndarray, np.ndarray]] = []
    t_head = 0.0
    t_gcv = 0.0
    decomp = None
    W_final = None

    # Exact GCV needs the spectrum of G (d' x d').  For n <= d' the nonzero
    # spectrum of G equals that of the n x n Gram K = Phi Phi^T, so use the
    # cheap dual eigensystem there and the primal G only once n > d'.
    n_fit_cum = [int(np.sum([f.size for f in fit_idx[:t + 1]]))
                 for t in range(len(tasks))]
    n_dual_max = max([n for n in n_fit_cum if n <= d_prime], default=0)
    Phi_dual = (np.empty((n_dual_max, d_prime), dtype=np.float64)
                if n_dual_max > 0 else None)
    labels_dual = (np.empty(n_dual_max, dtype=np.int64)
                   if n_dual_max > 0 else None)
    print(f"[x9] {dataset} {method} o{order_idx} s{seed}: "
          f"dual up to n={n_dual_max} of d'={d_prime} "
          f"({sum(n <= d_prime for n in n_fit_cum)}/{len(tasks)} tasks)",
          flush=True)

    for t, classes in enumerate(tasks):
        t0 = time.perf_counter()
        mask = np.isin(y_te, classes)
        tst_idx = np.flatnonzero(mask)
        if dry:
            tst_idx = x6._subsample(tst_idx, DRY_TEST, rng_sub)
        if method == "lift":
            # exact x6 per-task lift: seeded R regenerated per task
            Xt = x3._input_norm(norm, X_te[tst_idx], dataset)
            if t == 0:
                F_fit = best.pop("L0f")
                F_val = best.pop("L0v")
                F_tst = x6.lift_features(
                    x6.raw_features(tr, Xt), mean, std,
                    x2.random_projection(d_raw, m, seed))
            else:
                R = x2.random_projection(d_raw, m, seed)
                Xf = x3._input_norm(norm, X_tr[fit_idx[t]], dataset)
                Xv = x3._input_norm(norm, X_tr[val_idx[t]], dataset)
                F_fit = x6.lift_features(x6.raw_features(tr, Xf), mean, std, R)
                F_val = x6.lift_features(x6.raw_features(tr, Xv), mean, std, R)
                F_tst = x6.lift_features(x6.raw_features(tr, Xt), mean, std, R)
                del R, Xf, Xv
            del Xt
        else:
            Xf = features.normalize_input(X_tr[fit_idx[t]], dataset)
            Xv = features.normalize_input(X_tr[val_idx[t]], dataset)
            Xt = features.normalize_input(X_te[tst_idx], dataset)
            F_fit, F_val, F_tst = _c1_blocks(tr, mean, std, Xf, Xv, Xt)
            del Xf, Xv, Xt
        Z_fit = add_bias(F_fit)
        Z_val_t = add_bias(F_val)
        Z_tst = add_bias(F_tst)
        del F_fit, F_val, F_tst

        labels = pos_of_class[y_tr[fit_idx[t]]]
        z_val.append(Z_val_t)
        z_test.append(Z_tst)
        test_global.append(pos_of_class[y_te[tst_idx]])
        if keep_blocks:
            fit_blocks.append((Z_fit, labels))
        t_xform += time.perf_counter() - t0

        t0 = time.perf_counter()
        head.update(Z_fit, labels, n_seen_after=n_seen[t])
        t_head += time.perf_counter() - t0

        t0 = time.perf_counter()
        last = t == len(tasks) - 1
        n_cum = n_fit_cum[t]
        if n_cum <= d_prime:
            # dual eigensystem: same nonzero spectrum, n x n instead of d' x d'
            assert Phi_dual is not None and labels_dual is not None
            start = n_fit_cum[t - 1] if t > 0 else 0
            assert Z_fit.shape[0] == n_cum - start
            Phi_dual[start:n_cum] = Z_fit
            labels_dual[start:n_cum] = labels
            lam, W, diag, decomp_t = gcv_from_samples(
                Phi_dual[:n_cum], labels_dual[:n_cum], n_seen[t], GCV_GRID,
                keep_decomp=last)
        else:
            lam, W, diag, decomp_t = gcv_solve(head, GCV_GRID, keep_decomp=last)
        del Z_fit
        t_gcv += time.perf_counter() - t0
        lambdas_per_task.append(float(lam))
        gcv_per_task.append(diag)
        if last:
            decomp = decomp_t
            W_final = W

        t0 = time.perf_counter()
        preds, targets = [], []
        for j in range(t + 1):
            preds.append(head.predict(z_test[j], W))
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
        print(f"[x9] {dataset} {method} o{order_idx} s{seed} t{t + 1}/{len(tasks)}: "
              f"seen={n_seen[t]} lambda={lam:.4g} gcv={diag['gcv_min']:.4g} "
              f"acc={acc_per_task[-1]:.2f} "
              f"final-mean={float(np.mean(acc_matrix[t][:t + 1])):.2f} "
              f"({time.perf_counter() - t0:.1f}s)", flush=True)

    # ORACLE lambda (informational, x6 grid): union of all tasks' val data under
    # the final head, reusing the final eigendecomposition.
    t0 = time.perf_counter()
    assert decomp is not None and W_final is not None
    Phi_val_all = np.vstack(z_val)
    y_val_all = np.concatenate([pos_of_class[y_tr[v]] for v in val_idx])
    Ws = [solution_from_decomp(decomp, float(l)) for l in ORACLE_GRID]
    accs = [accuracy(head.predict(Phi_val_all, W), y_val_all) for W in Ws]
    oracle_idx = select_lambda(accs, ORACLE_GRID)
    oracle_lambda = float(ORACLE_GRID[oracle_idx])
    W_oracle = Ws[oracle_idx]
    oracle_task_accs = [accuracy(head.predict(z_test[j], W_oracle), test_global[j])
                        for j in range(len(tasks))]
    oracle_final_acc = float(np.mean(oracle_task_accs))
    del Phi_val_all, Ws, W_oracle, decomp
    t_head += time.perf_counter() - t0

    last_row = acc_matrix[-1]
    final_acc = float(np.mean(last_row))
    forgetting = [
        max(acc_matrix[t][j] for t in range(j, len(tasks) - 1)) - last_row[j]
        for j in range(len(tasks) - 1)
    ]
    total = time.perf_counter() - t_start
    run_id = f"{dataset}_{method}_o{order_idx}_s{seed}" + ("_dry" if dry else "")
    param_bytes = features.transform_param_nbytes(tr)
    metrics = {
        "run_id": run_id,
        "exp_id": EXP_ID,
        "dataset": dataset,
        "method": method,
        "order_idx": order_idx,
        "class_order": order,
        "seed": seed,
        "dry_run": dry,
        "n_kernels": n_kernels,
        "m": int(d) if method == "lift" else 0,
        "d": int(d),
        "d_prime": d_prime,
        "d_raw": d_raw,
        "input_norm": norm,
        "norm_choice": norm_rows,
        "lambda_grid": [float(x) for x in GCV_GRID],
        "lambdas_per_task": [float(x) for x in lambdas_per_task],
        "lambda_final": float(lambdas_per_task[-1]),
        "gcv_per_task": gcv_per_task,
        "gcv_estimator_per_task": [d["estimator"] for d in gcv_per_task],
        "acc_per_task": [float(x) for x in acc_per_task],
        "acc_matrix": acc_matrix,
        "final_acc": final_acc,
        "avg_inc_acc": float(np.mean(acc_per_task)),
        "avg_forgetting": float(np.mean(forgetting)),
        "oracle_lambda": oracle_lambda,
        "oracle_lambda_grid": [float(x) for x in ORACLE_GRID],
        "oracle_final_acc": oracle_final_acc,
        "n_classes": n_classes,
        "n_tasks": len(tasks),
        "n_fit": [int(f.size) for f in fit_idx],
        "n_early_stop": [int(e.size) for e in early_idx],
        "n_val": [int(v.size) for v in val_idx],
        "n_test": [int(g.size) for g in test_global],
        "memory_mib": memory_mib(d, d_prime, n_classes, param_bytes),
        "lift_R_mib_fp64": float(d_raw * d * 8 / 2**20) if method == "lift" else 0.0,
        "time_sec": {
            "transform": float(t_xform),
            "head_updates": float(t_head),
            "gcv": float(t_gcv),
            "total": float(total),
        },
        "threads": int(cfg["threads"]),
        "threads_env": os.environ.get("OMP_NUM_THREADS"),
        "aeon_version": cfg["aeon_version"],
        "numpy_version": np.__version__,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "test_used_for_reporting_only": True,
        "gcv_from": "fit statistics only (G, C, n); no val/test",
    }
    assert np.isfinite([final_acc, metrics["avg_inc_acc"],
                        metrics["avg_forgetting"], oracle_final_acc]).all()
    debug = {}
    if keep_blocks:
        debug = {"W_final": W_final, "fit_blocks": fit_blocks,
                 "lambda_final": float(lambdas_per_task[-1]),
                 "d_prime": d_prime, "n_classes": n_classes,
                 "n_seen_after": n_seen}
    return metrics, debug


def run_one(dataset: str, method: str, order_idx: int, seed: int, cfg: dict,
            data=None) -> dict:
    """One cell; writes raw_x9/<dataset>_<method>_o<o>_s<s>/metrics.json."""
    dry = bool(cfg["dry_run"])
    run_id = f"{dataset}_{method}_o{order_idx}_s{seed}" + ("_dry" if dry else "")
    run_dir = Path(cfg["results_dir"]) / "raw_x9" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    assert dataset in DATASETS and method in METHODS

    metrics_path = run_dir / "metrics.json"
    if data is None and metrics_path.is_file():
        prev = json.loads(metrics_path.read_text())
        if (prev.get("dataset") == dataset
                and prev.get("method") == method
                and prev.get("order_idx") == order_idx
                and prev.get("seed") == seed
                and bool(prev.get("dry_run")) == dry
                and int(prev.get("n_kernels", -1)) == int(cfg["scale"]["mini"])
                and int(prev.get("m", -1)) == (int(cfg["scale"]["lift_m"])
                                               if method == "lift" else 0)):
            print(f"[x9] resume {run_id} (metrics.json present)", flush=True)
            return prev

    metrics, _ = run_protocol(dataset, order_idx, seed, cfg, method=method,
                              data=data)
    assert metrics["run_id"] == run_id
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    (run_dir / "config.json").write_text(json.dumps({
        "run_id": run_id,
        "dataset": dataset,
        "method": method,
        "order_idx": order_idx,
        "seed": seed,
        "dry_run": dry,
        "n_kernels": metrics["n_kernels"],
        "m": metrics["m"],
        "d": metrics["d"],
        "d_raw": metrics["d_raw"],
        "input_norm": metrics["input_norm"],
        "lambda_grid": metrics["lambda_grid"],
        "lambdas_per_task": metrics["lambdas_per_task"],
        "oracle_lambda_grid": metrics["oracle_lambda_grid"],
        "tasks": task_classes(dataset, class_order(dataset, order_idx), "all"),
        "n_fit": metrics["n_fit"],
        "n_val": metrics["n_val"],
        "n_test": metrics["n_test"],
        "threads": int(cfg["threads"]),
        "git_hash": cfg["git_hash"],
        "git_dirty": cfg["git_dirty"],
        "aeon_version": cfg["aeon_version"],
        "numpy_version": np.__version__,
        "split": "per-task stratified 80/10/10, np.random.default_rng(seed), "
                 "random_state unshared, as n1_main",
        "early_stop_used": False,  # ridge head has no iterative training
        "notes": "lambda re-chosen by exact GCV after every task "
                 "(logspace(-3,7,41)); bias column kept (state is (d+1)^2); "
                 "lift: no post-lift standardisation, R regenerated from seed; "
                 "c1: MiniRocket 10k fitted on task-0 fit data",
        "timestamp": metrics["timestamp"],
    }, indent=2) + "\n")
    _append_results_jsonl(metrics)
    return metrics


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def load_rows(results_dir: str | Path) -> list[dict]:
    """All non-dry raw_x9 metrics rows."""
    raw = Path(results_dir) / "raw_x9"
    rows = []
    if raw.is_dir():
        for mp in sorted(raw.glob("*/metrics.json")):
            m = json.loads(mp.read_text())
            if m.get("dry_run"):
                continue
            rows.append(m)
    return rows


def read_c1(dataset: str, results_dir: str | Path) -> float | None:
    """C1 final_acc_mean from results/agg/main.csv (n1_main aggregate)."""
    import csv

    path = Path(results_dir) / "agg" / "main.csv"
    if not path.is_file():
        return None
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("dataset") == dataset and row.get("cond") == "C1":
                return float(row["final_acc_mean"])
    return None


def x6_reference(dataset: str, results_dir: str | Path) -> tuple[float, int] | None:
    """Mean x6 final acc over the orders that have finished (seed 0, non-dry)."""
    raw = Path(results_dir) / "raw_x6"
    accs = []
    if raw.is_dir():
        for mp in sorted(raw.glob(f"{dataset}_o*_s*/metrics.json")):
            m = json.loads(mp.read_text())
            if (m.get("dry_run") or int(m.get("seed", -1)) != SEED
                    or int(m.get("order_idx", -1)) not in range(5)):
                continue
            accs.append(float(m["final_acc"]))
    if not accs:
        return None
    return float(np.mean(accs)), len(accs)


def _fmt_lambdas(lams) -> str:
    return ", ".join(f"{float(x):.4g}" for x in lams)


def write_report(results_dir: str | Path, path: str | Path) -> Path:
    """Rewrite the x9 markdown report from all raw_x9 metrics rows."""
    rows = load_rows(results_dir)
    ds_order = {"wisdm": 0, "grabmyo": 1}
    method_order = {m: i for i, m in enumerate(METHODS)}
    rows.sort(key=lambda m: (ds_order.get(m["dataset"], 9),
                             method_order.get(m.get("method"), 9),
                             int(m["order_idx"])))

    lines = [
        "# x9_gcv — exemplar-free lambda re-selection by exact GCV (EXPLORATORY)",
        "Spec: experiments/specs/x9_gcv.md. Protocol and features identical to x6 "
        "(EnvCov-Lift: MiniRocket 10k + classic EMG + cov-tangent -> task-0 "
        "standardisation -> Gaussian ReLU lift M=20000 -> exact recursive ridge); "
        "`lift` re-chooses lambda after every task by GCV from the fit sufficient "
        "statistics only (logspace(-3,7,41), no val/test). `c1` = n1_main C1 "
        "MiniRocket head with the same GCV schedule (informational). Seed 0, "
        "orders 0-4, 8 threads, 1 run at a time.",
        "",
        "| dataset | method | order | per-task lambdas | final acc | avg inc acc | forgetting |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in rows:
        lines.append(
            f"| {m['dataset']} | {m['method']} | {m['order_idx']} | "
            f"{_fmt_lambdas(m['lambdas_per_task'])} | {m['final_acc']:.2f} | "
            f"{m['avg_inc_acc']:.2f} | {m['avg_forgetting']:.2f} |"
        )
    lines.append("")
    lines.append("| dataset | method | mean final acc | SD (orders) | x6 | C1 (n1_main) | TRACE |")
    lines.append("|---|---|---|---|---|---|---|")
    keys = []
    for m in rows:
        key = (m["dataset"], m["method"])
        if key not in keys:
            keys.append(key)
    keys.sort(key=lambda k: (ds_order.get(k[0], 9), method_order.get(k[1], 9)))
    for dataset, method in keys:
        accs = np.array([m["final_acc"] for m in rows
                         if m["dataset"] == dataset and m["method"] == method])
        mean = float(accs.mean())
        sd = float(np.std(accs, ddof=1)) if accs.size > 1 else float("nan")
        x6 = x6_reference(dataset, results_dir)
        x6_txt = "n/a" if x6 is None else f"{x6[0]:.2f} (n={x6[1]})"
        c1 = read_c1(dataset, results_dir)
        lines.append(
            f"| {dataset} | {method} | {mean:.2f} | {sd:.2f} | {x6_txt} | "
            f"{'n/a' if c1 is None else f'{c1:.2f}'} | "
            f"{TRACE_REF.get(dataset, float('nan')):.2f} |"
        )
    lines.append("")
    lines.append("x6 = mean over finished raw_x6 runs (seed 0, orders 0-4) at report "
                 "time; C1 from results/agg/main.csv (25 runs); TRACE = reported in "
                 "[TRACE]. Test set used for reporting only; ORACLE lambda (x6 grid, "
                 "val of all tasks under the final head) is in metrics.json.")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return out


# --------------------------------------------------------------------------- #
# CLI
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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--datasets", default="wisdm,grabmyo")
    p.add_argument("--methods", default="lift,c1",
                   help="lift (x6 features + GCV) and/or c1 (n1_main C1 + GCV)")
    p.add_argument("--orders", default="0-4", help="e.g. 0-4 or 0,2,4")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--threads", type=int, default=8,
                   help="BLAS / numba threads (spec x9: max 8)")
    p.add_argument("--n-kernels", type=int, default=MINI_KERNELS)
    p.add_argument("--lift-m", type=int, default=LIFT_M)
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    p.add_argument("--report", default=str(REPO_ROOT / "experiments" / "reports"
                                            / "x9_report.md"))
    p.add_argument("--dry-run", action="store_true",
                   help="order 0, 600 kernels, M=800, per-task "
                        "200 fit / 100 val / 200 test samples")
    return p


def main(argv=None) -> list[dict]:
    args = build_parser().parse_args(argv)
    if not 1 <= args.threads <= 8:
        raise SystemExit("--threads must be in 1..8 (spec x9 cap)")
    if args.seed != SEED:
        raise SystemExit(f"spec x9_gcv fixes seed {SEED}")
    if not args.dry_run:
        if args.n_kernels != MINI_KERNELS:
            raise SystemExit(f"spec fixes {MINI_KERNELS} MiniRocket kernels")
        if args.lift_m != LIFT_M:
            raise SystemExit(f"spec fixes M = {LIFT_M}")
    for var in THREAD_ENV_VARS:
        os.environ[var] = str(args.threads)

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for d in datasets:
        if d not in DATASETS:
            raise SystemExit(f"unknown dataset {d!r}")
    for meth in methods:
        if meth not in METHODS:
            raise SystemExit(f"unknown method {meth!r}")
    orders = [0] if args.dry_run else parse_int_list(args.orders)

    import aeon

    cfg = {
        "dry_run": bool(args.dry_run),
        "threads": int(args.threads),
        "results_dir": str(Path(args.results_dir).resolve()),
        "scale": dict(SCALE_DRY if args.dry_run else SCALE_FULL),
        "aeon_version": getattr(aeon, "__version__", "unknown"),
        "git_hash": _git_hash()[0],
        "git_dirty": _git_hash()[1],
    }
    print(f"[x9] datasets={datasets} methods={methods} orders={orders} "
          f"seed={args.seed} threads={args.threads} dry_run={args.dry_run} "
          f"scale={cfg['scale']} aeon={cfg['aeon_version']}", flush=True)

    results: list[dict] = []
    for method in methods:
        for dataset in datasets:
            for order_idx in orders:
                metrics = run_one(dataset, method, order_idx, args.seed, cfg)
                results.append(metrics)
                print(f"[x9] {metrics['run_id']}: "
                      f"lambdas={_fmt_lambdas(metrics['lambdas_per_task'])} "
                      f"final_acc={metrics['final_acc']:.2f} "
                      f"avg_inc={metrics['avg_inc_acc']:.2f} "
                      f"forget={metrics['avg_forgetting']:.2f} "
                      f"oracle={metrics['oracle_final_acc']:.2f} "
                      f"total={metrics['time_sec']['total']:.0f}s", flush=True)
                if not args.dry_run:
                    path = write_report(cfg["results_dir"], args.report)
                    print(f"[x9] wrote {path}", flush=True)
    return results


def _git_hash() -> tuple[str, bool]:
    import subprocess

    try:
        sha = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                               capture_output=True, text=True,
                               check=True).stdout.strip() != ""
        return sha, dirty
    except Exception:
        return "unknown", True


if __name__ == "__main__":
    main()
