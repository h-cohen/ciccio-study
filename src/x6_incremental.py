"""Spec x6_incremental: the best exploratory recipe under the n1_main protocol.

Method "EnvCov-Lift" (all parts data-free or fitted on task 0 only):
    1. Input ``[x, |x|, env]`` channels (env = centered moving average of |x|,
       window 8, edge-replicated).  Input normalisation is chosen per run
       between the TSCIL per-sample norm and identity by **task-0 val**
       accuracy (legitimate: task-0 data only).
    2. Features: multivariate MiniRocket 10k fitted on the task-0 fit data only,
       plus per-channel classic EMG features and channel-covariance tangent
       features (x4 Q2+Q3, data free).  Reused from ``src/x4_grabmyo.py``.
    3. Standardisation with the task-0 fit statistics (frozen).
    4. Fixed Gaussian lift R ~ N(0, 1/d) (seeded, shared by all splits) + ReLU,
       M = 20000.
    5. Exact recursive ridge on the lifted features (``src/head.py``,
       ``RecursiveRidge``) with label expansion, as n1_main.  Lambda chosen on
       task-0 val from logspace(-3, 7, 21), then frozen; ORACLE lambda (union of
       all tasks' val data under the final head) reported too.

Protocol identical to n1_main: TSCIL data, class order RandomState(1234+o),
2 classes per task, per-task stratified 80/10/10 split (fit / early / val,
early unused), test used for evaluation only, final accuracy = mean over tasks
of the last row of the accuracy matrix (A_T), avg incremental accuracy,
forgetting, memory (fp32/fp64), time.

Deviations, all documented in the run config:
    * the bias column of n1_main is kept, so the primal state is (M+1)^2, not
      exactly M^2 (3.2 GB float64 either way);
    * only the pre-lift features are standardised (spec step 3); unlike x3 the
      ReLU output is not standardised a second time;
    * the R matrix is regenerated from its seed per task instead of being
      retained (its size is reported separately, not counted in ``memory_mib``).

CLI:
    uv run python -m src.x6_incremental --datasets wisdm,grabmyo \
        --orders 0-4 --seed 0 --threads 8 [--dry-run]

Thread caps must be set before numpy/LAPACK/numba are imported, so only stdlib
is imported at module level and ``--threads`` is pre-parsed from sys.argv.
"""

from __future__ import annotations

import argparse
import csv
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
from src import x1_offline as x1  # noqa: E402
from src import x2_probe as x2  # noqa: E402
from src import x3_wide_lift as x3  # noqa: E402
from src import x4_grabmyo as x4  # noqa: E402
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

EXP_ID = "x6_incremental"
SEED = 0
MINI_KERNELS = 10_000
LIFT_M = 20_000
NORMS = ("tscil", "identity")
LAMBDAS = np.logspace(-3, 7, 21)
N_CLASSES_PER_TASK = 2
TRACE_REF = {"wisdm": 80.02, "grabmyo": 82.46}

SCALE_DRY = {"mini": 600, "lift_m": 800}
SCALE_FULL = {"mini": MINI_KERNELS, "lift_m": LIFT_M}
DRY_FIT, DRY_VAL, DRY_TEST = 200, 100, 200


# --------------------------------------------------------------------------- #
# features (x4 Q2 + Q3 blocks + MiniRocket fitted on task-0 fit data only)
# --------------------------------------------------------------------------- #
def one_hot(labels: np.ndarray, n_seen: int) -> np.ndarray:
    """One-hot {0,1} targets in the global class index ordered by arrival."""
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    assert labels.size > 0 and labels.min() >= 0 and labels.max() < n_seen
    Y = np.zeros((labels.size, int(n_seen)), dtype=np.float64)
    Y[np.arange(labels.size), labels] = 1.0
    return Y


def raw_features(tr, A: np.ndarray) -> np.ndarray:
    """Unstandardised feature block: MiniRocket + classic EMG + covariance.

    ``A`` is already input-normalised ``(n, C, L)``; the MiniRocket transform
    ``tr`` is frozen (fitted on task-0 fit data only by the caller).
    """
    A = np.asarray(A, dtype=np.float32)
    assert A.ndim == 3 and A.shape[0] > 0 and np.isfinite(A).all()
    mini = x1.featurize([tr], x4.emg_channels(A))
    classic = x4.classic_emg_features(A)
    cov = x4.cov_tangent_features(A)
    P = np.hstack([mini, classic, cov]).astype(np.float64, copy=False)
    n_channels = A.shape[1]
    d_expected = mini.shape[1] + 8 * n_channels + n_channels * (n_channels + 1) // 2
    assert P.shape == (A.shape[0], d_expected), f"bad block {P.shape} != {d_expected}"
    assert np.isfinite(P).all()
    return P


def lift_features(P: np.ndarray, mean: np.ndarray, std: np.ndarray,
                  R: np.ndarray) -> np.ndarray:
    """Frozen task-0 standardisation -> fixed Gaussian lift -> ReLU (no bias)."""
    P = np.asarray(P, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    assert P.ndim == 2 and R.ndim == 2 and R.shape[0] == P.shape[1]
    Z = standardize_apply(P, mean, std)
    L = np.maximum(Z @ R, 0.0)
    assert L.shape == (P.shape[0], R.shape[1])
    assert np.isfinite(L).all() and (L >= 0.0).all()
    return L


def fit_incremental(blocks, n_classes: int, n_seen_after, lam: float):
    """Exact recursive ridge across tasks; returns ``(head, W per task)``.

    ``blocks`` is a list of ``(Phi_b (n, d), labels)`` where ``Phi_b`` already
    carries the bias column and ``labels`` are global class indices.
    """
    assert blocks and len(blocks) == len(n_seen_after)
    d = int(blocks[0][0].shape[1])
    head = RecursiveRidge(d, int(n_classes))
    Ws = []
    for t, (Phi, labels) in enumerate(blocks):
        head.update(Phi, labels, n_seen_after=int(n_seen_after[t]))
        Ws.append(head.solve(float(lam)))
    return head, Ws


# --------------------------------------------------------------------------- #
# task-0 input-norm selection
# --------------------------------------------------------------------------- #
def select_input_norm(dataset: str, X_fit0, X_val0, pos_fit0, pos_val0,
                      n_seen0: int, seed: int,
                      cfg: dict) -> tuple[dict, list[dict]]:
    """Run the task-0 pipeline for every candidate norm; pick by val accuracy.

    Returns ``(best, rows)`` where ``best`` holds the frozen transform,
    standardisation statistics and task-0 lifted features of the winner, and
    ``rows`` is one summary dict per candidate (val accuracy, lambda).
    ``pos_*0`` are global class indices after the arrival permutation.
    """
    m = int(cfg["scale"]["lift_m"])
    n_kernels = int(cfg["scale"]["mini"])
    Y0 = one_hot(pos_fit0, n_seen0)
    cands: list[dict] = []
    rows: list[dict] = []
    for norm in NORMS:
        t0 = time.perf_counter()
        tr = features.make_transform("C1", seed, n_kernels, n_jobs=1)
        A0f = x3._input_norm(norm, X_fit0, dataset)
        features.fit_transform(tr, x4.emg_channels(A0f))
        A0v = x3._input_norm(norm, X_val0, dataset)
        P0f = raw_features(tr, A0f)
        P0v = raw_features(tr, A0v)
        mean, std = standardize_fit(P0f)
        d_raw = int(P0f.shape[1])
        R = x2.random_projection(d_raw, m, seed)
        L0f = lift_features(P0f, mean, std, R)
        L0v = lift_features(P0v, mean, std, R)
        del P0f, P0v, R

        # dual ridge on task-0 fit (n_fit0 << M): same model as the primal
        # recursive head at task 0, cheap eigendecomposition for the lambda grid
        ridge = x1.OfflineRidge(L0f, Y0, max_primal_d=0)
        assert ridge.mode == "dual"
        lam, idx, accs = x1.pick_lambda(ridge, L0v, pos_val0, LAMBDAS)
        del ridge
        cands.append({"norm": norm, "tr": tr, "mean": mean, "std": std,
                      "L0f": L0f, "L0v": L0v, "lambda": float(lam),
                      "val_acc": float(accs[idx]), "val_accs": [float(a) for a in accs],
                      "d_raw": d_raw, "select_sec": float(time.perf_counter() - t0)})
        rows.append({"input_norm": norm, "lambda": float(lam),
                     "val_acc": float(accs[idx]),
                     "val_accs": [float(a) for a in accs],
                     "select_sec": float(time.perf_counter() - t0)})
        print(f"[x6] {dataset} norm={norm}: task-0 val={accs[idx]:.2f} "
              f"lambda={lam:.4g} d_raw={d_raw} ({time.perf_counter() - t0:.0f}s)",
              flush=True)

    # ties go to the earlier candidate (tscil)
    best = max(cands, key=lambda c: (c["val_acc"], -NORMS.index(c["norm"])))
    for c in cands:
        if c is not best:
            c.pop("L0f")
            c.pop("L0v")
            c.pop("tr")
    assert best["norm"] in NORMS
    return best, rows


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #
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
        "params": {"dataset": metrics["dataset"], "order_idx": metrics["order_idx"],
                   "seed": metrics["seed"], "input_norm": metrics["input_norm"],
                   "m": metrics["m"], "n_kernels": metrics["n_kernels"],
                   "threads": metrics["threads"]},
        "metrics": {"final_acc": metrics["final_acc"],
                    "avg_inc_acc": metrics["avg_inc_acc"],
                    "avg_forgetting": metrics["avg_forgetting"],
                    "lambda": metrics["lambda"],
                    "oracle_lambda": metrics["oracle_lambda"],
                    "oracle_final_acc": metrics["oracle_final_acc"]},
        "duration_sec": metrics["time_sec"]["total"],
        "status": "ok",
        "notes": "dry_run" if metrics["dry_run"] else "stage_a",
    })
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(line + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _subsample(idx: np.ndarray, n: int, rng) -> np.ndarray:
    return np.sort(rng.choice(idx, size=min(int(n), idx.size), replace=False))


def run_protocol(dataset: str, order_idx: int, seed: int, cfg: dict,
                 data=None) -> tuple[dict, dict]:
    """One (dataset, order, seed) cell under the n1_main protocol.

    Returns ``(metrics, debug)``; ``debug`` carries the stacked lifted fit
    blocks and the final weights (used by the recursive == joint test).
    """
    t_start = time.perf_counter()
    dry = bool(cfg["dry_run"])
    m = int(cfg["scale"]["lift_m"])
    n_kernels = int(cfg["scale"]["mini"])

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

    # per-task stratified 80/10/10 split, identical rng consumption to n1_main
    rng_split = np.random.default_rng(seed)
    fit_idx, early_idx, val_idx = [], [], []
    for classes in tasks:
        f, e, v = split_indices(y_tr, classes, rng_split)
        fit_idx.append(f)
        early_idx.append(e)
        val_idx.append(v)
    if dry:
        rng_sub = np.random.default_rng(seed)
        fit_idx = [_subsample(f, DRY_FIT, rng_sub) for f in fit_idx]
        val_idx = [_subsample(v, DRY_VAL, rng_sub) for v in val_idx]

    # task-0 only: input-norm choice + lambda, on task-0 fit / val data
    pos_fit0 = pos_of_class[y_tr[fit_idx[0]]]
    pos_val0 = pos_of_class[y_tr[val_idx[0]]]
    best, norm_rows = select_input_norm(
        dataset, X_tr[fit_idx[0]], X_tr[val_idx[0]], pos_fit0, pos_val0,
        n_seen[0], seed, cfg)
    norm = best["norm"]
    tr = best["tr"]
    mean, std = best["mean"], best["std"]
    lam = float(best["lambda"])
    d_raw = int(best["d_raw"])
    print(f"[x6] {dataset} o{order_idx} s{seed}: input_norm={norm} "
          f"lambda={lam:.4g} (task-0 val {best['val_acc']:.2f})", flush=True)

    t_xform = float(sum(r["select_sec"] for r in norm_rows))
    d = int(m)
    d_prime = d + 1
    head = RecursiveRidge(d_prime, n_classes)

    z_val: list[np.ndarray] = []
    z_test: list[np.ndarray] = []
    test_global: list[np.ndarray] = []
    acc_matrix = [[None] * len(tasks) for _ in tasks]
    acc_per_task: list[float] = []
    keep_blocks = bool(cfg.get("debug", False))
    fit_blocks: list[tuple[np.ndarray, np.ndarray]] = []
    t_head = 0.0

    for t, classes in enumerate(tasks):
        t0 = time.perf_counter()
        R = x2.random_projection(d_raw, m, seed)
        if t == 0:
            L_fit = best.pop("L0f")
            L_val = best.pop("L0v")
        else:
            Xf = x3._input_norm(norm, X_tr[fit_idx[t]], dataset)
            L_fit = lift_features(raw_features(tr, Xf), mean, std, R)
            Xv = x3._input_norm(norm, X_tr[val_idx[t]], dataset)
            L_val = lift_features(raw_features(tr, Xv), mean, std, R)
            del Xf, Xv
        mask = np.isin(y_te, classes)
        tst_idx = np.flatnonzero(mask)
        if dry:
            tst_idx = _subsample(tst_idx, DRY_TEST, rng_sub)
        Xt = x3._input_norm(norm, X_te[tst_idx], dataset)
        L_tst = lift_features(raw_features(tr, Xt), mean, std, R)
        del R, Xt
        F_fit = add_bias(L_fit)
        z_val.append(add_bias(L_val))
        z_test.append(add_bias(L_tst))
        test_global.append(pos_of_class[y_te[tst_idx]])
        labels = pos_of_class[y_tr[fit_idx[t]]]
        if keep_blocks:
            fit_blocks.append((F_fit, labels))
        t_xform += time.perf_counter() - t0
        del L_fit, L_val, L_tst

        t0 = time.perf_counter()
        head.update(F_fit, labels, n_seen_after=n_seen[t])
        W = head.solve(lam)
        preds, targets = [], []
        for j in range(t + 1):
            pred = head.predict(z_test[j], W)
            targets.append(test_global[j])
            preds.append(pred)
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
        print(f"[x6] {dataset} o{order_idx} s{seed} t{t + 1}/{len(tasks)}: "
              f"seen={n_seen[t]} acc={acc_per_task[-1]:.2f} "
              f"final-mean={float(np.mean(acc_matrix[t][:t + 1])):.2f} "
              f"head={time.perf_counter() - t0:.0f}s", flush=True)

    # ORACLE lambda: union of all tasks' val data under the final head
    t0 = time.perf_counter()
    Phi_val_all = np.vstack(z_val)
    y_val_all = np.concatenate([pos_of_class[y_tr[v]] for v in val_idx])
    Ws = head.solve_all(LAMBDAS)
    accs = [accuracy(head.predict(Phi_val_all, W), y_val_all) for W in Ws]
    oracle_idx = select_lambda(accs, LAMBDAS)
    oracle_lambda = float(LAMBDAS[oracle_idx])
    W_oracle = Ws[oracle_idx]
    oracle_task_accs = [accuracy(head.predict(z_test[j], W_oracle), test_global[j])
                        for j in range(len(tasks))]
    oracle_final_acc = float(np.mean(oracle_task_accs))
    t_head += time.perf_counter() - t0
    del Phi_val_all, Ws, W_oracle

    last = acc_matrix[-1]
    final_acc = float(np.mean(last))
    forgetting = [
        max(acc_matrix[t][j] for t in range(j, len(tasks) - 1)) - last[j]
        for j in range(len(tasks) - 1)
    ]
    total = time.perf_counter() - t_start
    run_id = f"{dataset}_o{order_idx}_s{seed}" + ("_dry" if dry else "")
    param_bytes = features.transform_param_nbytes(tr)
    metrics = {
        "run_id": run_id,
        "exp_id": EXP_ID,
        "dataset": dataset,
        "order_idx": order_idx,
        "class_order": order,
        "seed": seed,
        "dry_run": dry,
        "n_kernels": n_kernels,
        "m": d,
        "d": d,
        "d_prime": d_prime,
        "d_raw": d_raw,
        "input_norm": norm,
        "norm_choice": norm_rows,
        "lambda": lam,
        "lambda_grid": [float(x) for x in LAMBDAS],
        "acc_per_task": [float(x) for x in acc_per_task],
        "acc_matrix": acc_matrix,
        "final_acc": final_acc,
        "avg_inc_acc": float(np.mean(acc_per_task)),
        "avg_forgetting": float(np.mean(forgetting)),
        "oracle_lambda": oracle_lambda,
        "oracle_final_acc": oracle_final_acc,
        "n_classes": n_classes,
        "n_tasks": len(tasks),
        "n_fit": [int(f.size) for f in fit_idx],
        "n_early_stop": [int(e.size) for e in early_idx],
        "n_val": [int(v.size) for v in val_idx],
        "n_test": [int(g.size) for g in test_global],
        "memory_mib": memory_mib(d, d_prime, n_classes, param_bytes),
        "lift_R_mib_fp64": float(d_raw * d * 8 / 2**20),
        "time_sec": {
            "transform": float(t_xform),
            "head_updates": float(t_head),
            "total": float(total),
        },
        "threads": int(cfg["threads"]),
        "threads_env": os.environ.get("OMP_NUM_THREADS"),
        "aeon_version": cfg["aeon_version"],
        "numpy_version": np.__version__,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "test_used_for_reporting_only": True,
    }
    assert np.isfinite([final_acc, metrics["avg_inc_acc"],
                        metrics["avg_forgetting"], oracle_final_acc]).all()
    debug = {}
    if keep_blocks:
        debug = {"W_final": head.solve(lam), "fit_blocks": fit_blocks,
                 "lambda": lam, "d_prime": d_prime, "n_classes": n_classes,
                 "n_seen_after": n_seen}
    return metrics, debug


def run_one(dataset: str, order_idx: int, seed: int, cfg: dict,
            data=None) -> dict:
    """One cell; writes raw_x6/<dataset>_o<o>_s<s>/metrics.json (+ config.json)."""
    dry = bool(cfg["dry_run"])
    run_id = f"{dataset}_o{order_idx}_s{seed}" + ("_dry" if dry else "")
    run_dir = Path(cfg["results_dir"]) / "raw_x6" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    assert dataset in DATASETS

    metrics_path = run_dir / "metrics.json"
    if data is None and metrics_path.is_file():
        prev = json.loads(metrics_path.read_text())
        if (prev.get("dataset") == dataset
                and prev.get("order_idx") == order_idx
                and prev.get("seed") == seed
                and bool(prev.get("dry_run")) == dry
                and int(prev.get("n_kernels", -1)) == int(cfg["scale"]["mini"])
                and int(prev.get("m", -1)) == int(cfg["scale"]["lift_m"])):
            print(f"[x6] resume {run_id} (metrics.json present)", flush=True)
            return prev

    metrics, _ = run_protocol(dataset, order_idx, seed, cfg, data=data)
    assert metrics["run_id"] == run_id
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    (run_dir / "config.json").write_text(json.dumps({
        "run_id": run_id,
        "dataset": dataset,
        "order_idx": order_idx,
        "seed": seed,
        "dry_run": dry,
        "n_kernels": metrics["n_kernels"],
        "m": metrics["m"],
        "d_raw": metrics["d_raw"],
        "input_norm": metrics["input_norm"],
        "norm_choice": metrics["norm_choice"],
        "lambda": metrics["lambda"],
        "lambda_grid": metrics["lambda_grid"],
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
        "notes": "bias column kept (state is (M+1)^2); no post-lift "
                 "standardisation; R regenerated from its seed per task",
        "timestamp": metrics["timestamp"],
    }, indent=2) + "\n")
    _append_results_jsonl(metrics)
    return metrics


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def load_rows(results_dir: str | Path) -> list[dict]:
    """All non-dry raw_x6 metrics rows."""
    raw = Path(results_dir) / "raw_x6"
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
    path = Path(results_dir) / "agg" / "main.csv"
    if not path.is_file():
        return None
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("dataset") == dataset and row.get("cond") == "C1":
                return float(row["final_acc_mean"])
    return None


def write_report(results_dir: str | Path, path: str | Path) -> Path:
    """Rewrite the incremental markdown report from all raw_x6 metrics."""
    rows = load_rows(results_dir)
    ds_order = {"wisdm": 0, "grabmyo": 1}
    rows.sort(key=lambda m: (ds_order.get(m["dataset"], 9), int(m["order_idx"])))

    lines = [
        "# x6_incremental — EnvCov-Lift under the n1_main class-incremental protocol "
        "(EXPLORATORY)",
        "Spec: experiments/specs/x6_incremental.md. Stage A: orders 0-4, seed 0. "
        "MiniRocket 10k (task-0 fit) + classic EMG + cov-tangent -> task-0 "
        "standardisation -> Gaussian ReLU lift M=20000 -> exact recursive ridge; "
        "lambda on task-0 val (logspace(-3,7,21)), frozen. `*` = grid edge. "
        "8 threads, 1 run at a time. C1 from results/agg/main.csv (25 runs); "
        "TRACE reported in [TRACE]; ORACLE lambda per run is in metrics.json.",
        "",
        "| dataset | order | input norm | lambda | final acc | avg inc acc | forgetting |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in rows:
        edge = ""
        grid = m.get("lambda_grid") or [1.0]
        if m["lambda"] in (min(grid), max(grid)):
            edge = "*"
        lines.append(
            f"| {m['dataset']} | {m['order_idx']} | {m['input_norm']} | "
            f"{m['lambda']:.4g}{edge} | {m['final_acc']:.2f} | "
            f"{m['avg_inc_acc']:.2f} | {m['avg_forgetting']:.2f} |"
        )
    lines.append("")
    lines.append("| dataset | mean final acc | SD (orders) | C1 (n1_main) | TRACE |")
    lines.append("|---|---|---|---|---|")
    for dataset in sorted({m["dataset"] for m in rows}, key=lambda d: ds_order.get(d, 9)):
        accs = np.array([m["final_acc"] for m in rows if m["dataset"] == dataset])
        sd = float(np.std(accs, ddof=1)) if accs.size > 1 else float("nan")
        c1 = read_c1(dataset, results_dir)
        lines.append(
            f"| {dataset} | {accs.mean():.2f} | {sd:.2f} | "
            f"{'n/a' if c1 is None else f'{c1:.2f}'} | {TRACE_REF.get(dataset, float('nan')):.2f} |"
        )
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
    p.add_argument("--orders", default="0-4", help="e.g. 0-4 or 0,2,4")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--threads", type=int, default=8,
                   help="BLAS / numba threads (spec x6: max 8)")
    p.add_argument("--n-kernels", type=int, default=MINI_KERNELS)
    p.add_argument("--lift-m", type=int, default=LIFT_M)
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    p.add_argument("--report", default=str(REPO_ROOT / "experiments" / "reports"
                                            / "x6_report.md"))
    p.add_argument("--dry-run", action="store_true",
                   help="one order/seed, 600 kernels, M=800, per-task "
                        "200 fit / 100 val / 200 test samples")
    return p


def main(argv=None) -> list[dict]:
    args = build_parser().parse_args(argv)
    if not 1 <= args.threads <= 8:
        raise SystemExit("--threads must be in 1..8 (spec x6 cap)")
    if args.seed != SEED:
        raise SystemExit(f"spec x6_incremental fixes seed {SEED}")
    if not args.dry_run:
        if args.n_kernels != MINI_KERNELS:
            raise SystemExit(f"spec x6_incremental fixes {MINI_KERNELS} MiniRocket kernels")
        if args.lift_m != LIFT_M:
            raise SystemExit(f"spec x6_incremental fixes M = {LIFT_M}")
    for var in THREAD_ENV_VARS:
        os.environ[var] = str(args.threads)

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    for d in datasets:
        if d not in DATASETS:
            raise SystemExit(f"unknown dataset {d!r}")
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
    print(f"[x6] datasets={datasets} orders={orders} seed={args.seed} "
          f"threads={args.threads} dry_run={args.dry_run} "
          f"scale={cfg['scale']} aeon={cfg['aeon_version']}", flush=True)

    results: list[dict] = []
    for dataset in datasets:
        for order_idx in orders:
            metrics = run_one(dataset, order_idx, args.seed, cfg)
            results.append(metrics)
            print(f"[x6] {metrics['run_id']}: norm={metrics['input_norm']} "
                  f"lambda={metrics['lambda']:.4g} "
                  f"final_acc={metrics['final_acc']:.2f} "
                  f"avg_inc={metrics['avg_inc_acc']:.2f} "
                  f"forget={metrics['avg_forgetting']:.2f} "
                  f"oracle={metrics['oracle_final_acc']:.2f} "
                  f"total={metrics['time_sec']['total']:.0f}s", flush=True)
            if not args.dry_run:
                path = write_report(cfg["results_dir"], args.report)
                print(f"[x6] wrote {path}", flush=True)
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
