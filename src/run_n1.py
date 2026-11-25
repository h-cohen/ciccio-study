"""N1 driver: MiniRocket / ROCKET features + exact recursive ridge on TSCIL.

CLI (spec n1_main):
    uv run python -m src.run_n1 --dataset X --cond C1|C2|C3 \
        --orders 0-4 --seeds 0-4 --n-jobs N [--dry-run]

Thread caps must be set before numpy/LAPACK/numba are imported, so only stdlib is
imported at module level and ``--threads`` is pre-parsed from sys.argv.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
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

import fcntl  # noqa: E402

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from src import features  # noqa: E402
from src.head import (  # noqa: E402
    LAMBDA_GRID,
    RecursiveRidge,
    accuracy,
    add_bias,
    select_lambda,
    standardize_apply,
    standardize_fit,
)
from src.tscil_data import DATASETS, class_order, load_dataset, task_classes  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_FIELDS = [
    "run_id", "dataset", "cond", "order_idx", "seed", "lambda", "final_acc",
    "oracle_lambda", "oracle_final_acc", "d", "time_total_sec", "status",
    "timestamp", "metrics_path",
]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def parse_int_list(spec: str) -> list[int]:
    """Parse ``0-4`` or ``0,2,4`` into a list of ints."""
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


def split_indices(y: np.ndarray, classes, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified per-class 80/10/10 split into fit / early-stop / val indices.

    ``n_fit = int(0.8 n)`` and ``n_early = int(0.1 n)`` per class; the remainder is
    validation.  The early-stop part is unused by the ridge head (no iterative
    training) but is kept so the protocol's split is identical for every method.
    """
    fit, early, val = [], [], []
    for c in classes:
        idx = np.flatnonzero(y == c)
        if idx.size < 3:
            raise AssertionError(f"class {c} has only {idx.size} train samples")
        perm = rng.permutation(idx.size)
        idx = idx[perm]
        n_fit = int(0.8 * idx.size)
        n_early = int(0.1 * idx.size)
        fit.append(idx[:n_fit])
        early.append(idx[n_fit:n_fit + n_early])
        val.append(idx[n_fit + n_early:])
    fit = np.sort(np.concatenate(fit))
    early = np.sort(np.concatenate(early))
    val = np.sort(np.concatenate(val))
    assert fit.size + early.size + val.size == sum(
        int(np.count_nonzero(y == c)) for c in classes
    )
    return fit, early, val


def git_hash() -> tuple[str, bool]:
    try:
        sha = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
            capture_output=True, text=True, check=True,
        ).stdout.strip() != ""
        return sha, dirty
    except Exception:
        return "unknown", True


def memory_mib(d: int, d_prime: int, n_classes: int, param_bytes: int) -> dict:
    """Retained head + transform memory in MiB, counted in float32 and float64."""
    out = {}
    for name, itemsize in (("float32", 4), ("float64", 8)):
        nbytes = itemsize * (d_prime * d_prime + d_prime * n_classes + 2 * d)
        out[name] = float((nbytes + param_bytes) / 2**20)
    return out


def append_registry(path: Path, row: dict) -> None:
    """flock-protected append of one CSV line (header written once)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            writer = csv.DictWriter(fh, fieldnames=REGISTRY_FIELDS)
            if fh.tell() == 0:
                writer.writeheader()
            writer.writerow({k: row.get(k) for k in REGISTRY_FIELDS})
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #
def run_one(dataset: str, cond: str, order_idx: int, seed: int, cfg: dict) -> dict:
    """Run one (dataset, cond, order, seed) cell and write its outputs."""
    t_start = time.perf_counter()
    dry_run = bool(cfg["dry_run"])
    n_kernels = int(cfg["n_kernels"])
    results_dir = Path(cfg["results_dir"])
    base_id = f"{dataset}_{cond}_o{order_idx}_s{seed}"
    run_id = f"dry_{base_id}" if dry_run else base_id
    run_dir = results_dir / "raw" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    X_tr, y_tr, X_te, y_te = load_dataset(dataset)
    order = class_order(dataset, order_idx)
    tasks = task_classes(dataset, order, "all")
    assert len(tasks) == DATASETS[dataset]["n_tasks"]
    n_classes = DATASETS[dataset]["n_classes"]
    pos_of_class = np.full(n_classes, -1, dtype=np.int64)
    for i, c in enumerate(order):
        pos_of_class[c] = i

    # per-sample TSCIL input normalisation (part of feature extraction time)
    t_xform = time.perf_counter()
    X_tr = features.normalize_input(X_tr, dataset)
    X_te = features.normalize_input(X_te, dataset)
    t_xform = time.perf_counter() - t_xform

    rng_split = np.random.default_rng(seed)
    rng_sub = np.random.default_rng(seed)
    fit_idx, early_idx, val_idx = [], [], []
    for classes in tasks:
        f, e, v = split_indices(y_tr, classes, rng_split)
        if dry_run and f.size > 200:
            f = np.sort(rng_sub.choice(f, size=200, replace=False))
        fit_idx.append(f)
        early_idx.append(e)
        val_idx.append(v)
    # union of all fit data, used only by C2 (oracle)
    union_fit = np.sort(np.concatenate(fit_idx))

    t0 = time.perf_counter()
    tr = features.make_transform(cond, seed, n_kernels, n_jobs=1)
    X_fit = X_tr[union_fit] if cond == "C2" else X_tr[fit_idx[0]]
    features.fit_transform(tr, X_fit)
    t_xform += time.perf_counter() - t0

    # transform val/test once; the transform is frozen for C1/C3 after task 0 and
    # for C2 it was fit on the union of all fit data (oracle condition).
    d = None
    val_feats, test_feats, test_global = [], [], []
    for t, classes in enumerate(tasks):
        t0 = time.perf_counter()
        Fv = features.transform(tr, X_tr[val_idx[t]])
        mask = np.isin(y_te, classes)
        Ft = features.transform(tr, X_te[mask])
        t_xform += time.perf_counter() - t0
        if d is None:
            d = int(Fv.shape[1])
        assert Fv.shape[1] == d and Ft.shape[1] == d
        val_feats.append(Fv)
        test_feats.append(Ft)
        test_global.append(pos_of_class[y_te[mask]])
    assert d is not None and d == test_feats[0].shape[1]

    d_prime = d + 1
    head = RecursiveRidge(d_prime, n_classes)
    lam = None
    acc_matrix = [[None] * len(tasks) for _ in tasks]
    acc_per_task: list[float] = []
    Z_val: list[np.ndarray] = []
    Z_test: list[np.ndarray] = []
    mean = std = None
    t_head = 0.0

    for t, classes in enumerate(tasks):
        t0 = time.perf_counter()
        Phi_fit = features.transform(tr, X_tr[fit_idx[t]])
        t_xform += time.perf_counter() - t0

        t0 = time.perf_counter()
        if t == 0:
            mean, std = standardize_fit(Phi_fit)
        Phi_fit = add_bias(standardize_apply(Phi_fit, mean, std))
        labels = pos_of_class[y_tr[fit_idx[t]]]
        head.update(Phi_fit, labels, n_seen_after=2 * (t + 1))
        Z_val.append(add_bias(standardize_apply(val_feats[t], mean, std)))
        Z_test.append(add_bias(standardize_apply(test_feats[t], mean, std)))
        t_head += time.perf_counter() - t0

        t0 = time.perf_counter()
        if t == 0:
            Ws = head.solve_all(LAMBDA_GRID)
            accs = [accuracy(head.predict(Z_val[0], W), pos_of_class[y_tr[val_idx[0]]])
                    for W in Ws]
            lam = float(LAMBDA_GRID[select_lambda(accs, LAMBDA_GRID)])
        W = head.solve(lam)
        preds = [head.predict(Z_test[j], W) for j in range(t + 1)]
        pred = np.concatenate(preds)
        target = np.concatenate(test_global[:t + 1])
        offset = 0
        for j in range(t + 1):
            n_j = test_feats[j].shape[0]
            acc_matrix[t][j] = accuracy(pred[offset:offset + n_j],
                                        target[offset:offset + n_j])
            offset += n_j
        acc_per_task.append(accuracy(pred, target))
        t_head += time.perf_counter() - t0

    # ORACLE lambda: best on the union of all tasks' val data with the final head.
    t0 = time.perf_counter()
    Phi_val_all = np.vstack(Z_val)
    y_val_all = np.concatenate([pos_of_class[y_tr[v]] for v in val_idx])
    Ws = head.solve_all(LAMBDA_GRID)
    accs = [accuracy(head.predict(Phi_val_all, W), y_val_all) for W in Ws]
    oracle_idx = select_lambda(accs, LAMBDA_GRID)
    oracle_lambda = float(LAMBDA_GRID[oracle_idx])
    W_oracle = Ws[oracle_idx]
    oracle_task_accs = [accuracy(head.predict(Z_test[j], W_oracle), test_global[j])
                        for j in range(len(tasks))]
    oracle_final_acc = float(np.mean(oracle_task_accs))
    t_head += time.perf_counter() - t0

    total = time.perf_counter() - t_start
    last = acc_matrix[-1]
    final_acc = float(np.mean(last))
    forgetting = [
        max(acc_matrix[t][j] for t in range(j, len(tasks) - 1)) - last[j]
        for j in range(len(tasks) - 1)
    ]
    metrics = {
        "run_id": run_id,
        "dataset": dataset,
        "cond": cond,
        "order_idx": order_idx,
        "class_order": order,
        "seed": seed,
        "dry_run": dry_run,
        "n_kernels": n_kernels,
        "d": d,
        "d_prime": d_prime,
        "lambda": lam,
        "acc_per_task": [float(x) for x in acc_per_task],
        "acc_matrix": acc_matrix,
        "final_acc": final_acc,
        "avg_inc_acc": float(np.mean(acc_per_task)),
        "avg_forgetting": float(np.mean(forgetting)),
        "oracle_lambda": oracle_lambda,
        "oracle_final_acc": oracle_final_acc,
        "memory_mib": memory_mib(d, d_prime, n_classes, features.transform_param_nbytes(tr)),
        "time_sec": {
            "transform": float(t_xform),
            "head_updates": float(t_head),
            "total": float(total),
        },
    }
    config = {
        "run_id": run_id,
        "dataset": dataset,
        "cond": cond,
        "order_idx": order_idx,
        "seed": seed,
        "dry_run": dry_run,
        "n_kernels": n_kernels,
        "lambda_grid": [float(x) for x in LAMBDA_GRID],
        "tasks": tasks,
        "n_fit": [int(f.size) for f in fit_idx],
        "n_early_stop": [int(e.size) for e in early_idx],
        "n_val": [int(v.size) for v in val_idx],
        "n_test": [int(t.shape[0]) for t in test_feats],
        "git_hash": cfg["git_hash"],
        "git_dirty": cfg["git_dirty"],
        "aeon_version": cfg["aeon_version"],
        "numpy_version": np.__version__,
        "threads": cfg["threads"],
        "n_jobs_runlist": cfg["n_jobs"],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "early_stop_used": False,  # ridge head has no iterative training
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    append_registry(results_dir / "registry.csv", {
        "run_id": run_id, "dataset": dataset, "cond": cond,
        "order_idx": order_idx, "seed": seed, "lambda": lam,
        "final_acc": final_acc, "oracle_lambda": oracle_lambda,
        "oracle_final_acc": oracle_final_acc, "d": d,
        "time_total_sec": round(total, 3), "status": "ok",
        "timestamp": config["timestamp"],
        "metrics_path": str(run_dir / "metrics.json"),
    })
    return metrics


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    p.add_argument("--cond", required=True, choices=list(features.CONDITIONS))
    p.add_argument("--orders", default="0-4", help="e.g. 0-4 or 0,2,4")
    p.add_argument("--seeds", default="0-4", help="e.g. 0-4 or 0,2,4")
    p.add_argument("--n-jobs", type=int, default=4,
                   help="parallel runs; n_jobs * threads must be <= 32")
    p.add_argument("--threads", type=int, default=8,
                   help="BLAS / numba threads per run (default 8)")
    p.add_argument("--n-kernels", type=int, default=10000)
    p.add_argument("--dry-run", action="store_true",
                   help="one order, one seed, 500 kernels, 200 fit samples per task")
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    return p


def main(argv=None) -> list[dict]:
    args = build_parser().parse_args(argv)
    if args.n_jobs < 1 or args.threads < 1:
        raise SystemExit("--n-jobs and --threads must be >= 1")
    if args.n_jobs * args.threads > 32:
        raise SystemExit(
            f"--n-jobs * --threads = {args.n_jobs * args.threads} > 32 cores; "
            "reduce one of them"
        )
    for var in THREAD_ENV_VARS:
        os.environ[var] = str(args.threads)

    orders = [0] if args.dry_run else parse_int_list(args.orders)
    seeds = [0] if args.dry_run else parse_int_list(args.seeds)
    n_kernels = 500 if args.dry_run else args.n_kernels
    sha, dirty = git_hash()
    import aeon

    cfg = {
        "dry_run": args.dry_run,
        "n_kernels": n_kernels,
        "threads": args.threads,
        "n_jobs": args.n_jobs,
        "results_dir": str(Path(args.results_dir).resolve()),
        "git_hash": sha,
        "git_dirty": dirty,
        "aeon_version": getattr(aeon, "__version__", "unknown"),
    }
    cells = [(o, s) for o in orders for s in seeds]
    print(f"[run_n1] {args.dataset} {args.cond}: {len(cells)} runs, "
          f"n_kernels={n_kernels}, dry_run={args.dry_run}, "
          f"n_jobs={args.n_jobs}, threads={args.threads}, git={sha[:8]}{'-dirty' if dirty else ''}",
          flush=True)

    if args.n_jobs == 1:
        results = [run_one(args.dataset, args.cond, o, s, cfg) for o, s in cells]
    else:
        results = Parallel(n_jobs=args.n_jobs)(
            delayed(run_one)(args.dataset, args.cond, o, s, cfg) for o, s in cells
        )
    for m in results:
        print(f"[run_n1] {m['run_id']}: final_acc={m['final_acc']:.2f} "
              f"lambda={m['lambda']:.4g} oracle={m['oracle_final_acc']:.2f} "
              f"total={m['time_sec']['total']:.1f}s", flush=True)
    return results


if __name__ == "__main__":
    main()
