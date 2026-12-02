"""Spec x1_offline: offline upper bound for random-kernel features + joint ridge.

Everything is fitted once, offline, on all classes at once: random-kernel
features (MiniRocket / MultiRocket / Hydra, transform fitted on all fit data),
then a joint ridge on one-hot targets.  This isolates the WISDM/GrabMyo gap
between C1 (65.8 / 56.2) and the TSCIL offline CNN (85.83 / 87.73): is it the
features or the incremental setup?

Head (spec x1_offline, "Head"):
    standardize features on all fit data (std < 1e-8 -> 1), append a 1 column,
    W = (G + lambda I)^-1 C with G = sum phi phi^T, C = sum phi y^T over all
    fit data (float64).  All lambdas come from one eigendecomposition of G
    (primal when d' <= 25k; otherwise the dual n x n Gram form).

CLI:
    uv run python -m src.x1_offline --datasets wisdm,grabmyo --feats F1-F5 \
        --seeds 0-4 --threads 8 [--dry-run]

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

from src import features  # noqa: E402
from src.head import (  # noqa: E402
    LAMBDA_GRID,
    accuracy,
    add_bias,
    select_lambda,
    standardize_apply,
    standardize_fit,
)
from src.run_n1 import split_indices  # noqa: E402
from src.tscil_data import DATASETS, load_dataset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

GRID_STD = np.asarray(LAMBDA_GRID, dtype=np.float64)          # logspace(-3, 4, 15)
GRID_EXT = np.logspace(-3, 7, 21)                             # logspace(-3, 7, 21)
MAX_PRIMAL_D = 25_000

FEATURE_SETS = ("F1", "F2", "F3", "F4", "F5")
FEATURE_PARTS = {
    "F1": ("mini",),
    "F2": ("multi",),
    "F3": ("hydra",),
    "F4": ("multi", "hydra"),
    "F5": ("mini", "hydra"),
}
MULTI_TARGET_FEATURES = 10_000
MULTI_KERNEL_CANDIDATES = (1000, 1300, 1600, 2000)

SCALE_FULL = {"mini": 10000, "multi": None, "hydra_k": 8, "hydra_g": 64}
SCALE_DRY = {"mini": 500, "multi": 200, "hydra_k": 2, "hydra_g": 8}

OFFLINE_CNN_REF = {"wisdm": 85.83, "grabmyo": 87.73}

_MULTI_NK_CACHE: dict[tuple[int, int], int] = {}


# --------------------------------------------------------------------------- #
# ridge head
# --------------------------------------------------------------------------- #
def standardize_all(Phi: np.ndarray):
    """Per-feature mean/std over ALL fit features (ddof=0, std < 1e-8 -> 1)."""
    assert np.asarray(Phi).ndim == 2
    return standardize_fit(Phi)


def gram_with_bias(Z: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """G = Zb^T Zb with Zb = [Z, 1], accumulated over row chunks (float64)."""
    Z = np.asarray(Z, dtype=np.float64)
    assert Z.ndim == 2 and Z.shape[0] > 0
    n, d = Z.shape
    G = np.zeros((d + 1, d + 1), dtype=np.float64)
    for i in range(0, n, chunk):
        b = min(chunk, n - i)
        P = np.empty((b, d + 1), dtype=np.float64)
        P[:, :d] = Z[i:i + b]
        P[:, d] = 1.0
        G += P.T @ P
    assert G.shape == (d + 1, d + 1) and np.isfinite(G).all()
    return G


class OfflineRidge:
    """Joint ridge over all classes: W(lambda) from one eigendecomposition."""

    def __init__(self, Z: np.ndarray, Y: np.ndarray, max_primal_d: int = MAX_PRIMAL_D):
        Z = np.asarray(Z, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        assert Z.ndim == 2 and Y.ndim == 2 and Z.shape[0] == Y.shape[0]
        assert Z.shape[0] > 1 and Y.shape[0] > 1
        self.n, self.d = Z.shape
        self.k = Y.shape[1]
        self.max_primal_d = int(max_primal_d)
        self.mode = "primal" if self.d + 1 <= self.max_primal_d else "dual"

        if self.mode == "primal":
            self.G = gram_with_bias(Z)
            n_chunk = min(self.n, max(1, 2_000_000 // max(1, self.d + 1)))
            C = np.zeros((self.d + 1, self.k), dtype=np.float64)
            for i in range(0, self.n, n_chunk):
                b = min(n_chunk, self.n - i)
                P = np.empty((b, self.d + 1), dtype=np.float64)
                P[:, :self.d] = Z[i:i + b]
                P[:, self.d] = 1.0
                C += P.T @ Y[i:i + b]
            self.C = C
            self.S, self.U = np.linalg.eigh(self.G)
            assert self.S.shape == (self.d + 1,) and self.U.shape == (self.d + 1,) * 2
            self.B = self.U.T @ self.C
        else:
            Zb = np.hstack([Z, np.ones((self.n, 1), dtype=np.float64)])
            self.Zb = Zb
            Gk = np.zeros((self.n, self.n), dtype=np.float64)
            chunk = max(1, 4_000_000 // max(1, self.n))
            for i in range(0, self.n, chunk):
                Gk[i:i + chunk, :] = Zb[i:i + chunk] @ Zb.T
            self.S, self.U = np.linalg.eigh(Gk)
            self.B = self.U.T @ Y

    def solve_all(self, lams) -> list[np.ndarray]:
        """Weights for every lambda from the single eigendecomposition."""
        lams = [float(x) for x in lams]
        assert lams and all(x > 0 for x in lams)
        out = []
        for lam in lams:
            V = self.U @ (self.B / (self.S + lam)[:, None])
            W = V if self.mode == "primal" else self.Zb.T @ V
            assert W.shape == (self.d + 1, self.k)
            out.append(W)
        return out


def predict(Z: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Argmax over all classes of Zb @ W."""
    Zb = add_bias(Z)
    assert Zb.shape[1] == W.shape[0]
    return np.argmax(Zb @ W, axis=1)


def accuracy_pooled(pred: np.ndarray, target: np.ndarray) -> float:
    """Plain test accuracy over all classes (percent)."""
    return accuracy(pred, target)


def accuracy_macro(pred: np.ndarray, target: np.ndarray) -> float:
    """Mean of per-class test accuracies (percent)."""
    pred = np.asarray(pred).reshape(-1)
    target = np.asarray(target).reshape(-1)
    assert pred.shape == target.shape and pred.size > 0
    classes = np.unique(target)
    return float(np.mean([100.0 * np.mean(pred[target == c] == c) for c in classes]))


def on_grid_edge(idx: int, grid) -> bool:
    """True when the chosen lambda index sits on either grid edge."""
    assert 0 <= idx < len(grid)
    return idx == 0 or idx == len(grid) - 1


def pick_lambda(ridge: OfflineRidge, Z_val, y_val, grid):
    """Best val accuracy per lambda; ties go to the larger lambda."""
    Ws = ridge.solve_all(grid)
    accs = [accuracy(predict(Z_val, W), y_val) for W in Ws]
    idx = select_lambda(accs, grid)
    return float(grid[idx]), int(idx), [float(a) for a in accs]


# --------------------------------------------------------------------------- #
# feature sets
# --------------------------------------------------------------------------- #
def choose_multi_kernels(X_pilot: np.ndarray) -> int:
    """n_kernels whose MultiRocket feature count is closest to ~10k."""
    from aeon.transformations.collection.convolution_based import MultiRocket

    key = (int(X_pilot.shape[1]), int(X_pilot.shape[2]))
    if key in _MULTI_NK_CACHE:
        return _MULTI_NK_CACHE[key]
    best_nk, best_d = None, None
    for nk in MULTI_KERNEL_CANDIDATES:
        d = MultiRocket(n_kernels=nk, n_jobs=1, random_state=0).fit_transform(X_pilot).shape[1]
        if best_d is None or abs(d - MULTI_TARGET_FEATURES) < abs(best_d - MULTI_TARGET_FEATURES):
            best_nk, best_d = nk, d
    assert best_nk is not None
    _MULTI_NK_CACHE[key] = int(best_nk)
    return int(best_nk)


def make_transforms(feat: str, seed: int, scale: dict, X_pilot: np.ndarray):
    """Untransformed aeon objects for one feature set, in concatenation order.

    Returns ``(transforms, kernels)`` where ``kernels`` records the counts used.
    """
    from aeon.transformations.collection.convolution_based import (
        HydraTransformer,
        MiniRocket,
        MultiRocket,
    )

    trs = []
    kernels = {"mini": int(scale["mini"]), "multi": None,
               "hydra_k": int(scale["hydra_k"]), "hydra_g": int(scale["hydra_g"])}
    for part in FEATURE_PARTS[feat]:
        if part == "mini":
            trs.append(MiniRocket(n_kernels=int(scale["mini"]), n_jobs=1, random_state=seed))
        elif part == "multi":
            nk = int(scale["multi"]) if scale["multi"] else choose_multi_kernels(X_pilot)
            kernels["multi"] = int(nk)
            trs.append(MultiRocket(n_kernels=nk, n_jobs=1, random_state=seed))
        else:
            trs.append(HydraTransformer(
                n_kernels=int(scale["hydra_k"]), n_groups=int(scale["hydra_g"]),
                n_jobs=1, random_state=seed, output_type="numpy",
            ))
    return trs, kernels


def featurize(trs, X: np.ndarray) -> np.ndarray:
    """Concatenate the float64 feature blocks of every fitted transform."""
    X = np.asarray(X, dtype=np.float32)
    assert X.ndim == 3 and np.isfinite(X).all()
    blocks = [np.asarray(tr.transform(X), dtype=np.float64) for tr in trs]
    Z = blocks[0] if len(blocks) == 1 else np.hstack(blocks)
    assert Z.ndim == 2 and Z.shape[0] == X.shape[0] and np.isfinite(Z).all()
    return Z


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
        "exp_id": "x1_offline",
        "timestamp": metrics["timestamp"],
        "gpu": None,
        "models": {"impl": "opencode-go/deepseek-v4.1-flash#high", "review": None},
        "params": {"dataset": metrics["dataset"], "feat": metrics["feat"],
                   "seed": metrics["seed"], "d": metrics["d"],
                   "n_kernels": metrics["n_kernels"], "threads": metrics["threads"]},
        "metrics": {"acc_std": metrics["acc_std"], "acc_ext": metrics["acc_ext"],
                    "macro_std": metrics["macro_std"], "macro_ext": metrics["macro_ext"],
                    "lambda_std": metrics["lambda_std"],
                    "lambda_ext": metrics["lambda_ext"]},
        "duration_sec": metrics["time_sec"]["total"],
        "status": "ok",
        "notes": "dry_run" if metrics["dry_run"] else "",
    })
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(line + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def run_one(dataset: str, feat: str, seed: int, cfg: dict) -> dict:
    """One (dataset, feature set, seed) cell; writes metrics.json + config.json."""
    t_start = time.perf_counter()
    dry = bool(cfg["dry_run"])
    run_id = f"{dataset}_{feat}_s{seed}" + ("_dry" if dry else "")
    run_dir = Path(cfg["results_dir"]) / "raw_x1" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    assert feat in FEATURE_SETS

    X_tr, y_tr, X_te, y_te = load_dataset(dataset)
    n_classes = int(DATASETS[dataset]["n_classes"])

    t_xform = time.perf_counter()
    X_tr = features.normalize_input(X_tr, dataset)
    X_te = features.normalize_input(X_te, dataset)
    t_xform = time.perf_counter() - t_xform

    # dev split: same per-class 80/10/10 as n1_main, all classes at once
    rng_split = np.random.default_rng(seed)
    fit_idx, early_idx, val_idx = split_indices(y_tr, list(range(n_classes)), rng_split)
    if dry:
        rng_sub = np.random.default_rng(seed)
        def _sub(idx, n):
            return np.sort(rng_sub.choice(idx, size=min(n, idx.size), replace=False))
        fit_idx, val_idx = _sub(fit_idx, 400), _sub(val_idx, 400)
        mask = np.isin(y_te, np.arange(n_classes))
        test_idx = np.flatnonzero(mask)
        test_idx = np.sort(rng_sub.choice(test_idx, size=min(1000, test_idx.size), replace=False))
    else:
        test_idx = np.arange(y_te.size)

    X_fit = X_tr[fit_idx]
    X_val = X_tr[val_idx]
    X_tst = X_te[test_idx]
    y_fit = y_tr[fit_idx]
    y_val = y_tr[val_idx]
    y_tst = y_te[test_idx]

    t0 = time.perf_counter()
    trs, kernels = make_transforms(feat, seed, cfg["scale"], X_fit[:8])
    for tr in trs:
        tr.fit(X_fit)
    Phi_fit = featurize(trs, X_fit)
    t_xform += time.perf_counter() - t0
    t0 = time.perf_counter()
    Phi_val = featurize(trs, X_val)
    Phi_tst = featurize(trs, X_tst)
    t_xform += time.perf_counter() - t0

    d = int(Phi_fit.shape[1])
    assert Phi_val.shape[1] == d and Phi_tst.shape[1] == d

    t0 = time.perf_counter()
    mean, std = standardize_all(Phi_fit)
    Z_fit = standardize_apply(Phi_fit, mean, std)
    Y_fit = np.zeros((Z_fit.shape[0], n_classes), dtype=np.float64)
    Y_fit[np.arange(Z_fit.shape[0]), y_fit] = 1.0
    t_std = time.perf_counter() - t0
    del Phi_fit

    Z_val = standardize_apply(Phi_val, mean, std)
    Z_tst = standardize_apply(Phi_tst, mean, std)
    del Phi_val, Phi_tst

    t0 = time.perf_counter()
    ridge = OfflineRidge(Z_fit, Y_fit)
    t_gram = time.perf_counter() - t0
    del Z_fit

    t0 = time.perf_counter()
    lam_std, idx_std, val_acc_std = pick_lambda(ridge, Z_val, y_val, GRID_STD)
    lam_ext, idx_ext, val_acc_ext = pick_lambda(ridge, Z_val, y_val, GRID_EXT)
    t_solve = time.perf_counter() - t0

    t0 = time.perf_counter()
    W_std = ridge.solve_all([lam_std])[0]
    W_ext = ridge.solve_all([lam_ext])[0]
    pred_std = predict(Z_tst, W_std)
    pred_ext = predict(Z_tst, W_ext)
    acc_std = accuracy_pooled(pred_std, y_tst)
    acc_ext = accuracy_pooled(pred_ext, y_tst)
    macro_std = accuracy_macro(pred_std, y_tst)
    macro_ext = accuracy_macro(pred_ext, y_tst)
    per_class_std = {int(c): float(100.0 * np.mean(pred_std[y_tst == c] == c))
                     for c in np.unique(y_tst)}
    per_class_ext = {int(c): float(100.0 * np.mean(pred_ext[y_tst == c] == c))
                     for c in np.unique(y_tst)}
    t_eval = time.perf_counter() - t0

    total = time.perf_counter() - t_start
    assert np.isfinite([acc_std, acc_ext, macro_std, macro_ext]).all()
    metrics = {
        "run_id": run_id,
        "dataset": dataset,
        "feat": feat,
        "seed": seed,
        "dry_run": dry,
        "d": d,
        "d_prime": d + 1,
        "solver": ridge.mode,
        "n_classes": n_classes,
        "n_fit": int(fit_idx.size),
        "n_early_stop": int(early_idx.size),
        "n_val": int(val_idx.size),
        "n_test": int(test_idx.size),
        "grid_std": [float(x) for x in GRID_STD],
        "grid_ext": [float(x) for x in GRID_EXT],
        "lambda_std": lam_std,
        "lambda_ext": lam_ext,
        "edge_std": bool(on_grid_edge(idx_std, GRID_STD)),
        "edge_ext": bool(on_grid_edge(idx_ext, GRID_EXT)),
        "acc_std": float(acc_std),
        "acc_ext": float(acc_ext),
        "macro_std": float(macro_std),
        "macro_ext": float(macro_ext),
        "val_acc_std": float(val_acc_std[idx_std]),
        "val_acc_ext": float(val_acc_ext[idx_ext]),
        "val_accs_std": val_acc_std,
        "val_accs_ext": val_acc_ext,
        "per_class_acc_std": per_class_std,
        "per_class_acc_ext": per_class_ext,
        "time_sec": {
            "transform": float(t_xform),
            "standardize": float(t_std),
            "gram_eigh": float(t_gram),
            "solve": float(t_solve),
            "evaluate": float(t_eval),
            "total": float(total),
        },
        "n_kernels": kernels,
        "threads": int(cfg["threads"]),
        "threads_env": os.environ.get("OMP_NUM_THREADS"),
        "aeon_version": cfg["aeon_version"],
        "numpy_version": np.__version__,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "test_used_for_reporting_only": True,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (run_dir / "config.json").write_text(json.dumps({
        "run_id": run_id, "dataset": dataset, "feat": feat, "seed": seed,
        "dry_run": dry, "threads": int(cfg["threads"]),
        "n_fit": int(fit_idx.size), "n_val": int(val_idx.size),
        "n_test": int(test_idx.size), "n_kernels": metrics["n_kernels"],
        "early_stop_used": False,  # ridge has no iterative training
        "split": "per-class 80/10/10, np.random.default_rng(seed), all classes",
    }, indent=2) + "\n")
    _append_results_jsonl(metrics)
    return metrics


# --------------------------------------------------------------------------- #
# aggregation
# --------------------------------------------------------------------------- #
def _read_c1(dataset: str) -> tuple[float | None, float | None]:
    path = REPO_ROOT / "results" / "agg" / "main.csv"
    if not path.is_file():
        return None, None
    import csv

    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("dataset") == dataset and row.get("cond") == "C1":
                return float(row["final_acc_mean"]), float(row["final_acc_sd_runs"])
    return None, None


def aggregate(results_dir: str | Path) -> Path:
    """Group raw_x1 metrics into results/agg/x1_offline.csv."""
    import csv

    raw = Path(results_dir) / "raw_x1"
    rows = []
    for mp in sorted(raw.glob("*/metrics.json")):
        m = json.loads(mp.read_text())
        if m.get("dry_run"):
            continue
        rows.append(m)
    groups: dict[tuple[str, str], list[dict]] = {}
    for m in rows:
        groups.setdefault((m["dataset"], m["feat"]), []).append(m)

    out_path = Path(results_dir) / "agg" / "x1_offline.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset", "feat", "d", "n_seeds",
        "acc_std_mean", "acc_std_sd", "acc_ext_mean", "acc_ext_sd",
        "macro_std_mean", "macro_ext_mean",
        "lambda_std_mean", "lambda_ext_mean",
        "edge_std_n", "edge_ext_n",
        "time_mean_sec", "solver", "c1_main", "c1_main_sd", "tscil_offline_cnn",
    ]
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for dataset in sorted({m["dataset"] for m in rows}):
            for feat in FEATURE_SETS:
                ms = groups.get((dataset, feat))
                if not ms:
                    continue
                c1, c1_sd = _read_c1(dataset)
                writer.writerow({
                    "dataset": dataset,
                    "feat": feat,
                    "d": ms[0]["d"],
                    "n_seeds": len(ms),
                    "acc_std_mean": float(np.mean([m["acc_std"] for m in ms])),
                    "acc_std_sd": float(np.std([m["acc_std"] for m in ms], ddof=1))
                    if len(ms) > 1 else None,
                    "acc_ext_mean": float(np.mean([m["acc_ext"] for m in ms])),
                    "acc_ext_sd": float(np.std([m["acc_ext"] for m in ms], ddof=1))
                    if len(ms) > 1 else None,
                    "macro_std_mean": float(np.mean([m["macro_std"] for m in ms])),
                    "macro_ext_mean": float(np.mean([m["macro_ext"] for m in ms])),
                    "lambda_std_mean": float(np.mean([m["lambda_std"] for m in ms])),
                    "lambda_ext_mean": float(np.mean([m["lambda_ext"] for m in ms])),
                    "edge_std_n": int(sum(m["edge_std"] for m in ms)),
                    "edge_ext_n": int(sum(m["edge_ext"] for m in ms)),
                    "time_mean_sec": float(np.mean([m["time_sec"]["total"] for m in ms])),
                    "solver": ms[0]["solver"],
                    "c1_main": c1,
                    "c1_main_sd": c1_sd,
                    "tscil_offline_cnn": OFFLINE_CNN_REF.get(dataset),
                })
    return out_path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_feats(spec: str) -> list[str]:
    out: list[str] = []
    for part in str(spec).split(","):
        part = part.strip().upper()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(f"F{i}" for i in range(int(lo[1:]), int(hi[1:]) + 1))
        else:
            out.append(part)
    bad = [f for f in out if f not in FEATURE_SETS]
    if not out or bad:
        raise ValueError(f"bad feature set list {spec!r} (bad: {bad})")
    return [f for f in FEATURE_SETS if f in out]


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
    p.add_argument("--feats", default="F1-F5")
    p.add_argument("--seeds", default="0-4")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--n-jobs", type=int, default=1,
                   help="parallel runs; n_jobs * threads must be <= 8 (node cap)")
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    p.add_argument("--dry-run", action="store_true",
                   help="1 seed, tiny kernels, 400 fit / 400 val / 1000 test samples")
    return p


def main(argv=None) -> list[dict]:
    args = build_parser().parse_args(argv)
    if args.threads < 1 or args.threads > 8:
        raise SystemExit("--threads must be in 1..8 (shared node cap)")
    if args.n_jobs < 1 or args.n_jobs * args.threads > 8:
        raise SystemExit(
            f"--n-jobs * --threads = {args.n_jobs * args.threads} > 8 (shared node cap)"
        )
    for var in THREAD_ENV_VARS:
        os.environ[var] = str(args.threads)

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    for d in datasets:
        if d not in DATASETS:
            raise SystemExit(f"unknown dataset {d!r}")
    feats = parse_feats(args.feats)
    seeds = [0] if args.dry_run else parse_int_list(args.seeds)
    if not args.dry_run and datasets != ["wisdm", "grabmyo"]:
        print("[x1] note: spec datasets are wisdm + grabmyo", flush=True)

    import aeon

    cfg = {
        "dry_run": args.dry_run,
        "threads": int(args.threads),
        "results_dir": str(Path(args.results_dir).resolve()),
        "scale": dict(SCALE_DRY if args.dry_run else SCALE_FULL),
        "aeon_version": getattr(aeon, "__version__", "unknown"),
    }
    print(f"[x1] datasets={datasets} feats={feats} seeds={seeds} "
          f"threads={args.threads} dry_run={args.dry_run} aeon={cfg['aeon_version']}",
          flush=True)

    results = []
    cells = [(dataset, feat, seed) for dataset in datasets
             for feat in feats for seed in seeds]
    if args.n_jobs == 1:
        for dataset, feat, seed in cells:
            m = run_one(dataset, feat, seed, cfg)
            results.append(m)
            print(f"[x1] {m['run_id']}: d={m['d']} "
                  f"acc_std={m['acc_std']:.2f} acc_ext={m['acc_ext']:.2f} "
                  f"lam_std={m['lambda_std']:.4g} lam_ext={m['lambda_ext']:.4g} "
                  f"edge={m['edge_std']}/{m['edge_ext']} "
                  f"total={m['time_sec']['total']:.0f}s", flush=True)
    else:
        from joblib import Parallel, delayed

        results = Parallel(n_jobs=args.n_jobs, verbose=10)(
            delayed(run_one)(dataset, feat, seed, cfg) for dataset, feat, seed in cells
        )
        for m in results:
            print(f"[x1] {m['run_id']}: d={m['d']} "
                  f"acc_std={m['acc_std']:.2f} acc_ext={m['acc_ext']:.2f} "
                  f"lam_std={m['lambda_std']:.4g} lam_ext={m['lambda_ext']:.4g} "
                  f"edge={m['edge_std']}/{m['edge_ext']} "
                  f"total={m['time_sec']['total']:.0f}s", flush=True)
    if not args.dry_run:
        path = aggregate(cfg["results_dir"])
        print(f"[x1] wrote {path}", flush=True)
    return results


if __name__ == "__main__":
    main()
