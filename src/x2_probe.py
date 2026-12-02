"""Spec x2_probe: fast-signal probes for the WISDM / GrabMyo gap.

EXPLORATORY.  Same offline joint-ridge protocol as x1_offline (feature transform
fitted on all fit data, ridge on one-hot targets, lambda chosen on val, standard
and extended grids, test used for reporting only).  Reuses ``src/x1_offline.py``
by import; only the feature pipelines and the probe driver live here.

Probes (vs P0 = x1 F1, MiniRocket 10k on TSCIL-normalized input):
    P0  MiniRocket 10k on TSCIL-normalized input (baseline)
    P1  RanPAC-style lift: standardized MiniRocket 10k -> fixed Gaussian R
        (d x M, N(0, 1/d), seeded) -> ReLU -> ridge.  M in {10000, 20000}.
    P2  derivative channels: MiniRocket on [x, first difference of x (pad 1)]
    P3a identity input (no per-sample norm)
    P3b per-channel z-score (statistics from all fit data)
    P4  EMG envelopes: MiniRocket on [x, |x|, moving-average(window 8) of |x|]
    P5  bigger bank: MiniRocket 30k kernels, dual n x n solve when cheaper
    P6  best two of P1-P5 concatenated (picked on val accuracy only)

Derived-feature conventions (documented because the spec leaves them open):
    * first difference keeps the length: the last difference is repeated;
    * envelope = centered moving average of |x| over 8 samples, edge-replicated
      (``scipy.ndimage.uniform_filter1d``, mode="nearest");
    * the ReLU output of P1 is standardized again by the common ridge head,
      like every other feature block (per-column, ddof=0, over all fit data);
    * P6 concatenates the standardized feature blocks of its two sources and
      runs the same common head on the concatenation.

CLI:
    uv run python -m src.x2_probe --datasets wisdm,grabmyo --probes P0-P6 \\
        --threads 8 [--dry-run]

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
from src import x1_offline as x1  # noqa: E402
from src.head import standardize_apply  # noqa: E402
from src.run_n1 import split_indices  # noqa: E402
from src.tscil_data import DATASETS, load_dataset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

PROBES = ("P0", "P1", "P3a", "P3b", "P4", "P2", "P5", "P6")
# spec execution order (cheapest signal first); P0 baseline runs before it
PROBE_ORDER = ("P0", "P1", "P3a", "P3b", "P4", "P2", "P5", "P6")
P6_CANDIDATES = ("P1", "P3a", "P3b", "P4", "P2", "P5")
M_LIST = (10000, 20000)
BANK_KERNELS = 30000
MINI_KERNELS = 10000

SCALE_DRY = {
    "mini": 600,
    "bank": 600,
    "p1_m": (300, 500),
}
SCALE_FULL = {
    "mini": MINI_KERNELS,
    "bank": BANK_KERNELS,
    "p1_m": M_LIST,
}

BASELINE_REF = {"wisdm": 70.55}  # x1 F1 seed 0 pooled test accuracy
ENV_WINDOW = 8


# --------------------------------------------------------------------------- #
# derived channels / projections
# --------------------------------------------------------------------------- #
def random_projection(d: int, m: int, seed: int) -> np.ndarray:
    """Fixed Gaussian R (d x m) with entries N(0, 1/d), deterministic per seed."""
    assert d > 0 and m > 0
    rng = np.random.default_rng(int(seed))
    R = rng.standard_normal((int(d), int(m)), dtype=np.float64)
    R /= np.sqrt(float(d))
    assert R.shape == (d, m) and np.isfinite(R).all()
    return R


def random_lift(Phi: np.ndarray, m: int, seed: int) -> np.ndarray:
    """relu(Phi @ R) with R from ``random_projection``; shape (n, m)."""
    Phi = np.asarray(Phi, dtype=np.float64)
    assert Phi.ndim == 2 and Phi.shape[0] > 0
    R = random_projection(Phi.shape[1], m, seed)
    Z = np.maximum(Phi @ R, 0.0)
    assert Z.shape == (Phi.shape[0], m) and np.isfinite(Z).all()
    return Z


def derivative_channels(X: np.ndarray) -> np.ndarray:
    """Same-length first difference: dx[t] = x[t+1] - x[t], last value repeated."""
    X = np.asarray(X, dtype=np.float32)
    assert X.ndim == 3
    dx = np.diff(X, axis=2)
    dx = np.concatenate([dx, dx[..., -1:]], axis=2)
    assert dx.shape == X.shape
    return dx


def envelope_channels(X: np.ndarray, window: int = ENV_WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """|x| and its centered moving average over ``window`` samples (edge mode)."""
    from scipy.ndimage import uniform_filter1d

    X = np.asarray(X, dtype=np.float32)
    assert X.ndim == 3 and window >= 1
    amp = np.abs(X)
    env = uniform_filter1d(amp, size=int(window), axis=2, mode="nearest")
    assert amp.shape == env.shape == X.shape
    return amp, env.astype(np.float32)


def zscore_channels(X_fit: np.ndarray, X_val: np.ndarray, X_tst: np.ndarray):
    """Per-channel z-score with mean/std over all fit samples and time."""
    F = np.asarray(X_fit, dtype=np.float64)
    assert F.ndim == 3
    mean = F.mean(axis=(0, 2), keepdims=True)            # (1, C, 1)
    std = F.std(axis=(0, 2), keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    assert mean.shape == std.shape == (1, F.shape[1], 1)
    out = []
    for X in (X_fit, X_val, X_tst):
        A = np.asarray(X, dtype=np.float64)
        out.append(((A - mean) / std).astype(np.float32))
    return out


# --------------------------------------------------------------------------- #
# feature pipelines
# --------------------------------------------------------------------------- #
def _mini_features(X_fit, X_val, X_tst, seed: int, n_kernels: int):
    """Fit MiniRocket on fit data; float64 features for fit / val / test."""
    from aeon.transformations.collection.convolution_based import MiniRocket

    tr = MiniRocket(n_kernels=int(n_kernels), n_jobs=1, random_state=seed)
    tr.fit(np.asarray(X_fit, dtype=np.float32))
    assert tr.n_kernels == int(n_kernels)
    Z_fit = x1.featurize([tr], X_fit)
    Z_val = x1.featurize([tr], X_val)
    Z_tst = x1.featurize([tr], X_tst)
    assert Z_fit.shape[1] == Z_val.shape[1] == Z_tst.shape[1]
    return Z_fit, Z_val, Z_tst


def _norm_inputs(probe: str, dataset: str, X_fit, X_val, X_tst):
    """Per-probe input normalization applied after the dev split."""
    if probe == "P3a":
        return [np.asarray(X, dtype=np.float32) for X in (X_fit, X_val, X_tst)]
    if probe == "P3b":
        return zscore_channels(X_fit, X_val, X_tst)
    return [features.normalize_input(X, dataset) for X in (X_fit, X_val, X_tst)]


def probe_features(probe: str, dataset: str, X_fit, X_val, X_tst,
                   seed: int, cfg: dict, variant: str | None = None):
    """Feature blocks (fit, val, test) + metadata for one probe.

    Blocks are the input to the common ridge head: standardization over all fit
    data happens in ``run_one`` after concatenation (P6) or directly.
    """
    scale = cfg["scale"]
    meta = {"variant": variant, "max_primal_d": None, "n_kernels": None}

    if probe == "P1":
        m = int(str(variant).lstrip("M"))
        Xf, Xv, Xt = _norm_inputs("P0", dataset, X_fit, X_val, X_tst)
        Pf, Pv, Pt = _mini_features(Xf, Xv, Xt, seed, scale["mini"])
        mean, std = x1.standardize_all(Pf)
        Zf = standardize_apply(Pf, mean, std)
        Zv = standardize_apply(Pv, mean, std)
        Zt = standardize_apply(Pt, mean, std)
        del Pf, Pv, Pt
        Lf = random_lift(Zf, m, seed)
        Lv = random_lift(Zv, m, seed)
        Lt = random_lift(Zt, m, seed)
        meta.update({"m": m, "n_kernels": int(scale["mini"])})
        return Lf, Lv, Lt, meta

    if probe == "P0":
        Xf, Xv, Xt = _norm_inputs(probe, dataset, X_fit, X_val, X_tst)
        Zf, Zv, Zt = _mini_features(Xf, Xv, Xt, seed, scale["mini"])
        meta["n_kernels"] = int(scale["mini"])
        return Zf, Zv, Zt, meta

    if probe == "P2":
        Xf, Xv, Xt = _norm_inputs(probe, dataset, X_fit, X_val, X_tst)
        Af = np.concatenate([Xf, derivative_channels(Xf)], axis=1)
        Av = np.concatenate([Xv, derivative_channels(Xv)], axis=1)
        At = np.concatenate([Xt, derivative_channels(Xt)], axis=1)
        Zf, Zv, Zt = _mini_features(Af, Av, At, seed, scale["mini"])
        meta["n_kernels"] = int(scale["mini"])
        return Zf, Zv, Zt, meta

    if probe == "P4":
        Xf, Xv, Xt = _norm_inputs(probe, dataset, X_fit, X_val, X_tst)
        af, ef = envelope_channels(Xf)
        av, ev = envelope_channels(Xv)
        at, et = envelope_channels(Xt)
        Af = np.concatenate([Xf, af, ef], axis=1)
        Av = np.concatenate([Xv, av, ev], axis=1)
        At = np.concatenate([Xt, at, et], axis=1)
        Zf, Zv, Zt = _mini_features(Af, Av, At, seed, scale["mini"])
        meta["n_kernels"] = int(scale["mini"])
        return Zf, Zv, Zt, meta

    if probe == "P5":
        Xf, Xv, Xt = _norm_inputs(probe, dataset, X_fit, X_val, X_tst)
        Zf, Zv, Zt = _mini_features(Xf, Xv, Xt, seed, scale["bank"])
        meta["n_kernels"] = int(scale["bank"])
        # dual is cheaper when n_fit < d + 1 (spec P5)
        meta["max_primal_d"] = int(Zf.shape[0] - 1)
        return Zf, Zv, Zt, meta

    if probe in ("P3a", "P3b"):
        Xf, Xv, Xt = _norm_inputs(probe, dataset, X_fit, X_val, X_tst)
        Zf, Zv, Zt = _mini_features(Xf, Xv, Xt, seed, scale["mini"])
        meta["n_kernels"] = int(scale["mini"])
        return Zf, Zv, Zt, meta

    raise ValueError(f"probe_features called with {probe!r}; P6 is handled by run_one")


# --------------------------------------------------------------------------- #
# ridge fit + evaluation (same protocol as x1)
# --------------------------------------------------------------------------- #
def fit_eval(Z_fit, Y_fit, Z_val, y_val, Z_tst, y_tst, max_primal_d=None):
    """Ridge on the common protocol; returns chosen lambdas, accs and timings."""
    t0 = time.perf_counter()
    mpd = x1.MAX_PRIMAL_D if max_primal_d is None else int(max_primal_d)
    ridge = x1.OfflineRidge(Z_fit, Y_fit, max_primal_d=mpd)
    t_gram = time.perf_counter() - t0

    t0 = time.perf_counter()
    lam_std, idx_std, val_accs_std = x1.pick_lambda(ridge, Z_val, y_val, x1.GRID_STD)
    lam_ext, idx_ext, val_accs_ext = x1.pick_lambda(ridge, Z_val, y_val, x1.GRID_EXT)
    t_solve = time.perf_counter() - t0

    t0 = time.perf_counter()
    W_std = ridge.solve_all([lam_std])[0]
    W_ext = ridge.solve_all([lam_ext])[0]
    pred_std = x1.predict(Z_tst, W_std)
    pred_ext = x1.predict(Z_tst, W_ext)
    out = {
        "solver": ridge.mode,
        "lambda_std": lam_std,
        "lambda_ext": lam_ext,
        "edge_std": x1.on_grid_edge(idx_std, x1.GRID_STD),
        "edge_ext": x1.on_grid_edge(idx_ext, x1.GRID_EXT),
        "val_acc_std": float(val_accs_std[idx_std]),
        "val_acc_ext": float(val_accs_ext[idx_ext]),
        "acc_std": x1.accuracy_pooled(pred_std, y_tst),
        "acc_ext": x1.accuracy_pooled(pred_ext, y_tst),
        "macro_std": x1.accuracy_macro(pred_std, y_tst),
        "macro_ext": x1.accuracy_macro(pred_ext, y_tst),
        "per_class_acc_ext": {
            int(c): float(100.0 * np.mean(pred_ext[y_tst == c] == c))
            for c in np.unique(y_tst)
        },
        "val_accs_std": [float(a) for a in val_accs_std],
        "val_accs_ext": [float(a) for a in val_accs_ext],
        "time_sec": {"gram_eigh": float(t_gram), "solve": float(t_solve),
                     "evaluate": float(time.perf_counter() - t0)},
    }
    return out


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
        "exp_id": "x2_probe",
        "timestamp": metrics["timestamp"],
        "gpu": None,
        "models": {"impl": "opencode-go/deepseek-v4.1-flash#high", "review": None},
        "params": {"dataset": metrics["dataset"], "probe": metrics["probe"],
                   "variant": metrics["variant"], "seed": metrics["seed"],
                   "d": metrics["d"], "n_kernels": metrics["n_kernels"],
                   "threads": metrics["threads"]},
        "metrics": {"val_acc_ext": metrics["val_acc_ext"],
                    "acc_ext": metrics["acc_ext"], "acc_std": metrics["acc_std"],
                    "macro_ext": metrics["macro_ext"],
                    "lambda_ext": metrics["lambda_ext"],
                    "lambda_std": metrics["lambda_std"]},
        "duration_sec": metrics["time_sec"]["total"],
        "status": "ok",
        "notes": "dry_run" if metrics["dry_run"] else metrics.get("p6_sources", ""),
    })
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(line + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def run_one(dataset: str, probe: str, seed: int, cfg: dict,
            variant: str | None = None, p6_sources=None) -> dict:
    """One (dataset, probe, seed) cell; writes raw_x2/<run_id>/metrics.json."""
    t_start = time.perf_counter()
    dry = bool(cfg["dry_run"])
    label = probe if not variant else f"{probe}_{variant}"
    run_id = f"{dataset}_{label}_s{seed}" + ("_dry" if dry else "")
    run_dir = Path(cfg["results_dir"]) / "raw_x2" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    assert probe in PROBES

    X_tr, y_tr, X_te, y_te = load_dataset(dataset)
    n_classes = int(DATASETS[dataset]["n_classes"])

    # dev split identical to x1 / n1_main (all classes at once)
    rng_split = np.random.default_rng(seed)
    fit_idx, early_idx, val_idx = split_indices(y_tr, list(range(n_classes)), rng_split)
    if dry:
        rng_sub = np.random.default_rng(seed)
        def _sub(idx, n):
            return np.sort(rng_sub.choice(idx, size=min(n, idx.size), replace=False))
        fit_idx, val_idx = _sub(fit_idx, 400), _sub(val_idx, 400)
        mask = np.isin(y_te, np.arange(n_classes))
        test_idx = np.flatnonzero(mask)
        test_idx = np.sort(rng_sub.choice(test_idx, size=min(1000, test_idx.size),
                                          replace=False))
    else:
        test_idx = np.arange(y_te.size)

    X_fit, X_val, X_tst = X_tr[fit_idx], X_tr[val_idx], X_te[test_idx]
    y_fit, y_val, y_tst = y_tr[fit_idx], y_tr[val_idx], y_te[test_idx]

    t0 = time.perf_counter()
    if probe == "P6":
        assert p6_sources and len(p6_sources) == 2, p6_sources
        blocks = [probe_features(src["probe"], dataset, X_fit, X_val, X_tst,
                                 seed, cfg, variant=src.get("variant"))
                  for src in p6_sources]
        Phi_fit = np.hstack([b[0] for b in blocks])
        Phi_val = np.hstack([b[1] for b in blocks])
        Phi_tst = np.hstack([b[2] for b in blocks])
        n_kernels = [b[3]["n_kernels"] for b in blocks]
        max_primal_d = None  # default x1 rule (dual only above 25k)
        del blocks
    else:
        Phi_fit, Phi_val, Phi_tst, meta = probe_features(
            probe, dataset, X_fit, X_val, X_tst, seed, cfg, variant=variant)
        n_kernels = meta["n_kernels"]
        max_primal_d = meta["max_primal_d"]
    t_xform = time.perf_counter() - t0

    d = int(Phi_fit.shape[1])
    assert Phi_val.shape[1] == d and Phi_tst.shape[1] == d
    assert np.isfinite(Phi_fit).all() and np.isfinite(Phi_val).all() \
        and np.isfinite(Phi_tst).all()

    t0 = time.perf_counter()
    mean, std = x1.standardize_all(Phi_fit)
    Z_fit = standardize_apply(Phi_fit, mean, std)
    del Phi_fit
    Y_fit = np.zeros((Z_fit.shape[0], n_classes), dtype=np.float64)
    Y_fit[np.arange(Z_fit.shape[0]), y_fit] = 1.0
    Z_val = standardize_apply(Phi_val, mean, std)
    Z_tst = standardize_apply(Phi_tst, mean, std)
    del Phi_val, Phi_tst
    t_std = time.perf_counter() - t0

    ev = fit_eval(Z_fit, Y_fit, Z_val, y_val, Z_tst, y_tst, max_primal_d)
    del Z_fit, Z_val, Z_tst

    total = time.perf_counter() - t_start
    assert np.isfinite([ev["acc_std"], ev["acc_ext"],
                        ev["macro_std"], ev["macro_ext"]]).all()
    metrics = {
        "run_id": run_id,
        "dataset": dataset,
        "probe": probe,
        "variant": variant,
        "p6_sources": p6_sources,
        "seed": seed,
        "dry_run": dry,
        "d": d,
        "d_prime": d + 1,
        "solver": ev["solver"],
        "n_classes": n_classes,
        "n_fit": int(fit_idx.size),
        "n_early_stop": int(early_idx.size),
        "n_val": int(val_idx.size),
        "n_test": int(test_idx.size),
        "n_kernels": n_kernels,
        "grid_std": [float(x) for x in x1.GRID_STD],
        "grid_ext": [float(x) for x in x1.GRID_EXT],
        "lambda_std": ev["lambda_std"],
        "lambda_ext": ev["lambda_ext"],
        "edge_std": ev["edge_std"],
        "edge_ext": ev["edge_ext"],
        "val_acc_std": ev["val_acc_std"],
        "val_acc_ext": ev["val_acc_ext"],
        "acc_std": ev["acc_std"],
        "acc_ext": ev["acc_ext"],
        "macro_std": ev["macro_std"],
        "macro_ext": ev["macro_ext"],
        "val_accs_std": ev["val_accs_std"],
        "val_accs_ext": ev["val_accs_ext"],
        "per_class_acc_ext": ev["per_class_acc_ext"],
        "time_sec": {
            "transform": float(t_xform),
            "standardize": float(t_std),
            "gram_eigh": ev["time_sec"]["gram_eigh"],
            "solve": ev["time_sec"]["solve"],
            "evaluate": ev["time_sec"]["evaluate"],
            "total": float(total),
        },
        "threads": int(cfg["threads"]),
        "threads_env": os.environ.get("OMP_NUM_THREADS"),
        "aeon_version": cfg["aeon_version"],
        "numpy_version": np.__version__,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "test_used_for_reporting_only": True,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (run_dir / "config.json").write_text(json.dumps({
        "run_id": run_id, "dataset": dataset, "probe": probe,
        "variant": variant, "p6_sources": p6_sources, "seed": seed,
        "dry_run": dry, "threads": int(cfg["threads"]),
        "n_fit": int(fit_idx.size), "n_val": int(val_idx.size),
        "n_test": int(test_idx.size), "n_kernels": n_kernels,
        "split": "per-class 80/10/10, np.random.default_rng(seed), all classes",
    }, indent=2) + "\n")
    _append_results_jsonl(metrics)
    return metrics


# --------------------------------------------------------------------------- #
# P6 selection and report
# --------------------------------------------------------------------------- #
def select_p6(results: list[dict]) -> list[dict]:
    """Two best P1-P5 sources by val accuracy (ties: earlier probe in order)."""
    cands = [m for m in results if m["probe"] in P6_CANDIDATES]
    if len(cands) < 2:
        raise ValueError(f"need >= 2 candidate probes for P6, got {len(cands)}")
    order = {p: i for i, p in enumerate(P6_CANDIDATES)}
    cands.sort(key=lambda m: (-m["val_acc_ext"], order[m["probe"]]))
    chosen = cands[:2]
    return [{"probe": m["probe"], "variant": m["variant"]} for m in chosen]


def _row_label(m: dict) -> str:
    p, v = m["probe"], m.get("variant")
    if p == "P0":
        return "P0 baseline (x1 F1)"
    if p == "P1":
        return f"P1 lift M={str(v).lstrip('M')}"
    if p == "P3a":
        return "P3a identity"
    if p == "P3b":
        return "P3b z-score"
    if p == "P4":
        return "P4 envelope"
    if p == "P2":
        return "P2 diff"
    if p == "P5":
        return f"P5 bank {int(m['n_kernels']) // 1000}k"
    if p == "P6":
        src = " + ".join(
            s["probe"] + (f" M={str(s['variant']).lstrip('M')}"
                          if s.get("variant") else "")
            for s in (m.get("p6_sources") or []))
        return f"P6 {src}"
    return p


def _sort_key(m: dict):
    p = m["probe"]
    base = p.rstrip("ab")
    v = str(m.get("variant") or "")
    return (PROBES.index(p) if p in PROBES else len(PROBES), v)


def write_report(results_dir: str | Path, path: str | Path) -> Path:
    """Rewrite the incremental markdown report from all raw_x2 metrics."""
    raw = Path(results_dir) / "raw_x2"
    rows = []
    if raw.is_dir():
        for mp in sorted(raw.glob("*/metrics.json")):
            m = json.loads(mp.read_text())
            if m.get("dry_run"):
                continue
            rows.append(m)
    rows.sort(key=lambda m: (m["dataset"] != "wisdm", _sort_key(m)))

    lines = [
        "# x2_probe — fast-signal probes (EXPLORATORY)",
        "Spec: experiments/specs/x2_probe.md. Seed 0. Offline joint ridge, extended grid "
        "logspace(-3,7,21); lambda on val, test reporting only. `*` = lambda on a grid edge.",
        f"Threads: 8. d = feature dim before bias. Data: TSCIL dev split (fit/val), "
        f"held-out test.",
        "",
        "| dataset | probe | d | val acc | test acc | lambda | time |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in rows:
        lam = f"{m['lambda_ext']:.4g}" + ("*" if m["edge_ext"] else "")
        lines.append(
            f"| {m['dataset']} | {_row_label(m)} | {m['d']} | "
            f"{m['val_acc_ext']:.2f} | {m['acc_ext']:.2f} | {lam} | "
            f"{m['time_sec']['total']:.0f}s |"
        )
    lines.append("")
    lines.append("Standard-grid test accuracy is in each run's metrics.json "
                 "(acc_std). Test acc is pooled over all classes.")
    p0 = [m for m in rows if m["probe"] == "P0" and m["dataset"] == "wisdm"]
    if p0:
        lines.append(f"Sanity: wisdm P0 = {p0[0]['acc_ext']:.2f} vs x1 F1 seed-0 "
                     f"{BASELINE_REF['wisdm']:.2f} (differs only by ext-grid lambda choice).")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_probes(spec: str) -> list[str]:
    out: list[str] = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            # probe labels are not a numeric range; support only P0-P6 shorthand
            order = list(PROBE_ORDER)
            assert lo in order and hi in order, f"bad probe range {part!r}"
            out.extend(order[order.index(lo):order.index(hi) + 1])
        else:
            out.append(part)
    unknown = [p for p in out if p not in PROBES]
    if not out or unknown:
        raise ValueError(f"bad probe list {spec!r} (unknown: {unknown})")
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--datasets", default="wisdm,grabmyo")
    p.add_argument("--probes", default="P0,P1,P3a,P3b,P4,P2,P5,P6")
    p.add_argument("--seeds", default="0")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    p.add_argument("--report", default=str(REPO_ROOT / "experiments" / "reports"
                                            / "x2_report.md"))
    p.add_argument("--dry-run", action="store_true",
                   help="tiny kernels, 400 fit / 400 val / 1000 test samples")
    return p


def main(argv=None) -> list[dict]:
    args = build_parser().parse_args(argv)
    if args.threads < 1 or args.threads > 8:
        raise SystemExit("--threads must be in 1..8 (shared node cap)")
    for var in THREAD_ENV_VARS:
        os.environ[var] = str(args.threads)

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    for d in datasets:
        if d not in DATASETS:
            raise SystemExit(f"unknown dataset {d!r}")
    probes = parse_probes(args.probes)
    seeds = [0]  # spec x2_probe: seed 0 only

    import aeon

    cfg = {
        "dry_run": args.dry_run,
        "threads": int(args.threads),
        "results_dir": str(Path(args.results_dir).resolve()),
        "scale": dict(SCALE_DRY if args.dry_run else SCALE_FULL),
        "aeon_version": getattr(aeon, "__version__", "unknown"),
    }
    print(f"[x2] datasets={datasets} probes={probes} seeds={seeds} "
          f"threads={args.threads} dry_run={args.dry_run} aeon={cfg['aeon_version']}",
          flush=True)

    results: list[dict] = []

    def _emit(m: dict):
        results.append(m)
        print(f"[x2] {m['run_id']}: d={m['d']} solver={m['solver']} "
              f"val_acc={m['val_acc_ext']:.2f} acc_ext={m['acc_ext']:.2f} "
              f"lam_ext={m['lambda_ext']:.4g} edge={m['edge_ext']} "
              f"total={m['time_sec']['total']:.0f}s", flush=True)
        if not args.dry_run:
            write_report(cfg["results_dir"], args.report)

    for dataset in datasets:
        # baseline first, then the spec's probe order
        order = [p for p in ("P0",) + tuple(PROBE_ORDER) if p in probes]
        order = list(dict.fromkeys(order))
        for probe in order:
            for seed in seeds:
                if probe == "P1":
                    for m in cfg["scale"]["p1_m"]:
                        _emit(run_one(dataset, "P1", seed, cfg, variant=f"M{m}"))
                elif probe == "P6":
                    ds_results = [m for m in results if m["dataset"] == dataset]
                    sources = select_p6(ds_results)
                    variant = "+".join(
                        s["probe"] + (f"_{s['variant']}" if s.get("variant") else "")
                        for s in sources)
                    _emit(run_one(dataset, "P6", seed, cfg, variant=variant,
                                  p6_sources=sources))
                else:
                    _emit(run_one(dataset, probe, seed, cfg))

    if not args.dry_run:
        path = write_report(cfg["results_dir"], args.report)
        print(f"[x2] wrote {path}", flush=True)
    return results


if __name__ == "__main__":
    main()
