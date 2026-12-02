"""Spec x3_wide_lift: wider random ReLU lift for MiniRocket features (EXPLORATORY).

Follows x2 P1: MiniRocket 10k (TSCIL input norm) -> per-feature
standardisation -> fixed Gaussian R (d x M, N(0, 1/d), seeded) -> ReLU ->
joint ridge.  x3 widens the lift (M up to 80000) and repeats it on GrabMyo,
including a check of the input normalisation (TSCIL LayerNorm vs identity).

Protocol (identical to x2_probe): offline joint fit on all fit data, one-hot
targets, lambda chosen on val over the standard and extended grids, test used
for reporting only, seed 0.

Solver rule (spec): primal (M x M Gram) when M <= n_fit, otherwise the dual
(n x n kernel Gram) form.  Both are exactly ridge on the lifted features; the
equivalence is tested on tiny data in ``tests/test_x3.py``.

Runs, in order (``--steps 1-4``):
    1. grabmyo  M=20000  TSCIL LayerNorm input
    2. grabmyo  M=20000  identity input
    3. wisdm    M=40000, M=80000  (TSCIL norm; identity for wisdm)
    4. grabmyo  M=40000  using the step-1/2 input norm with the better val acc

The primal Gram size is recorded for every M (memory note: an incremental
deployment would have to hold it) but never optimised.

CLI:
    uv run python -m src.x3_wide_lift --steps 1-4 --threads 16 [--dry-run]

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
from src import x2_probe as x2  # noqa: E402
from src.head import standardize_apply  # noqa: E402
from src.run_n1 import split_indices  # noqa: E402
from src.tscil_data import DATASETS, load_dataset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

EXP_ID = "x3_wide_lift"
SEED = 0
MINI_KERNELS = 10_000
NORMS = ("tscil", "identity")
STEP4_M = 40_000

# (dataset, M, input-norm) cells of steps 1-3; step 4 depends on steps 1-2.
STEPS = {
    1: (("grabmyo", 20_000, "tscil"),),
    2: (("grabmyo", 20_000, "identity"),),
    3: (("wisdm", 40_000, "tscil"), ("wisdm", 80_000, "tscil")),
}
STEPS_ALL = (1, 2, 3, 4)

# dry-run: tiny bank / lift and 400 fit / 400 val / 1000 test samples
SCALE_DRY = {"mini": 600, "m": 800}
SCALE_FULL = {"mini": MINI_KERNELS, "m": None}


# --------------------------------------------------------------------------- #
# memory note
# --------------------------------------------------------------------------- #
def primal_gram_mib(m: int) -> float:
    """Size of the primal M x M Gram matrix in MiB at float32."""
    assert int(m) > 0
    return float(int(m) ** 2 * 4 / 1024.0 ** 2)


# --------------------------------------------------------------------------- #
# solver selection
# --------------------------------------------------------------------------- #
def choose_max_primal_d(m: int, n_fit: int) -> int:
    """``max_primal_d`` for x1.OfflineRidge that yields the spec's rule.

    x1 picks primal when ``d + 1 <= max_primal_d``.  Spec: primal iff
    M <= n_fit, dual otherwise.
    """
    assert int(m) > 0 and int(n_fit) > 0
    return int(m) + 1 if int(m) <= int(n_fit) else 0


# --------------------------------------------------------------------------- #
# feature pipeline (x2 P1 lift, input norm selectable)
# --------------------------------------------------------------------------- #
def _input_norm(norm: str, X: np.ndarray, dataset: str) -> np.ndarray:
    """TSCIL-normalised (``features.normalize_input``) or identity input."""
    assert norm in NORMS, f"unknown input norm {norm!r}"
    if norm == "identity":
        X = np.asarray(X, dtype=np.float32)
        assert X.ndim == 3 and np.isfinite(X).all()
        return X
    return features.normalize_input(X, dataset)


def lift_block(dataset: str, X_fit, X_val, X_tst, m: int, seed: int,
               norm: str, n_kernels: int = MINI_KERNELS):
    """MiniRocket -> standardise -> relu(Phi R): blocks (fit, val, test).

    Exactly x2's P1 pipeline (same standardisation, same seeded R, same
    relu), with the input normalisation chosen explicitly.
    """
    assert norm in NORMS and int(m) > 0 and int(n_kernels) > 0
    Xf = _input_norm(norm, X_fit, dataset)
    Xv = _input_norm(norm, X_val, dataset)
    Xt = _input_norm(norm, X_tst, dataset)
    Pf, Pv, Pt = x2._mini_features(Xf, Xv, Xt, seed, int(n_kernels))
    d_mini = int(Pf.shape[1])
    assert d_mini > 0 and Pv.shape[1] == Pt.shape[1] == d_mini
    mean, std = x1.standardize_all(Pf)
    Zf = standardize_apply(Pf, mean, std)
    Zv = standardize_apply(Pv, mean, std)
    Zt = standardize_apply(Pt, mean, std)
    del Pf, Pv, Pt

    # one fixed projection matrix shared by all three splits (x2 semantics)
    R = x2.random_projection(d_mini, int(m), seed)
    Lf = np.maximum(Zf @ R, 0.0)
    del Zf
    Lv = np.maximum(Zv @ R, 0.0)
    del Zv
    Lt = np.maximum(Zt @ R, 0.0)
    del Zt, R
    assert Lf.shape == (X_fit.shape[0], int(m))
    assert Lv.shape == (X_val.shape[0], int(m))
    assert Lt.shape == (X_tst.shape[0], int(m))
    assert np.isfinite(Lf).all() and np.isfinite(Lv).all() and np.isfinite(Lt).all()
    assert (Lf >= 0).all() and (Lv >= 0).all() and (Lt >= 0).all()
    return Lf, Lv, Lt, {"d_mini": d_mini, "n_kernels": int(n_kernels), "m": int(m)}


# --------------------------------------------------------------------------- #
# ridge fit + evaluation (same protocol as x1 / x2)
# --------------------------------------------------------------------------- #
def fit_eval(Z_fit, Y_fit, Z_val, y_val, Z_tst, y_tst, m: int, n_fit: int):
    """Ridge on the common protocol, asserting the spec's primal/dual rule."""
    t0 = time.perf_counter()
    mpd = choose_max_primal_d(m, n_fit)
    ridge = x1.OfflineRidge(Z_fit, Y_fit, max_primal_d=mpd)
    expected = "primal" if int(m) <= int(n_fit) else "dual"
    assert ridge.mode == expected, f"solver {ridge.mode} != spec {expected}"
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
        "exp_id": EXP_ID,
        "timestamp": metrics["timestamp"],
        "gpu": None,
        "models": {"impl": "opencode-go/deepseek-v4.1-flash#high", "review": None},
        "params": {"dataset": metrics["dataset"], "m": metrics["m"],
                   "input_norm": metrics["input_norm"], "seed": metrics["seed"],
                   "n_kernels": metrics["n_kernels"], "d_mini": metrics["d_mini"],
                   "n_fit": metrics["n_fit"], "solver": metrics["solver"],
                   "threads": metrics["threads"]},
        "metrics": {"val_acc_ext": metrics["val_acc_ext"],
                    "acc_ext": metrics["acc_ext"], "acc_std": metrics["acc_std"],
                    "macro_ext": metrics["macro_ext"],
                    "lambda_ext": metrics["lambda_ext"],
                    "lambda_std": metrics["lambda_std"],
                    "primal_gram_mib_fp32": metrics["primal_gram_mib_fp32"]},
        "duration_sec": metrics["time_sec"]["total"],
        "status": "ok",
        "notes": "dry_run" if metrics["dry_run"] else f"step{metrics['step']}",
    })
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(line + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def run_one(dataset: str, m: int, norm: str, step: int, seed: int, cfg: dict) -> dict:
    """One (dataset, M, input-norm) cell; writes raw_x3/<run_id>/metrics.json."""
    t_start = time.perf_counter()
    dry = bool(cfg["dry_run"])
    m_eff = int(min(m, cfg["scale"]["m"])) if dry else int(m)
    run_id = f"{dataset}_M{int(m)}_{norm}_s{seed}" + ("_dry" if dry else "")
    run_dir = Path(cfg["results_dir"]) / "raw_x3" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    assert dataset in DATASETS and norm in NORMS and step in STEPS_ALL

    metrics_path = run_dir / "metrics.json"
    if metrics_path.is_file():
        prev = json.loads(metrics_path.read_text())
        if (prev.get("dataset") == dataset and int(prev.get("m", -1)) == m_eff
                and int(prev.get("m_spec", -1)) == int(m)
                and prev.get("input_norm") == norm
                and bool(prev.get("dry_run")) == dry):
            print(f"[x3] resume {run_id} (metrics.json present)", flush=True)
            return prev

    X_tr, y_tr, X_te, y_te = load_dataset(dataset)
    n_classes = int(DATASETS[dataset]["n_classes"])

    # dev split identical to x1 / x2 (per-class 80/10/10, all classes at once)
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
    Phi_fit, Phi_val, Phi_tst, meta = lift_block(
        dataset, X_fit, X_val, X_tst, m_eff, seed, norm, cfg["scale"]["mini"])
    t_xform = time.perf_counter() - t0
    del X_tr, X_te, X_fit, X_val, X_tst

    d = int(Phi_fit.shape[1])
    assert d == m_eff and Phi_val.shape[1] == d and Phi_tst.shape[1] == d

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

    n_fit = int(fit_idx.size)
    ev = fit_eval(Z_fit, Y_fit, Z_val, y_val, Z_tst, y_tst, m_eff, n_fit)
    del Z_fit, Z_val, Z_tst, Y_fit

    total = time.perf_counter() - t_start
    assert np.isfinite([ev["acc_std"], ev["acc_ext"],
                        ev["macro_std"], ev["macro_ext"]]).all()
    metrics = {
        "run_id": run_id,
        "exp_id": EXP_ID,
        "step": int(step),
        "dataset": dataset,
        "input_norm": norm,
        "m": m_eff,
        "m_spec": int(m),
        "seed": seed,
        "dry_run": dry,
        "d_mini": meta["d_mini"],
        "n_kernels": meta["n_kernels"],
        "d": d,
        "d_prime": d + 1,
        "solver": ev["solver"],
        "primal_gram_mib_fp32": float(primal_gram_mib(m_eff)),
        "n_classes": n_classes,
        "n_fit": n_fit,
        "n_early_stop": int(early_idx.size),
        "n_val": int(val_idx.size),
        "n_test": int(test_idx.size),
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
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    (run_dir / "config.json").write_text(json.dumps({
        "run_id": run_id, "dataset": dataset, "input_norm": norm, "m": m_eff,
        "seed": seed, "step": int(step), "dry_run": dry,
        "threads": int(cfg["threads"]), "n_kernels": meta["n_kernels"],
        "n_fit": n_fit, "n_val": int(val_idx.size), "n_test": int(test_idx.size),
        "solver_rule": "primal iff M <= n_fit, else dual",
        "split": "per-class 80/10/10, np.random.default_rng(seed), all classes",
    }, indent=2) + "\n")
    _append_results_jsonl(metrics)
    return metrics


# --------------------------------------------------------------------------- #
# step-4 norm choice + report
# --------------------------------------------------------------------------- #
def pick_step4_norm(results: list[dict]) -> str:
    """Input norm of steps 1-2 with the better val accuracy (ties: step 1)."""
    rows = [m for m in results
            if int(m.get("step", 0)) in (1, 2)
            and m.get("dataset") == "grabmyo" and not m.get("dry_run")]
    if {int(m["step"]) for m in rows} != {1, 2}:
        raise ValueError(f"need grabmyo steps 1 and 2 before step 4, got "
                         f"{sorted(m.get('run_id') for m in rows)}")
    rows.sort(key=lambda m: int(m["step"]))
    best = max(rows, key=lambda m: m["val_acc_ext"])
    return best["input_norm"]


def load_rows(results_dir: str | Path) -> list[dict]:
    """All non-dry raw_x3 metrics rows."""
    raw = Path(results_dir) / "raw_x3"
    rows = []
    if raw.is_dir():
        for mp in sorted(raw.glob("*/metrics.json")):
            m = json.loads(mp.read_text())
            if m.get("dry_run"):
                continue
            rows.append(m)
    return rows


def write_report(results_dir: str | Path, path: str | Path) -> Path:
    """Rewrite the incremental markdown report from all raw_x3 metrics."""
    rows = load_rows(results_dir)
    rows.sort(key=lambda m: (int(m["step"]), m["dataset"], int(m["m"])))

    lines = [
        "# x3_wide_lift — wider random ReLU lift (EXPLORATORY)",
        "Spec: experiments/specs/x3_wide_lift.md. Seed 0. MiniRocket 10k -> "
        "fixed Gaussian R (N(0,1/d)) -> ReLU -> joint ridge, offline fit.",
        "Extended grid logspace(-3,7,21); lambda on val, test reporting only. "
        "`*` = lambda on a grid edge. Threads: 16.",
        "",
        "| dataset | input norm | M | val acc | test acc | lambda | time | "
        "primal G MiB fp32 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in rows:
        lam = f"{m['lambda_ext']:.4g}" + ("*" if m["edge_ext"] else "")
        lines.append(
            f"| {m['dataset']} | {m['input_norm']} | {m['m']} | "
            f"{m['val_acc_ext']:.2f} | {m['acc_ext']:.2f} | {lam} | "
            f"{m['time_sec']['total']:.0f}s | {m['primal_gram_mib_fp32']:.0f} |"
        )
    lines.append("")
    steps12 = {int(m["step"]): m for m in rows if int(m["step"]) in (1, 2)}
    if set(steps12) == {1, 2}:
        winner = pick_step4_norm(rows)
        lines.append(f"Step 4 uses input norm `{winner}` (better val acc of steps 1-2).")
    lines.append("WISDM's TSCIL input norm is identity. Primal Gram = M x M "
                 "float32 (bias column adds < 1 MiB).")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_steps(spec: str) -> list[int]:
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
    unknown = [s for s in out if s not in STEPS_ALL]
    if not out or unknown:
        raise ValueError(f"bad step list {spec!r} (unknown: {unknown})")
    return list(dict.fromkeys(out))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--steps", default="1-4",
                   help="steps to run in the given order (spec order 1-4)")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    p.add_argument("--report", default=str(REPO_ROOT / "experiments" / "reports"
                                            / "x3_report.md"))
    p.add_argument("--dry-run", action="store_true",
                   help="tiny kernels/lift, 400 fit / 400 val / 1000 test samples")
    return p


def main(argv=None) -> list[dict]:
    args = build_parser().parse_args(argv)
    if args.threads < 1 or args.threads > 16:
        raise SystemExit("--threads must be in 1..16 (node cap)")
    if args.seed != SEED:
        raise SystemExit(f"spec x3_wide_lift fixes seed {SEED}")
    for var in THREAD_ENV_VARS:
        os.environ[var] = str(args.threads)

    steps = parse_steps(args.steps)
    import aeon

    cfg = {
        "dry_run": bool(args.dry_run),
        "threads": int(args.threads),
        "results_dir": str(Path(args.results_dir).resolve()),
        "scale": dict(SCALE_DRY if args.dry_run else SCALE_FULL),
        "aeon_version": getattr(aeon, "__version__", "unknown"),
    }
    print(f"[x3] steps={steps} seed={args.seed} threads={args.threads} "
          f"dry_run={args.dry_run} aeon={cfg['aeon_version']}", flush=True)

    results: list[dict] = []
    for step in steps:
        if step == 4:
            if args.dry_run:
                norm = "tscil"  # smoke mode: no real step-1/2 comparison
            else:
                rows = load_rows(cfg["results_dir"])
                for r in results:  # include this process's fresh rows
                    if all(r["run_id"] != q["run_id"] for q in rows):
                        rows.append(r)
                norm = pick_step4_norm(rows)
                print(f"[x3] step 4 input norm from steps 1-2: {norm}", flush=True)
            cells = (("grabmyo", STEP4_M, norm),)
        else:
            cells = STEPS[step]

        for dataset, m, norm in cells:
            metrics = run_one(dataset, m, norm, step, args.seed, cfg)
            results.append(metrics)
            print(f"[x3] {metrics['run_id']}: solver={metrics['solver']} "
                  f"d={metrics['d']} val_acc={metrics['val_acc_ext']:.2f} "
                  f"acc_ext={metrics['acc_ext']:.2f} "
                  f"lam_ext={metrics['lambda_ext']:.4g} "
                  f"edge={metrics['edge_ext']} "
                  f"total={metrics['time_sec']['total']:.0f}s", flush=True)
            if not args.dry_run:
                path = write_report(cfg["results_dir"], args.report)
                print(f"[x3] wrote {path}", flush=True)

    return results


if __name__ == "__main__":
    main()
