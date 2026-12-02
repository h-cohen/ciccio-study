"""Spec x11_rocket_max: original ROCKET (PPV + MAX) on GrabMyo (EXPLORATORY).

Hypothesis (user, 2026-11-26): MiniRocket's PPV-only pooling discards
amplitude, which carries the GrabMyo gesture signal.  Original ROCKET pools
both PPV and MAX with fully data-free random normal weights/biases.

Protocol (spec experiments/specs/x11_rocket_max.md): offline GrabMyo, seed 0,
identity input norm, per-class 80/10/10 split as x1/x2/x4/x10, lambda on val
over logspace(-6, 7, 27), test for reporting only.  One process, 16 threads
(aeon ``n_jobs`` + numba/BLAS threads).  aeon Rocket with ``normalise=False``,
``n_kernels=10000`` -> 20,000 features (PPV + MAX per kernel).

Column order (verified in the installed aeon 1.6.0 source,
aeon/transformations/collection/convolution_based/_rocket.py::_apply_kernels):

    _X[i, a3] = _ppv
    _X[i, a3 + 1] = _max

so **even columns (0, 2, 4, ...) are PPV (in [0, 1]) and odd columns
(1, 3, 5, ...) are MAX**.  The class docstring's "first feature is global max
pooling and the second is PPV" wording contradicts the code; the code and a
[0, 1] range check on the transform output both confirm PPV-even.  K2 selects
even columns for PPV-only and odd columns for MAX-only.

Runs (appended one row per run to experiments/reports/x11_report.md):
    K1 ROCKET on raw x, PPV+MAX, Head A (exact ridge, dual).
    K2 same transform, PPV columns only / MAX columns only, Head A.
    K3 ROCKET on [x, |x|, env] channels + x4 EMG/cov extras, Head A.
    K4 K3 features -> ReLU lift M=20000 -> ridge (Head B).
    K5 only if K4 beats 73.11 on VAL: K3 -> lift M=40000; and MiniRocket 10k
       + ROCKET-MAX columns + extras -> lift M=20000.

Reuses ``src/x4_grabmyo.py`` (emg_channels), ``src/x10_mrh.py`` (add_extras,
standardize_blocks, DualRidge, one-hot), ``src/x10b_fast.py`` (solve_dual,
solve_lift) and ``src/x2_probe.py`` (MiniRocket features) by import.  Existing
modules are not modified.

Outputs
    experiments/reports/x11_report.md   (header once, one row per run)
    results/raw_x11/<run_id>/metrics.json + config.json
    one line per run in experiments/results.jsonl (flock-protected)

CLI
    uv run python -m src.x11_rocket --threads 16 [--dry-run]

Thread caps must be set before numpy/LAPACK/numba are imported, so only
stdlib is imported at module level and ``--threads`` is pre-parsed from
sys.argv.
"""

from __future__ import annotations

import argparse
import gc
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
from src import x4_grabmyo as x4  # noqa: E402
from src import x10_mrh as x10  # noqa: E402
from src import x10b_fast as x10b  # noqa: E402
from src.run_n1 import split_indices  # noqa: E402
from src.tscil_data import DATASETS, load_dataset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

EXP_ID = "x11_rocket"
SEED = 0
DATASET = "grabmyo"
N_KERNELS = 10_000
MINI_KERNELS = 10_000
GRID = np.logspace(-6, 7, 27)          # x10/x11 spec grid
LIFT_M = 20_000
LIFT_M_BEST = 40_000
MAX_THREADS = 16
BASELINE_TEST = 73.11                  # x4 MiniRocket 10k, lift 20k (test)
BASELINE_HEAD_A_TEST = 65.83           # MiniRocket+extras Head A (test)
TRACE_TEST = 82.46
K5_TRIGGER_VAL = 73.11                 # spec: K5 only if K4 val > 73.11

DRY_ROCKET_KERNELS = 200
DRY_MINI_KERNELS = 200
DRY_LIFT_M = 400
DRY_LIFT_M_BEST = 600
DRY_FIT, DRY_VAL, DRY_TEST = 600, 300, 400

COLUMN_ORDER_NOTE = (
    "Verified aeon column order (installed aeon source, "
    "aeon/transformations/collection/convolution_based/_rocket.py::"
    "_apply_kernels): `_X[i, a3] = _ppv; _X[i, a3 + 1] = _max`, i.e. even "
    "columns (0, 2, 4, ...) are PPV in [0, 1] and odd columns (1, 3, 5, ...) "
    "are MAX. (The class docstring's 'first ... max' wording contradicts the "
    "code; the code and a [0, 1] range check confirm PPV-even.) K2 therefore "
    "uses columns 0::2 for PPV-only and 1::2 for MAX-only."
)


# --------------------------------------------------------------------------- #
# threads
# --------------------------------------------------------------------------- #
def setup_threads(threads: int) -> None:
    """Pin numba / torch thread pools to ``threads`` inside this process."""
    for var in THREAD_ENV_VARS:
        os.environ[var] = str(int(threads))
    try:
        from numba import set_num_threads

        set_num_threads(int(threads))
    except Exception:  # numba is imported by aeon before the first transform
        pass


# --------------------------------------------------------------------------- #
# feature extraction
# --------------------------------------------------------------------------- #
def make_rocket(n_kernels: int, seed: int, threads: int):
    """Unfitted aeon Rocket: normalise=False (identity input norm is ours)."""
    from aeon.transformations.collection.convolution_based import Rocket

    return Rocket(
        n_kernels=int(n_kernels),
        normalise=False,
        n_jobs=int(threads),
        random_state=int(seed),
    )


def rocket_raw(X_fit, X_val, X_tst, n_kernels: int, seed: int, threads: int):
    """Fit ROCKET on ``X_fit``; raw (unstandardised) PPV+MAX blocks."""
    assert int(n_kernels) > 0
    tr = make_rocket(n_kernels, seed, threads)
    features.fit_transform(tr, X_fit)
    Z = [features.transform(tr, X) for X in (X_fit, X_val, X_tst)]
    n_input_channels = int(np.asarray(X_fit).shape[1])
    d = int(Z[0].shape[1])
    assert d == 2 * int(n_kernels), (d, n_kernels)
    assert Z[1].shape[1] == Z[2].shape[1] == d
    assert all(np.isfinite(z).all() for z in Z)
    meta = {
        "n_kernels": int(n_kernels),
        "d": d,
        "n_input_channels": n_input_channels,
        "normalise": False,
    }
    del tr
    return Z, meta


def pooling_split(Z, kind: str):
    """PPV (even columns) or MAX (odd columns) subset of raw ROCKET output."""
    assert kind in ("ppv", "max"), kind
    off = 0 if kind == "ppv" else 1
    # copy so the caller can free the full-width arrays (a plain stride view
    # would keep the 2 x n_kernels base matrix alive)
    out = [np.asarray(z)[:, off::2].copy() for z in Z]
    d = int(out[0].shape[1])
    assert out[1].shape[1] == out[2].shape[1] == d
    if kind == "ppv":
        assert all(float(np.min(z)) >= 0.0 and float(np.max(z)) <= 1.0
                   for z in out), "PPV columns outside [0, 1]"
    return out


def standardize(Z):
    """In-place standardisation with the fit-block per-column statistics."""
    Z, _, _ = x10.standardize_blocks(Z)
    return Z


def mini_raw(X_fit, X_val, X_tst, n_kernels: int, seed: int):
    """Raw aeon MiniRocket features on [x, |x|, env] (x4 Q1 channels)."""
    A = [x4.emg_channels(X) for X in (X_fit, X_val, X_tst)]
    Z = x2._mini_features(A[0], A[1], A[2], seed, int(n_kernels))
    assert all(np.isfinite(z).all() for z in Z)
    return Z, {"n_kernels": int(n_kernels), "d": int(Z[0].shape[1]),
               "n_input_channels": int(A[0].shape[1])}


def build_k3(X_fit, X_val, X_tst, n_kernels: int, seed: int, threads: int):
    """ROCKET on [x, |x|, env] + x4 EMG/cov extras, standardised.

    Returns ``(Z_std, max_raw, meta)``.  ``max_raw`` keeps the raw ROCKET-MAX
    columns for the K5 MiniRocket + MAX concatenation.
    """
    A = [x4.emg_channels(X) for X in (X_fit, X_val, X_tst)]
    assert A[0].shape[1] == 3 * np.asarray(X_fit).shape[1]
    raw, meta = rocket_raw(A[0], A[1], A[2], n_kernels, seed, threads)
    max_raw = [np.asarray(z)[:, 1::2].copy() for z in raw]
    assert max_raw[0].shape[1] == int(n_kernels)
    del A
    A_norm = [np.asarray(X, dtype=np.float32) for X in (X_fit, X_val, X_tst)]
    Z, ex_dims = x10.add_extras(raw, A_norm)
    del raw
    d_pre = int(Z[0].shape[1])
    Z = standardize(Z)
    assert d_pre == meta["d"] + ex_dims["extras"]
    meta = {
        **meta,
        "rocket_d": int(meta["d"]),
        "extras_dims": ex_dims,
        "d_pre": d_pre,
        "d": int(Z[0].shape[1]),
    }
    gc.collect()
    return Z, max_raw, meta


def build_k5b(X_fit, X_val, X_tst, max_raw, mini_kernels: int, seed: int):
    """MiniRocket 10k + ROCKET-MAX columns + extras, standardised."""
    mini, mini_meta = mini_raw(X_fit, X_val, X_tst, mini_kernels, seed)
    concat = [np.hstack([mini[i], max_raw[i]]) for i in range(3)]
    del mini
    A_norm = [np.asarray(X, dtype=np.float32) for X in (X_fit, X_val, X_tst)]
    Z, ex_dims = x10.add_extras(concat, A_norm)
    del concat
    d_pre = int(Z[0].shape[1])
    Z = standardize(Z)
    assert d_pre == mini_meta["d"] + int(max_raw[0].shape[1]) + ex_dims["extras"]
    meta = {
        "mini_kernels": int(mini_kernels),
        "mini_d": mini_meta["d"],
        "rocket_max_d": int(max_raw[0].shape[1]),
        "extras_dims": ex_dims,
        "d_pre": d_pre,
        "d": int(Z[0].shape[1]),
    }
    gc.collect()
    return Z, meta


# --------------------------------------------------------------------------- #
# heads (reuse x10b exact ridge recipes)
# --------------------------------------------------------------------------- #
def solve_head_a(Z, y_fit, y_val, y_tst, n_classes: int) -> dict:
    """Exact ridge on the standardised features, dual Gram (spec Head A)."""
    Y = x10._one_hot(y_fit, n_classes)
    res = x10b.solve_dual(Z[0], Y, Z[1], y_val, Z[2], y_tst)
    assert res["solver"] == "dual"
    return res


def solve_head_b(Z, y_fit, y_val, y_tst, n_classes: int, seed: int, m: int):
    """ReLU lift M -> standardise -> exact ridge (x4 Q4 / x10 Head B)."""
    return x10b.solve_lift(Z, y_fit, y_val, y_tst, n_classes, seed, m)


# --------------------------------------------------------------------------- #
# report / records
# --------------------------------------------------------------------------- #
def _open_locked(path: Path):
    import fcntl

    fh = open(path, "a+")
    fcntl.flock(fh, fcntl.LOCK_EX)
    return fh


def init_report(path: Path, threads: int, dry: bool) -> None:
    """Write the header once; rows are appended as runs finish."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = _open_locked(path)
    try:
        fh.seek(0)
        if not fh.read().strip():
            fh.write(
                "# x11_rocket — original ROCKET (PPV + MAX) on GrabMyo "
                "(EXPLORATORY)\n"
                "Protocol: offline, GrabMyo, seed 0, identity input norm, "
                "per-class 80/10/10 split, aeon "
                f"Rocket(normalise=False, n_kernels={N_KERNELS}) -> "
                f"{2 * N_KERNELS} features; lambda on val over "
                "logspace(-6,7,27); test reporting only.  One process, "
                f"{int(threads)} threads.  "
                + COLUMN_ORDER_NOTE + "\n"
                f"Baselines (same split, test): MiniRocket+extras Head A "
                f"{BASELINE_HEAD_A_TEST:.2f}, lift20k {BASELINE_TEST:.2f}; "
                f"TRACE {TRACE_TEST:.2f}.  K5 runs only if K4 val > "
                f"{K5_TRIGGER_VAL:.2f}.  time = run wall time (K1/K3 include "
                "their ROCKET transform; K2 shares the K1 transform and "
                "K4/K5 share the K3 transform).\n\n"
                "| run | features | d | head | val | test | lambda (edge) | time |\n"
                "|---|---|---|---|---|---|---|---|\n"
            )
            fh.flush()
    finally:
        fh.close()


def append_report(path: Path, run: str, feats: str, d: int, head: str,
                  val: float, test: float, lam: float, edge: bool,
                  sec: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lam_s = f"{lam:.4g}" + ("*" if edge else "")
    line = (f"| {run} | {feats} | {int(d)} | {head} | {val:.2f} | "
            f"{test:.2f} | {lam_s} | {sec:.0f}s |\n")
    fh = _open_locked(path)
    try:
        fh.write(line)
        fh.flush()
    finally:
        fh.close()


def append_note(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = _open_locked(path)
    try:
        fh.write("\n" + text + "\n")
        fh.flush()
    finally:
        fh.close()


def _append_results_jsonl(row: dict, dataset: str) -> None:
    import fcntl

    path = REPO_ROOT / "experiments" / "results.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({
        "run_id": row["run_id"],
        "exp_id": EXP_ID,
        "timestamp": row["timestamp"],
        "gpu": None,
        "models": {"impl": "opencode-go/deepseek-v4.1-flash#high", "review": None},
        "params": {"dataset": dataset, "run": row["run"],
                   "head": row["head"], "seed": row["seed"],
                   "d": row["d"], "n_kernels": row.get("n_kernels"),
                   "lift_m": row.get("lift_m"),
                   "threads": row["threads"]},
        "metrics": {"val_acc": row["val_acc"], "test_acc": row["test_acc"],
                    "lambda": row["lambda"], "edge": row["edge"]},
        "duration_sec": row["time_sec"],
        "status": "ok",
        "notes": "dry_run" if row["dry_run"] else row["run"],
    })
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(line + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _write_run(results_dir: str, row: dict, config: dict) -> None:
    run_dir = Path(results_dir) / "raw_x11" / row["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(
        json.dumps(row, indent=2) + "\n")
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2) + "\n")


# --------------------------------------------------------------------------- #
# CLI / driver
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    p.add_argument("--report", default=str(REPO_ROOT / "experiments" / "reports"
                                            / "x11_report.md"))
    p.add_argument("--dry-run", action="store_true",
                   help="tiny kernels/lift, 600 fit / 300 val / 400 test")
    p.add_argument("--force-k5", action="store_true",
                   help="run K5 even if K4 does not beat the trigger (debug)")
    return p


def _record(run: str, feats: str, head: str, res: dict, t_sec: float,
            n_classes: int, n_fit: int, n_val: int, n_test: int,
            dataset: str, seed: int, threads: int, dry: bool,
            results_dir: str, report: Path, extra_params: dict) -> dict:
    """Write metrics/config, append the report row and results.jsonl line."""
    d = int(res["d"])
    row = {
        "run_id": f"{dataset}_{run}_s{seed}" + ("_dry" if dry else ""),
        "run": run,
        "features": feats,
        "head": head,
        "dataset": dataset,
        "seed": seed,
        "dry_run": dry,
        "d": d,
        "solver": res["solver"],
        "lambda": float(res["lambda"]),
        "lambda_idx": int(res["lambda_idx"]),
        "edge": bool(res["edge"]),
        "val_acc": float(res["val_acc"]),
        "test_acc": float(res["test_acc"]),
        "val_accs": [float(a) for a in res["val_accs"]],
        "n_classes": int(n_classes),
        "n_fit": int(n_fit),
        "n_val": int(n_val),
        "n_test": int(n_test),
        "threads": int(threads),
        "lambda_grid": [float(x) for x in GRID],
        "time_sec": float(t_sec),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "test_used_for_reporting_only": True,
        **extra_params,
    }
    assert np.isfinite([row["val_acc"], row["test_acc"], row["lambda"]]).all()
    config = {
        "run": run,
        "features": feats,
        "head": head,
        "dataset": dataset,
        "seed": seed,
        "dry_run": dry,
        "d": d,
        "lambda_grid": "logspace(-6, 7, 27)",
        "input_norm": "identity",
        "split": "per-class 80/10/10, np.random.default_rng(seed), all classes",
        "rocket": {"n_kernels": N_KERNELS, "normalise": False,
                   "column_order": "even=PPV, odd=MAX (aeon 1.6.0 source)"},
        **extra_params,
    }
    _write_run(results_dir, row, config)
    if not dry:
        _append_results_jsonl(row, dataset)
    append_report(report, run, feats, d, head, row["val_acc"],
                  row["test_acc"], row["lambda"], row["edge"], t_sec)
    return row


def main(argv=None) -> list[dict]:
    args = build_parser().parse_args(argv)
    if not 1 <= args.threads <= MAX_THREADS:
        raise SystemExit(f"--threads must be in 1..{MAX_THREADS}")
    if args.seed != SEED:
        raise SystemExit(f"spec fixes seed {SEED}")
    setup_threads(args.threads)

    dry = bool(args.dry_run)
    report = Path(args.report)
    if dry:
        report = report.with_name("x11_report_dry.md")
    results_dir = str(Path(args.results_dir).resolve())

    import aeon

    aeon_version = getattr(aeon, "__version__", "unknown")
    n_rocket = DRY_ROCKET_KERNELS if dry else N_KERNELS
    n_mini = DRY_MINI_KERNELS if dry else MINI_KERNELS
    m_lift = DRY_LIFT_M if dry else LIFT_M
    m_best = DRY_LIFT_M_BEST if dry else LIFT_M_BEST

    print(f"[x11] dataset={DATASET} seed={args.seed} threads={args.threads} "
          f"dry_run={dry} aeon={aeon_version} n_kernels={n_rocket}",
          flush=True)
    print(f"[x11] column order: even=PPV, odd=MAX (verified in aeon source)",
          flush=True)

    n_classes = int(DATASETS[DATASET]["n_classes"])
    X_tr, y_tr, X_te, y_te = load_dataset(DATASET)
    rng_split = np.random.default_rng(args.seed)
    fit_idx, _early, val_idx = split_indices(
        y_tr, list(range(n_classes)), rng_split)
    if dry:
        rng_sub = np.random.default_rng(args.seed)

        def _sub(idx, n):
            return np.sort(rng_sub.choice(idx, size=min(n, idx.size),
                                          replace=False))

        fit_idx, val_idx = _sub(fit_idx, DRY_FIT), _sub(val_idx, DRY_VAL)
        test_idx = _sub(np.arange(y_te.size), DRY_TEST)
    else:
        test_idx = np.arange(y_te.size)
    X_fit, X_val, X_tst = X_tr[fit_idx], X_tr[val_idx], X_te[test_idx]
    y_fit, y_val, y_tst = y_tr[fit_idx], y_tr[val_idx], y_te[test_idx]
    del X_tr, X_te
    n_fit, n_val, n_test = int(y_fit.size), int(y_val.size), int(y_tst.size)
    print(f"[x11] {DATASET}: n_fit={n_fit} n_val={n_val} n_test={n_test} "
          f"C={X_fit.shape[1]} L={X_fit.shape[2]}", flush=True)

    init_report(report, args.threads, dry)
    rows: list[dict] = []
    common = dict(dataset=DATASET, seed=args.seed, threads=args.threads,
                  dry=dry, results_dir=results_dir, report=report)

    # --------------------------------------------------------------- K1/K2
    t0 = time.perf_counter()
    raw, raw_meta = rocket_raw(X_fit, X_val, X_tst, n_rocket, args.seed,
                               args.threads)
    t_transform_k1 = time.perf_counter() - t0
    print(f"[x11] K1 transform: d={raw_meta['d']} "
          f"({t_transform_k1:.0f}s)", flush=True)

    ppv_raw = pooling_split(raw, "ppv")
    mx_raw = pooling_split(raw, "max")
    assert ppv_raw[0].shape[1] == mx_raw[0].shape[1] == n_rocket
    # a range check on the real features too (PPV must be in [0, 1])
    assert all(float(np.min(z)) >= 0.0 and float(np.max(z)) <= 1.0
               for z in ppv_raw)

    t0 = time.perf_counter()
    Zk1 = standardize(raw)
    res = solve_head_a(Zk1, y_fit, y_val, y_tst, n_classes)
    t_k1 = time.perf_counter() - t0 + t_transform_k1
    rows.append(_record("K1", "ROCKET PPV+MAX (raw x)", "A", res, t_k1,
                        n_classes, n_fit, n_val, n_test,
                        extra_params={"n_kernels": int(n_rocket),
                                      "rocket_d": int(raw_meta["d"])},
                        **common))
    print(f"[x11] K1: d={res['d']} val={res['val_acc']:.2f} "
          f"test={res['test_acc']:.2f} lam={res['lambda']:.4g} "
          f"({t_k1:.0f}s)", flush=True)
    del Zk1, raw
    gc.collect()

    for kind, label in (("ppv", "ROCKET PPV only (raw x)"),
                        ("max", "ROCKET MAX only (raw x)")):
        t0 = time.perf_counter()
        Zk2 = standardize([z.copy() for z in
                           (ppv_raw if kind == "ppv" else mx_raw)])
        res = solve_head_a(Zk2, y_fit, y_val, y_tst, n_classes)
        t_k2 = time.perf_counter() - t0
        rows.append(_record(f"K2-{kind.upper()}", label, "A", res, t_k2,
                            n_classes, n_fit, n_val, n_test,
                            extra_params={"n_kernels": int(n_rocket),
                                          "pooling": kind},
                            **common))
        print(f"[x11] K2-{kind}: d={res['d']} val={res['val_acc']:.2f} "
              f"test={res['test_acc']:.2f} lam={res['lambda']:.4g} "
              f"({t_k2:.0f}s)", flush=True)
        del Zk2
        gc.collect()
    del ppv_raw
    gc.collect()

    # ------------------------------------------------------------------- K3
    t0 = time.perf_counter()
    Zk3, mx_raw, k3_meta = build_k3(X_fit, X_val, X_tst, n_rocket, args.seed,
                                    args.threads)
    print(f"[x11] K3 transform: d_pre={k3_meta['d_pre']} "
          f"(rocket {k3_meta['rocket_d']} + extras "
          f"{k3_meta['extras_dims']['extras']})", flush=True)
    res = solve_head_a(Zk3, y_fit, y_val, y_tst, n_classes)
    t_k3 = time.perf_counter() - t0
    rows.append(_record(
        "K3", "ROCKET PPV+MAX on [x,|x|,env] + EMG/cov extras", "A", res,
        t_k3, n_classes, n_fit, n_val, n_test,
        extra_params={"n_kernels": int(n_rocket),
                      "rocket_d": int(k3_meta["rocket_d"]),
                      "d_pre": int(k3_meta["d_pre"]),
                      "extras": int(k3_meta["extras_dims"]["extras"])},
        **common))
    print(f"[x11] K3: d={res['d']} val={res['val_acc']:.2f} "
          f"test={res['test_acc']:.2f} lam={res['lambda']:.4g} "
          f"({t_k3:.0f}s)", flush=True)

    # ------------------------------------------------------------------- K4
    t0 = time.perf_counter()
    res = solve_head_b(Zk3, y_fit, y_val, y_tst, n_classes, args.seed, m_lift)
    t_k4 = time.perf_counter() - t0
    rows.append(_record("K4", f"K3 features -> ReLU lift M={int(m_lift)}", "B",
                        res, t_k4, n_classes, n_fit, n_val, n_test,
                        extra_params={"lift_m": int(m_lift),
                                      "d_pre": int(k3_meta["d"])},
                        **common))
    print(f"[x11] K4: d={res['d']} solver={res['solver']} "
          f"val={res['val_acc']:.2f} test={res['test_acc']:.2f} "
          f"lam={res['lambda']:.4g} ({t_k4:.0f}s)", flush=True)
    k4_val = float(res["val_acc"])

    # ------------------------------------------------------------------- K5
    if k4_val > K5_TRIGGER_VAL or args.force_k5 or dry:
        print(f"[x11] K5 triggered (K4 val={k4_val:.2f} > "
              f"{K5_TRIGGER_VAL:.2f})", flush=True)

        t0 = time.perf_counter()
        res = solve_head_b(Zk3, y_fit, y_val, y_tst, n_classes, args.seed,
                           m_best)
        t_k5a = time.perf_counter() - t0
        rows.append(_record("K5a", f"K3 features -> ReLU lift M={int(m_best)}",
                            "B", res, t_k5a, n_classes, n_fit, n_val, n_test,
                            extra_params={"lift_m": int(m_best),
                                          "d_pre": int(k3_meta["d"])},
                            **common))
        print(f"[x11] K5a: d={res['d']} solver={res['solver']} "
              f"val={res['val_acc']:.2f} test={res['test_acc']:.2f} "
              f"lam={res['lambda']:.4g} ({t_k5a:.0f}s)", flush=True)
        del Zk3
        gc.collect()

        t0 = time.perf_counter()
        Zk5b, k5b_meta = build_k5b(X_fit, X_val, X_tst, mx_raw, n_mini,
                                   args.seed)
        print(f"[x11] K5b features: d_pre={k5b_meta['d_pre']} = "
              f"mini {k5b_meta['mini_d']} + max {k5b_meta['rocket_max_d']} "
              f"+ extras {k5b_meta['extras_dims']['extras']}", flush=True)
        res = solve_head_b(Zk5b, y_fit, y_val, y_tst, n_classes, args.seed,
                           m_lift)
        t_k5b = time.perf_counter() - t0
        rows.append(_record(
            "K5b",
            f"MiniRocket {int(n_mini)} + ROCKET-MAX + extras -> ReLU lift "
            f"M={int(m_lift)}", "B", res, t_k5b, n_classes, n_fit, n_val,
            n_test, extra_params={"lift_m": int(m_lift),
                                  "mini_kernels": int(n_mini),
                                  "rocket_max_d": int(
                                      k5b_meta["rocket_max_d"]),
                                  "d_pre": int(k5b_meta["d_pre"])},
            **common))
        print(f"[x11] K5b: d={res['d']} solver={res['solver']} "
              f"val={res['val_acc']:.2f} test={res['test_acc']:.2f} "
              f"lam={res['lambda']:.4g} ({t_k5b:.0f}s)", flush=True)
        del Zk5b
        gc.collect()
    else:
        msg = (f"K5 skipped: K4 val={k4_val:.2f} <= {K5_TRIGGER_VAL:.2f}.")
        print(f"[x11] {msg}", flush=True)
        append_note(report, msg)

    print(f"[x11] wrote {report}", flush=True)
    print("[x11] all done", flush=True)
    return rows


if __name__ == "__main__":
    main()
