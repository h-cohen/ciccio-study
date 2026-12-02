"""x10b_fast: narrow fast MultiRocket / Hydra probe on GrabMyo (EXPLORATORY).

Follow-up to the x10 spec (experiments/specs/x10_multirocket_hydra.md): one
process, all 16 threads (aeon ``n_jobs`` for the extraction, BLAS/numba/torch
threads set to 16), identity-norm input, GrabMyo offline, seed 0.

Config B1
    aeon MultiRocket at its DEFAULT configuration (n_kernels default; ~50k
    features) on the raw identity-norm channels [x, |x|, env] (env = moving
    average of |x|, window 8, x4 convention), concatenated with the x4 Q2+Q3
    extras (per-channel classic EMG features + channel covariance tangent
    features), standardized; head A = dual ridge on the features, head B =
    ReLU lift M=20000 -> ridge.
Config B2
    same, with aeon HydraTransformer(n_kernels=8, n_groups=256) instead of MR.

Lambda is chosen on val over logspace(-6, 7, 27) (x10 grid); the test split is
used for reporting only.  Baseline to beat: 73.11 (x4 MiniRocket 10k recipe,
lift 20k).

Reuse: ``src/x4_grabmyo.py`` (emg_channels, extras), ``src/x10_mrh.py``
(add_extras, standardize_blocks, lift_blocks, DualRidge, offline_solve, one-hot,
grid), ``src/x1_offline.py`` / ``src/x8_width_curve.py`` by import.  Existing
modules are not modified.

Outputs (one row appended per finished config/head):
    experiments/reports/x10b_report.md  | config | head | d | val | test |
                                        lambda | time |
    results/raw_x10b/<config>_<head>_s0/metrics.json
    one line in experiments/results.jsonl (flock-protected)

Thread caps must be set before numpy/LAPACK/numba are imported, so only stdlib
is imported at module level and ``--threads`` is pre-parsed from sys.argv.

CLI
    uv run python -m src.x10b_fast --threads 16 [--configs B1,B2] [--dry-run]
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
from src import x4_grabmyo as x4  # noqa: E402
from src import x10_mrh as x10  # noqa: E402
from src.head import accuracy, select_lambda  # noqa: E402
from src.run_n1 import split_indices  # noqa: E402
from src.tscil_data import DATASETS, load_dataset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

EXP_ID = "x10b_fast"
SEED = 0
DATASET = "grabmyo"
CONFIGS = ("B1", "B2")
CONFIG_LABEL = {"B1": "MultiRocket", "B2": "Hydra(g256)"}
HEADS = ("A", "B")
GRID = np.logspace(-6, 7, 27)          # x10 spec grid
HYDRA_KERNELS = 8
HYDRA_GROUPS = 256
LIFT_M = 20_000
BASELINE_TEST = 73.11
MAX_THREADS = 16

DRY_MR_KERNELS = 200
DRY_HYDRA_KERNELS = 2
DRY_HYDRA_GROUPS = 8
DRY_LIFT_M = 400
DRY_FIT, DRY_VAL, DRY_TEST = 400, 200, 400


# --------------------------------------------------------------------------- #
# feature extraction (parallel inside this single process)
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


def make_extractor(config: str, seed: int, threads: int, dry: bool):
    """Unfitted aeon transformer for one config (n_jobs = all 16 threads)."""
    assert config in CONFIGS
    if config == "B1":
        from aeon.transformations.collection.convolution_based import MultiRocket

        kwargs = {"n_jobs": int(threads), "random_state": int(seed)}
        if dry:
            kwargs["n_kernels"] = DRY_MR_KERNELS
        return MultiRocket(**kwargs)  # full run: aeon DEFAULT configuration

    from aeon.transformations.collection.convolution_based import HydraTransformer

    return HydraTransformer(
        n_kernels=DRY_HYDRA_KERNELS if dry else HYDRA_KERNELS,
        n_groups=DRY_HYDRA_GROUPS if dry else HYDRA_GROUPS,
        n_jobs=int(threads),
        random_state=int(seed),
        output_type="numpy",
    )


def build_features(config: str, X_fit, X_val, X_tst, seed: int, threads: int,
                   dry: bool):
    """Standardised [extractor on x,|x|,env | classic EMG | cov] blocks."""
    t0 = time.perf_counter()
    A = [x4.emg_channels(X) for X in (X_fit, X_val, X_tst)]
    assert A[0].shape[1] == 3 * X_fit.shape[1]
    tr = make_extractor(config, seed, threads, dry)
    features.fit_transform(tr, A[0])
    Z = [features.transform(tr, X) for X in A]
    d_extractor = int(Z[0].shape[1])
    n_kernels = int(getattr(tr, "n_kernels", -1))
    n_groups = int(getattr(tr, "n_groups", -1))
    assert Z[1].shape[1] == Z[2].shape[1] == d_extractor
    del A, tr
    gc.collect()

    # x4 Q3 extras from the raw identity-norm signal
    A_norm = [np.asarray(X, dtype=np.float32) for X in (X_fit, X_val, X_tst)]
    Z, ex_dims = x10.add_extras(Z, A_norm)
    del A_norm
    d_pre = int(Z[0].shape[1])
    Z, _, _ = x10.standardize_blocks(Z)
    d = int(Z[0].shape[1])
    assert d == d_pre == d_extractor + ex_dims["extras"]
    meta = {
        "d_extractor": d_extractor,
        "extras_dims": ex_dims,
        "d_pre": d_pre,
        "n_input_channels": int(3 * X_fit.shape[1]),
        "n_kernels": n_kernels,
        "n_groups": n_groups,
        "transform_sec": float(time.perf_counter() - t0),
    }
    return Z, meta


# --------------------------------------------------------------------------- #
# heads
# --------------------------------------------------------------------------- #
def solve_dual(Z_fit, Y_fit, Z_val, y_val, Z_tst, y_tst) -> dict:
    """Exact ridge from the n x n dual Gram; lambda chosen on val (x10 grid)."""
    d = int(Z_fit.shape[1])
    t0 = time.perf_counter()
    ridge = x10.DualRidge(Z_fit, Y_fit)
    accs = []
    for lam in GRID:
        W = ridge.weights(float(lam))
        pred = np.argmax(Z_val @ W[:d] + W[d], axis=1)
        accs.append(accuracy(pred, y_val))
    idx = select_lambda(accs, GRID)          # ties -> larger lambda
    lam = float(GRID[idx])
    W = ridge.weights(lam)
    pred_tst = np.argmax(Z_tst @ W[:d] + W[d], axis=1)
    out = {
        "solver": "dual",
        "d": d,
        "lambda": lam,
        "lambda_idx": int(idx),
        "edge": bool(idx == 0 or idx == len(GRID) - 1),
        "val_acc": float(accs[idx]),
        "val_accs": [float(a) for a in accs],
        "test_acc": float(accuracy(pred_tst, y_tst)),
        "head_sec": float(time.perf_counter() - t0),
    }
    del ridge, W
    gc.collect()
    return out


def solve_lift(Z, y_fit, y_val, y_tst, n_classes: int, seed: int, m: int) -> dict:
    """ReLU lift M -> standardised -> common ridge (x4 Q4 / x10 head B recipe)."""
    t0 = time.perf_counter()
    L = x10.lift_blocks(Z, int(m), seed)
    t_lift = float(time.perf_counter() - t0)
    L, _, _ = x10.standardize_blocks(L)      # x4 Q4: head standardises the lift
    Y = x10._one_hot(y_fit, n_classes)
    res = x10.offline_solve(L[0], Y, L[1], y_val, L[2], y_tst, grid=GRID)
    res["lift_sec"] = t_lift
    del L, Y
    gc.collect()
    return res


# --------------------------------------------------------------------------- #
# report / records
# --------------------------------------------------------------------------- #
def _open_locked(path: Path):
    import fcntl

    fh = open(path, "a+")
    fcntl.flock(fh, fcntl.LOCK_EX)
    return fh


def init_report(path: Path, threads: int, dry: bool) -> None:
    """Write the header once; rows are appended as they finish."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = _open_locked(path)
    try:
        fh.seek(0)
        if not fh.read().strip():
            fh.write(
                "# x10b_fast — GrabMyo offline, seed 0, identity norm, 16 threads "
                "(EXPLORATORY)\n"
                f"Config B1 = aeon MultiRocket (default, ~50k) | B2 = "
                f"Hydra(n_kernels={HYDRA_KERNELS}, n_groups={HYDRA_GROUPS}); "
                "channels [x, |x|, env(w=8)] + x4 EMG/cov extras; standardized; "
                "lambda on val over logspace(-6,7,27); test reporting only.\n"
                f"Baseline to beat: {BASELINE_TEST:.2f} (x4 MiniRocket 10k, lift "
                "20k). time = cumulative config wall time.\n\n"
                "| config | head | d | val | test | lambda | time |\n"
                "|---|---|---|---|---|---|---|\n"
            )
            fh.flush()
    finally:
        fh.close()


def append_report(path: Path, config: str, head: str, d: int, val: float,
                  test: float, lam: float, edge: bool, sec: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lam_s = f"{lam:.4g}" + ("*" if edge else "")
    line = (f"| {config} | {head} | {int(d)} | {val:.2f} | {test:.2f} | "
            f"{lam_s} | {sec:.0f}s |\n")
    fh = _open_locked(path)
    try:
        fh.write(line)
        fh.flush()
    finally:
        fh.close()


def _append_results_jsonl(row: dict) -> None:
    import fcntl

    path = REPO_ROOT / "experiments" / "results.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({
        "run_id": row["run_id"],
        "exp_id": EXP_ID,
        "timestamp": row["timestamp"],
        "gpu": None,
        "models": {"impl": "opencode-go/deepseek-v4.1-flash#high", "review": None},
        "params": {"dataset": DATASET, "config": row["config"],
                   "head": row["head"], "seed": SEED, "d": row["d"],
                   "lift_m": LIFT_M if row["head"] == "B" else None,
                   "threads": row["threads"]},
        "metrics": {"val_acc": row["val_acc"], "test_acc": row["test_acc"],
                    "lambda": row["lambda"], "edge": row["edge"]},
        "duration_sec": row["time_sec"]["cumulative"],
        "status": "ok",
        "notes": "dry_run" if row["dry_run"] else f"{row['config']}/{row['head']}",
    })
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(line + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _write_run(cfg: dict, row: dict, meta: dict) -> None:
    run_dir = Path(cfg["results_dir"]) / "raw_x10b" / row["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps({**row, **meta}, indent=2) + "\n")
    (run_dir / "config.json").write_text(json.dumps({
        "run_id": row["run_id"], "dataset": DATASET, "config": row["config"],
        "head": row["head"], "seed": SEED, "dry_run": row["dry_run"],
        "threads": row["threads"], "d": row["d"], "lift_m": LIFT_M,
        "lambda_grid": "logspace(-6, 7, 27)",
        "split": "per-class 80/10/10, np.random.default_rng(seed), all classes "
                 "(x1/x2/x4/x10 offline split)",
        "input_norm": "identity",
        "channels": "[x, |x|, env(w=8)] + classic EMG + cov tangent",
        **meta,
    }, indent=2) + "\n")


# --------------------------------------------------------------------------- #
# CLI / driver
# --------------------------------------------------------------------------- #
def parse_configs(spec: str) -> list[str]:
    out = [p.strip().upper() for p in str(spec).split(",") if p.strip()]
    unknown = [p for p in out if p not in CONFIGS]
    if not out or unknown:
        raise ValueError(f"bad config list {spec!r} (unknown: {unknown})")
    return [c for c in CONFIGS if c in out]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--configs", default="B1,B2")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    p.add_argument("--report", default=str(REPO_ROOT / "experiments" / "reports"
                                            / "x10b_report.md"))
    p.add_argument("--dry-run", action="store_true",
                   help="tiny kernels/lift, 400 fit / 200 val / 400 test")
    return p


def main(argv=None) -> list[dict]:
    args = build_parser().parse_args(argv)
    if not 1 <= args.threads <= MAX_THREADS:
        raise SystemExit(f"--threads must be in 1..{MAX_THREADS}")
    if args.seed != SEED:
        raise SystemExit(f"spec fixes seed {SEED}")
    setup_threads(args.threads)

    configs = parse_configs(args.configs)
    dry = bool(args.dry_run)
    report = Path(args.report)
    if dry:
        report = report.with_name("x10b_report_dry.md")
        results_dir = str(Path(args.results_dir).resolve() / "raw_x10b_dry")
    else:
        results_dir = str(Path(args.results_dir).resolve())

    import aeon

    cfg = {
        "dry_run": dry,
        "threads": int(args.threads),
        "results_dir": results_dir,
        "aeon_version": getattr(aeon, "__version__", "unknown"),
    }
    print(f"[x10b] dataset={DATASET} configs={configs} seed={args.seed} "
          f"threads={args.threads} dry_run={dry} aeon={cfg['aeon_version']}",
          flush=True)
    print(f"[x10b] thread env: OMP={os.environ.get('OMP_NUM_THREADS')} "
          f"NUMBA={os.environ.get('NUMBA_NUM_THREADS')}", flush=True)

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
    print(f"[x10b] {DATASET}: n_fit={y_fit.size} n_val={y_val.size} "
          f"n_test={y_tst.size} C={X_fit.shape[1]} L={X_fit.shape[2]}",
          flush=True)

    init_report(report, args.threads, dry)

    rows: list[dict] = []
    for config in configs:
        t_cfg = time.perf_counter()
        print(f"[x10b] {config} ({CONFIG_LABEL[config]}): extracting ...",
              flush=True)
        Z, meta = build_features(config, X_fit, X_val, X_tst, args.seed,
                                 args.threads, dry)
        print(f"[x10b] {config}: d_pre={meta['d_pre']} "
              f"(extractor {meta['d_extractor']} + extras "
              f"{meta['extras_dims']['extras']}) "
              f"transform={meta['transform_sec']:.0f}s", flush=True)

        for head in HEADS:
            if head == "A":
                res = solve_dual(Z[0], x10._one_hot(y_fit, n_classes),
                                 Z[1], y_val, Z[2], y_tst)
                row = {
                    "run_id": f"{DATASET}_{config}_{head}_s{args.seed}"
                              + ("_dry" if dry else ""),
                    "config": config, "head": head, "seed": args.seed,
                    "dry_run": dry, "d": int(res["d"]),
                    "solver": res["solver"], "lambda": res["lambda"],
                    "lambda_idx": res["lambda_idx"], "edge": res["edge"],
                    "val_acc": res["val_acc"], "test_acc": res["test_acc"],
                    "val_accs": res["val_accs"], "n_classes": n_classes,
                    "n_fit": int(y_fit.size), "n_val": int(y_val.size),
                    "n_test": int(y_tst.size), "threads": int(args.threads),
                    "aeon_version": cfg["aeon_version"],
                    "lambda_grid": [float(x) for x in GRID],
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "test_used_for_reporting_only": True,
                    "time_sec": {"head": res["head_sec"],
                                 "transform_shared": meta["transform_sec"],
                                 "cumulative": float(time.perf_counter() - t_cfg)},
                }
            else:
                m = DRY_LIFT_M if dry else LIFT_M
                res = solve_lift(Z, y_fit, y_val, y_tst, n_classes,
                                 args.seed, m)
                row = {
                    "run_id": f"{DATASET}_{config}_{head}_s{args.seed}"
                              + ("_dry" if dry else ""),
                    "config": config, "head": head, "seed": args.seed,
                    "dry_run": dry, "d": int(res["d"]), "lift_m": int(m),
                    "solver": res["solver"], "lambda": res["lambda"],
                    "lambda_idx": res["lambda_idx"], "edge": res["edge"],
                    "val_acc": res["val_acc"], "test_acc": res["test_acc"],
                    "val_accs": res["val_accs"], "n_classes": n_classes,
                    "n_fit": int(y_fit.size), "n_val": int(y_val.size),
                    "n_test": int(y_tst.size), "threads": int(args.threads),
                    "aeon_version": cfg["aeon_version"],
                    "lambda_grid": [float(x) for x in GRID],
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "test_used_for_reporting_only": True,
                    "time_sec": {"lift": res["lift_sec"],
                                 "head": res["head_sec"],
                                 "cumulative": float(time.perf_counter() - t_cfg)},
                }
            assert np.isfinite([row["val_acc"], row["test_acc"],
                                row["lambda"]]).all()
            if not dry and head == "A":
                assert row["solver"] == "dual", row["solver"]
            if not dry and head == "B":
                assert row["solver"] == "primal", row["solver"]
            rows.append(row)
            _write_run(cfg, row, meta)
            if not dry:
                _append_results_jsonl(row)
            append_report(report, config, head, row["d"], row["val_acc"],
                          row["test_acc"], row["lambda"], row["edge"],
                          row["time_sec"]["cumulative"])
            print(f"[x10b] {config}/{head}: d={row['d']} "
                  f"solver={row['solver']} val={row['val_acc']:.2f} "
                  f"test={row['test_acc']:.2f} "
                  f"lam={row['lambda']:.4g}{'*' if row['edge'] else ''} "
                  f"time={row['time_sec']['cumulative']:.0f}s", flush=True)

        del Z
        gc.collect()
        print(f"[x10b] {config}: done ({time.perf_counter() - t_cfg:.0f}s)",
              flush=True)

    print(f"[x10b] wrote {report}", flush=True)
    print("[x10b] all done", flush=True)
    return rows


if __name__ == "__main__":
    main()
