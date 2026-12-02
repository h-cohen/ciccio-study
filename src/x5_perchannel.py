"""Spec x5_perchannel: channel-identity-preserving MiniRocket (EXPLORATORY).

Hypothesis (spec): multivariate MiniRocket sums random channel subsets inside
each kernel, so a feature cannot say *which* of GrabMyo's 28 electrodes fired.
Fix: univariate MiniRocket fitted per channel, features concatenated over
channels, so every feature stays tied to one electrode.

Probes:
    R1  GrabMyo: per-channel univariate MiniRocket, 840 kernels per channel
        (28 x 840 = 23,520 features) -> joint ridge.
    R2  GrabMyo: R1 on [x, env] per channel (env = moving average of |x|,
        window 8, edge-replicated), 420 kernels per series
        (28 x 2 x 420 = 23,520 features) -> ridge.
    R3  GrabMyo: best of R1/R2 by **val** accuracy -> standardize -> fixed
        Gaussian R (d x M, N(0, 1/d), seeded) -> ReLU -> ridge, M = 20000.
    R4  WISDM: R1/R2 analogues (3 channels; 3360 kernels per series, so
        d ~ 10k / 20k), then the same lift on the better one.

Protocol (same as x2 / x3 / x4): identity input norm, offline joint ridge on
all fit data, one-hot targets, lambda chosen on val over the standard and
extended grids, test used for reporting only, seed 0, threads <= 16.
Reuses ``src/x1_offline.py`` / ``src/x2_probe.py`` / ``src/x4_grabmyo.py`` by
import (ridge head, MiniRocket featurizer, envelope, lift, split).

CLI:
    uv run python -m src.x5_perchannel --datasets grabmyo,wisdm --probes R1-R4 \\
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

from src import x1_offline as x1  # noqa: E402
from src import x2_probe as x2  # noqa: E402
from src import x4_grabmyo as x4  # noqa: E402
from src.head import standardize_apply  # noqa: E402
from src.run_n1 import split_indices  # noqa: E402
from src.tscil_data import DATASETS, load_dataset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

EXP_ID = "x5_perchannel"
SEED = 0
PROBES = ("R1", "R2", "R3", "R4")
BASE_PROBES = ("R1", "R2")
LIFT_M = 20_000
ENV_WINDOW = x2.ENV_WINDOW                  # 8

# kernels per input series (per channel).  aeon's MiniRocket emits 84 features
# per 84 requested kernels, so multiples of 84 keep d exactly at the spec value.
KERNELS = {
    "grabmyo": {"R1": 840, "R2": 420},
    "wisdm": {"R1": 3360, "R2": 3360},
}
# R3 lifts the better GrabMyo base; R4 lifts the better WISDM base.
LIFT_OF = {"R3": "grabmyo", "R4": "wisdm"}

SCALE_DRY = {"kernels": 84, "lift_m": 300}
SCALE_FULL = {"kernels": None, "lift_m": LIFT_M}


# --------------------------------------------------------------------------- #
# per-channel feature pipeline
# --------------------------------------------------------------------------- #
def series_channels(X: np.ndarray, kind: str, window: int = ENV_WINDOW) -> np.ndarray:
    """Input series for the per-channel MiniRockets, stacked on the channel axis.

    ``kind="x"`` keeps ``x``; ``kind="x_env"`` returns ``[x, env]`` where env is
    the centered moving average of |x| (window 8, edge-replicated).
    """
    X = np.asarray(X, dtype=np.float32)
    assert X.ndim == 3 and np.isfinite(X).all()
    assert kind in ("x", "x_env"), f"unknown series kind {kind!r}"
    if kind == "x":
        return X
    _, env = x2.envelope_channels(X, window)
    A = np.concatenate([X, env], axis=1)
    assert A.shape == (X.shape[0], 2 * X.shape[1], X.shape[2])
    assert np.isfinite(A).all()
    return A


def perchannel_features(X_fit: np.ndarray, X_val: np.ndarray, X_tst: np.ndarray,
                        n_kernels: int, seed: int = SEED):
    """Univariate MiniRocket fitted independently on every input series.

    One transform per series of the stacked ``(n, S, L)`` input; the feature
    blocks are concatenated in channel order, so feature ``j`` belongs to
    exactly one input series.  Returns ``(Z_fit, Z_val, Z_tst, per_channel_d)``.
    """
    assert int(n_kernels) > 0
    A = [np.asarray(X, dtype=np.float32) for X in (X_fit, X_val, X_tst)]
    assert all(a.ndim == 3 for a in A)
    n_series = int(A[0].shape[1])
    assert A[1].shape[1] == A[2].shape[1] == n_series

    fits, vals, tsts = [], [], []
    per_channel_d = None
    for c in range(n_series):
        Zf, Zv, Zt = x2._mini_features(A[0][:, c:c + 1], A[1][:, c:c + 1],
                                       A[2][:, c:c + 1], seed, int(n_kernels))
        if per_channel_d is None:
            per_channel_d = int(Zf.shape[1])
        assert Zf.shape[1] == Zv.shape[1] == Zt.shape[1] == per_channel_d
        fits.append(Zf)
        vals.append(Zv)
        tsts.append(Zt)

    Z_fit = np.hstack(fits)
    Z_val = np.hstack(vals)
    Z_tst = np.hstack(tsts)
    d = int(per_channel_d * n_series)
    assert Z_fit.shape == (A[0].shape[0], d)
    assert Z_val.shape[1] == Z_tst.shape[1] == d
    assert np.isfinite(Z_fit).all() and np.isfinite(Z_val).all() \
        and np.isfinite(Z_tst).all()
    return Z_fit, Z_val, Z_tst, int(per_channel_d)


def probe_features(probe: str, dataset: str, X_fit, X_val, X_tst, seed: int,
                   cfg: dict):
    """Unstandardized feature block (fit, val, test) + metadata for R1/R2."""
    assert probe in BASE_PROBES, probe
    kk = int(cfg["scale"]["kernels"]) if cfg["scale"]["kernels"] else \
        int(KERNELS[dataset][probe])
    kind = "x" if probe == "R1" else "x_env"
    A = [series_channels(X, kind) for X in (X_fit, X_val, X_tst)]
    Zf, Zv, Zt, per_channel_d = perchannel_features(*A, kk, seed)
    meta = {
        "probe": probe,
        "dataset": dataset,
        "n_kernels_per_series": kk,
        "n_series": int(A[0].shape[1]),
        "per_channel_d": per_channel_d,
        "n_input_channels": int(X_fit.shape[1]),
        "series_kind": kind,
        "d": int(Zf.shape[1]),
    }
    assert meta["d"] == meta["n_series"] * per_channel_d
    del A
    return Zf, Zv, Zt, meta


# --------------------------------------------------------------------------- #
# best base selection (val accuracy only, never test)
# --------------------------------------------------------------------------- #
def select_best_base(rows, dataset: str) -> str:
    """Best of R1/R2 by val accuracy; ties go to the earlier probe."""
    order = {p: i for i, p in enumerate(BASE_PROBES)}
    cands = [m for m in rows if m.get("dataset") == dataset
             and m.get("probe") in BASE_PROBES and not m.get("dry_run")]
    got = {m["probe"] for m in cands}
    if got != set(BASE_PROBES):
        raise ValueError(f"need R1-R2 rows for {dataset} before lifting, "
                         f"have {sorted(got)}")
    latest = {}
    for m in cands:
        latest[m["probe"]] = m
    best = max(latest.values(), key=lambda m: (m["val_acc_ext"], -order[m["probe"]]))
    return best["probe"]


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
        "params": {"dataset": metrics["dataset"], "probe": metrics["probe"],
                   "base_probe": metrics["base_probe"], "seed": metrics["seed"],
                   "d": metrics["d"], "m": metrics["m"],
                   "n_kernels_per_series": metrics["n_kernels_per_series"],
                   "n_series": metrics["n_series"],
                   "threads": metrics["threads"]},
        "metrics": {"val_acc_ext": metrics["val_acc_ext"],
                    "acc_ext": metrics["acc_ext"], "acc_std": metrics["acc_std"],
                    "macro_ext": metrics["macro_ext"],
                    "lambda_ext": metrics["lambda_ext"],
                    "lambda_std": metrics["lambda_std"]},
        "duration_sec": metrics["time_sec"]["total"],
        "status": "ok",
        "notes": "dry_run" if metrics["dry_run"] else metrics["probe"],
    })
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(line + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def run_one(dataset: str, probe: str, seed: int, cfg: dict,
            base_probe: str | None = None) -> dict:
    """One (dataset, probe) cell; writes results/raw_x5/<run_id>/metrics.json."""
    t_start = time.perf_counter()
    dry = bool(cfg["dry_run"])
    run_id = f"{dataset}_{probe}_s{seed}" + ("_dry" if dry else "")
    run_dir = Path(cfg["results_dir"]) / "raw_x5" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    assert dataset in DATASETS and probe in PROBES
    if probe in LIFT_OF:
        assert base_probe in BASE_PROBES, base_probe
    else:
        assert base_probe is None

    metrics_path = run_dir / "metrics.json"
    if metrics_path.is_file():
        prev = json.loads(metrics_path.read_text())
        if (prev.get("dataset") == dataset and prev.get("probe") == probe
                and prev.get("base_probe") == base_probe
                and bool(prev.get("dry_run")) == dry):
            print(f"[x5] resume {run_id} (metrics.json present)", flush=True)
            return prev

    X_tr, y_tr, X_te, y_te = load_dataset(dataset)
    n_classes = int(DATASETS[dataset]["n_classes"])

    # dev split identical to x1 / x2 / x3 / x4 (per-class 80/10/10, all classes)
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
    if probe in LIFT_OF:
        Pf, Pv, Pt, base_meta = probe_features(base_probe, dataset, X_fit, X_val,
                                               X_tst, seed, cfg)
        m = int(cfg["scale"]["lift_m"])
        Pf, Pv, Pt = x4.lift_features(Pf, Pv, Pt, m, seed)
        meta = {**base_meta, "base_probe": base_probe, "lift_m": m}
    else:
        Pf, Pv, Pt, meta = probe_features(probe, dataset, X_fit, X_val, X_tst,
                                          seed, cfg)
        m = None
    t_xform = time.perf_counter() - t0
    del X_tr, X_te, X_fit, X_val, X_tst

    d = int(Pf.shape[1])
    assert Pv.shape[1] == d and Pt.shape[1] == d
    if m is not None:
        assert d == m == int(cfg["scale"]["lift_m"])

    t0 = time.perf_counter()
    mean, std = x1.standardize_all(Pf)
    Z_fit = standardize_apply(Pf, mean, std)
    del Pf
    Y_fit = np.zeros((Z_fit.shape[0], n_classes), dtype=np.float64)
    Y_fit[np.arange(Z_fit.shape[0]), y_fit] = 1.0
    Z_val = standardize_apply(Pv, mean, std)
    Z_tst = standardize_apply(Pt, mean, std)
    del Pv, Pt
    t_std = time.perf_counter() - t0

    # common head: primal while d <= 25k (x1 rule, same as x2 / x3 / x4)
    ev = x2.fit_eval(Z_fit, Y_fit, Z_val, y_val, Z_tst, y_tst,
                     max_primal_d=x1.MAX_PRIMAL_D)
    del Z_fit, Z_val, Z_tst, Y_fit

    total = time.perf_counter() - t_start
    assert np.isfinite([ev["acc_std"], ev["acc_ext"],
                        ev["macro_std"], ev["macro_ext"]]).all()
    metrics = {
        "run_id": run_id,
        "exp_id": EXP_ID,
        "dataset": dataset,
        "probe": probe,
        "base_probe": base_probe,
        "seed": seed,
        "dry_run": dry,
        "d": d,
        "d_prime": d + 1,
        "m": m,
        "n_kernels_per_series": meta["n_kernels_per_series"],
        "n_series": meta["n_series"],
        "per_channel_d": meta["per_channel_d"],
        "series_kind": meta["series_kind"],
        "n_input_channels": meta["n_input_channels"],
        "solver": ev["solver"],
        "primal_gram_mib_fp32": float(d * d * 4 / 1024.0 ** 2),
        "n_classes": n_classes,
        "n_fit": int(fit_idx.size),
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
        "run_id": run_id, "dataset": dataset, "probe": probe,
        "base_probe": base_probe, "seed": seed, "dry_run": dry,
        "threads": int(cfg["threads"]), "d": d, "m": m,
        "n_kernels_per_series": meta["n_kernels_per_series"],
        "n_series": meta["n_series"], "per_channel_d": meta["per_channel_d"],
        "n_fit": int(fit_idx.size), "n_val": int(val_idx.size),
        "n_test": int(test_idx.size),
        "input_norm": "identity",
        "feature_rule": "univariate MiniRocket per input series, concatenated",
        "split": "per-class 80/10/10, np.random.default_rng(seed), all classes",
    }, indent=2) + "\n")
    _append_results_jsonl(metrics)
    return metrics


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def load_rows(results_dir: str | Path) -> list[dict]:
    """All non-dry raw_x5 metrics rows."""
    raw = Path(results_dir) / "raw_x5"
    rows = []
    if raw.is_dir():
        for mp in sorted(raw.glob("*/metrics.json")):
            m = json.loads(mp.read_text())
            if m.get("dry_run"):
                continue
            rows.append(m)
    return rows


def _row_label(m: dict) -> str:
    p = m["probe"]
    if p in LIFT_OF:
        return f"{p} lift M={int(m['m'])} on {m['base_probe']}"
    return p


def write_report(results_dir: str | Path, path: str | Path) -> Path:
    """Rewrite the incremental markdown report from all raw_x5 metrics."""
    rows = load_rows(results_dir)
    ds_order = {"grabmyo": 0, "wisdm": 1}
    rows.sort(key=lambda m: (ds_order.get(m["dataset"], 9), PROBES.index(m["probe"])))

    lines = [
        "# x5_perchannel — channel-identity-preserving MiniRocket (EXPLORATORY)",
        "Spec: experiments/specs/x5_perchannel.md. Seed 0. Identity input norm; per-channel "
        "univariate MiniRocket features concatenated over channels; offline joint ridge, "
        "extended grid logspace(-3,7,21); lambda on val, test reporting only. "
        "`*` = lambda on a grid edge. Threads: 16.",
        "R1 840 kernels/channel; R2 420 per series on [x, env] (env: |x| moving average, "
        "window 8); R3/R4 ReLU lift M=20000 on the R1/R2 with better VAL acc.",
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
    if any(m["probe"] in LIFT_OF for m in rows):
        lines.append("Lift base chosen on val only (ties: earlier probe); R4 is the "
                     "WISDM analogue of R3.")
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
        part = part.strip().upper()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            assert lo in PROBES and hi in PROBES, f"bad probe range {part!r}"
            out.extend(PROBES[PROBES.index(lo):PROBES.index(hi) + 1])
        else:
            out.append(part)
    unknown = [p for p in out if p not in PROBES]
    if not out or unknown:
        raise ValueError(f"bad probe list {spec!r} (unknown: {unknown})")
    return [p for p in PROBES if p in out]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--datasets", default="grabmyo,wisdm")
    p.add_argument("--probes", default="R1-R4")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    p.add_argument("--report", default=str(REPO_ROOT / "experiments" / "reports"
                                            / "x5_report.md"))
    p.add_argument("--dry-run", action="store_true",
                   help="tiny kernels/lift, 400 fit / 400 val / 1000 test samples")
    return p


def main(argv=None) -> list[dict]:
    args = build_parser().parse_args(argv)
    if args.threads < 1 or args.threads > 16:
        raise SystemExit("--threads must be in 1..16 (spec x5_perchannel cap)")
    if args.seed != SEED:
        raise SystemExit(f"spec x5_perchannel fixes seed {SEED}")
    for var in THREAD_ENV_VARS:
        os.environ[var] = str(args.threads)

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    for d in datasets:
        if d not in DATASETS:
            raise SystemExit(f"unknown dataset {d!r}")
    probes = parse_probes(args.probes)

    import aeon

    cfg = {
        "dry_run": bool(args.dry_run),
        "threads": int(args.threads),
        "results_dir": str(Path(args.results_dir).resolve()),
        "scale": dict(SCALE_DRY if args.dry_run else SCALE_FULL),
        "aeon_version": getattr(aeon, "__version__", "unknown"),
    }
    print(f"[x5] datasets={datasets} probes={probes} seed={args.seed} "
          f"threads={args.threads} dry_run={args.dry_run} aeon={cfg['aeon_version']}",
          flush=True)

    results: list[dict] = []
    for dataset in datasets:
        for probe in probes:
            if probe in LIFT_OF and LIFT_OF[probe] != dataset:
                continue
            base_probe = None
            if probe in LIFT_OF:
                if args.dry_run:
                    base_probe = "R1"  # smoke mode: no real R1/R2 comparison
                else:
                    rows = load_rows(cfg["results_dir"]) + [
                        r for r in results if not r.get("dry_run")]
                    base_probe = select_best_base(rows, dataset)
                    print(f"[x5] {dataset}: {probe} base from val acc = "
                          f"{base_probe}", flush=True)
            metrics = run_one(dataset, probe, args.seed, cfg, base_probe=base_probe)
            results.append(metrics)
            print(f"[x5] {metrics['run_id']}: d={metrics['d']} "
                  f"solver={metrics['solver']} "
                  f"val_acc={metrics['val_acc_ext']:.2f} "
                  f"acc_ext={metrics['acc_ext']:.2f} "
                  f"lam_ext={metrics['lambda_ext']:.4g} "
                  f"edge={metrics['edge_ext']} "
                  f"total={metrics['time_sec']['total']:.0f}s", flush=True)
            if not args.dry_run:
                path = write_report(cfg["results_dir"], args.report)
                print(f"[x5] wrote {path}", flush=True)

    return results


if __name__ == "__main__":
    main()
