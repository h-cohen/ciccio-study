"""Spec x4_grabmyo: EMG-aware random-kernel features for GrabMyo (EXPLORATORY).

Motivation (spec): gestures are encoded in the relative amplitude / power across
the 28 EMG channels; the TSCIL per-time-step LayerNorm over channels and
MiniRocket's channel summing wash that out.  Every probe therefore uses the
**identity** input normalisation.

Probes (GrabMyo; the best one is repeated on WISDM as a check):
    Q1  MiniRocket 10k on [x, |x|, env] channels (env = moving average of |x|,
        window 8, edge-replicated) -> ridge.
    Q2  Q1 features + per-channel classic EMG features (8 per channel, data
        free): log(mean x^2), mean |x|, waveform length (sum |dx|),
        zero-crossing rate (fraction of sign changes), log band power in 4
        equal FFT bands.
    Q3  Q2 features + channel covariance tangent features: per sample
        C = x x^T / L + 1e-6 I (28 x 28), symmetric matrix log, upper triangle
        (406 features).
    Q4  best of Q1-Q3 by **val** accuracy -> standardize -> fixed Gaussian
        R (d x M, N(0, 1/d), seeded) -> ReLU -> ridge, M = 20000.

Protocol (same as x2 / x3): offline joint ridge on all fit data, one-hot
targets, lambda chosen on val over the standard and extended grids, test used
for reporting only, seed 0.  Reuses ``src/x1_offline.py`` / ``src/x2_probe.py``
/ ``src/x3_wide_lift.py`` by import.  Each feature block is standardized with
all-fit-data statistics before concatenation (offline probe).

CLI:
    uv run python -m src.x4_grabmyo --datasets grabmyo --probes Q1-Q4 \\
        --threads 12 [--dry-run]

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
from src import x3_wide_lift as x3  # noqa: E402
from src.head import standardize_apply  # noqa: E402
from src.run_n1 import split_indices  # noqa: E402
from src.tscil_data import DATASETS, load_dataset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

EXP_ID = "x4_grabmyo"
SEED = 0
MINI_KERNELS = 10_000
LIFT_M = 20_000
N_BANDS = 4
ENV_WINDOW = x2.ENV_WINDOW          # 8
COV_EPS = 1e-6
LOG_EPS = 1e-12

PROBES = ("Q1", "Q2", "Q3", "Q4")
BASE_PROBES = ("Q1", "Q2", "Q3")
BLOCKS_OF = {"Q1": ("mini",), "Q2": ("mini", "classic"), "Q3": ("mini", "classic", "cov")}

SCALE_DRY = {"mini": 600, "lift_m": 800}
SCALE_FULL = {"mini": MINI_KERNELS, "lift_m": LIFT_M}


# --------------------------------------------------------------------------- #
# derived feature blocks (data free / per sample)
# --------------------------------------------------------------------------- #
def emg_channels(X: np.ndarray, window: int = ENV_WINDOW) -> np.ndarray:
    """[x, |x|, env] stacked along the channel axis; identity input norm."""
    X = np.asarray(X, dtype=np.float32)
    assert X.ndim == 3 and np.isfinite(X).all()
    amp, env = x2.envelope_channels(X, window)
    A = np.concatenate([X, amp, env], axis=1)
    assert A.shape == (X.shape[0], 3 * X.shape[1], X.shape[2])
    assert np.isfinite(A).all()
    return A


def classic_emg_features(X: np.ndarray) -> np.ndarray:
    """8 classic EMG features per channel, data free: (n, 8 * C) float64."""
    X = np.asarray(X, dtype=np.float64)
    assert X.ndim == 3 and np.isfinite(X).all()
    n, C, L = X.shape
    assert n > 0 and C > 0 and L >= 2 * N_BANDS

    log_power = np.log(np.mean(X ** 2, axis=2) + LOG_EPS)      # (n, C)
    mean_abs = np.mean(np.abs(X), axis=2)                      # (n, C)
    waveform_len = np.sum(np.abs(np.diff(X, axis=2)), axis=2)  # (n, C)
    zcr = np.mean((X[..., 1:] * X[..., :-1]) < 0.0, axis=2)    # (n, C)

    spec = np.fft.rfft(X, axis=2)
    power = spec.real ** 2 + spec.imag ** 2                    # (n, C, F)
    bands = np.array_split(np.arange(power.shape[2]), N_BANDS)
    assert len(bands) == N_BANDS and all(b.size > 0 for b in bands)
    band_log = np.stack(
        [np.log(power[:, :, b].sum(axis=2) + LOG_EPS) for b in bands], axis=2
    )                                                          # (n, C, 4)

    feats = np.concatenate(
        [log_power[..., None], mean_abs[..., None], waveform_len[..., None],
         zcr[..., None], band_log], axis=2,
    )
    assert feats.shape == (n, C, 4 + N_BANDS)
    out = feats.reshape(n, C * (4 + N_BANDS))
    assert out.shape == (n, 8 * C) and np.isfinite(out).all()
    return out


def matrix_log_spd(C: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Symmetric matrix log of SPD matrices ``C`` of shape (..., d, d).

    Uses the symmetric eigendecomposition (exact for symmetric PD input) and
    re-symmetrizes the result against floating-point asymmetry.
    """
    C = np.asarray(C, dtype=np.float64)
    assert C.ndim >= 2 and C.shape[-1] == C.shape[-2]
    d = C.shape[-1]
    assert np.allclose(C, np.swapaxes(C, -1, -2), rtol=0.0, atol=1e-10)
    flat = C.reshape(-1, d, d)
    outs = []
    for i in range(0, flat.shape[0], chunk):
        evals, evecs = np.linalg.eigh(flat[i:i + chunk])
        assert evals.size > 0 and evals.min() > 0.0, "matrix is not SPD"
        lg = (evecs * np.log(evals)[..., None, :]) @ np.swapaxes(evecs, -1, -2)
        lg = 0.5 * (lg + np.swapaxes(lg, -1, -2))
        assert np.isfinite(lg).all()
        outs.append(lg)
    out = np.concatenate(outs, axis=0).reshape(C.shape)
    assert np.allclose(out, np.swapaxes(out, -1, -2), rtol=0.0, atol=1e-10)
    return out


def cov_tangent_features(X: np.ndarray, eps: float = COV_EPS) -> np.ndarray:
    """Per-sample C = x x^T / L + eps I, matrix log, upper triangle."""
    X = np.asarray(X, dtype=np.float64)
    assert X.ndim == 3 and np.isfinite(X).all()
    n, C, L = X.shape
    assert L > 0 and eps > 0
    cov = (X @ np.swapaxes(X, 1, 2)) / float(L)
    cov += eps * np.eye(C, dtype=np.float64)[None, :, :]
    assert cov.shape == (n, C, C)
    log_cov = matrix_log_spd(cov)
    iu = np.triu_indices(C)
    out = log_cov[:, iu[0], iu[1]]
    assert out.shape == (n, C * (C + 1) // 2) and np.isfinite(out).all()
    return out


# --------------------------------------------------------------------------- #
# raw feature blocks (cached within one process; three probes share them)
# --------------------------------------------------------------------------- #
_BLOCK_CACHE: dict[tuple, tuple] = {}


def raw_block(kind: str, dataset: str, X_fit, X_val, X_tst, seed: int, cfg: dict):
    """Unstandardized block (fit, val, test) + metadata for one feature kind."""
    assert kind in ("mini", "classic", "cov")
    scale = cfg["scale"]
    key = (kind, dataset, int(seed), int(scale["mini"]), bool(cfg["dry_run"]))
    if key in _BLOCK_CACHE:
        return _BLOCK_CACHE[key]

    if kind == "mini":
        A = [emg_channels(X) for X in (X_fit, X_val, X_tst)]
        Z = x2._mini_features(*A, seed, int(scale["mini"]))
        meta = {"n_kernels": int(scale["mini"]), "n_input_channels": int(A[0].shape[1])}
        del A
    elif kind == "classic":
        Z = tuple(classic_emg_features(X) for X in (X_fit, X_val, X_tst))
        meta = {"n_per_channel": 4 + N_BANDS}
    else:
        Z = tuple(cov_tangent_features(X) for X in (X_fit, X_val, X_tst))
        meta = {"cov_eps": COV_EPS}

    assert len(Z) == 3
    d = int(Z[0].shape[1])
    assert Z[1].shape[1] == Z[2].shape[1] == d
    assert np.isfinite(Z[0]).all() and np.isfinite(Z[1]).all() and np.isfinite(Z[2]).all()
    _BLOCK_CACHE[key] = (Z, meta, d)
    return _BLOCK_CACHE[key]


def probe_features(probe: str, dataset: str, X_fit, X_val, X_tst, seed: int, cfg: dict):
    """Standardized concatenated block (fit, val, test) + metadata for Q1-Q3."""
    assert probe in BASE_PROBES, probe
    parts, dims = [], {}
    for kind in BLOCKS_OF[probe]:
        (Pf, Pv, Pt), meta, d = raw_block(kind, dataset, X_fit, X_val, X_tst, seed, cfg)
        # block standardization with all-fit-data statistics (spec)
        mean, std = x1.standardize_all(Pf)
        parts.append((standardize_apply(Pf, mean, std),
                      standardize_apply(Pv, mean, std),
                      standardize_apply(Pt, mean, std)))
        dims[kind] = int(d)
        if kind == "mini":
            dims["n_kernels"] = meta["n_kernels"]
            dims["n_input_channels"] = meta["n_input_channels"]
    Phi = tuple(np.hstack([p[i] for p in parts]) for i in range(3))
    del parts
    d = int(Phi[0].shape[1])
    assert Phi[1].shape[1] == Phi[2].shape[1] == d
    assert d == sum(dims[k] for k in BLOCKS_OF[probe])
    assert np.isfinite(Phi[0]).all() and np.isfinite(Phi[1]).all() \
        and np.isfinite(Phi[2]).all()
    meta = {"base_probe": probe, "block_dims": dims, "d": d}
    return Phi[0], Phi[1], Phi[2], meta


def lift_features(Pf, Pv, Pt, m: int, seed: int):
    """standardize -> fixed Gaussian R (N(0,1/d)) -> ReLU; blocks (fit, val, test)."""
    assert int(m) > 0
    mean, std = x1.standardize_all(Pf)
    Zf = standardize_apply(Pf, mean, std)
    Zv = standardize_apply(Pv, mean, std)
    Zt = standardize_apply(Pt, mean, std)
    d = int(Zf.shape[1])
    assert Zv.shape[1] == Zt.shape[1] == d
    R = x2.random_projection(d, int(m), seed)  # one matrix for all splits
    Lf = np.maximum(Zf @ R, 0.0)
    del Zf
    Lv = np.maximum(Zv @ R, 0.0)
    del Zv
    Lt = np.maximum(Zt @ R, 0.0)
    del Zt, R
    assert Lf.shape == (Pf.shape[0], int(m))
    assert Lv.shape == (Pv.shape[0], int(m)) and Lt.shape == (Pt.shape[0], int(m))
    assert np.isfinite(Lf).all() and np.isfinite(Lv).all() and np.isfinite(Lt).all()
    assert (Lf >= 0).all() and (Lv >= 0).all() and (Lt >= 0).all()
    return Lf, Lv, Lt


# --------------------------------------------------------------------------- #
# Q4 base selection (val accuracy only, never test)
# --------------------------------------------------------------------------- #
def select_best_base(rows, dataset: str) -> str:
    """Best of Q1-Q3 by val accuracy; ties go to the earlier probe."""
    order = {p: i for i, p in enumerate(BASE_PROBES)}
    cands = [m for m in rows if m.get("dataset") == dataset
             and m.get("probe") in BASE_PROBES and not m.get("dry_run")]
    got = {m["probe"] for m in cands}
    if got != set(BASE_PROBES):
        raise ValueError(f"need Q1-Q3 rows for {dataset} before Q4, have {sorted(got)}")
    # one row per probe (latest wins)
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
                   "n_kernels": metrics["block_dims"].get("n_kernels"),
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
    """One (dataset, probe) cell; writes raw_x4/<run_id>/metrics.json."""
    t_start = time.perf_counter()
    dry = bool(cfg["dry_run"])
    run_id = f"{dataset}_{probe}_s{seed}" + ("_dry" if dry else "")
    run_dir = Path(cfg["results_dir"]) / "raw_x4" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    assert dataset in DATASETS and probe in PROBES
    if probe == "Q4":
        assert base_probe in BASE_PROBES, base_probe

    metrics_path = run_dir / "metrics.json"
    if metrics_path.is_file():
        prev = json.loads(metrics_path.read_text())
        if (prev.get("dataset") == dataset and prev.get("probe") == probe
                and prev.get("base_probe") == base_probe
                and bool(prev.get("dry_run")) == dry):
            print(f"[x4] resume {run_id} (metrics.json present)", flush=True)
            return prev

    X_tr, y_tr, X_te, y_te = load_dataset(dataset)
    n_classes = int(DATASETS[dataset]["n_classes"])

    # dev split identical to x1 / x2 / x3 (per-class 80/10/10, all classes)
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
    if probe == "Q4":
        Pf, Pv, Pt, meta = probe_features(base_probe, dataset, X_fit, X_val, X_tst,
                                          seed, cfg)
        m = int(cfg["scale"]["lift_m"])
        Pf, Pv, Pt = lift_features(Pf, Pv, Pt, m, seed)
        meta = {**meta, "lift_m": m}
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

    # common head: primal until 25k dims (x1 rule), same as x2 / x3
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
        "block_dims": meta["block_dims"],
        "solver": ev["solver"],
        "primal_gram_mib_fp32": float(x3.primal_gram_mib(d)),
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
        "block_dims": meta["block_dims"],
        "n_fit": int(fit_idx.size), "n_val": int(val_idx.size),
        "n_test": int(test_idx.size),
        "input_norm": "identity",
        "split": "per-class 80/10/10, np.random.default_rng(seed), all classes",
    }, indent=2) + "\n")
    _append_results_jsonl(metrics)
    return metrics


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def load_rows(results_dir: str | Path) -> list[dict]:
    """All non-dry raw_x4 metrics rows."""
    raw = Path(results_dir) / "raw_x4"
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
    if p == "Q4":
        return f"Q4 lift M={int(m['m'])} on {m['base_probe']}"
    return p


def write_report(results_dir: str | Path, path: str | Path) -> Path:
    """Rewrite the incremental markdown report from all raw_x4 metrics."""
    rows = load_rows(results_dir)
    ds_order = {"grabmyo": 0, "wisdm": 1}
    rows.sort(key=lambda m: (ds_order.get(m["dataset"], 9), PROBES.index(m["probe"])))

    lines = [
        "# x4_grabmyo — EMG-aware random-kernel features (EXPLORATORY)",
        "Spec: experiments/specs/x4_grabmyo.md. Seed 0. Identity input norm; offline joint "
        "ridge, extended grid logspace(-3,7,21); lambda on val, test reporting only. "
        "`*` = lambda on a grid edge. Threads: 12.",
        "Q2/Q3 add per-channel classic EMG features / covariance tangent features to Q1; "
        "Q4 lifts the best Q1-Q3 set (by VAL acc) with a ReLU M=20000.",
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
    q4 = [m for m in rows if m["probe"] == "Q4"]
    if q4:
        lines.append("WISDM repeats the best GrabMyo probe; Q4 there re-selects its base "
                     "on WISDM val.")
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
    p.add_argument("--datasets", default="grabmyo")
    p.add_argument("--probes", default="Q1-Q4")
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    p.add_argument("--report", default=str(REPO_ROOT / "experiments" / "reports"
                                            / "x4_report.md"))
    p.add_argument("--dry-run", action="store_true",
                   help="tiny kernels/lift, 400 fit / 400 val / 1000 test samples")
    return p


def main(argv=None) -> list[dict]:
    args = build_parser().parse_args(argv)
    if args.threads < 1 or args.threads > 12:
        raise SystemExit("--threads must be in 1..12 (spec x4_grabmyo cap)")
    if args.seed != SEED:
        raise SystemExit(f"spec x4_grabmyo fixes seed {SEED}")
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
    print(f"[x4] datasets={datasets} probes={probes} seed={args.seed} "
          f"threads={args.threads} dry_run={args.dry_run} aeon={cfg['aeon_version']}",
          flush=True)

    results: list[dict] = []
    for dataset in datasets:
        for probe in probes:
            base_probe = None
            if probe == "Q4":
                if args.dry_run:
                    base_probe = "Q1"  # smoke mode: no real Q1-Q3 comparison
                else:
                    rows = load_rows(cfg["results_dir"]) + [
                        r for r in results if not r.get("dry_run")]
                    base_probe = select_best_base(rows, dataset)
                    print(f"[x4] {dataset}: Q4 base from val acc = {base_probe}",
                          flush=True)
            metrics = run_one(dataset, probe, args.seed, cfg, base_probe=base_probe)
            results.append(metrics)
            print(f"[x4] {metrics['run_id']}: d={metrics['d']} "
                  f"solver={metrics['solver']} "
                  f"val_acc={metrics['val_acc_ext']:.2f} "
                  f"acc_ext={metrics['acc_ext']:.2f} "
                  f"lam_ext={metrics['lambda_ext']:.4g} "
                  f"edge={metrics['edge_ext']} "
                  f"total={metrics['time_sec']['total']:.0f}s", flush=True)
            if not args.dry_run:
                path = write_report(cfg["results_dir"], args.report)
                print(f"[x4] wrote {path}", flush=True)

    return results


if __name__ == "__main__":
    main()
