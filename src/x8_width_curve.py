"""Spec x8_width_curve: random ReLU lift width curve up to the kernel limit
(EXPLORATORY, offline).

Evidence (GrabMyo, offline s0, x4 Q3 features): ReLU lift M=20k -> 73.11;
exact arc-cosine kernel ridge (M -> infinity) -> 82.86 with lambda on the lower
grid edge 1e-3.  n_fit ~ 28.9k, so M = 20k-40k sits near the interpolation
threshold M ~ n where random-feature ridge has a double-descent dip.  This
module maps the curve up to M = 320k, reruns the exact arc-cosine kernel with
the wider lambda grid logspace(-6, 7, 27), and adds one orthogonal-random-
features (ORF) variant at M = 40k.

Protocol (spec):
    * offline, seed 0, GrabMyo, x4 Q3 feature set (standardized with fit stats),
      identity input norm;
    * lift R ~ N(0, 1/d), ReLU, ridge solved in the DUAL (n x n Gram of lifted
      features), lambda grid logspace(-6, 7, 27) chosen on val;
    * float64, max 16 threads, dual Gram accumulated in column chunks of the
      lift so nothing of size n x M is ever materialized;
    * the Gaussian R is one rng draw split into column blocks, so wider widths
      use a column prefix of the wider R;
    * ORF: ceil(M/d) blocks of d x d orthogonal matrices (QR of a Gaussian),
      block-scaled so the concatenated row norms match N(0, 1/d) rowwise
      (unit row norm); first M columns are used.

Feature inputs are the x4 Q3 blocks standardized with all-fit-data statistics.
They are loaded from the x7 feature cache when the cached metadata matches the
expected dataset / seed / n_mini / split sizes (the cache was produced by
``x7.load_or_build_features``); otherwise the features are rebuilt through
``x4.probe_features`` and re-cached.

Outputs
    results/raw_x8/<run_id>/metrics.json + config.json
    experiments/reports/x8_report.md  (rewritten after every run, <= 15 lines)
    one line per run in experiments/results.jsonl (flock-protected)

CLI
    uv run python -m src.x8_width_curve --threads 16 [--dry-run]
    uv run python -m src.x8_width_curve --widths 10000,20000 --orf-m 40000

Thread caps must be set before numpy/LAPACK are imported, so only stdlib is
imported at module level and ``--threads`` is pre-parsed from sys.argv.
"""

from __future__ import annotations

import argparse
import json
import math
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
from src import x4_grabmyo as x4  # noqa: E402
from src import x7_kernel_ceiling as x7  # noqa: E402
from src.run_n1 import split_indices  # noqa: E402
from src.tscil_data import DATASETS, load_dataset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

EXP_ID = "x8_width_curve"
SEED = 0
MINI_KERNELS = 10_000
WIDTHS = (10_000, 20_000, 40_000, 80_000, 160_000, 320_000)
CHUNK_COLS = 5_000
ORF_M = 40_000
DRY_WIDTHS = (100, 200)
DRY_ORF_M = 200
DRY_ORF_D = 256
ROW_CHUNK = 4096
LAMBDA_GRID = np.logspace(-6.0, 7.0, 27)     # spec: logspace(-6, 7, 27)
VARIANT_LABEL = {
    "arc_cosine": "arc-cosine (exact)",
    "relu_lift": "ReLU lift",
    "relu_orf": "ReLU ORF",
}

SCALE_DRY = {"mini": 600}
SCALE_FULL = {"mini": MINI_KERNELS}

# x4 Q3 ReLU-lift reference (seed 0, M=20000) for a printed soft sanity check.
LIFT_20K_REF = 73.11


# --------------------------------------------------------------------------- #
# randomized feature matrices (colum blocks; prefix-consistent across widths)
# --------------------------------------------------------------------------- #
def _gauss_block(d: int, b: int, rng) -> np.ndarray:
    """One column block of R ~ N(0, 1/d), shape (d, b)."""
    assert int(d) > 0 and int(b) > 0
    R = rng.standard_normal((int(d), int(b)), dtype=np.float64)
    R /= np.sqrt(float(d))
    assert R.shape == (int(d), int(b)) and np.isfinite(R).all()
    return R


def lift_block_iter(d: int, m_max: int, seed: int, chunk: int = CHUNK_COLS):
    """Yield column blocks of the Gaussian lift matrix, in order.

    Block ``i`` is drawn from the same rng stream for every ``m_max``, so the
    blocks of a wide width are a column prefix of any wider width.
    """
    assert int(d) > 0 and int(m_max) > 0 and int(chunk) > 0
    rng = np.random.default_rng(int(seed))
    left = int(m_max)
    while left > 0:
        b = min(int(chunk), left)
        yield _gauss_block(d, b, rng)
        left -= b


def lift_R(d: int, m: int, seed: int, chunk: int = CHUNK_COLS) -> np.ndarray:
    """Full Gaussian lift matrix (d, m); equals the concatenated block stream."""
    blocks = list(lift_block_iter(d, m, seed, chunk))
    R = np.hstack(blocks)
    assert R.shape == (int(d), int(m)) and np.isfinite(R).all()
    return R


def orf_R(d: int, m: int, seed: int) -> np.ndarray:
    """Orthogonal-random-features matrix (d, m).

    ``ceil(m/d)`` blocks of d x d orthogonal matrices (QR of a Gaussian, column
    signs fixed from R's diagonal), each block scaled by 1/sqrt(n_blocks) so a
    full concatenation has unit row norms, matching the N(0, 1/d) lift.
    """
    d, m = int(d), int(m)
    assert d > 0 and m > 0
    n_blocks = int(math.ceil(m / d))
    rng = np.random.default_rng(int(seed))
    scale = 1.0 / math.sqrt(float(n_blocks))
    blocks = []
    left = m
    for _ in range(n_blocks):
        G = rng.standard_normal((d, d), dtype=np.float64)
        Q, Rq = np.linalg.qr(G)
        s = np.sign(np.diag(Rq))
        s = np.where(s == 0.0, 1.0, s)
        Q *= s[None, :]
        assert np.allclose(Q.T @ Q, np.eye(d), rtol=0.0, atol=1e-10)
        take = min(d, left)
        blocks.append((scale * Q)[:, :take])
        left -= take
    R = np.hstack(blocks)
    assert R.shape == (d, m) and np.isfinite(R).all()
    return R


def _column_blocks(R: np.ndarray, chunk: int):
    """Yield consecutive column blocks of R (bounded temporary size)."""
    assert R.ndim == 2 and int(chunk) > 0
    for i in range(0, R.shape[1], int(chunk)):
        yield R[:, i:i + int(chunk)]


# --------------------------------------------------------------------------- #
# chunked dual Grams of the lifted features
# --------------------------------------------------------------------------- #
def _add_outer(G: np.ndarray, A: np.ndarray, B: np.ndarray | None = None) -> None:
    """G += A B^T accumulated over row chunks of A (float64, BLAS)."""
    B = A if B is None else B
    assert A.ndim == B.ndim == 2 and A.shape[1] == B.shape[1]
    assert G.shape == (A.shape[0], B.shape[0])
    for i in range(0, A.shape[0], ROW_CHUNK):
        G[i:i + ROW_CHUNK] += A[i:i + ROW_CHUNK] @ B.T


def accumulate_lift_grams(Z_fit: np.ndarray, Z_val: np.ndarray, Z_tst: np.ndarray,
                          blocks, m_targets, on_checkpoint=None):
    """Dual Grams of relu(Z R) accumulated in lift-column blocks.

    Returns (G_ff, G_vf, G_tf) for the full block stream.  ``on_checkpoint`` is
    called as ``fn(m, G_ff, G_vf, G_tf, lift_sec)`` exactly when the cumulative
    column count reaches each target; the Grams are the prefix-``m`` Grams and
    are still owned (and later extended) by this function.
    """
    Z_fit = np.asarray(Z_fit, dtype=np.float64)
    Z_val = np.asarray(Z_val, dtype=np.float64)
    Z_tst = np.asarray(Z_tst, dtype=np.float64)
    assert Z_fit.ndim == Z_val.ndim == Z_tst.ndim == 2
    assert Z_fit.shape[1] == Z_val.shape[1] == Z_tst.shape[1]
    assert np.isfinite(Z_fit).all() and np.isfinite(Z_val).all() \
        and np.isfinite(Z_tst).all()

    n_fit = int(Z_fit.shape[0])
    G_ff = np.zeros((n_fit, n_fit), dtype=np.float64)
    G_vf = np.zeros((Z_val.shape[0], n_fit), dtype=np.float64)
    G_tf = np.zeros((Z_tst.shape[0], n_fit), dtype=np.float64)

    targets = [int(t) for t in sorted(set(int(t) for t in m_targets))]
    assert targets and all(t > 0 for t in targets)
    ti, done, acc = 0, 0, 0.0

    for R in blocks:
        b = int(np.asarray(R).shape[1])
        assert b > 0 and np.asarray(R).shape[0] == Z_fit.shape[1]
        t0 = time.perf_counter()
        Lf = np.maximum(Z_fit @ R, 0.0)
        Lv = np.maximum(Z_val @ R, 0.0)
        Lt = np.maximum(Z_tst @ R, 0.0)
        _add_outer(G_ff, Lf)
        _add_outer(G_vf, Lv, Lf)
        _add_outer(G_tf, Lt, Lf)
        del Lf, Lv, Lt, R
        acc += time.perf_counter() - t0
        done += b
        while ti < len(targets) and done >= targets[ti]:
            assert done == targets[ti], f"block size misses target {targets[ti]}"
            if on_checkpoint is not None:
                on_checkpoint(done, G_ff, G_vf, G_tf, acc)
            acc = 0.0
            ti += 1

    assert done == targets[-1], f"stream ended at {done}, targets {targets}"
    assert np.isfinite(G_ff).all() and np.isfinite(G_vf).all() \
        and np.isfinite(G_tf).all()
    return G_ff, G_vf, G_tf


# --------------------------------------------------------------------------- #
# dual ridge over the wider lambda grid
# --------------------------------------------------------------------------- #
def fit_dual_grid(G_ff: np.ndarray, G_vf: np.ndarray, G_tf: np.ndarray,
                  Y: np.ndarray, y_val, y_tst):
    """One eigendecomposition of G_ff; val acc for every lambda, test for best.

    The Gram is copied to Fortran order so LAPACK's in-place eigh consumes the
    copy and leaves the caller's accumulator intact.
    """
    assert G_ff.ndim == 2 and G_ff.shape[0] == G_ff.shape[1]
    Kf = np.array(G_ff, dtype=np.float64, order="F", copy=True)
    return x7.fit_kernel_grid(Kf, Y, G_vf, y_val, G_tf, y_tst,
                              lambdas=LAMBDA_GRID)


# --------------------------------------------------------------------------- #
# feature inputs (x7 cache when valid, else x4 Q3 rebuild)
# --------------------------------------------------------------------------- #
def load_features(dataset: str, X_fit, X_val, X_tst, seed: int, cfg: dict):
    """Standardized x4 Q3 blocks (fit, val, test) + info (cached on disk)."""
    cdir = x7._cache_dir(dataset, seed, cfg)
    expected = {
        "version": x7.FEATURE_CACHE_VERSION,
        "dataset": dataset,
        "seed": int(seed),
        "dry_run": bool(cfg["dry_run"]),
        "source": x7.FEATURE_SOURCE[dataset],
        "n_mini": int(cfg["scale"]["mini"]),
        "n_fit": int(X_fit.shape[0]),
        "n_val": int(X_val.shape[0]),
        "n_test": int(X_tst.shape[0]),
        "aeon_version": cfg["aeon_version"],
    }
    meta_path = cdir / "meta.json"
    if meta_path.is_file():
        try:
            got = json.loads(meta_path.read_text())
            d = int(got.get("d", -1))
            if d > 0 and all(got.get(k) == v for k, v in expected.items()):
                Z = [np.load(cdir / f"{split}.npy")
                     for split in ("fit", "val", "test")]
                if (Z[0].shape == (expected["n_fit"], d)
                        and Z[1].shape == (expected["n_val"], d)
                        and Z[2].shape == (expected["n_test"], d)
                        and np.isfinite(Z[0]).all()):
                    print(f"[x8] feature cache hit: {cdir} (d={d})", flush=True)
                    return Z[0], Z[1], Z[2], {
                        "source": got["source"], "d": d, "cache": "hit"}
        except (OSError, ValueError, KeyError):
            pass

    print(f"[x8] feature cache miss -> rebuild x4 Q3 into {cdir}", flush=True)
    Z_fit, Z_val, Z_tst, info = x7.load_or_build_features(
        dataset, X_fit, X_val, X_tst, seed, cfg)
    info = {**info, "cache": "built"}
    return Z_fit, Z_val, Z_tst, info


# --------------------------------------------------------------------------- #
# metrics / results.jsonl / report
# --------------------------------------------------------------------------- #
def _run_id(dataset: str, variant: str, m: int | None, seed: int,
            dry: bool) -> str:
    assert variant in VARIANT_LABEL
    if variant == "arc_cosine":
        base = "arc_cosine_wide"
    elif variant == "relu_lift":
        base = f"lift_m{int(m)}"
    else:
        base = f"orf_m{int(m)}"
    return f"{dataset}_{base}_s{int(seed)}" + ("_dry" if dry else "")


def _metrics_dir(cfg: dict, run_id: str) -> Path:
    return Path(cfg["results_dir"]) / "raw_x8" / run_id


def _existing(cfg: dict, run_id: str, variant: str, m: int | None):
    path = _metrics_dir(cfg, run_id) / "metrics.json"
    if not path.is_file():
        return None
    try:
        prev = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if (prev.get("run_id") == run_id and prev.get("variant") == variant
            and prev.get("m") == m
            and bool(prev.get("dry_run")) == bool(cfg["dry_run"])):
        return prev
    return None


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
        "params": {"dataset": metrics["dataset"],
                   "variant": metrics["variant"], "m": metrics["m"],
                   "seed": metrics["seed"], "d": metrics["d"],
                   "n_fit": metrics["n_fit"], "threads": metrics["threads"]},
        "metrics": {"val_acc": metrics["val_acc"],
                    "test_acc": metrics["test_acc"],
                    "macro_test": metrics["macro_test"],
                    "lambda": metrics["lambda"], "edge": metrics["edge"]},
        "duration_sec": metrics["time_sec"]["total"],
        "status": "ok",
        "notes": "dry_run" if metrics["dry_run"] else metrics["variant"],
    })
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(line + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _write_run(cfg: dict, metrics: dict, extra_config: dict) -> dict:
    run_dir = _metrics_dir(cfg, metrics["run_id"])
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (run_dir / "config.json").write_text(json.dumps({
        "run_id": metrics["run_id"],
        "dataset": metrics["dataset"],
        "variant": metrics["variant"],
        "m": metrics["m"],
        "seed": metrics["seed"],
        "dry_run": metrics["dry_run"],
        "threads": metrics["threads"],
        "d": metrics["d"],
        "n_fit": metrics["n_fit"],
        "n_val": metrics["n_val"],
        "n_test": metrics["n_test"],
        "lambda_grid": "logspace(-6, 7, 27)",
        "split": "per-class 80/10/10, np.random.default_rng(seed), all classes",
        "solver": "dual ridge, one eigendecomposition of the fit Gram",
        **extra_config,
    }, indent=2) + "\n")
    _append_results_jsonl(metrics)
    if not cfg["dry_run"]:
        write_report(cfg["results_dir"], cfg["report"])
    return metrics


def _metrics_common(dataset: str, variant: str, m: int | None, seed: int,
                    cfg: dict, d: int, n_fit: int, n_val: int, n_test: int,
                    n_classes: int, ev: dict, t_lift: float) -> dict:
    return {
        "run_id": _run_id(dataset, variant, m, seed, cfg["dry_run"]),
        "exp_id": EXP_ID,
        "dataset": dataset,
        "variant": variant,
        "m": None if m is None else int(m),
        "seed": int(seed),
        "dry_run": bool(cfg["dry_run"]),
        "d": int(d),
        "n_fit": int(n_fit),
        "n_val": int(n_val),
        "n_test": int(n_test),
        "n_classes": int(n_classes),
        "lambda": float(ev["lambda"]),
        "lambda_idx": int(ev["lambda_idx"]),
        "edge": bool(ev["edge"]),
        "val_acc": float(ev["val_acc"]),
        "test_acc": float(ev["test_acc"]),
        "macro_test": float(ev["macro_test"]),
        "val_accs": [float(a) for a in ev["val_accs"]],
        "grid": [float(x) for x in LAMBDA_GRID],
        "min_eig": float(ev["min_eig"]),
        "max_eig": float(ev["max_eig"]),
        "solver": "dual",
        "float_dtype": "float64",
        "time_sec": {
            "lift_gram": float(t_lift),
            "eigh": float(ev["time_sec"]["eigh"]),
            "grid": float(ev["time_sec"]["grid"]),
            "test_eval": float(ev["time_sec"]["test"]),
            "total": float(t_lift + ev["time_sec"]["eigh"]
                           + ev["time_sec"]["grid"] + ev["time_sec"]["test"]),
        },
        "threads": int(cfg["threads"]),
        "threads_env": os.environ.get("OMP_NUM_THREADS"),
        "aeon_version": cfg["aeon_version"],
        "numpy_version": np.__version__,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "test_used_for_reporting_only": True,
    }


def _log_row(m: dict) -> None:
    lam = f"{m['lambda']:.4g}" + ("*" if m["edge"] else "")
    print(f"[x8] {m['run_id']}: val={m['val_acc']:.2f} "
          f"test={m['test_acc']:.2f} macro={m['macro_test']:.2f} "
          f"lambda={lam} lift={m['time_sec']['lift_gram']:.0f}s "
          f"total={m['time_sec']['total']:.0f}s", flush=True)


def write_report(results_dir: str | Path, path: str | Path) -> Path:
    """Rewrite the markdown report from all raw_x8 metrics (<= 15 lines)."""
    raw = Path(results_dir) / "raw_x8"
    rows = []
    if raw.is_dir():
        for mp in sorted(raw.glob("*/metrics.json")):
            m = json.loads(mp.read_text())
            if m.get("dry_run"):
                continue
            rows.append(m)
    order = {"arc_cosine": 0, "relu_lift": 1, "relu_orf": 2}
    rows.sort(key=lambda m: (order.get(m["variant"], 9),
                             -1 if m["m"] is None else int(m["m"])))

    lines = [
        "# x8_width_curve — ReLU lift width curve (EXPLORATORY); spec "
        "experiments/specs/x8_width_curve.md; GrabMyo s0, x4 Q3 features; "
        "dual ridge, float64; lambda on val over logspace(-6,7,27); "
        "test reporting only; `*` = grid edge.",
        "| M | variant | lambda (edge) | val acc | test acc | time |",
        "|---|---|---|---|---|---|",
    ]
    for m in rows:
        mm = "∞" if m["m"] is None else f"{int(m['m'])}"
        lam = f"{m['lambda']:.4g}" + ("*" if m["edge"] else "")
        lines.append(
            f"| {mm} | {VARIANT_LABEL[m['variant']]} | {lam} | "
            f"{m['val_acc']:.2f} | {m['test_acc']:.2f} | "
            f"{_fmt_time(m['time_sec']['total'])} |"
        )
    if rows:
        r0 = rows[0]
        lines.append("")
        lines.append(f"d={r0['d']}, n_fit={r0['n_fit']}, "
                     f"n_val={r0['n_val']}, n_test={r0['n_test']}.")
        if any(m["variant"] == "relu_orf" for m in rows):
            lines.append("Lift widths share one Gaussian R column prefix; ORF "
                         "uses orthogonal d x d blocks scaled to unit row norm.")
    assert len(lines) <= 15, f"report too long: {len(lines)} lines"
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return out


def _fmt_time(sec: float) -> str:
    s = float(sec)
    if s < 120.0:
        return f"{s:.0f}s"
    if s < 3600.0:
        return f"{s / 60.0:.1f}m"
    return f"{s / 3600.0:.2f}h"


# --------------------------------------------------------------------------- #
# runs
# --------------------------------------------------------------------------- #
def run_arc(dataset: str, Z_fit, Z_val, Z_tst, Y, y_val, y_tst,
            seed: int, cfg: dict) -> dict:
    """Exact arc-cosine kernel ridge on the wider lambda grid (M -> infinity)."""
    run_id = _run_id(dataset, "arc_cosine", None, seed, cfg["dry_run"])
    prev = _existing(cfg, run_id, "arc_cosine", None)
    if prev is not None:
        print(f"[x8] resume {run_id} (metrics.json present)", flush=True)
        return prev

    t_start = time.perf_counter()
    d = int(Z_fit.shape[1])
    n2_f = x7.sq_norms(Z_fit)
    n2_v = x7.sq_norms(Z_val)
    n2_t = x7.sq_norms(Z_tst)

    S_ff = x7._gram(Z_fit, Z_fit)
    S_vf = x7._gram(Z_val, Z_fit)
    S_tf = x7._gram(Z_tst, Z_fit)
    K_ff = x7.arc_cosine_from_inner(S_ff, n2_f, n2_f, d)
    del S_ff
    K_vf = x7.arc_cosine_from_inner(S_vf, n2_v, n2_f, d)
    del S_vf
    K_tf = x7.arc_cosine_from_inner(S_tf, n2_t, n2_f, d)
    del S_tf
    t_lift = time.perf_counter() - t_start

    ev = x7.fit_kernel_grid(K_ff, Y, K_vf, y_val, K_tf, y_tst,
                            lambdas=LAMBDA_GRID)
    del K_ff, K_vf, K_tf

    metrics = _metrics_common(dataset, "arc_cosine", None, seed, cfg, d,
                              Y.shape[0], len(y_val), len(y_tst),
                              Y.shape[1], ev, t_lift)
    _log_row(metrics)
    return _write_run(cfg, metrics, {
        "kernel": "arc-cosine order 1 (exact infinite-width ReLU lift limit)",
        "R": "n/a (exact kernel via inner products)",
    })


def _solve_run(dataset: str, variant: str, m: int, G_ff, G_vf, G_tf,
               Y, y_val, y_tst, seed: int, cfg: dict, t_lift: float,
               extra_config: dict, extra_time: dict | None = None,
               total: float | None = None) -> dict:
    """Solve one lift width from its prefix Grams and record it."""
    run_id = _run_id(dataset, variant, m, seed, cfg["dry_run"])
    prev = _existing(cfg, run_id, variant, int(m))
    if prev is not None:
        print(f"[x8] resume {run_id} (metrics.json present)", flush=True)
        return prev

    ev = fit_dual_grid(G_ff, G_vf, G_tf, Y, y_val, y_tst)
    metrics = _metrics_common(dataset, variant, m, seed, cfg, G_ff.shape[0],
                              Y.shape[0], len(y_val), len(y_tst), Y.shape[1],
                              ev, t_lift)
    if extra_time:
        metrics["time_sec"].update({k: float(v) for k, v in extra_time.items()})
    if total is not None:
        metrics["time_sec"]["total"] = float(total)
    _log_row(metrics)
    return _write_run(cfg, metrics, extra_config)


def run_lift_widths(dataset: str, Z_fit, Z_val, Z_tst, Y, y_val, y_tst,
                    seed: int, cfg: dict, widths) -> list[dict]:
    """Incremental lift width sweep; one checkpoint per width, ascending."""
    widths = [int(w) for w in widths]
    assert widths == sorted(widths) and len(set(widths)) == len(widths)
    g = math.gcd(*widths)
    chunk = int(min(int(cfg["chunk"]), g))
    assert chunk >= 1 and all(w % chunk == 0 for w in widths)
    d = int(Z_fit.shape[1])
    print(f"[x8] lift widths={widths} chunk={chunk} d={d}", flush=True)

    rows: list[dict] = []

    def cb(m, G_ff, G_vf, G_tf, lift_sec):
        rows.append(_solve_run(dataset, "relu_lift", m, G_ff, G_vf, G_tf, Y,
                               y_val, y_tst, seed, cfg, lift_sec, {
                                   "lift": "relu(Z R), R ~ N(0, 1/d), one rng "
                                           "stream, column blocks",
                                   "chunk_cols": int(cfg["chunk"]),
                                   "gram": "dual n x n Gram accumulated over "
                                           "lift-column blocks",
                               }))

    accumulate_lift_grams(Z_fit, Z_val, Z_tst,
                          lift_block_iter(d, widths[-1], seed, chunk),
                          widths, on_checkpoint=cb)
    return rows


def run_orf(dataset: str, Z_fit, Z_val, Z_tst, Y, y_val, y_tst,
            seed: int, cfg: dict, m: int) -> dict:
    """One orthogonal-random-features lift at width m."""
    run_id = _run_id(dataset, "relu_orf", m, seed, cfg["dry_run"])
    prev = _existing(cfg, run_id, "relu_orf", int(m))
    if prev is not None:
        print(f"[x8] resume {run_id} (metrics.json present)", flush=True)
        return prev

    Zs = [Z_fit, Z_val, Z_tst]
    note = "full feature dimension"
    if cfg["dry_run"] and int(Z_fit.shape[1]) > DRY_ORF_D:
        Zs = [Z[:, :DRY_ORF_D] for Z in Zs]
        note = f"dry smoke: first {DRY_ORF_D} feature columns only"
    d = int(Zs[0].shape[1])
    t_r0 = time.perf_counter()
    R = orf_R(d, int(m), seed)
    t_r = time.perf_counter() - t_r0
    chunk = int(min(int(cfg["chunk"]), int(m)))
    assert int(m) % chunk == 0
    rows: list[dict] = []

    def cb(mm, G_ff, G_vf, G_tf, lift_sec):
        rows.append(_solve_run(dataset, "relu_orf", mm, G_ff, G_vf, G_tf, Y,
                               y_val, y_tst, seed, cfg, lift_sec + t_r, {
                                   "lift": "relu(Z R), R from ceil(M/d) d x d "
                                           "orthogonal blocks (QR of Gaussian), "
                                           "block scale 1/sqrt(n_blocks)",
                                   "orf_d": int(d),
                                   "orf_note": note,
                                   "orf_scale": float(1.0 / math.sqrt(
                                       float(math.ceil(m / d)))),
                                   "chunk_cols": chunk,
                               }, extra_time={"r_build": t_r}))

    accumulate_lift_grams(Zs[0], Zs[1], Zs[2], _column_blocks(R, chunk),
                          [int(m)], on_checkpoint=cb)
    del R
    assert len(rows) == 1
    metrics = rows[0]
    print(f"[x8] {run_id}: ORF done ({note})", flush=True)
    return metrics


def run_dataset(dataset: str, seed: int, cfg: dict, widths, orf_m: int):
    """Arc-cosine rerun, lift width sweep, then ORF (spec run order)."""
    assert dataset in DATASETS
    X_tr, y_tr, X_te, y_te = load_dataset(dataset)
    n_classes = int(DATASETS[dataset]["n_classes"])

    rng_split = np.random.default_rng(int(seed))
    fit_idx, early_idx, val_idx = split_indices(y_tr, list(range(n_classes)),
                                                rng_split)
    if cfg["dry_run"]:
        rng_sub = np.random.default_rng(int(seed))

        def _sub(idx, n):
            return np.sort(rng_sub.choice(idx, size=min(n, idx.size),
                                          replace=False))

        fit_idx, val_idx = _sub(fit_idx, 400), _sub(val_idx, 400)
        mask = np.isin(y_te, np.arange(n_classes))
        test_idx = np.flatnonzero(mask)
        test_idx = np.sort(rng_sub.choice(test_idx,
                                          size=min(1000, test_idx.size),
                                          replace=False))
    else:
        test_idx = np.arange(y_te.size)

    X_fit, X_val, X_tst = X_tr[fit_idx], X_tr[val_idx], X_te[test_idx]
    y_fit, y_val, y_tst = y_tr[fit_idx], y_tr[val_idx], y_te[test_idx]
    del X_tr, X_te

    Z_fit, Z_val, Z_tst, finfo = load_features(dataset, X_fit, X_val, X_tst,
                                               seed, cfg)
    del X_fit, X_val, X_tst
    d = int(Z_fit.shape[1])
    assert Z_val.shape[1] == Z_tst.shape[1] == d
    assert Z_fit.shape[0] == y_fit.size and Z_val.shape[0] == y_val.size \
        and Z_tst.shape[0] == y_tst.size
    Y = np.zeros((Z_fit.shape[0], n_classes), dtype=np.float64)
    Y[np.arange(Z_fit.shape[0]), y_fit] = 1.0
    print(f"[x8] {dataset}: d={d} n_fit={Y.shape[0]} n_val={y_val.size} "
          f"n_test={y_tst.size} features={finfo['source']} "
          f"cache={finfo.get('cache')}", flush=True)

    rows = [run_arc(dataset, Z_fit, Z_val, Z_tst, Y, y_val, y_tst, seed, cfg)]
    rows += run_lift_widths(dataset, Z_fit, Z_val, Z_tst, Y, y_val, y_tst,
                            seed, cfg, widths)
    rows.append(run_orf(dataset, Z_fit, Z_val, Z_tst, Y, y_val, y_tst,
                        seed, cfg, int(orf_m)))
    del Z_fit, Z_val, Z_tst

    lift20 = [m for m in rows
              if m["variant"] == "relu_lift" and m["m"] == 20_000]
    if lift20 and not cfg["dry_run"]:
        delta = lift20[0]["test_acc"] - LIFT_20K_REF
        print(f"[x8] soft sanity: M=20k lift test={lift20[0]['test_acc']:.2f} "
              f"vs x4 ref {LIFT_20K_REF:.2f} (delta {delta:+.2f})", flush=True)
    print(f"[x8] {dataset}: done ({len(rows)} rows)", flush=True)
    return rows


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_int_list(spec: str) -> list[int]:
    out = [int(x) for x in str(spec).replace(" ", "").split(",") if x]
    assert out and all(v > 0 for v in out), f"bad int list {spec!r}"
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--datasets", default="grabmyo")
    p.add_argument("--widths", default=None,
                   help=f"comma-separated lift widths (default {WIDTHS})")
    p.add_argument("--orf-m", type=int, default=None,
                   help=f"ORF width (default {ORF_M})")
    p.add_argument("--chunk", type=int, default=CHUNK_COLS,
                   help="lift column block size")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    p.add_argument("--report", default=str(REPO_ROOT / "experiments" / "reports"
                                            / "x8_report.md"))
    p.add_argument("--dry-run", action="store_true",
                   help="tiny features/widths, 400 fit / 400 val / 1000 test")
    return p


def main(argv=None) -> list[dict]:
    args = build_parser().parse_args(argv)
    if args.threads < 1 or args.threads > 16:
        raise SystemExit("--threads must be in 1..16 (spec x8 cap)")
    if args.seed != SEED:
        raise SystemExit(f"spec x8_width_curve fixes seed {SEED}")
    if args.chunk < 1:
        raise SystemExit("--chunk must be positive")
    for var in THREAD_ENV_VARS:
        os.environ[var] = str(args.threads)

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    for d in datasets:
        if d not in DATASETS:
            raise SystemExit(f"unknown dataset {d!r}")
    widths = (DRY_WIDTHS if args.dry_run else WIDTHS) if args.widths is None \
        else tuple(parse_int_list(args.widths))
    orf_m = int(args.orf_m if args.orf_m is not None
                else (DRY_ORF_M if args.dry_run else ORF_M))

    import aeon

    cfg = {
        "dry_run": bool(args.dry_run),
        "threads": int(args.threads),
        "chunk": int(args.chunk),
        "results_dir": str(Path(args.results_dir).resolve()),
        "report": str(Path(args.report).resolve()),
        "scale": dict(SCALE_DRY if args.dry_run else SCALE_FULL),
        "aeon_version": getattr(aeon, "__version__", "unknown"),
    }
    print(f"[x8] datasets={datasets} widths={widths} orf_m={orf_m} "
          f"seed={args.seed} threads={args.threads} chunk={args.chunk} "
          f"dry_run={args.dry_run} aeon={cfg['aeon_version']}", flush=True)

    results: list[dict] = []
    for dataset in datasets:
        results.extend(run_dataset(dataset, args.seed, cfg, widths, orf_m))
    if not cfg["dry_run"]:
        path = write_report(cfg["results_dir"], cfg["report"])
        print(f"[x8] wrote {path}", flush=True)
    print("[x8] all done", flush=True)
    return results


if __name__ == "__main__":
    main()
