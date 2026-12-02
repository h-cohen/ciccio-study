"""Spec x12_gpu: named feature sets computed once, cached as float32 .npy.

The probe turnaround bottleneck was recomputing random-kernel features for every
probe.  This module computes a named feature set for one (dataset, features,
seed) dev split, stores it under ``cache/`` (gitignored) as float32 ``.npy``
plus a JSON manifest (config, seed, shapes, git hash), and returns float64
blocks for the GPU head.

Named feature sets (all reuse existing repo code by import; no src module is
modified):

    x4q3    GrabMyo x4 Q3: MiniRocket 10k on [x, |x|, env] + per-channel
            classic EMG features + channel covariance tangent features, each
            block standardised on the fit data (x4.probe_features("Q3")).
    x4q1    x4 Q1: the same MiniRocket block on [x, |x|, env] only.
    x2p4    x2 P4: MiniRocket 10k on [x, |x|, env] after the dataset's TSCIL
            input normalisation.
    x10b    x10b B1: aeon MultiRocket (default config) on [x, |x|, env] plus the
            x4 classic + covariance extras, standardised (x10b.build_features).
    rocket  x11 K1: original aeon ROCKET, 10k kernels, PPV + MAX, identity norm.
    rocket_env  x11 K3: ROCKET on [x, |x|, env] plus the x4 extras, standardised.

Cache layout (``cache/features/<features>/<dataset>_s<seed>[_dry]/``):
    fit.npy, val.npy, test.npy   float32 features (n, d)
    manifest.json                config, seed, shapes, git hash, timestamps

CLI:
    uv run python -m src.featcache --dataset grabmyo --features x4q3 \\
        --seed 0 [--threads 16] [--dry-run] [--force]
"""

from __future__ import annotations

import argparse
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

import numpy as np  # noqa: E402

from src import x1_offline as x1  # noqa: E402
from src import x2_probe as x2  # noqa: E402
from src import x4_grabmyo as x4  # noqa: E402
from src.run_n1 import split_indices  # noqa: E402
from src.tscil_data import DATASETS, load_dataset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

CACHE_VERSION = 1
MINI_KERNELS = 10_000
ROCKET_KERNELS = 10_000
FEATURE_SETS = ("x4q3", "x4q1", "x2p4", "x10b", "rocket", "rocket_env")
SPLIT_DESC = "per-class 80/10/10, np.random.default_rng(seed), all classes"

SCALE_DRY = {"mini": 600, "rocket": 400, "multi_default": 200, "hydra": 2}
SCALE_FULL = {"mini": MINI_KERNELS, "rocket": ROCKET_KERNELS,
              "multi_default": None, "hydra": None}


# --------------------------------------------------------------------------- #
# dev split (identical to x1/x2/x4/x7)
# --------------------------------------------------------------------------- #
def dev_split(dataset: str, seed: int, dry: bool):
    """Fit/val/test blocks of the x1 dev split (test reporting only)."""
    assert dataset in DATASETS, dataset
    X_tr, y_tr, X_te, y_te = load_dataset(dataset)
    n_classes = int(DATASETS[dataset]["n_classes"])
    rng_split = np.random.default_rng(int(seed))
    fit_idx, _early, val_idx = split_indices(y_tr, list(range(n_classes)),
                                             rng_split)
    if dry:
        rng_sub = np.random.default_rng(int(seed))

        def _sub(idx, n):
            return np.sort(rng_sub.choice(idx, size=min(n, idx.size),
                                          replace=False))

        fit_idx, val_idx = _sub(fit_idx, 400), _sub(val_idx, 400)
        test_idx = np.flatnonzero(np.isin(y_te, np.arange(n_classes)))
        test_idx = np.sort(rng_sub.choice(test_idx,
                                          size=min(1000, test_idx.size),
                                          replace=False))
    else:
        test_idx = np.arange(y_te.size)
    blocks = {
        "X_fit": X_tr[fit_idx], "y_fit": y_tr[fit_idx],
        "X_val": X_tr[val_idx], "y_val": y_tr[val_idx],
        "X_tst": X_te[test_idx], "y_tst": y_te[test_idx],
        "n_classes": n_classes,
    }
    assert blocks["X_fit"].shape[0] == fit_idx.size > 0
    return blocks


# --------------------------------------------------------------------------- #
# builders (one per named set; each returns float64 (fit, val, test) + meta)
# --------------------------------------------------------------------------- #
def _mini(seed, n_kernels, Xf, Xv, Xt):
    return x2._mini_features(Xf, Xv, Xt, seed, int(n_kernels))


def _rocket(seed, n_kernels, Xf, Xv, Xt):
    from aeon.transformations.collection.convolution_based import Rocket

    # x11: normalise=False (identity input norm, no second normalisation)
    tr = Rocket(n_kernels=int(n_kernels), normalise=False, n_jobs=1,
                random_state=int(seed))
    tr.fit(np.asarray(Xf, dtype=np.float32))
    Z = [x1.featurize([tr], X) for X in (Xf, Xv, Xt)]
    assert Z[0].shape[1] == 2 * int(n_kernels)
    return Z[0], Z[1], Z[2]


def build_features(features: str, dataset: str, blocks: dict, seed: int,
                   cfg: dict):
    """Uncached (fit, val, test) float64 blocks + meta for one named set."""
    assert features in FEATURE_SETS, features
    Xf, Xv, Xt = blocks["X_fit"], blocks["X_val"], blocks["X_tst"]
    scale = cfg["scale"]
    meta: dict = {"features": features, "dataset": dataset}

    if features in ("x4q3", "x4q1"):
        probe = "Q3" if features == "x4q3" else "Q1"
        Pf, Pv, Pt, m = x4.probe_features(probe, dataset, Xf, Xv, Xt, seed,
                                          cfg)
        meta.update({k: v for k, v in m.items() if k != "d"})
        meta["source"] = f"x4 {probe}"
    elif features == "x2p4":
        Pf, Pv, Pt, m = x2.probe_features("P4", dataset, Xf, Xv, Xt, seed, cfg)
        meta["source"] = "x2 P4 envelope, TSCIL input norm"
        meta["n_kernels"] = m.get("n_kernels")
    elif features == "x10b":
        from src import x10b_fast as x10b

        Z, m = x10b.build_features("B1", Xf, Xv, Xt, seed, cfg["threads"],
                                   bool(cfg["dry_run"]))
        Pf, Pv, Pt = Z
        meta["source"] = "x10b B1 MultiRocket(default)+extras"
        meta.update({k: v for k, v in m.items() if k != "transform_sec"})
        meta["transform_sec"] = float(m["transform_sec"])
    elif features == "rocket":
        Pf, Pv, Pt = _rocket(seed, scale["rocket"], Xf, Xv, Xt)
        meta["source"] = "x11 K1 ROCKET 10k PPV+MAX, identity norm"
        meta["n_kernels"] = int(scale["rocket"])
    elif features == "rocket_env":
        from src import x10_mrh as x10

        A = [x4.emg_channels(X) for X in (Xf, Xv, Xt)]
        Z = list(_rocket(seed, scale["rocket"], *A))
        del A
        A_norm = [np.asarray(X, dtype=np.float32) for X in (Xf, Xv, Xt)]
        Z, ex = x10.add_extras(Z, A_norm)
        Z, _, _ = x10.standardize_blocks(Z)
        Pf, Pv, Pt = Z
        meta["source"] = "x11 K3 ROCKET on [x,|x|,env]+extras"
        meta["n_kernels"] = int(scale["rocket"])
        meta["extras_dims"] = ex

    d = int(Pf.shape[1])
    assert Pv.shape[1] == Pt.shape[1] == d
    assert Pf.shape[0] == blocks["X_fit"].shape[0]
    assert np.isfinite(Pf).all() and np.isfinite(Pv).all() \
        and np.isfinite(Pt).all()
    meta["d"] = d
    return Pf, Pv, Pt, meta


# --------------------------------------------------------------------------- #
# cache
# --------------------------------------------------------------------------- #
def cache_dir(features: str, dataset: str, seed: int, cfg: dict) -> Path:
    tag = "_dry" if cfg["dry_run"] else ""
    return (Path(cfg["cache_root"]) / "features" / features
            / f"{dataset}_s{int(seed)}{tag}")


def git_state() -> dict:
    """Repository HEAD + dirty flag for the manifest (never a secret)."""
    def _run(args):
        try:
            return subprocess.run(args, cwd=REPO_ROOT, check=True,
                                  capture_output=True, text=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return "unknown"

    return {"git_hash": _run(["git", "rev-parse", "HEAD"]),
            "git_dirty": bool(_run(["git", "status", "--porcelain"]))}


def _expected_key(features: str, dataset: str, seed: int, blocks: dict,
                  cfg: dict) -> dict:
    return {
        "version": CACHE_VERSION,
        "features": features,
        "dataset": dataset,
        "seed": int(seed),
        "dry_run": bool(cfg["dry_run"]),
        "split": SPLIT_DESC,
        "n_fit": int(blocks["X_fit"].shape[0]),
        "n_val": int(blocks["X_val"].shape[0]),
        "n_test": int(blocks["X_tst"].shape[0]),
        "n_classes": int(blocks["n_classes"]),
        "aeon_version": cfg["aeon_version"],
        "scale": {k: (None if v is None else int(v))
                  for k, v in cfg["scale"].items()},
    }


def load_cached(features: str, dataset: str, seed: int, blocks: dict,
                cfg: dict):
    """Validated cache hit -> (Zf, Zv, Zt, meta) or None."""
    cdir = cache_dir(features, dataset, seed, cfg)
    man = cdir / "manifest.json"
    if not man.is_file():
        return None
    try:
        got = json.loads(man.read_text())
        exp = _expected_key(features, dataset, seed, blocks, cfg)
        if any(got.get(k) != v for k, v in exp.items()):
            return None
        d = int(got["shapes"]["d"])
        Z = []
        for split, n in (("fit", exp["n_fit"]), ("val", exp["n_val"]),
                         ("test", exp["n_test"])):
            arr = np.load(cdir / f"{split}.npy", mmap_mode="r")
            if tuple(arr.shape) != (n, d) or arr.dtype != np.float32:
                return None
            Z.append(np.asarray(arr, dtype=np.float64))
        assert all(z.shape[1] == d for z in Z)
        if not (np.isfinite(Z[0]).all() and np.isfinite(Z[1]).all()
                and np.isfinite(Z[2]).all()):
            return None
        meta = {**got["config"], "cache": "hit", "d": d,
                "cache_dir": str(cdir),
                "git_hash_now": git_state()["git_hash"]}
        print(f"[featcache] hit {cdir} d={d}", flush=True)
        return Z[0], Z[1], Z[2], meta
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_cached(features: str, dataset: str, seed: int, blocks: dict,
                cfg: dict, Z, meta: dict) -> Path:
    cdir = cache_dir(features, dataset, seed, cfg)
    cdir.mkdir(parents=True, exist_ok=True)
    for split, arr in zip(("fit", "val", "test"), Z):
        np.save(cdir / f"{split}.npy", np.asarray(arr, dtype=np.float32))
    key = _expected_key(features, dataset, seed, blocks, cfg)
    d = int(Z[0].shape[1])
    manifest = {
        **key,
        "shapes": {"d": d, "fit": [int(Z[0].shape[0]), d],
                   "val": [int(Z[1].shape[0]), d],
                   "test": [int(Z[2].shape[0]), d]},
        "dtype": "float32",
        "config": {k: v for k, v in meta.items() if k not in ("cache",)},
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        **git_state(),
    }
    tmp = cdir / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(tmp, cdir / "manifest.json")
    print(f"[featcache] built {cdir} d={d}", flush=True)
    return cdir


def load_or_build(features: str, dataset: str, seed: int, cfg: dict,
                  blocks: dict | None = None):
    """Cached float64 (fit, val, test) blocks for one named feature set."""
    assert features in FEATURE_SETS, f"unknown feature set {features!r}"
    if blocks is None:
        blocks = dev_split(dataset, seed, bool(cfg["dry_run"]))
    if not cfg.get("force", False):
        hit = load_cached(features, dataset, seed, blocks, cfg)
        if hit is not None:
            return hit
    t0 = time.perf_counter()
    Zf, Zv, Zt, meta = build_features(features, dataset, blocks, seed, cfg)
    meta["build_sec"] = float(time.perf_counter() - t0)
    save_cached(features, dataset, seed, blocks, cfg, (Zf, Zv, Zt), meta)
    return Zf, Zv, Zt, {**meta, "cache": "built"}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", default="grabmyo")
    p.add_argument("--features", default="x4q3", choices=FEATURE_SETS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--cache-root", default=str(REPO_ROOT / "cache"))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true", help="rebuild ignoring cache")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    for var in THREAD_ENV_VARS:
        os.environ[var] = str(args.threads)
    import aeon

    cfg = {
        "dry_run": bool(args.dry_run),
        "force": bool(args.force),
        "threads": int(args.threads),
        "cache_root": str(Path(args.cache_root).resolve()),
        "scale": dict(SCALE_DRY if args.dry_run else SCALE_FULL),
        "aeon_version": getattr(aeon, "__version__", "unknown"),
    }
    Zf, Zv, Zt, meta = load_or_build(args.features, args.dataset, args.seed, cfg)
    print(f"[featcache] {args.features}/{args.dataset} s{args.seed} "
          f"d={Zf.shape[1]} n={Zf.shape[0]}/{Zv.shape[0]}/{Zt.shape[0]} "
          f"cache={meta['cache']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
