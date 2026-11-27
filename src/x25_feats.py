"""Spec x25_wisdm Stage 1: feature blocks F1 / F2 / F3 (WISDM).

All three blocks start from the x9 recipe input: the WISDM TSCIL normalisation
(identity, ``src.features.NORM_BY_DATASET``) -> ``[x, |x|, env(8)]`` EMG channel
stack -> MiniRocket 10k **fitted on the task-0 fit rows only** (aeon's exact
routine, ``src.x13_minirocket.fit_params``).

    F1  x9 recipe: MiniRocket PPV (aeon layout, task-0 biases) + classic EMG
        features (8 per raw channel) + channel-covariance tangent features
        (``src.x4_grabmyo``), d = 10 026 for WISDM.
    F2  F1 + MPV pooled at the same task-0 biases
        (``src.x13_minirocket.transform_poolings``), ~ 20k columns.
    F3  F1 + bias-free MPV0 on the same 84 fixed kernels and dilations
        (``src.x22_rocket.k1_conv_biasfree`` / ``pool_sets["p1"]``: threshold 0,
        mean of the positive convolution values over the whole window, one
        column per (kernel, dilation), 84 * n_dilations columns).

Nothing here is fitted on val, test or non-task-0 fit rows: MiniRocket
parameters (channel combinations, dilations, quantile biases) are fitted on the
task-0 fit rows only, and the per-feature standardiser used downstream is fitted
on those same rows (``src.x25_run``).  F1's classic/covariance blocks and F3's
pooling have no fitted state at all.

Blocks are cached per (dataset, order, seed, n_kernels) as float32 ``.npy``
under ``$X25_CACHE_ROOT`` (default ``/tmp/opencode/x25_cache``) so that several
runs of the same order share one feature build; the split row indices and the
fitted MiniRocket parameters are stored with them.

CLI (build one order's cache, e.g. before a parallel batch):
    uv run --project gpu python -m src.x25_feats --orders 0 --features F1,F2,F3
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from src import x4_grabmyo as x4
from src import x13_minirocket as mr
from src.run_n1 import split_indices
from src.tscil_data import DATASETS, class_order, load_dataset, task_classes

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_ID = "x25_wisdm"
DATASET = "wisdm"
SEED = 0
MINI_KERNELS = 10_000
FEATURES = ("F1", "F2", "F3")
N_KERNELS_DRY = 600
DRY_MAX_ROWS = 600
CACHE_ROOT = Path(os.environ.get("X25_CACHE_ROOT", "/tmp/opencode/x25_cache"))


# --------------------------------------------------------------------------- #
# split (identical rng consumption to n1_main / x6 / x9)
# --------------------------------------------------------------------------- #
def class_positions(dataset: str, order_idx: int) -> np.ndarray:
    """``pos_of_class``: position of every class in the arrival order."""
    order = class_order(dataset, int(order_idx))
    n_classes = int(DATASETS[dataset]["n_classes"])
    pos = np.full(n_classes, -1, dtype=np.int64)
    for i, c in enumerate(order):
        pos[c] = i
    assert (pos >= 0).all() and sorted(pos.tolist()) == list(range(n_classes))
    return pos


def splits(dataset: str = DATASET, order_idx: int = 0, seed: int = SEED,
           y_tr: np.ndarray | None = None, y_te: np.ndarray | None = None) -> dict:
    """Per-task stratified 80/10/10 split + per-task test rows, as x6/x9."""
    if y_tr is None or y_te is None:
        X_tr, y_tr, X_te, y_te, = load_dataset(dataset)[:4]
        del X_tr, X_te
    info = DATASETS[dataset]
    n_classes = int(info["n_classes"])
    per_task = int(info["classes_per_task"])
    order = class_order(dataset, int(order_idx))
    tasks = task_classes(dataset, order, "all")
    assert len(tasks) * per_task == n_classes
    assert all(len(t) == per_task for t in tasks)
    pos = class_positions(dataset, int(order_idx))

    rng_split = np.random.default_rng(int(seed))
    fit_idx, early_idx, val_idx = [], [], []
    for classes in tasks:
        f, e, v = split_indices(y_tr, classes, rng_split)
        fit_idx.append(f)
        early_idx.append(e)
        val_idx.append(v)
    test_idx = [np.flatnonzero(np.isin(y_te, classes)) for classes in tasks]
    for t, g in enumerate(test_idx):
        assert g.size > 0
        assert np.isin(y_te[g], tasks[t]).all()
    return {
        "order": [int(c) for c in order],
        "tasks": [[int(c) for c in t] for t in tasks],
        "pos_of_class": pos,
        "fit_idx": fit_idx,
        "early_idx": early_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "n_classes": n_classes,
        "n_seen": [int(x) for x in np.cumsum([len(t) for t in tasks])],
    }


# --------------------------------------------------------------------------- #
# caches
# --------------------------------------------------------------------------- #
def cache_dir(dataset: str, order_idx: int, seed: int, n_kernels: int,
              root: str | Path | None = None) -> Path:
    tag = "dry" if int(n_kernels) != MINI_KERNELS else "full"
    return Path(root if root is not None else CACHE_ROOT) / \
        f"{dataset}_o{int(order_idx)}_s{int(seed)}_{tag}_{int(n_kernels)}"


def load_meta(dataset: str, order_idx: int, seed: int, n_kernels: int,
              root: str | Path | None = None) -> dict | None:
    mp = cache_dir(dataset, order_idx, seed, n_kernels, root) / "meta.json"
    if not mp.is_file():
        return None
    return json.loads(mp.read_text())


def load_block(feature: str, split: str, dataset: str, order_idx: int,
               seed: int, n_kernels: int, root: str | Path | None = None):
    assert feature in FEATURES and split in ("fit", "test")
    path = cache_dir(dataset, order_idx, seed, n_kernels, root) / \
        f"{feature}_{split}.npy"
    return np.load(path, mmap_mode="r")


def load_split(dataset: str, order_idx: int, seed: int, n_kernels: int,
               root: str | Path | None = None) -> dict:
    """Split row indices from the cache (lists of ints)."""
    p = cache_dir(dataset, order_idx, seed, n_kernels, root) / "split.json"
    raw = json.loads(p.read_text())
    out = {k: raw[k] for k in ("order", "tasks", "n_classes", "n_seen")}
    for k in ("fit_idx", "early_idx", "val_idx", "test_idx"):
        out[k] = [np.asarray(v, dtype=np.int64) for v in raw[k]]
    out["pos_of_class"] = np.asarray(raw["pos_of_class"], dtype=np.int64)
    return out


# --------------------------------------------------------------------------- #
# feature blocks
# --------------------------------------------------------------------------- #
def biasfree_mpv0(A: np.ndarray, params, device, batch: int = 64) -> np.ndarray:
    """Bias-free MPV0 block (x22 K1), one column per (kernel, dilation)."""
    import torch

    from src import x22_rocket as rk22

    A = np.asarray(A, dtype=np.float32)
    assert A.ndim == 3 and A.shape[0] > 0 and np.isfinite(A).all()
    assert A.shape[1] == params.n_channels and A.shape[2] == params.n_timepoints
    dev = torch.device(device)
    cols = int(mr.N_KERNELS_MINI * params.n_dilations)
    out = np.empty((A.shape[0], cols), dtype=np.float32)
    for i0 in range(0, A.shape[0], int(batch)):
        i1 = min(i0 + int(batch), A.shape[0])
        xb = torch.from_numpy(np.ascontiguousarray(A[i0:i1])).to(dev)
        blocks = rk22.k1_conv_biasfree(xb, params, dev)
        C = torch.cat(blocks, dim=1)
        del blocks
        p1 = rk22.pool_sets(C)["p1"]
        out[i0:i1] = rk22.flatten_pools({"p1": p1})["p1"].cpu().numpy()
        del C, p1
    assert out.shape == (A.shape[0], cols) and np.isfinite(out).all()
    return out


def blocks_for_rows(X_raw: np.ndarray, X_norm: np.ndarray, A_conv: np.ndarray,
                    params, features, device, batch: int) -> dict:
    """Raw F blocks for a row subset (float32, no fitted statistics)."""
    t0 = time.perf_counter()
    got = mr.transform_poolings(A_conv, params, poolings=("ppv", "mpv"),
                                device=device, batch=batch)
    classic = x4.classic_emg_features(X_norm)
    cov = x4.cov_tangent_features(X_norm)
    f1 = np.hstack([got["ppv"], classic, cov]).astype(np.float32, copy=False)
    out = {}
    if "F1" in features:
        out["F1"] = f1
    if "F2" in features:
        out["F2"] = np.hstack([f1, got["mpv"]]).astype(np.float32, copy=False)
    if "F3" in features:
        mpv0 = biasfree_mpv0(A_conv, params, device, batch=batch)
        out["F3"] = np.hstack([f1, mpv0]).astype(np.float32, copy=False)
    del got, classic, cov, f1
    for k, v in out.items():
        assert v.dtype == np.float32 and np.isfinite(v).all(), k
    print(f"[x25] blocks {sorted(out)} rows={X_raw.shape[0]} "
          f"{time.perf_counter() - t0:.1f}s", flush=True)
    return out


def build(dataset: str = DATASET, order_idx: int = 0, seed: int = SEED,
          features=FEATURES, n_kernels: int = MINI_KERNELS, device="cuda:0",
          batch: int = 64, root: str | Path | None = None,
          force: bool = False, verbose: bool = True, data=None) -> dict:
    """Build (or reuse) the cached F blocks of one class order.

    ``data`` optionally overrides ``load_dataset(dataset)`` (tests only).
    """
    from src import x22_features as xf22

    features = tuple(features)
    assert features and all(f in FEATURES for f in features), features
    out_dir = cache_dir(dataset, order_idx, seed, n_kernels, root)
    meta_path = out_dir / "meta.json"
    have_all = lambda: (meta_path.is_file() and (out_dir / "split.json").is_file()
                        and all((out_dir / f"{f}_{s}.npy").is_file()
                                for f in features for s in ("fit", "test")))
    if not force and have_all():
        if verbose:
            print(f"[x25] cache hit {out_dir} {features}", flush=True)
        return json.loads(meta_path.read_text())
    prev_meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}

    t_all = time.perf_counter()
    X_tr, y_tr, X_te, y_te = data if data is not None else load_dataset(dataset)
    sp = splits(dataset, order_idx, seed, y_tr=y_tr, y_te=y_te)
    Xn_fit = xf22.input_norm(X_tr, dataset)
    Xn_tst = xf22.input_norm(X_te, dataset)
    A_fit = x4.emg_channels(Xn_fit)
    A_tst = x4.emg_channels(Xn_tst)
    rows0 = sp["fit_idx"][0]
    t0 = time.perf_counter()
    params = mr.fit_params(A_fit[rows0], n_kernels=int(n_kernels),
                           seed=int(seed))
    t_params = time.perf_counter() - t0
    if verbose:
        print(f"[x25] {dataset} o{order_idx} s{seed}: params fitted on "
              f"{rows0.size} task-0 fit rows -> {params.n_features} columns, "
              f"{params.n_dilations} dilations ({t_params:.1f}s)", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    dims: dict[str, int] = {}
    t0 = time.perf_counter()
    for split, Xn, A in (("fit", Xn_fit, A_fit), ("test", Xn_tst, A_tst)):
        blk = blocks_for_rows(Xn, Xn, A, params, features, device, batch)
        for name, arr in blk.items():
            np.save(out_dir / f"{name}_{split}.npy", arr)
            dims.setdefault(name, int(arr.shape[1]))
            assert dims[name] == int(arr.shape[1])
        del blk
    t_feat = time.perf_counter() - t0
    np.save(out_dir / "y_fit.npy", np.asarray(y_tr, dtype=np.int64))
    np.save(out_dir / "y_test.npy", np.asarray(y_te, dtype=np.int64))
    params.save(out_dir / "params.npz")
    (out_dir / "split.json").write_text(json.dumps({
        "order": sp["order"], "tasks": sp["tasks"],
        "pos_of_class": [int(x) for x in sp["pos_of_class"]],
        "fit_idx": [np.asarray(f).tolist() for f in sp["fit_idx"]],
        "early_idx": [np.asarray(f).tolist() for f in sp["early_idx"]],
        "val_idx": [np.asarray(f).tolist() for f in sp["val_idx"]],
        "test_idx": [np.asarray(f).tolist() for f in sp["test_idx"]],
        "n_classes": int(sp["n_classes"]), "n_seen": sp["n_seen"],
    }) + "\n")
    meta = {
        "dataset": dataset, "order": int(order_idx), "seed": int(seed),
        "n_kernels": int(n_kernels),
        "features": sorted(set(prev_meta.get("features", [])) | set(features)),
        "dims": {**prev_meta.get("dims", {}), **dims},
        "n_fit": int(y_tr.size), "n_test": int(y_te.size),
        "n_task0_fit": int(rows0.size),
        "mini_features": int(params.n_features),
        "n_dilations": int(params.n_dilations),
        "conv_channels": int(params.n_channels),
        "n_timepoints": int(params.n_timepoints),
        "params_sec": float(t_params), "feature_sec": float(t_feat),
        "total_sec": float(time.perf_counter() - t_all),
        "device": str(device),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "notes": "MiniRocket parameters + downstream standardiser fitted on "
                 "task-0 fit rows only; F2 = F1 + biased MPV of the same "
                 "task-0 biases; F3 = F1 + bias-free MPV0 (x22 K1).",
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    if verbose:
        print(f"[x25] built {out_dir} dims={dims} "
              f"total={meta['total_sec']:.0f}s", flush=True)
    return meta


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description="x25_wisdm feature cache builder")
    p.add_argument("--dataset", default=DATASET)
    p.add_argument("--orders", default="0")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--features", default="F1,F2,F3")
    p.add_argument("--n-kernels", type=int, default=MINI_KERNELS)
    p.add_argument("--gpu", type=int, default=None,
                   help="CUDA_VISIBLE_DEVICES ordinal; default: current env")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--cache-root", default=str(CACHE_ROOT))
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(int(args.gpu))
    features = tuple(f.strip() for f in args.features.split(",") if f.strip())
    orders = []
    for part in str(args.orders).split(","):
        if "-" in part:
            lo, hi = part.split("-")
            orders += list(range(int(lo), int(hi) + 1))
        elif part.strip():
            orders.append(int(part))
    metas = {}
    for o in orders:
        metas[o] = build(args.dataset, o, args.seed, features,
                         n_kernels=args.n_kernels, device="cuda:0",
                         batch=args.batch, root=args.cache_root,
                         force=args.force)
    return metas


if __name__ == "__main__":
    main()
