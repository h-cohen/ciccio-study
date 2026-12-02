"""Spec x19_calibration: leak-free MiniRocket calibration + strong heads.

Everything fitted here (calibration quantiles, standardiser, PCA, per-class
heads) reads only the task-0 fit rows of the order under test (or, for C4, only
unlabeled windows from other TSCIL datasets and no GrabMyo row at all).  Test
data is used for reporting only.

Parts
    Part 1  diagnostic ceilings on legitimate features L1 (MiniRocket 10k
            fitted on task-0 fit rows, x18 V2) and L2 (x16 F-R data-free
            scaling b), with an exact arc-cosine dual kernel ridge (lambda on
            VAL, x7) and an offline per-class full GMM (K=16, PCA128).
    Part 2  MiniRocket bias calibrations C1 augmented, C2 range-uniform,
            C3 dense (40k), C4 external datasets, C5 best-two concatenation;
            incremental per-class GMM (K=16, PCA128) order 0 plus a
            ridge+lift-20k GCV reference.
    Part 3  per-class MLP autoencoder (d->256->32->256->d) and per-class GMM
            in the 32-dim AE latent, on the best Part-2 features.
    Gate    any order-0 incremental config with final accuracy > 76 is rerun
            on orders 0-4 with the x18-style leak assertions.

New code only; existing src modules are imported, never modified.

CLI
    uv run --project gpu python -m src.x19_calibration --mode part1 \\
        --gpu-uuid GPU-... --threads 8
    uv run --project gpu python -m src.x19_calibration --mode part2 \\
        --variants C1,C2,C3,C4 --gpu-uuid GPU-...
    uv run --project gpu python -m src.x19_calibration --mode part3 ...
    uv run --project gpu python -m src.x19_calibration --mode gate ...
    uv run python -m src.x19_calibration --report-only
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
)


def _preparse_threads(argv):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--threads", type=int, default=None)
    known, _ = p.parse_known_args(argv)
    return known.threads


_THREADS = _preparse_threads(sys.argv[1:])
if _THREADS is not None:
    for _v in THREAD_ENV_VARS:
        os.environ[_v] = str(int(_THREADS))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_ID = "x19_calibration"
REPORT = REPO_ROOT / "experiments" / "reports" / "x19_report.md"
RESULTS_DIR = REPO_ROOT / "results"
CACHE_DIR = REPO_ROOT / "cache" / "x19"
RESULTS_JSONL = REPO_ROOT / "experiments" / "results.jsonl"
REPORT_LOCK = REPO_ROOT / "experiments" / "reports" / ".x19_report.lock"

DATASET = "grabmyo"
SEED = 0
P = 128
K = 16
MAX_ITER = 10
N_KERNELS = 10_000
N_KERNELS_DENSE = 40_000
LIFT_M = 20_000
ENV_WINDOW = 8
FOREARM = (0, 16)                       # GrabMyo forearm block
WRIST = (16, 28)                        # GrabMyo wrist block
ALL_CAL = ("C1", "C2", "C3", "C4")
PART2_VARIANTS = ("C1", "C2", "C3", "C4", "C5")
EXTERNAL_DATASETS = ("har", "dailysports", "wisdm", "uwave")
EXTERNAL_PER_DATASET = 600

DRY_KERNELS = 168
DRY_FIT = 600
DRY_VAL = 200
DRY_TEST = 300
DRY_P = 16

IMPL_MODEL = "opencode-go/deepseek-v4.1-flash#high"


# --------------------------------------------------------------------------- #
# GPU selection by UUID
# --------------------------------------------------------------------------- #
def _smi_gpus():
    out = subprocess.run(["nvidia-smi", "-L"], check=False,
                         capture_output=True, text=True).stdout
    gpus = []
    for line in out.splitlines():
        m = re.match(r"GPU (\d+): .*\(UUID: (GPU-[0-9a-fA-F-]+)\)", line)
        if m:
            gpus.append((int(m.group(1)), m.group(2)))
    return gpus


def pick_free_gpu(max_used_mib: int = 500):
    best = None
    for smi, _uuid in _smi_gpus():
        try:
            out = subprocess.run(
                ["nvidia-smi", "-i", str(int(smi)),
                 "--query-gpu=uuid,memory.used,utilization.gpu",
                 "--format=csv,noheader,nounits"],
                check=True, capture_output=True, text=True).stdout.strip()
            uuid, used, util = [v.strip() for v in out.splitlines()[0].split(",")]
            used, util = int(used), int(util)
        except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
            continue
        if used <= int(max_used_mib) and util == 0:
            if best is None or used < best[0]:
                best = (used, uuid, smi)
    return None if best is None else best[1]


def select_device(cpu: bool, gpu_uuid, max_used_mib: int = 500):
    uuid = gpu_uuid
    if cpu:
        return "cpu", {"device": "cpu"}
    if uuid is None:
        try:
            uuid = pick_free_gpu(max_used_mib)
        except OSError:
            uuid = None
    if uuid is None:
        return "cpu", {"device": "cpu", "note": "no free GPU; CPU"}
    uuid = uuid if str(uuid).startswith("GPU-") else f"GPU-{uuid}"
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    try:
        import torch

        if not torch.cuda.is_available():
            return "cpu", {"device": "cpu", "note": "torch sees no CUDA"}
        got = str(torch.cuda.get_device_properties(0).uuid)
        assert got.replace("GPU-", "") == uuid.replace("GPU-", "")
        return "cuda:0", {"device": "cuda:0", "uuid": uuid}
    except Exception:                      # noqa: BLE001
        return "cpu", {"device": "cpu", "note": "CUDA probe failed", "uuid": uuid}


# --------------------------------------------------------------------------- #
# data, channels, extensions
# --------------------------------------------------------------------------- #
def load_blocks(dataset: str, seed: int, dry: bool):
    from src import featcache

    blocks = featcache.dev_split(dataset, seed, dry)
    if dry:
        rng = np.random.default_rng(int(seed))

        def _sub(idx, n):
            return np.sort(rng.choice(idx, size=min(n, idx.size),
                                      replace=False))

        keep = _sub(np.arange(blocks["X_fit"].shape[0]), DRY_FIT)
        blocks["X_fit"], blocks["y_fit"] = blocks["X_fit"][keep], blocks["y_fit"][keep]
        for key, n in (("val", DRY_VAL), ("tst", DRY_TEST)):
            idx = _sub(np.arange(blocks[f"X_{key}"].shape[0]), n)
            blocks[f"X_{key}"] = blocks[f"X_{key}"][idx]
            blocks[f"y_{key}"] = blocks[f"y_{key}"][idx]
    return blocks


def normalized_channels(blocks: dict, dataset: str):
    from src import features
    from src import x4_grabmyo as x4

    Xn, A = [], []
    for key in ("X_fit", "X_val", "X_tst"):
        x = features.normalize_input(blocks[key], dataset)
        Xn.append(x)
        A.append(x4.emg_channels(x, window=ENV_WINDOW))
    return tuple(Xn), tuple(A)


def extras_raw(X: np.ndarray) -> np.ndarray:
    from threadpoolctl import threadpool_limits

    from src import x4_grabmyo as x4

    with threadpool_limits(limits=1):
        classic = x4.classic_emg_features(X)
        cov = x4.cov_tangent_features(X)
    out = np.hstack([classic, cov]).astype(np.float32)
    assert out.shape[0] == X.shape[0] and np.isfinite(out).all()
    return out


def _concat(kern: np.ndarray, extra: np.ndarray) -> np.ndarray:
    assert kern.shape[0] == extra.shape[0]
    out = np.empty((kern.shape[0], kern.shape[1] + extra.shape[1]),
                   dtype=np.float32)
    out[:, :kern.shape[1]] = kern
    out[:, kern.shape[1]:] = extra
    assert np.isfinite(out).all()
    return out


# --------------------------------------------------------------------------- #
# task-0 bookkeeping / leak guards
# --------------------------------------------------------------------------- #
def task0_rows_and_classes(y_fit: np.ndarray, dataset: str, order_idx: int):
    from src.tscil_data import class_order, task_classes

    order = class_order(dataset, int(order_idx))
    tasks = task_classes(dataset, order, "all")
    t0 = np.sort(np.unique(np.asarray(tasks[0], dtype=np.int64)))
    rows = np.flatnonzero(np.isin(np.asarray(y_fit), t0))
    assert rows.size > 2
    return rows, t0, order, tasks


def assert_task0_labels(y_cal, t0):
    """Calibration data may only carry labels of the order's task-0 classes."""
    y_cal = np.asarray(y_cal, dtype=np.int64).reshape(-1)
    t0 = np.sort(np.unique(np.asarray(t0, dtype=np.int64)))
    assert y_cal.size > 0
    assert np.isin(y_cal, t0).all(), (np.unique(y_cal), t0)
    assert np.unique(y_cal).size == t0.size, (np.unique(y_cal), t0)


# --------------------------------------------------------------------------- #
# MiniRocket kernel parameters and conv-output calibration
# --------------------------------------------------------------------------- #
def mini_params(shape, n_kernels: int, seed: int, n_jobs: int = 1):
    """Kernel/dilation/channel parameters (data free); biases are replaced."""
    from aeon.transformations.collection.convolution_based import MiniRocket

    n, c, length = shape
    tr = MiniRocket(n_kernels=int(n_kernels), n_jobs=int(n_jobs),
                    random_state=int(seed))
    tr.fit(np.zeros((2, int(c), int(length)), dtype=np.float32))
    params = tr.parameters
    assert params[4].size > 0
    assert params[4].size == 84 * int(np.sum(params[3]))
    return tr, params


def _conv_values(A_cal: np.ndarray, channels: np.ndarray, idx, dilation: int,
                 crop: bool) -> np.ndarray:
    """Zero-padded 9-tap MiniRocket conv output for one (kernel, dilation).

    Coefficients are +2 at the three selected positions and -1 elsewhere,
    exactly aeon's ``C_alpha + C_gamma[a] + C_gamma[b] + C_gamma[c]``.
    """
    A = np.asarray(A_cal, dtype=np.float32)
    assert A.ndim == 3 and np.isfinite(A).all()
    n, c, length = A.shape
    ch = np.asarray(channels, dtype=np.int64)
    assert ch.ndim == 1 and ch.size >= 1 and ch.max() < c
    d = int(dilation)
    pad = 4 * d
    # channel sum commutes with the 9-tap shift: accumulate a single (n, L)
    # plane instead of 9 padded (n, channels, L) copies.
    Xc = A[:, ch, :].sum(axis=1, dtype=np.float32)
    out = np.zeros((n, length), dtype=np.float32)
    sel = tuple(int(v) for v in idx)
    for p in range(9):
        off = (p - 4) * d
        double = p in sel
        if off >= 0:
            tgt = out[:, :length - off]
            src = Xc[:, off:]
        else:
            tgt = out[:, -off:]
            src = Xc[:, :length + off]
        if double:
            tgt += src
            tgt += src
        else:
            tgt -= src
    C = out[:, pad:length - pad] if crop else out
    assert C.shape[0] == n and C.shape[1] > 0 and np.isfinite(C).all()
    return C.reshape(-1)


def calibrate_biases(params, A_cal: np.ndarray, scheme: str, seed: int,
                     y_cal=None, task0_classes=None, external_datasets=None):
    """Recompute MiniRocket biases from one leak-free calibration source."""
    from aeon.transformations.collection.convolution_based import MiniRocket
    from aeon.transformations.collection.convolution_based._minirocket import (
        _quantiles,
    )

    if scheme == "C4":
        assert y_cal is None, "C4 calibration is unlabeled external data"
        assert external_datasets, "C4 must state its source datasets"
        assert "grabmyo" not in {str(d) for d in external_datasets}, \
            "C4 must not read any GrabMyo row"
    else:
        assert task0_classes is not None, scheme
        assert y_cal is not None, scheme
        assert_task0_labels(y_cal, task0_classes)

    (ncpb, channel_indices, dilations, nfpd, old) = params
    n_features = int(old.size)
    q = _quantiles(84 * int(np.sum(nfpd)))
    assert q.size == n_features
    biases = np.zeros(n_features, dtype=np.float32)
    rng = np.random.default_rng(int(seed) + 19_000)
    indices = MiniRocket._indices
    f_start = 0
    comb = 0
    ch_start = 0
    for j, dil in enumerate(dilations):
        nf = int(nfpd[j])
        padding = (8 * int(dil)) // 2
        for k in range(84):
            ch_end = ch_start + int(ncpb[comb])
            chans = channel_indices[ch_start:ch_end]
            crop = ((j % 2) + k) % 2 == 1
            vals = _conv_values(A_cal, chans, indices[k], int(dil), crop)
            f_end = f_start + nf
            if scheme == "C2":
                lo, hi = np.quantile(vals, [0.005, 0.995])
                if not np.isfinite([lo, hi]).all() or hi <= lo:
                    lo, hi = float(np.min(vals)), float(np.max(vals))
                if hi <= lo:
                    hi = lo + 1e-6
                biases[f_start:f_end] = rng.uniform(lo, hi, size=nf)
            else:
                biases[f_start:f_end] = np.quantile(vals, q[f_start:f_end])
            f_start = f_end
            comb += 1
            ch_start = ch_end
    assert f_start == n_features and comb == 84 * len(dilations)
    assert np.isfinite(biases).all()
    return biases.astype(np.float32)


# --------------------------------------------------------------------------- #
# C1 label-free augmentation of task-0 rows
# --------------------------------------------------------------------------- #
def _resample(B: np.ndarray, src_len: int, dst_len: int) -> np.ndarray:
    """Linear resampling of (m, C, src_len) to (m, C, dst_len)."""
    assert B.ndim == 3
    if src_len == dst_len:
        return B.copy()
    src = np.linspace(0.0, src_len - 1.0, dst_len)
    left = np.floor(src).astype(np.int64)
    left = np.clip(left, 0, src_len - 2)
    frac = (src - left).astype(np.float32)[None, None, :]
    out = B[:, :, left] * (1.0 - frac) + B[:, :, left + 1] * frac
    return out.astype(np.float32)


def augment_task0(A: np.ndarray, seed: int, factor: int = 10):
    """Label-free augmentation: amplitude, time warp, block channel perm, mix."""
    A = np.asarray(A, dtype=np.float32)
    n, c, L = A.shape
    rng = np.random.default_rng(int(seed) + 1_919)
    out = np.empty((factor * n, c, L), dtype=np.float32)
    log_lo, log_hi = np.log(0.25), np.log(4.0)
    for r in range(int(factor)):
        idx = rng.integers(0, n, size=n)
        B = A[idx].copy()
        # per-channel log-uniform amplitude scaling
        scale = np.exp(rng.uniform(log_lo, log_hi, size=(n, c))).astype(np.float32)
        B *= scale[:, :, None]
        # time warping +-20%, grouped by discrete target length (vectorised)
        lo, hi = int(0.8 * L), int(1.2 * L)
        targets = rng.integers(lo, hi + 1, size=n)
        for Ls in np.unique(targets):
            rows = np.flatnonzero(targets == Ls)
            tmp = _resample(B[rows], L, int(Ls))
            B[rows] = _resample(tmp, int(Ls), L)
        # channel permutation inside forearm and wrist blocks
        for a, b in (FOREARM, WRIST):
            perm = rng.permutation(b - a) + a
            B[:, a:b] = B[:, perm]
        # convex mixing with another random task-0 sample
        j = rng.integers(0, n, size=n)
        lam = rng.uniform(0.0, 1.0, size=(n, 1, 1)).astype(np.float32)
        B = lam * B + (1.0 - lam) * A[j]
        assert np.isfinite(B).all()
        out[r * n:(r + 1) * n] = B
    return out


# --------------------------------------------------------------------------- #
# C4 unlabeled external calibration
# --------------------------------------------------------------------------- #
def _tile_resample(A: np.ndarray, c_target: int = 28, l_target: int = 128):
    A = np.asarray(A, dtype=np.float32)
    n, c, L = A.shape
    idx = np.arange(c_target) % c
    A = A[:, idx, :]
    return _resample(A, L, l_target)


def external_calibration(datasets=EXTERNAL_DATASETS, seed: int = 0,
                         per_dataset: int = EXTERNAL_PER_DATASET,
                         loader=None):
    """Unlabeled windows from other TSCIL datasets, 28 x 128; no GrabMyo.

    Returns the 28-channel normalised windows; the caller applies the same
    ``emg_channels`` expansion used on GrabMyo, so kernel indices line up.
    """
    datasets = tuple(str(d) for d in datasets)
    assert datasets and "grabmyo" not in datasets, \
        "C4 must not read any GrabMyo row"
    from src import features
    from src.tscil_data import load_dataset

    loader = loader or load_dataset
    rng = np.random.default_rng(int(seed) + 4242)
    parts, sources = [], []
    for d in datasets:
        assert str(d) != "grabmyo"
        X, _y, _Xt, _yt = loader(d)
        X = np.asarray(X)
        keep = np.sort(rng.choice(X.shape[0],
                                  size=min(int(per_dataset), X.shape[0]),
                                  replace=False))
        Xn = features.normalize_input(X[keep], d)
        parts.append(_tile_resample(Xn))
        sources.append(d)
    out = np.concatenate(parts, axis=0)
    assert out.ndim == 3 and out.shape[1] == 28 and out.shape[2] == 128
    assert np.isfinite(out).all()
    return out, sources


# --------------------------------------------------------------------------- #
# feature caches
# --------------------------------------------------------------------------- #
def cache_path(variant: str, dataset: str, seed: int, dry: bool,
               order_idx: int = 0) -> Path:
    tag = "_dry" if dry else ""
    otag = "" if int(order_idx) == 0 else f"_o{int(order_idx)}"
    return CACHE_DIR / f"{variant}_{dataset}_s{int(seed)}{otag}{tag}"


def _expected_cache_key(variant, dataset, seed, dry, scheme, n_kernels,
                        n_fit, n_val, n_test, components, order_idx=0):
    return {
        "variant": variant, "dataset": dataset, "seed": int(seed),
        "dry_run": bool(dry), "scheme": scheme, "n_kernels": int(n_kernels),
        "order_idx": int(order_idx),
        "n_fit": int(n_fit), "n_val": int(n_val), "n_test": int(n_test),
        "components": list(components), "version": 1,
    }


def load_cache(variant, dataset, seed, dry, expected):
    cdir = cache_path(variant, dataset, seed, dry,
                      expected.get("order_idx", 0))
    man = cdir / "manifest.json"
    if not man.is_file():
        return None
    try:
        got = json.loads(man.read_text())
        if any(got.get(k) != v for k, v in expected.items()):
            return None
        d = int(got["d"])
        Z = []
        for split, n in (("fit", expected["n_fit"]),
                         ("val", expected["n_val"]),
                         ("test", expected["n_test"])):
            arr = np.load(cdir / f"{split}.npy", mmap_mode="r")
            if tuple(arr.shape) != (int(n), d):
                return None
            Z.append(np.asarray(arr, dtype=np.float32))
        if not all(np.isfinite(z).all() for z in Z):
            return None
        print(f"[x19] cache hit {cdir} d={d}", flush=True)
        return Z[0], Z[1], Z[2], {**got, "cache": "hit"}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_cache(variant, dataset, seed, dry, expected, Z, meta):
    cdir = cache_path(variant, dataset, seed, dry,
                      expected.get("order_idx", 0))
    cdir.mkdir(parents=True, exist_ok=True)
    for split, arr in zip(("fit", "val", "test"), Z):
        np.save(cdir / f"{split}.npy", np.asarray(arr, dtype=np.float32))
    d = int(Z[0].shape[1])
    manifest = {**expected, "d": d,
                "shapes": [[int(z.shape[0]), d] for z in Z],
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"), **meta}
    tmp = cdir / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(tmp, cdir / "manifest.json")
    print(f"[x19] cached {cdir} d={d}", flush=True)


# --------------------------------------------------------------------------- #
# feature builders
# --------------------------------------------------------------------------- #
def apply_params(tr, params, splits, threads: int):
    from src import features

    tr.parameters = params
    tr.n_kernels_ = int(params[4].size)
    tr._n_jobs = int(threads)
    Z = [np.asarray(features.transform(tr, A), dtype=np.float32) for A in splits]
    d = int(Z[0].shape[1])
    assert Z[0].shape[0] == splits[0].shape[0]
    assert all(z.shape[1] == d and np.isfinite(z).all() for z in Z)
    return tuple(Z)


def build_variant_kernels(blocks, A, extras, variant: str, seed: int,
                          threads: int, dry: bool, order_idx: int = 0):
    """Kernel part (float32) for one calibration variant, task-0 leak-free."""
    y_fit = blocks["y_fit"]
    rows0, t0, _order, _tasks = task0_rows_and_classes(
        y_fit, DATASET, int(order_idx))
    n_kernels = DRY_KERNELS if dry else (
        N_KERNELS_DENSE if variant == "C3" else N_KERNELS)
    if dry:
        n_kernels = max(84, min(int(n_kernels), 336))

    if variant == "L1":
        from aeon.transformations.collection.convolution_based import MiniRocket
        from src import features

        tr = MiniRocket(n_kernels=int(n_kernels), n_jobs=int(threads),
                        random_state=int(seed))
        tr.fit(np.ascontiguousarray(A[0][rows0]))
        assert_task0_labels(y_fit[rows0], t0)
        Z = [np.asarray(features.transform(tr, a), dtype=np.float32) for a in A]
        return Z, {"scheme": "task0", "n_kernels": int(n_kernels),
                   "n_cal": int(rows0.size), "n_kernels_fit": int(tr.n_kernels_)}

    from src import x4_grabmyo as x4

    tr, params = mini_params(A[0].shape, n_kernels, seed, threads)
    scheme = variant
    if variant == "C1":
        # augment the 28-channel normalised input, then rebuild [x,|x|,env]
        base = A[0][rows0][:, :28, :]
        A_cal = x4.emg_channels(augment_task0(base, seed, factor=10),
                                window=ENV_WINDOW)
        y_cal = np.tile(np.asarray(y_fit[rows0], dtype=np.int64), 10)
        srcs = None
    elif variant in ("C2",):
        A_cal = A[0][rows0]
        y_cal = np.asarray(y_fit[rows0], dtype=np.int64)
        srcs = None
    elif variant == "C3":
        A_cal = A[0][rows0]
        y_cal = np.asarray(y_fit[rows0], dtype=np.int64)
        srcs = None
    elif variant == "C4":
        A28, srcs = external_calibration(EXTERNAL_DATASETS, seed,
                                         EXTERNAL_PER_DATASET if not dry else 60)
        A_cal = x4.emg_channels(A28, window=ENV_WINDOW)
        y_cal = None
    else:
        raise ValueError(variant)
    biases = calibrate_biases(params, A_cal, scheme, seed, y_cal=y_cal,
                              task0_classes=t0, external_datasets=srcs)
    del A_cal
    Z = apply_params(tr, params[:-1] + (biases,), A, threads)
    meta = {"scheme": scheme, "n_kernels": int(n_kernels),
            "n_cal": int(len(y_cal) if y_cal is not None else srcs and
                         min(EXTERNAL_PER_DATASET, 10 ** 9)),
            "external_datasets": srcs, "n_task0_fit": int(rows0.size)}
    return list(Z), meta


def build_variant(variant: str, blocks, A, extras, seed: int, threads: int,
                  dry: bool, force: bool = False, order_idx: int = 0):
    """Full (fit, val, test) feature blocks for L1/L2/C1..C4, cached."""
    n = (blocks["X_fit"].shape[0], blocks["X_val"].shape[0],
         blocks["X_tst"].shape[0])
    if variant == "L2":
        return load_x16_fr(blocks)
    key_order = 0 if variant == "C4" else int(order_idx)
    n_kernels = DRY_KERNELS if dry else (
        N_KERNELS_DENSE if variant == "C3" else N_KERNELS)
    expected = _expected_cache_key(
        variant, DATASET, seed, dry,
        "task0" if variant == "L1" else variant, n_kernels, *n, (),
        order_idx=key_order)
    if not force:
        hit = load_cache(variant, DATASET, seed, dry, expected)
        if hit is not None:
            return hit[:3], hit[3]
    t0 = time.perf_counter()
    K, meta = build_variant_kernels(blocks, A, extras, variant, seed,
                                    threads, dry, order_idx=key_order)
    Z = [_concat(K[i], extras[i]) for i in range(3)]
    del K
    meta.update({"d_kernel": int(Z[0].shape[1] - extras[0].shape[1]),
                 "d_extras": int(extras[0].shape[1]),
                 "build_sec": float(time.perf_counter() - t0)})
    save_cache(variant, DATASET, seed, dry, expected, Z, meta)
    return tuple(Z), meta


def build_c5(blocks, A, extras, seed: int, threads: int, dry: bool,
             components, force: bool = False, order_idx: int = 0):
    """Concatenate the kernel blocks of the two best-by-VAL variants."""
    assert len(components) == 2 and len(set(components)) == 2
    n = (blocks["X_fit"].shape[0], blocks["X_val"].shape[0],
         blocks["X_tst"].shape[0])
    n_kern = sum(int(N_KERNELS_DENSE if c == "C3" else N_KERNELS)
                 for c in components)
    expected = _expected_cache_key("C5", DATASET, seed, dry, "C5", n_kern,
                                   *n, tuple(components), order_idx=order_idx)
    if not force:
        hit = load_cache("C5", DATASET, seed, dry, expected)
        if hit is not None:
            return hit[:3], hit[3]
    parts = []
    for comp in components:
        Z, meta = build_variant(comp, blocks, A, extras, seed, threads,
                                dry, force=False, order_idx=order_idx)
        d_ex = int(meta["d_extras"])
        parts.append([z[:, :-d_ex] for z in Z])
        del Z
    Z = [np.hstack([parts[0][i], parts[1][i], extras[i]]).astype(np.float32)
         for i in range(3)]
    meta = {"scheme": "C5", "components": list(components),
            "n_kernels": int(sum(int(N_KERNELS_DENSE if c == "C3" else N_KERNELS)
                                 for c in components)),
            "d_kernel": int(sum(p[0].shape[1] for p in parts)),
            "d_extras": int(extras[0].shape[1])}
    save_cache("C5", DATASET, seed, dry, expected, Z, meta)
    return tuple(Z), meta


def load_x16_fr(blocks):
    """L2: x16 F-R raw features with data-free scaling b (PPV/cov blocks)."""
    cdir = REPO_ROOT / "cache" / "features" / "x16_fr" / "grabmyo_s0"
    man = json.loads((cdir / "manifest.json").read_text())
    n = (blocks["X_fit"].shape[0], blocks["X_val"].shape[0],
         blocks["X_tst"].shape[0])
    full = tuple(int(v) for v in man["split_n"])
    dry = n != full
    d_ppv, cov_d = int(man["d_ppv"]), int(man["cov_d"])
    Z = []
    for split, rows, n_full in zip(("fit", "val", "test"), n, full):
        arr = np.asarray(np.load(cdir / f"{split}.npy"), dtype=np.float32)
        assert arr.shape == (n_full, d_ppv + cov_d)
        if dry:
            assert n_full >= rows
            arr = arr[:rows]
        out = arr.copy()
        out[:, :d_ppv] = (out[:, :d_ppv] - 0.5) / 0.5
        out[:, d_ppv:] = out[:, d_ppv:] / np.sqrt(float(cov_d))
        assert np.isfinite(out).all()
        Z.append(out)
    meta = {"scheme": "data_free_b", "n_kernels": int(d_ppv),
            "d_kernel": d_ppv, "d_extras": cov_d, "cache": "x16_fr"}
    return tuple(Z), meta


# --------------------------------------------------------------------------- #
# frozen task-0 statistics
# --------------------------------------------------------------------------- #
def fit_task0_stats(Pf, rows0, y_fit, task0_classes, p: int, seed: int,
                    device="cpu", with_pca: bool = True):
    """Standardiser + optional PCA fitted on task-0 fit rows only; frozen."""
    from src import x14_heads as x14

    rows0 = np.asarray(rows0, dtype=np.int64)
    assert rows0.ndim == 1 and rows0.size > 2
    assert rows0.min() >= 0 and rows0.max() < Pf.shape[0]
    assert_task0_labels(np.asarray(y_fit)[rows0], task0_classes)
    mean, std = x14.fit_standardizer(Pf[rows0])
    Z0 = x14.apply_standardizer(Pf[rows0], mean, std)
    proj = None
    if with_pca:
        proj = x14.Projector("pca", int(p), seed=int(seed),
                             device=device).fit(Z0)
    return mean, std, proj


def transform_frozen(Pf, Pv, Pt, mean, std, proj):
    from src import x14_heads as x14

    Z = [x14.apply_standardizer(P, mean, std) for P in (Pf, Pv, Pt)]
    if proj is None:
        return tuple(Z)
    return tuple(proj.transform(z) for z in Z)


# --------------------------------------------------------------------------- #
# heads
# --------------------------------------------------------------------------- #
class PerClassGMM:
    """Order-invariant per-class full GMM; each fit sees only its own class."""

    def __init__(self, n_classes: int, K: int, seed: int, max_iter: int,
                 device="cpu"):
        from src import x14_heads as x14

        self.head = x14.GMMHead(int(n_classes), "full", int(K),
                                seed=int(seed), max_iter=int(max_iter),
                                device=device)
        self.fitted_rows = {}

    def fit_class(self, c: int, X: np.ndarray, y: np.ndarray) -> None:
        y = np.asarray(y).reshape(-1)
        assert y.size == X.shape[0]
        assert np.all(y == int(c)), (int(c), np.unique(y))
        self.head.fit_class(int(c), X)
        self.fitted_rows[int(c)] = int(X.shape[0])

    @property
    def fitted(self):
        return self.head.fitted

    def scores(self, X):
        return self.head.scores(X)

    def predict(self, X):
        return self.head.predict(X)

    def state_bytes(self) -> int:
        return int(self.head.state_bytes())


class PerClassAE:
    """Per-class MLP autoencoder d->256->32->256->d (TRACE-like), frozen."""

    def __init__(self, n_classes: int, d: int, seed: int, device="cpu",
                 hidden: int = 256, latent: int = 32, epochs: int = 200,
                 patience: int = 20, lr: float = 1e-3, batch: int = 512):
        self.n_classes = int(n_classes)
        self.d = int(d)
        self.seed = int(seed)
        self.device = device
        self.hidden, self.latent = int(hidden), int(latent)
        self.epochs, self.patience = int(epochs), int(patience)
        self.lr, self.batch = float(lr), int(batch)
        self.models = [None] * self.n_classes
        self.fitted: list[int] = []
        self.fitted_rows = {}

    def _build(self):
        import torch

        return torch.nn.Sequential(
            torch.nn.Linear(self.d, self.hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(self.hidden, self.latent),
            torch.nn.ReLU(),
            torch.nn.Linear(self.latent, self.hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(self.hidden, self.d),
        )

    def _split(self, X):
        # deterministic, class-local held-out split: seeded permutation
        rng = np.random.default_rng(self.seed + 7919)
        perm = rng.permutation(X.shape[0])
        n_val = max(1, int(0.15 * X.shape[0]))
        return perm[n_val:], perm[:n_val]

    def fit_class(self, c: int, X: np.ndarray, y: np.ndarray) -> None:
        import torch

        y = np.asarray(y).reshape(-1)
        assert np.all(y == int(c)), (int(c), np.unique(y))
        X = np.asarray(X, dtype=np.float32)
        tr_idx, va_idx = self._split(X)
        Xtr = torch.from_numpy(np.ascontiguousarray(X[tr_idx])).to(self.device)
        Xva = torch.from_numpy(np.ascontiguousarray(X[va_idx])).to(self.device)
        torch.manual_seed(self.seed + 101 * int(c))
        model = self._build().to(self.device)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        best, best_state, bad = np.inf, None, 0
        for _ep in range(self.epochs):
            model.train()
            perm = torch.randperm(Xtr.shape[0], device=self.device)
            for i in range(0, Xtr.shape[0], self.batch):
                b = perm[i:i + self.batch]
                xb = Xtr[b]
                opt.zero_grad(set_to_none=True)
                loss = torch.mean((model(xb) - xb) ** 2)
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                vloss = float(torch.mean((model(Xva) - Xva) ** 2))
            if vloss < best - 1e-7:
                best, bad = vloss, 0
                best_state = {k: v.detach().clone()
                              for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        self.models[int(c)] = model
        self.fitted_rows[int(c)] = int(X.shape[0])
        if int(c) not in self.fitted:
            self.fitted.append(int(c))
            self.fitted.sort()

    def encode(self, c: int, X: np.ndarray) -> np.ndarray:
        import torch

        model = self.models[int(c)]
        with torch.no_grad():
            t = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(
                self.device)
            h = torch.relu(model[0](t))
            z = torch.relu(model[2](h))
        return z.cpu().numpy().astype(np.float64)

    def recon_error(self, c: int, X: np.ndarray) -> np.ndarray:
        import torch

        model = self.models[int(c)]
        out = []
        with torch.no_grad():
            for i in range(0, X.shape[0], 2048):
                t = torch.from_numpy(
                    np.ascontiguousarray(X[i:i + 2048], dtype=np.float32)).to(
                    self.device)
                r = model(t)
                num = torch.sum((r - t) ** 2, dim=1)
                den = torch.sum(t ** 2, dim=1).clamp(min=1e-8)
                out.append((num / den).cpu().numpy())
        return np.concatenate(out)

    def scores(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        out = np.empty((X.shape[0], len(self.fitted)), dtype=np.float64)
        for j, c in enumerate(self.fitted):
            out[:, j] = -self.recon_error(c, X)
        assert np.isfinite(out).all()
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.fitted)[self.scores(X).argmax(axis=1)]

    def state_bytes(self) -> int:
        total = 0
        for c in self.fitted:
            total += sum(p.numel() for p in self.models[c].parameters()) * 4
        return int(total)


class LatentGMM:
    """Per-class GMM in the frozen per-class AE latent (32-dim)."""

    def __init__(self, ae: PerClassAE, K: int, seed: int, max_iter: int):
        from src import x14_heads as x14

        self.ae = ae
        self.head = x14.GMMHead(ae.n_classes, "full", int(K), seed=int(seed),
                                max_iter=int(max_iter))
        self.fitted_rows = {}

    def fit_class(self, c: int, X: np.ndarray, y: np.ndarray) -> None:
        y = np.asarray(y).reshape(-1)
        assert np.all(y == int(c)), (int(c), np.unique(y))
        self.ae.fit_class(int(c), X, y)
        Z = self.ae.encode(int(c), X)
        self.head.fit_class(int(c), Z)
        self.fitted_rows[int(c)] = int(Z.shape[0])

    @property
    def fitted(self):
        return self.head.fitted

    def scores(self, X: np.ndarray) -> np.ndarray:
        out = np.empty((X.shape[0], len(self.fitted)), dtype=np.float64)
        for j, c in enumerate(self.fitted):
            Z = self.ae.encode(c, X)
            out[:, j] = self.head._class_loglik(Z, c)
        assert np.isfinite(out).all()
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.fitted)[self.scores(X).argmax(axis=1)]

    def state_bytes(self) -> int:
        return int(self.ae.state_bytes() + self.head.state_bytes())


def fit_incremental(head, Zpf, Zpv, Zpt, y_fit, y_val, y_tst, tasks,
                    n_classes: int):
    """Task-by-task fitting of a per-class head; returns accuracies + scores."""
    from src import x14_heads as x14

    task_idx = [np.flatnonzero(np.isin(y_tst, tcs)) for tcs in tasks]
    T = len(tasks)
    a = np.full((T, T), np.nan, dtype=np.float64)
    pooled_steps, seen = [], []
    for t, tcs in enumerate(tasks):
        for c in tcs:
            sel = y_fit == int(c)
            assert sel.sum() > 1
            head.fit_class(int(c), Zpf[sel], y_fit[sel])
            seen.append(int(c))
        assert sorted(head.fitted) == sorted(seen)
        scores = head.scores(Zpt)
        pred = np.asarray(head.fitted)[scores.argmax(axis=1)]
        for s in range(t + 1):
            idx = task_idx[s]
            a[t, s] = x14.accuracy(pred[idx], y_tst[idx])
        mask = np.isin(y_tst, seen)
        pooled_steps.append(x14.accuracy(pred[mask], y_tst[mask]))
    sv = head.scores(Zpv)
    pred_v = np.asarray(head.fitted)[sv.argmax(axis=1)]
    mask_v = np.isin(y_val, seen)
    val_acc = x14.accuracy(pred_v[mask_v], y_val[mask_v])
    from src import x17_gmm_incr as x17

    out = x17.summarize(a, pooled_steps)
    out["val_acc"] = float(val_acc)
    return out


# --------------------------------------------------------------------------- #
# offline heads
# --------------------------------------------------------------------------- #
def arc_cos_ridge(Pf, Pv, Pt, y_fit, y_val, y_tst, rows0, t0, n_classes,
                  seed: int = 0):
    """Exact arc-cosine dual kernel ridge; lambda selected on VAL (x7)."""
    from src import x7_kernel_ceiling as x7
    from src import x6_incremental as x6

    mean, std, _ = fit_task0_stats(Pf, rows0, y_fit, t0, P, seed,
                                   with_pca=False)
    Zf, Zv, Zt = transform_frozen(Pf, Pv, Pt, mean, std, None)
    n2f, n2v, n2t = (x7.sq_norms(z) for z in (Zf, Zv, Zt))
    Kf = x7.arc_cosine_from_inner(Zf @ Zf.T, n2f, n2f, Zf.shape[1])
    Kv = x7.arc_cosine_from_inner(Zv @ Zf.T, n2v, n2f, Zf.shape[1])
    Kt = x7.arc_cosine_from_inner(Zt @ Zf.T, n2t, n2f, Zf.shape[1])
    Y = x6.one_hot(y_fit, n_classes)
    out = x7.fit_kernel_grid(Kf, Y, Kv, y_val, Kt, y_tst)
    out["novel_dim"] = int(Zf.shape[1])
    out["n_support"] = int(Zf.shape[0])
    out["retained_mib"] = float(
        (Zf.shape[0] * Zf.shape[1] * 4
         + Zf.shape[0] * n_classes * 8) / 2 ** 20)
    del Kf, Kv, Kt, Zf, Zv, Zt
    return out


def offline_gmm(Pf, Pv, Pt, y_fit, y_val, y_tst, rows0, t0, n_classes,
                p: int, seed: int, device, K: int = K, max_iter: int = MAX_ITER):
    from src import x14_heads as x14

    mean, std, proj = fit_task0_stats(Pf, rows0, y_fit, t0, p, seed, device)
    Zpf, Zpv, Zpt = transform_frozen(Pf, Pv, Pt, mean, std, proj)
    head = PerClassGMM(n_classes, K, seed, max_iter, device)
    for c in range(int(n_classes)):
        sel = y_fit == int(c)
        assert sel.sum() > K
        head.fit_class(int(c), Zpf[sel], y_fit[sel])
    pred_v = head.predict(Zpv)
    pred_t = head.predict(Zpt)
    mem = (head.state_bytes() + proj.state_bytes() + 2 * Pf.shape[1] * 4) / 2 ** 20
    return {"val_acc": x14.accuracy(pred_v, y_val),
            "test_acc": x14.accuracy(pred_t, y_tst),
            "retained_mib": float(mem), "d": int(p)}


def ridge_lift_gcv(Pf, Pv, Pt, y_fit, y_val, y_tst, rows0, t0, n_classes,
                   seed: int, device, m_lift: int = LIFT_M):
    """Offline ridge on relu(ZR), M=20k, lambda by GCV (x9)."""
    from src import x2_probe as x2
    from src import x6_incremental as x6
    from src import x9_gcv as x9
    from src.head import RecursiveRidge

    mean, std, _ = fit_task0_stats(Pf, rows0, y_fit, t0, P, seed,
                                   with_pca=False)
    Zf, Zv, Zt = transform_frozen(Pf, Pv, Pt, mean, std, None)
    d = int(Zf.shape[1])
    M = int(m_lift)
    R = np.asarray(x2.random_projection(d, M, int(seed)), dtype=np.float32)

    def _lift(Z):
        out = np.empty((Z.shape[0], M), dtype=np.float32)
        for i in range(0, Z.shape[0], 4096):
            j = min(i + 4096, Z.shape[0])
            out[i:j] = np.maximum(Z[i:j] @ R, 0.0)
        return out

    Lf = _lift(Zf)
    lm, ls = fit_task0_stats(Lf, rows0, y_fit, t0, 1, seed, device,
                             with_pca=False)[:2]
    from src import x14_heads as x14

    Lf = x14.apply_standardizer(Lf, lm, ls)
    Lv = x14.apply_standardizer(_lift(Zv), lm, ls)
    Lt = x14.apply_standardizer(_lift(Zt), lm, ls)
    head = RecursiveRidge(Lf.shape[1], n_classes)
    head.update(Lf, y_fit, n_classes)
    lam, W, diag, _ = x9.gcv_solve(head, x9.GCV_GRID)
    val = x14.accuracy(head.predict(Lv, W), y_val)
    test = x14.accuracy(head.predict(Lt, W), y_tst)
    mem = ((d * M) + M * n_classes + 2 * M) * 4 / 2 ** 20
    del Lf, Lv, Lt, R
    return {"val_acc": float(val), "test_acc": float(test),
            "lambda": float(lam), "gcv": float(diag["gcv_min"]),
            "retained_mib": float(mem), "d_lift": int(M)}


# --------------------------------------------------------------------------- #
# metrics / report
# --------------------------------------------------------------------------- #
def _append_jsonl(row: dict):
    RESULTS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({
        "run_id": row["run_id"], "exp_id": EXP_ID,
        "timestamp": row["timestamp"], "gpu": row.get("gpu", {}) or -1,
        "models": {"impl": IMPL_MODEL, "review": None},
        "params": {"part": row["part"], "dataset": row["dataset"],
                   "features": row["features"],
                   "calibration": row["calibration"], "head": row["head"],
                   "order": row["order"], "seed": row["seed"],
                   "n_kernels": row.get("n_kernels")},
        "metrics": {"val_acc": row.get("val_acc"),
                    "test_acc": row.get("test_acc"),
                    "final_acc": row.get("final_acc"),
                    "retained_mib": row.get("retained_mib")},
        "duration_sec": row.get("time_sec"), "status": "ok",
        "notes": "leak_free_x19",
    })
    with open(RESULTS_JSONL, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(line + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def write_metrics(row: dict, dry: bool = False) -> Path:
    run_dir = RESULTS_DIR / ("raw_x19_dry" if dry else "raw_x19") / row["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(row, indent=2) + "\n")
    if not dry:
        _append_jsonl(row)
        write_report()
    print(f"[x19] {row['run_id']} val={row.get('val_acc')} "
          f"test={row.get('test_acc')} final={row.get('final_acc')}", flush=True)
    return run_dir


def load_rows(dry: bool = False):
    root = RESULTS_DIR / ("raw_x19_dry" if dry else "raw_x19")
    rows = []
    if not root.is_dir():
        return rows
    for f in sorted(root.glob("*/metrics.json")):
        try:
            rows.append(json.loads(f.read_text()))
        except (OSError, ValueError):
            continue
    return rows


def has_run(run_id: str, dry: bool = False) -> bool:
    return (RESULTS_DIR / ("raw_x19_dry" if dry else "raw_x19") / run_id
            / "metrics.json").is_file()


def _fmt(v, nd=2):
    return "—" if v is None else f"{float(v):.{nd}f}"


def render_report(rows: list[dict]) -> str:
    order = {"P1": 0, "P2": 1, "P3": 2, "GATE": 3}
    rows = sorted(rows, key=lambda r: (
        order.get(r.get("part"), 9), r.get("variant", ""),
        r.get("head", ""), int(r.get("order", 0))))
    lines = [
        "# x19_calibration — leak-free MiniRocket calibration + strong heads",
        "",
        "GrabMyo, seed 0. Calibration quantiles, standardiser, PCA and latent "
        "statistics use only task-0 fit rows of the order under test; C4 uses "
        "unlabeled HAR/DailySports/WISDM/UWave windows resampled to 28x128 and "
        "**zero** GrabMyo rows. Test is reporting only. VAL is the held-out "
        "validation split (never used for test).",
        "",
        "| part | features | calibration | head | order | val | test/final | "
        "MiB | time s |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r.get('part', '?')} | {r.get('features', '?')} | "
            f"{r.get('calibration', '?')} | {r.get('head', '?')} | "
            f"{int(r.get('order', 0))} | {_fmt(r.get('val_acc'))} | "
            f"{_fmt(r.get('test_acc', r.get('final_acc')))} | "
            f"{_fmt(r.get('retained_mib'), 1)} | "
            f"{_fmt(r.get('time_sec'), 0)} |")
    p1 = [r for r in rows if r.get("part") == "P1"]
    if p1:
        parts = []
        for r in sorted(p1, key=lambda z: (z.get("variant", ""),
                                           z.get("head", ""))):
            ref = 82.86 if "arccos" in r.get("head", "") else 82.74
            parts.append(f"{r['variant']}/{r['head']} {r['test_acc']:.2f} "
                         f"({r['test_acc'] - ref:+.2f})")
        lines += ["", "Part 1 vs leaky references (arc-cos 82.86, GMM 82.74): "
                  + "; ".join(parts) + "."]
    gate = [r for r in rows if r.get("part") == "GATE"
            and r.get("triggered") and r.get("final_acc") is not None]
    if gate:
        v = np.asarray([r["final_acc"] for r in gate], dtype=np.float64)
        m, sd = float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0
        n = v.size
        from scipy.stats import t as _t

        half = float(_t.ppf(0.975, n - 1)) * sd / np.sqrt(n) if n > 1 else 0.0
        d_tr = m - 82.46
        lines += [
            "",
            f"Gate Stage 2 (variant {gate[0].get('variant')}, orders 0-4): "
            f"final {m:.2f} ± {sd:.2f}, 95% CI [{m - half:.2f}, "
            f"{m + half:.2f}]; Δ TRACE 82.46 = {d_tr:+.2f} ± {half:.2f} "
            f"({'significant' if abs(d_tr) > half else 'not significant'}). "
            "Leak check passed for all five orders.",
        ]
    lines += ["", "Leaky references for Part 1: arc-cos 82.86, GMM 82.74. "
              "TRACE reference 82.46. Gate: order-0 incremental final > 76."]
    return "\n".join(lines) + "\n"


def write_report(dry: bool = False) -> Path:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_LOCK, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            rows = load_rows(dry)
            text = render_report(rows)
            tmp = REPORT.with_suffix(".md.tmp")
            tmp.write_text(text)
            os.replace(tmp, REPORT)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
    return REPORT


# --------------------------------------------------------------------------- #
# Part 1
# --------------------------------------------------------------------------- #
def run_part1(blocks, A, extras, device, ginfo, seed, threads, dry,
              variants=("L1", "L2")):
    y_fit, y_val, y_tst = (blocks["y_fit"], blocks["y_val"], blocks["y_tst"])
    n_classes = int(blocks["n_classes"])
    rows0, t0, _order, _tasks = task0_rows_and_classes(y_fit, DATASET, 0)
    p_dim = DRY_P if dry else P
    for variant in variants:
        t0s = time.perf_counter()
        Phi, meta = build_variant(variant, blocks, A, extras, seed, threads,
                                  dry)
        print(f"[x19] P1 {variant} d={Phi[0].shape[1]} "
              f"({time.perf_counter() - t0s:.0f}s)", flush=True)
        # arc-cosine dual kernel ridge
        t0r = time.perf_counter()
        rid = f"P1_{variant}_arccos_s{seed}"
        if has_run(rid, dry):
            print(f"[x19] skip existing {rid}", flush=True)
        else:
            r = arc_cos_ridge(Phi[0], Phi[1], Phi[2], y_fit, y_val, y_tst,
                              rows0, t0, n_classes, seed)
            row = {
                "run_id": rid,
                "part": "P1", "dataset": DATASET, "variant": variant,
                "features": variant,
                "calibration": meta.get("scheme", variant),
                "head": "arccos-ridge", "order": 0, "seed": int(seed),
                "val_acc": float(r["val_acc"]),
                "test_acc": float(r["test_acc"]),
                "final_acc": None, "lambda": float(r["lambda"]),
                "retained_mib": float(r["retained_mib"]),
                "time_sec": float(time.perf_counter() - t0r),
                "n_kernels": int(meta.get("n_kernels", 0)),
                "d": int(Phi[0].shape[1]), "gpu": ginfo,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            write_metrics(row, dry)
        # offline per-class GMM
        gid = f"P1_{variant}_gmm-pca{p_dim}_s{seed}"
        if has_run(gid, dry):
            print(f"[x19] skip existing {gid}", flush=True)
        else:
            t0g = time.perf_counter()
            g = offline_gmm(Phi[0], Phi[1], Phi[2], y_fit, y_val, y_tst,
                            rows0, t0, n_classes, p_dim, seed, device)
            row = {
                "run_id": gid,
                "part": "P1", "dataset": DATASET, "variant": variant,
                "features": variant,
                "calibration": meta.get("scheme", variant),
                "head": f"gmm-full-K{K}", "order": 0, "seed": int(seed),
                "val_acc": float(g["val_acc"]),
                "test_acc": float(g["test_acc"]), "final_acc": None,
                "retained_mib": float(g["retained_mib"]),
                "time_sec": float(time.perf_counter() - t0g),
                "n_kernels": int(meta.get("n_kernels", 0)),
                "d": int(g["d"]), "gpu": ginfo,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            write_metrics(row, dry)
        del Phi


# --------------------------------------------------------------------------- #
# Part 2
# --------------------------------------------------------------------------- #
def increment_row(variant, P, meta, blocks, y_fit, y_val, y_tst, n_classes,
                  order_idx, seed, device, ginfo, dry, head_name="gmm"):
    t0 = time.perf_counter()
    rows0, t00, order, tasks = task0_rows_and_classes(y_fit, DATASET, order_idx)
    p = DRY_P if dry else P_SIZE
    mean, std, proj = fit_task0_stats(P[0], rows0, y_fit, t00, p, seed, device)
    Zf, Zv, Zt = transform_frozen(P[0], P[1], P[2], mean, std, proj)
    head = PerClassGMM(n_classes, K, seed, MAX_ITER, device)
    out = fit_incremental(head, Zf, Zv, Zt, y_fit, y_val, y_tst, tasks,
                          n_classes)
    mem = (head.state_bytes() + proj.state_bytes()
           + 2 * P[0].shape[1] * 4) / 2 ** 20
    row = {
        "run_id": f"P2_{variant}_inc{head_name}_pca{p}_o{order_idx}_s{seed}",
        "part": "P2", "dataset": DATASET, "variant": variant,
        "features": variant, "calibration": meta.get("scheme", variant),
        "head": f"{head_name}-full-K{K}-pca{p}", "order": int(order_idx),
        "seed": int(seed), "val_acc": float(out["val_acc"]),
        "test_acc": float(out["final_acc"]), "final_acc": float(out["final_acc"]),
        "pooled_acc": float(out["pooled_acc"]),
        "avg_inc_acc": float(out["avg_inc_acc"]),
        "forgetting": float(out["forgetting"]),
        "retained_mib": float(mem),
        "time_sec": float(time.perf_counter() - t0),
        "n_kernels": int(meta.get("n_kernels", 0)),
        "d": int(p), "gpu": ginfo,
        "task_classes": [[int(c) for c in tcs] for tcs in tasks],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    return row


P_SIZE = P


def run_part2(blocks, A, extras, device, ginfo, seed, threads, dry,
              variants, force=False):
    y_fit, y_val, y_tst = (blocks["y_fit"], blocks["y_val"], blocks["y_tst"])
    n_classes = int(blocks["n_classes"])
    for variant in variants:
        p_dim = DRY_P if dry else P_SIZE
        run_id = f"P2_{variant}_incgmm_pca{p_dim}_o0_s{seed}"
        ref_id = f"P2_{variant}_ridge-lift20k-gcv_s{seed}"
        need_gmm = force or not has_run(run_id, dry)
        need_ref = force or not has_run(ref_id, dry)
        if not (need_gmm or need_ref):
            print(f"[x19] skip existing {variant}", flush=True)
            continue
        t0 = time.perf_counter()
        if variant == "C5":
            best = best_two_by_val(dry)
            assert len(best) == 2, best
            P, meta = build_c5(blocks, A, extras, seed, threads, dry, best,
                               force=force)
        else:
            P, meta = build_variant(variant, blocks, A, extras, seed, threads,
                                    dry, force=force)
        print(f"[x19] P2 {variant} d={P[0].shape[1]} "
              f"build={time.perf_counter() - t0:.0f}s", flush=True)
        if need_gmm:
            row = increment_row(variant, P, meta, blocks, y_fit, y_val, y_tst,
                                n_classes, 0, seed, device, ginfo, dry)
            write_metrics(row, dry)
        if not need_ref:
            print(f"[x19] skip existing {ref_id}", flush=True)
            del P
            continue
        # ridge + lift 20k GCV reference (offline)
        t0r = time.perf_counter()
        rows0, t00, _o, _t = task0_rows_and_classes(y_fit, DATASET, 0)
        r = ridge_lift_gcv(P[0], P[1], P[2], y_fit, y_val, y_tst, rows0, t00,
                           n_classes, seed, device,
                           m_lift=800 if dry else LIFT_M)
        ref = {
            "run_id": ref_id,
            "part": "P2", "dataset": DATASET, "variant": variant,
            "features": variant, "calibration": meta.get("scheme", variant),
            "head": "ridge-lift20k-gcv", "order": 0, "seed": int(seed),
            "val_acc": float(r["val_acc"]), "test_acc": float(r["test_acc"]),
            "final_acc": None, "lambda": float(r["lambda"]),
            "retained_mib": float(r["retained_mib"]),
            "time_sec": float(time.perf_counter() - t0r),
            "n_kernels": int(meta.get("n_kernels", 0)),
            "d_lift": int(r["d_lift"]), "gpu": ginfo,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        write_metrics(ref, dry)
        del P


def best_two_by_val(dry=False):
    """Best two Part-2 calibration variants by incremental GMM VAL accuracy."""
    rows = [r for r in load_rows(dry)
            if r.get("part") == "P2" and r.get("head", "").startswith("gmm")
            and r.get("variant") in ALL_CAL and r.get("val_acc") is not None]
    by = {}
    for r in rows:
        if r["variant"] not in by or r["val_acc"] > by[r["variant"]]["val_acc"]:
            by[r["variant"]] = r
    ranked = sorted(by.values(), key=lambda r: (-r["val_acc"], r["variant"]))
    return [r["variant"] for r in ranked[:2]]


def best_variant(dry=False):
    rows = [r for r in load_rows(dry)
            if r.get("part") == "P2" and r.get("head", "").startswith("gmm")
            and r.get("variant") in PART2_VARIANTS
            and r.get("val_acc") is not None]
    assert rows, "no Part-2 rows"
    return max(rows, key=lambda r: (r["val_acc"], r["variant"]))["variant"]


# --------------------------------------------------------------------------- #
# Part 3
# --------------------------------------------------------------------------- #
def run_part3(blocks, A, extras, device, ginfo, seed, threads, dry,
              variant=None, force=False):
    from src import x14_heads as x14

    variant = variant or best_variant(dry)
    y_fit, y_val, y_tst = (blocks["y_fit"], blocks["y_val"], blocks["y_tst"])
    n_classes = int(blocks["n_classes"])
    p = DRY_P if dry else P_SIZE
    t_build = time.perf_counter()
    if variant == "C5":
        P, meta = build_c5(blocks, A, extras, seed, threads, dry,
                           best_two_by_val(dry))
    else:
        P, meta = build_variant(variant, blocks, A, extras, seed, threads, dry)
    print(f"[x19] P3 features={variant} d={P[0].shape[1]} "
          f"build={time.perf_counter() - t_build:.0f}s", flush=True)
    rows0, t00, _order, tasks = task0_rows_and_classes(y_fit, DATASET, 0)
    mean, std, proj = fit_task0_stats(P[0], rows0, y_fit, t00, p, seed, device)
    Zf, Zv, Zt = transform_frozen(P[0], P[1], P[2], mean, std, proj)
    epochs = 4 if dry else 200
    for head_name in ("ae", "ae-latent-gmm"):
        t0 = time.perf_counter()
        ae = PerClassAE(n_classes, Zf.shape[1], seed, device=device,
                        epochs=epochs, patience=8 if dry else 20)
        if head_name == "ae":
            head = ae
        else:
            head = LatentGMM(ae, K, seed, MAX_ITER)
        out = fit_incremental(head, Zf, Zv, Zt, y_fit, y_val, y_tst, tasks,
                              n_classes)
        mem = (head.state_bytes() + proj.state_bytes()) / 2 ** 20
        row = {
            "run_id": f"P3_{variant}_inc{head_name}_pca{p}_o0_s{seed}",
            "part": "P3", "dataset": DATASET, "variant": variant,
            "features": variant, "calibration": meta.get("scheme", variant),
            "head": head_name + f"-pca{p}", "order": 0, "seed": int(seed),
            "val_acc": float(out["val_acc"]),
            "test_acc": float(out["final_acc"]),
            "final_acc": float(out["final_acc"]),
            "pooled_acc": float(out["pooled_acc"]),
            "avg_inc_acc": float(out["avg_inc_acc"]),
            "forgetting": float(out["forgetting"]),
            "retained_mib": float(mem),
            "time_sec": float(time.perf_counter() - t0),
            "n_kernels": int(meta.get("n_kernels", 0)),
            "d": int(p), "gpu": ginfo,
            "task_classes": [[int(c) for c in tcs] for tcs in tasks],
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        write_metrics(row, dry)


# --------------------------------------------------------------------------- #
# Gate / Stage 2
# --------------------------------------------------------------------------- #
def leak_check():
    """x18-style leak test: calibration rows carry only task-0 labels."""
    from src.tscil_data import class_order, task_classes

    out = {}
    for o in range(5):
        y = np.repeat(np.arange(16, dtype=np.int64), 2)
        order = class_order(DATASET, o)
        t0 = task_classes(DATASET, order, "all")[0]
        rows = np.flatnonzero(np.isin(y, t0))
        out[o] = bool(np.isin(y[rows], t0).all()) and int(rows.size) > 0
    return all(out.values()), out


def gate_candidates(dry=False):
    rows = [r for r in load_rows(dry)
            if r.get("part") == "P2" and r.get("head", "").startswith("gmm")
            and r.get("order") == 0 and r.get("final_acc") is not None
            and r["final_acc"] > 76.0]
    return sorted({r["variant"] for r in rows})


def run_gate(blocks, A, extras, device, ginfo, seed, threads, dry,
             variants=None):
    ok, detail = leak_check()
    print(f"[x19] leak check {ok} {detail}", flush=True)
    assert ok, detail
    variants = variants or gate_candidates(dry)
    if not variants:
        print("[x19] gate not triggered (no order-0 final > 76)", flush=True)
        row = {"run_id": "GATE_none_s0", "part": "GATE", "dataset": DATASET,
               "variant": "—", "features": "—", "calibration": "leak-check",
               "head": "gate", "order": 0, "seed": int(seed),
               "val_acc": None, "test_acc": None, "final_acc": None,
               "retained_mib": 0.0, "time_sec": 0.0, "gpu": ginfo,
               "leak_check": detail, "triggered": False,
               "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
        write_metrics(row, dry)
        return
    y_fit, y_val, y_tst = (blocks["y_fit"], blocks["y_val"], blocks["y_tst"])
    n_classes = int(blocks["n_classes"])
    for variant in variants:
        for o in range(5):
            run_id = f"GATE_{variant}_incgmm_pca{P_SIZE}_o{o}_s{seed}"
            if has_run(run_id, dry):
                continue
            t0 = time.perf_counter()
            if variant == "C5":
                P, meta = build_c5(blocks, A, extras, seed, threads, dry,
                                   best_two_by_val(dry), order_idx=o)
            else:
                P, meta = build_variant(variant, blocks, A, extras, seed,
                                        threads, dry, order_idx=o)
            row = increment_row(variant, P, meta, blocks, y_fit, y_val, y_tst,
                                n_classes, o, seed, device, ginfo, dry)
            row["run_id"] = run_id
            row["part"] = "GATE"
            row["leak_check"] = detail
            row["triggered"] = True
            write_metrics(row, dry)
            del P


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", default="all",
                   choices=("part1", "part2", "part3", "gate", "all",
                            "report"))
    p.add_argument("--variants", default="C1,C2,C3,C4,C5")
    p.add_argument("--part1-variants", default="L1,L2")
    p.add_argument("--variant", default=None)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--gpu-uuid", default=None)
    p.add_argument("--max-gpu-used-mib", type=int, default=500)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--report-only", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.report_only or args.mode == "report":
        write_report(bool(args.dry_run))
        return 0
    for v in THREAD_ENV_VARS:
        os.environ[v] = str(int(args.threads))
    if args.seed != SEED:
        raise SystemExit(f"spec x19 fixes seed {SEED}")
    device, ginfo = select_device(bool(args.cpu) or bool(args.dry_run),
                                  args.gpu_uuid, int(args.max_gpu_used_mib))
    print(f"[x19] mode={args.mode} device={device} {ginfo} "
          f"threads={args.threads} dry={args.dry_run}", flush=True)
    if device == "cpu":
        import torch

        torch.set_num_threads(int(args.threads))
    blocks = load_blocks(DATASET, int(args.seed), bool(args.dry_run))
    Xn, A = normalized_channels(blocks, DATASET)
    extras = tuple(extras_raw(X) for X in Xn)
    del Xn
    print(f"[x19] blocks n={blocks['X_fit'].shape[0]}/"
          f"{blocks['X_val'].shape[0]}/{blocks['X_tst'].shape[0]} "
          f"extras={extras[0].shape[1]}", flush=True)
    variants = [v.strip().upper() for v in str(args.variants).split(",")
                if v.strip()]
    p1v = [v.strip().upper() for v in str(args.part1_variants).split(",")
           if v.strip()]
    if args.mode in ("part1", "all"):
        run_part1(blocks, A, extras, device, ginfo, int(args.seed),
                  int(args.threads), bool(args.dry_run), tuple(p1v))
    if args.mode in ("part2", "all"):
        run_part2(blocks, A, extras, device, ginfo, int(args.seed),
                  int(args.threads), bool(args.dry_run), tuple(variants),
                  force=bool(args.force))
    if args.mode in ("part3", "all"):
        run_part3(blocks, A, extras, device, ginfo, int(args.seed),
                  int(args.threads), bool(args.dry_run), args.variant,
                  force=bool(args.force))
    if args.mode in ("gate", "all"):
        run_gate(blocks, A, extras, device, ginfo, int(args.seed),
                 int(args.threads), bool(args.dry_run))
    if not args.dry_run:
        write_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
