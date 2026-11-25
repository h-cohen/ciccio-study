"""Loader for the official TSCIL benchmark (Qiao et al., KDD 2024).

Source: https://github.com/zqiao11/TSCIL (Apache-2.0), commit 5a8aee4.
The benchmark ships *preprocessed* pickles (``data/saved/<Dataset>/``); this
module loads them verbatim and only transposes (L, C) -> (C, L) for
scikit-learn/MiniRocket-style estimators.  No values are altered.

Protocol facts reproduced here (see third_party/TSCIL):
  * ``utils/setup_elements.py``: class counts, task counts, val/exp task split,
    preset (fixed) orders, (L, C) input sizes.
  * ``utils/stream.py::get_cls_order``: class order per run is a *random*
    permutation drawn after ``seed_fixer(args.seed + run)`` (``utils/utils.py``),
    default seed 1234.  :func:`class_order` reproduces that draw exactly
    (``np.random.RandomState(seed + run).permutation(n_classes)`` equals
    ``np.random.seed(seed + run); np.random.shuffle(np.arange(n_classes))``).
  * ``utils/stream.py::setup_offline``: the offline baseline uses
    ``order_list`` as the label permutation.  Task-incremental streams use
    ``order_list`` sliced to the val (first 3 tasks) or exp (remaining) part.

Normalisation is *not* baked into the pickles.  The benchmark applies it in
the model (``models/base.py``): a non-trainable LayerNorm / InstanceNorm over
channels.  The offline CNN baseline instead uses per-channel z-score fitted on
its own training split (``experiment/exp.py``); :func:`zscore_fit` /
:func:`zscore_apply` reproduce that convention for callers that want it.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DATA_ROOT = Path(os.environ.get("TSCIL_DATA_ROOT", _REPO_ROOT / "data" / "processed"))

__all__ = [
    "DATASETS",
    "load_dataset",
    "load_val_set",
    "class_order",
    "preset_order",
    "task_classes",
    "zscore_fit",
    "zscore_apply",
]

# Mirrors utils/setup_elements.py in third_party/TSCIL (do not edit casually).
DATASETS = {
    "har": dict(
        dir="HAR_inertial", n_classes=6, n_tasks=3, n_tasks_val=3,
        length=128, channels=9, preset_order=list(range(6)),
        official_test="UCI HAR fixed train/test split (test set untouched)",
    ),
    "uwave": dict(
        dir="UWave", n_classes=8, n_tasks=4, n_tasks_val=4,
        length=315, channels=3, preset_order=[0, 2, 1, 3, 4, 6, 5, 7],
        official_test="UEA UWaveGestureLibraryAll fixed TRAIN/TEST split",
    ),
    "dailysports": dict(
        dir="DailySports", n_classes=18, n_tasks=9, n_tasks_val=3,
        length=125, channels=45, preset_order=list(range(18)),
        official_test="no official split: 75/25 stratified (random_state=0)",
    ),
    "wisdm": dict(
        dir="WISDM", n_classes=18, n_tasks=9, n_tasks_val=3,
        length=200, channels=3, preset_order=list(range(18)),
        official_test="no official split: 75/25 stratified (random_state=0)",
    ),
    "grabmyo": dict(
        dir="GRABMyo", n_classes=16, n_tasks=8, n_tasks_val=3,
        length=128, channels=28, preset_order=list(range(16)),
        official_test="no official split: 75/25 stratified (random_state=0)",
    ),
}

for _info in DATASETS.values():
    _info["classes_per_task"] = _info["n_classes"] // _info["n_tasks"]
    _info["n_tasks_exp"] = (
        _info["n_tasks"] if _info["n_tasks"] < 5
        else _info["n_tasks"] - _info["n_tasks_val"]
    )


def _info(name: str) -> dict:
    try:
        return DATASETS[name]
    except KeyError:
        raise KeyError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}") from None


def _load_pkl(path: Path):
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} missing; download the official TSCIL pickles into "
            f"{_DATA_ROOT} (see experiments/reports/data_report.md)"
        )
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _as_float32_NCL(x, name: str, expected: tuple[int, int]):
    arr = np.asarray(x)
    if arr.ndim != 3:
        raise AssertionError(f"{name}: expected 3-D array, got {arr.shape}")
    if tuple(arr.shape[1:]) != expected:
        raise AssertionError(f"{name}: expected (N, {expected[0]}, {expected[1]}), got {arr.shape}")
    arr = arr.astype(np.float32, copy=False)
    if not np.isfinite(arr).all():
        raise AssertionError(f"{name}: non-finite values")
    return np.transpose(arr, (0, 2, 1))  # (N, L, C) -> (N, C, L)


def _as_int_labels(y, name: str, n_classes: int):
    arr = np.asarray(y).reshape(-1)
    if not np.all(np.equal(np.mod(arr, 1), 0)):
        raise AssertionError(f"{name}: non-integer labels")
    arr = arr.astype(np.int64)
    if arr.size == 0:
        raise AssertionError(f"{name}: empty labels")
    if arr.min() < 0 or arr.max() >= n_classes:
        raise AssertionError(f"{name}: labels outside [0, {n_classes})")
    return arr


def load_dataset(name: str):
    """Return ``(X_train, y_train, X_test, y_test)`` for one benchmark dataset.

    ``X`` arrays are float32 ``(N, C, L)``; labels are int64 in the canonical
    dataset label space ``0..C-1`` (not yet permuted into a task order).
    ``X_test`` is the official TSCIL test split, used for evaluation only.
    """
    info = _info(name)
    root = _DATA_ROOT / info["dir"]
    expected = (info["length"], info["channels"])

    X_train = _as_float32_NCL(_load_pkl(root / "x_train.pkl"), f"{name}/train", expected)
    y_train = _as_int_labels(_load_pkl(root / "state_train.pkl"), f"{name}/train", info["n_classes"])
    X_test = _as_float32_NCL(_load_pkl(root / "x_test.pkl"), f"{name}/test", expected)
    y_test = _as_int_labels(_load_pkl(root / "state_test.pkl"), f"{name}/test", info["n_classes"])

    if len(X_train) != len(y_train) or len(X_test) != len(y_test):
        raise AssertionError(f"{name}: sample/label count mismatch")
    return X_train, y_train, X_test, y_test


def load_val_set(name: str):
    """Return ``(X_val, y_val)`` when the benchmark ships a separate val split.

    Only HAR and UWave have ``x_val.pkl`` (10% of the official TRAIN split,
    ``train_test_split(..., test_size=0.1, random_state=0)``); they are used as
    the validation *task stream*, not for early stopping.  Other datasets
    return ``None``: their early-stopping split is drawn at runtime by
    ``utils/stream.py::make_valid_from_train(cut=0.9)`` (torch RNG), which is
    not reproduced here.
    """
    info = _info(name)
    root = _DATA_ROOT / info["dir"]
    if not (root / "x_val.pkl").is_file():
        return None
    expected = (info["length"], info["channels"])
    X_val = _as_float32_NCL(_load_pkl(root / "x_val.pkl"), f"{name}/val", expected)
    y_val = _as_int_labels(_load_pkl(root / "state_val.pkl"), f"{name}/val", info["n_classes"])
    if len(X_val) != len(y_val):
        raise AssertionError(f"{name}: val sample/label count mismatch")
    return X_val, y_val


def preset_order(name: str) -> list[int]:
    """Fixed class order used when ``--fix_order`` is set (stream.py)."""
    return list(_info(name)["preset_order"])


def class_order(name: str, run: int = 0, seed: int = 1234) -> list[int]:
    """Benchmark class order for a run: ``permutation(C)`` at numpy seed ``seed+run``.

    Matches ``utils/stream.py::get_cls_order(fix_order=False)`` after
    ``seed_fixer(args.seed + run)`` with the default ``args.seed = 1234``.
    """
    info = _info(name)
    if run < 0:
        raise ValueError("run must be non-negative")
    return [int(c) for c in np.random.RandomState(seed + run).permutation(info["n_classes"])]


def task_classes(name: str, order: list[int], split: str = "all") -> list[list[int]]:
    """Group a class order into per-task class lists for ``stream_split=split``.

    ``split="val"`` = first ``n_tasks_val`` tasks, ``"exp"`` = remaining tasks
    (for HAR/UWave, whose val stream covers all tasks, ``"exp"`` is all tasks),
    ``"all"`` = the whole sequence.  Mirrors ``IncrementalTaskStream.__init__``.
    """
    info = _info(name)
    if sorted(order) != list(range(info["n_classes"])):
        raise ValueError("order must be a permutation of 0..C-1")
    if split == "all":
        start, end = 0, info["n_tasks"]
    elif split == "val":
        start, end = 0, info["n_tasks_val"]
    elif split == "exp":
        start = 0 if info["n_tasks"] < 5 else info["n_tasks_val"]
        end = info["n_tasks"]
    else:
        raise ValueError("split must be one of 'all', 'val', 'exp'")
    k = info["classes_per_task"]
    flat = list(order)[start * k:end * k]
    return [flat[i:i + k] for i in range(0, len(flat), k)]


def zscore_fit(X: np.ndarray):
    """Per-channel mean/std over ``(N, L)``, as in ``experiment/exp.py``."""
    X = np.asarray(X)
    if X.ndim != 3:
        raise AssertionError(f"expected (N, C, L), got {X.shape}")
    return X.mean(axis=(0, 2), dtype=np.float64), X.std(axis=(0, 2), dtype=np.float64)


def zscore_apply(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Apply frozen statistics ``(C,)`` broadcast over ``(N, C, L)``."""
    X = np.asarray(X, dtype=np.float32)
    mean = np.asarray(mean, dtype=np.float32).reshape(1, -1, 1)
    std = np.asarray(std, dtype=np.float32).reshape(1, -1, 1)
    if X.shape[1] != mean.shape[1]:
        raise AssertionError("channel mismatch")
    return (X - mean) / std
