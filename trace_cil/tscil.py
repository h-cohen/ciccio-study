"""TSCIL data, class orders and per-class 80/10/10 development splits.

Two data sources feed the same array-based task builder:

* the official TSCIL benchmark pickles (``src.tscil_data``): ``har``, ``uwave``,
  ``dailysports``, ``wisdm``, ``grabmyo``;
* local ``(N, C, L)`` ``.npy`` datasets registered in :data:`ARRAY_DATASETS`
  (currently ``speech_logmel``), which need no edits to the vendored release.

Every dataset is reduced to plain arrays and handed to
:func:`build_tasks_from_arrays`, which reproduces the partition rule of the
TRACE paper (§4.1) and of the authors' release (``build_tasks`` in
``third_party/TRACE/trace_cil/data.py``):

    each class of the development pool -> seeded permutation ->
    80% fitting + 10% (second hold-out) merged for fitting, 10% early stopping

The official test split is returned separately and is used for evaluation
only; no statistic here is derived from it.

Everything is seeded: the class order follows the benchmark
(``np.random.RandomState(1234 + order).permutation(C)``) and the per-class
partition uses ``np.random.default_rng([1234 + order, seed, label])``.  The
vendored release instead draws an *unseeded* permutation
(``np.random.default_rng()``), so our splits are reproducible while theirs are
not; sample counts and the 80/10/10 rule are identical.

Development pool (``dev_pool``):

``official`` (default, faithful to the release)
    pool the shipped ``x_val`` split into ``x_train`` before repartitioning.
    Only HAR and UWave ship one; the release's ``load_development`` does the
    same for any NPZ that carries ``x_val``.
``train_only``
    use ``x_train`` alone.  This is what the MiniRocket/ridge runs of this
    repository see (``src/featcache.py``), so it is the apples-to-apples pool
    for a head-to-head comparison; ``official`` gives TRACE ~11% more fitting
    data on HAR and UWave.

Datasets without a shipped validation split (DailySports/WISDM/GrabMyo,
``speech_logmel``) are identical under both settings.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # ``src`` is a namespace package at repo root
    sys.path.insert(0, str(_REPO_ROOT))

from src.tscil_data import DATASETS as _TSCIL_DATASETS  # noqa: E402
from src.tscil_data import load_dataset, load_val_set  # noqa: E402

from .official import Task  # noqa: E402

__all__ = [
    "ARRAY_DATASETS",
    "DATASETS",
    "benchmark_order",
    "build_tasks",
    "build_tasks_from_arrays",
    "classes_per_task",
    "development_pool",
    "evaluation_split",
    "load_arrays",
    "split_summary",
    "task_sizes",
]

_DATA_ROOT = Path(os.environ.get("TSCIL_DATA_ROOT", _REPO_ROOT / "data" / "processed"))

# Local .npy datasets: (N, C, L) arrays + a 35-way Speech Commands class space.
# No vendored file is touched: the frontend profile lives in ``trace_cil/configs``.
ARRAY_DATASETS = {
    "speech_logmel": dict(
        dir="speech_logmel",
        n_classes=35,
        classes_per_task=2,
        task_sizes=[2] * 16 + [3],
        length=101,
        channels=40,
        official_test="Speech Commands v0.02 official testing_list.txt (fixed)",
        split_template="split_o{order}_s{seed}.json",
        note="log-mel frontend (data-free, untuned); development pool = x_train only",
    ),
}

#: Uniform view over both sources (``run.py`` CLI choices, ``classes_per_task``).
DATASETS = {
    name: dict(info, kind="tscil", classes_per_task=int(info["classes_per_task"]))
    for name, info in _TSCIL_DATASETS.items()
} | {
    name: dict(info, kind="arrays") for name, info in ARRAY_DATASETS.items()
}


def _info(name: str) -> dict:
    try:
        return DATASETS[name]
    except KeyError:
        raise KeyError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}") from None


def classes_per_task(name: str) -> int:
    return int(_info(name)["classes_per_task"])


def benchmark_order(name: str, order: int) -> list[int]:
    """Class arrival order for run ``order`` (benchmark draw, seed 1234).

    ``np.random.RandomState(1234 + order).permutation(C)`` — the same draw as
    ``src.tscil_data.class_order(name, run=order)``.
    """
    n_classes = int(_info(name)["n_classes"])
    return [int(c) for c in np.random.RandomState(1234 + int(order)).permutation(n_classes)]


def task_sizes(name: str) -> list[int]:
    """Per-task class counts (last task absorbs a remainder; 35 -> 16x2 + 3)."""
    return _task_sizes(int(_info(name)["n_classes"]), classes_per_task(name),
                       _info(name).get("task_sizes"))


def _task_sizes(n_classes: int, per_task: int, sizes: list[int] | None = None) -> list[int]:
    if sizes is not None:
        if any(int(s) < 1 for s in sizes) or sum(int(s) for s in sizes) != n_classes:
            raise ValueError(f"task_sizes {sizes} must be positive and sum to {n_classes}")
        return [int(s) for s in sizes]
    if per_task < 1:
        raise ValueError("classes_per_task must be positive")
    sizes = [per_task] * (n_classes // per_task)
    remainder = n_classes - per_task * len(sizes)
    if remainder:
        if sizes:
            sizes[-1] += remainder
        else:
            sizes = [remainder]
    return sizes


def _to_time_major(X: np.ndarray) -> np.ndarray:
    """``(N, C, L)`` -> ``(N, L, C)``: the vendored CNN expects [samples, time, channels]."""
    return np.ascontiguousarray(np.transpose(np.asarray(X, dtype=np.float32), (0, 2, 1)))


# ------------------------------------------------------------------- data sources
def _load_npy(root: Path, key: str, name: str) -> np.ndarray:
    path = root / f"{key}.npy"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} missing; build the {name!r} arrays first (see its meta.json)"
        )
    return np.load(path, allow_pickle=False)


def _validated_arrays(name: str, split: str):
    """Load and validate one split (``"train"`` or ``"test"``) of a local dataset.

    Layout matches the TSCIL pickles: ``x_*.npy`` are ``(N, C, L)``; the
    transposition to the learner's ``(N, L, C)`` happens in
    :func:`development_pool` / :func:`evaluation_split`.
    """
    info = _info(name)
    if info["kind"] != "arrays":
        raise KeyError(f"{name!r} is not a local array dataset")
    root = _DATA_ROOT / info["dir"]
    X = _load_npy(root, f"x_{split}", name)
    y = _load_npy(root, f"y_{split}", name)
    expected = (info["channels"], info["length"])
    if X.ndim != 3 or tuple(X.shape[1:]) != expected:
        raise AssertionError(f"{name}/x_{split}: expected (N, {expected[0]}, {expected[1]}), "
                             f"got {X.shape}")
    if not np.isfinite(X).all():
        raise AssertionError(f"{name}/x_{split}: non-finite values")
    if y.ndim != 1 or len(y) != len(X):
        raise AssertionError(f"{name}/y_{split}: expected {len(X)} one-dimensional labels")
    n_classes = int(info["n_classes"])
    if int(y.min()) < 0 or int(y.max()) >= n_classes:
        raise AssertionError(f"{name}/y_{split}: labels outside [0, {n_classes})")
    return X, y.astype(np.int64)


def load_arrays(name: str):
    """Return the raw ``(N, C, L)`` arrays of a local ``.npy`` dataset."""
    X_train, y_train = _validated_arrays(name, "train")
    X_test, y_test = _validated_arrays(name, "test")
    return X_train, y_train, X_test, y_test


def development_pool(name: str, dev_pool: str = "official"):
    """Development data as ``(X, y)`` with ``X`` float32 ``(N, L, C)``.

    ``dev_pool="official"`` pools a shipped ``x_val`` split (HAR/UWave only,
    as the release does); ``dev_pool="train_only"`` keeps ``x_train`` alone.
    Local array datasets have no shipped validation split, so both are equal.
    """
    if dev_pool not in ("official", "train_only"):
        raise ValueError("dev_pool must be 'official' or 'train_only'")
    if _info(name)["kind"] == "arrays":
        X_train, y_train = _validated_arrays(name, "train")
    else:
        X_train, y_train, _, _ = load_dataset(name)
        if dev_pool == "official":
            val = load_val_set(name)
            if val is not None:
                X_val, y_val = val
                X_train = np.concatenate([X_train, X_val], axis=0)
                y_train = np.concatenate([y_train, y_val], axis=0)
    return _to_time_major(X_train), np.asarray(y_train, dtype=np.int64)


def evaluation_split(name: str):
    """Official test split, for evaluation only. ``(X, y)`` with ``X`` ``(N, L, C)``."""
    if _info(name)["kind"] == "arrays":
        X_test, y_test = _validated_arrays(name, "test")
    else:
        _, _, X_test, y_test = load_dataset(name)
    return _to_time_major(X_test), np.asarray(y_test, dtype=np.int64)


# ------------------------------------------------------------------- task builder
def build_tasks_from_arrays(X_pool, y_pool, X_test, y_test, order, seed,
                            classes_per_task: int = 2, task_sizes=None,
                            name: str = "dataset", dev_pool: str = "official",
                            order_idx: int = 0) -> tuple:
    """Build TRACE tasks from plain arrays — the dataset-agnostic entry point.

    ``X_pool``/``X_test`` are ``(N, L, C)`` (time-major) float arrays, ``y`` the
    matching integer labels.  Nothing dataset-specific is required: register a
    config profile in ``trace_cil/configs/`` and call this function (or add a
    one-line entry to :data:`ARRAY_DATASETS`).

    Returns ``(tasks, info)``: ``tasks`` are ``(classes, Task)`` pairs accepted
    by :meth:`trace_cil.official.TRACE.fit_task`, ``info`` records the split.
    ``X_test``/``y_test`` are validated but never used to build a task or a
    statistic.
    """
    X_pool = np.asarray(X_pool, dtype=np.float32)
    y_pool = np.asarray(y_pool, dtype=np.int64).reshape(-1)
    X_test = np.asarray(X_test, dtype=np.float32)
    y_test = np.asarray(y_test, dtype=np.int64).reshape(-1)
    if X_pool.ndim != 3 or X_test.ndim != 3 or X_pool.shape[1:] != X_test.shape[1:]:
        raise ValueError(f"pool {X_pool.shape} and test {X_test.shape} must be (N, L, C) alike")
    if len(X_pool) != len(y_pool) or len(X_test) != len(y_test):
        raise ValueError("sample/label count mismatch")

    labels = sorted(set(int(v) for v in y_pool.tolist()))
    unknown = sorted(set(int(v) for v in y_test.tolist()) - set(labels))
    if unknown:
        raise ValueError(f"test split has classes absent from the development pool: {unknown}")
    order = [int(c) for c in order]
    if sorted(order) != labels:
        raise ValueError("class order must permute all development classes")

    fit_parts, early_parts, sizes = {}, {}, {}
    for label in labels:
        rng = np.random.default_rng([1234 + int(order_idx), int(seed), int(label)])
        idx = np.flatnonzero(y_pool == label)
        if len(idx) < 10:
            raise ValueError(f"{name}: class {label} has fewer than 10 development samples")
        idx = rng.permutation(idx)
        fit_end, early_count = int(0.8 * len(idx)), int(0.1 * len(idx))
        early = idx[fit_end:fit_end + early_count]
        fit = np.concatenate((idx[:fit_end], idx[fit_end + early_count:]))
        fit_parts[label], early_parts[label] = fit, early
        sizes[label] = dict(fit=len(fit), early=len(early))

    sizes_per_task = _task_sizes(len(labels), int(classes_per_task), task_sizes)
    tasks, offset = [], 0
    for k in sizes_per_task:
        incoming = order[offset:offset + k]
        offset += k
        fit = np.concatenate([fit_parts[c] for c in incoming])
        early = np.concatenate([early_parts[c] for c in incoming])
        task = Task(x_fit=X_pool[fit], y_fit=y_pool[fit],
                    x_early=X_pool[early], y_early=y_pool[early])
        tasks.append((list(incoming), task))
    info = dict(dataset=name, order=int(order_idx), seed=int(seed),
                n_classes=len(labels), n_tasks=len(tasks),
                classes_per_task=int(classes_per_task), task_sizes=sizes_per_task,
                class_order=order, development_samples=int(len(y_pool)),
                test_samples=int(len(y_test)), dev_pool=dev_pool,
                split_sizes=sizes,
                split_rule="per-class 80% fit + 10% merged into fit, 10% early stopping")
    return tasks, info


def _pool_and_test(name: str, dev_pool: str):
    """``(X_pool, y_pool, X_test, y_test)`` in ``(N, L, C)``, loading each file once."""
    if dev_pool not in ("official", "train_only"):
        raise ValueError("dev_pool must be 'official' or 'train_only'")
    if _info(name)["kind"] == "arrays":
        X_train, y_train, X_test, y_test = load_arrays(name)
    else:
        X_train, y_train, X_test, y_test = load_dataset(name)
        if dev_pool == "official":
            val = load_val_set(name)
            if val is not None:
                X_val, y_val = val
                X_train = np.concatenate([X_train, X_val], axis=0)
                y_train = np.concatenate([y_train, y_val], axis=0)
    return (_to_time_major(X_train), np.asarray(y_train, dtype=np.int64),
            _to_time_major(X_test), np.asarray(y_test, dtype=np.int64))


def build_tasks(name: str, order: int, seed: int, dev_pool: str = "official"):
    """Return ``(tasks, info)`` for one benchmark run of a registered dataset."""
    info = _info(name)
    X_pool, y_pool, X_test, y_test = _pool_and_test(name, dev_pool)
    seq = benchmark_order(name, order)
    tasks, task_info = build_tasks_from_arrays(
        X_pool, y_pool, X_test, y_test, seq, seed,
        classes_per_task=info["classes_per_task"],
        task_sizes=info.get("task_sizes"),
        name=name, dev_pool=dev_pool, order_idx=int(order),
    )
    task_info["class_space"] = "canonical 0..C-1"
    return tasks, task_info


def split_summary(name: str, order: int = 0, seed: int = 0,
                  dev_pool: str = "official") -> dict:
    _, info = build_tasks(name, order, seed, dev_pool=dev_pool)
    return {k: info[k] for k in ("dataset", "order", "seed", "n_classes", "n_tasks",
                                 "class_order", "development_samples", "dev_pool",
                                 "test_samples", "task_sizes")}
