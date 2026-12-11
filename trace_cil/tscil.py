"""TSCIL data, class orders and per-class 80/10/10 development splits.

Wraps :mod:`src.tscil_data` (the benchmark loader already used elsewhere in
this repository) and reproduces the partition rule of the TRACE paper (§4.1)
and of the authors' release (``TraceConfig``/``build_tasks``):

    each class of the development pool -> seeded permutation ->
    80% fitting + 10% (second hold-out) merged for fitting, 10% early stopping

The official TSCIL test split is loaded separately and is used for evaluation
only; no statistic here is derived from it.

Everything is seeded: the class order follows the benchmark
(``np.random.RandomState(1234 + order).permutation(C)``) and the per-class
partition uses ``np.random.default_rng([1234 + order, seed, label])``.  The
vendored release instead draws an *unseeded* permutation
(``np.random.default_rng()``), so our splits are reproducible while theirs are
not; sample counts and the 80/10/10 rule are identical.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # ``src`` is a namespace package at repo root
    sys.path.insert(0, str(_REPO_ROOT))

from src.tscil_data import DATASETS, class_order, load_dataset, load_val_set  # noqa: E402

from .official import Task  # noqa: E402

__all__ = [
    "DATASETS",
    "benchmark_order",
    "build_tasks",
    "classes_per_task",
    "development_pool",
    "evaluation_split",
    "split_summary",
]


def classes_per_task(name: str) -> int:
    return int(DATASETS[name]["classes_per_task"])


def benchmark_order(name: str, order: int) -> list[int]:
    """Class arrival order for run ``order`` (benchmark draw, seed 1234)."""
    return class_order(name, run=int(order), seed=1234)


def _to_time_major(X: np.ndarray) -> np.ndarray:
    """``(N, C, L)`` -> ``(N, L, C)``: the vendored CNN expects [samples, time, channels]."""
    return np.ascontiguousarray(np.transpose(np.asarray(X, dtype=np.float32), (0, 2, 1)))


def development_pool(name: str):
    """Development data: official train split (+ official val pool if shipped).

    HAR and UWave ship a separate ``x_val`` development pool; the authors'
    release pools it with ``x_train`` before repartitioning, and so do we.
    DailySports/WISDM/GrabMyo ship no val pool.

    Returns ``(X, y)`` with ``X`` float32 ``(N, L, C)`` and ``y`` int64.
    """
    X_train, y_train, _, _ = load_dataset(name)
    val = load_val_set(name)
    if val is not None:
        X_val, y_val = val
        X_train = np.concatenate([X_train, X_val], axis=0)
        y_train = np.concatenate([y_train, y_val], axis=0)
    return _to_time_major(X_train), np.asarray(y_train, dtype=np.int64)


def evaluation_split(name: str):
    """Official test split, for evaluation only. ``(X, y)`` with ``X`` ``(N, L, C)``."""
    _, _, X_test, y_test = load_dataset(name)
    return _to_time_major(X_test), np.asarray(y_test, dtype=np.int64)


def build_tasks(name: str, order: int, seed: int):
    """Return ``(tasks, info)`` for one benchmark run.

    ``tasks`` are ``(classes, Task)`` pairs as expected by
    :meth:`trace_cil.official.TRACE.fit_task`; ``info`` records the split.
    """
    X, y = development_pool(name)
    labels = sorted(set(y.tolist()))
    if sorted(benchmark_order(name, order)) != labels:
        raise AssertionError("class order must permute all development classes")

    fit_parts, early_parts, sizes = {}, {}, {}
    for label in labels:
        rng = np.random.default_rng([1234 + int(order), int(seed), int(label)])
        idx = np.flatnonzero(y == label)
        if len(idx) < 10:
            raise ValueError(f"{name}: class {label} has fewer than 10 development samples")
        idx = rng.permutation(idx)
        fit_end, early_count = int(0.8 * len(idx)), int(0.1 * len(idx))
        early = idx[fit_end:fit_end + early_count]
        fit = np.concatenate((idx[:fit_end], idx[fit_end + early_count:]))
        fit_parts[label], early_parts[label] = fit, early
        sizes[label] = dict(fit=len(fit), early=len(early))

    k = classes_per_task(name)
    seq = benchmark_order(name, order)
    tasks = []
    for start in range(0, len(seq), k):
        incoming = seq[start:start + k]
        fit = np.concatenate([fit_parts[c] for c in incoming])
        early = np.concatenate([early_parts[c] for c in incoming])
        task = Task(x_fit=X[fit], y_fit=y[fit], x_early=X[early], y_early=y[early])
        tasks.append((list(incoming), task))
    info = dict(dataset=name, order=int(order), seed=int(seed), n_classes=len(labels),
                n_tasks=len(tasks), classes_per_task=k, class_order=seq,
                development_samples=int(len(y)), split_sizes=sizes,
                split_rule="per-class 80% fit + 10% merged into fit, 10% early stopping")
    return tasks, info


def split_summary(name: str, order: int = 0, seed: int = 0) -> dict:
    _, info = build_tasks(name, order, seed)
    return {k: info[k] for k in ("dataset", "order", "seed", "n_classes", "n_tasks",
                                 "class_order", "development_samples")}
