"""Tests for the official TSCIL benchmark loader (src/tscil_data.py)."""

import numpy as np
import pytest

from src.tscil_data import (
    DATASETS,
    class_order,
    load_dataset,
    load_val_set,
    preset_order,
    task_classes,
    zscore_apply,
    zscore_fit,
)

# Exact official shapes: (N_train, N_val, N_test, C, L).  N_test is the benchmark
# test split (official test set for HAR/UWave; fixed 75/25 split otherwise).
EXPECTED = {
    "har": (6616, 736, 2947, 9, 128),
    "uwave": (806, 90, 3582, 3, 315),
    "dailysports": (6480, None, 2160, 45, 125),
    "wisdm": (18184, None, 6062, 3, 200),
    "grabmyo": (36120, None, 12040, 28, 128),
}


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_load_dataset_shapes_dtypes(name):
    n_train, n_val, n_test, n_ch, L = EXPECTED[name]
    n_classes = DATASETS[name]["n_classes"]
    X_train, y_train, X_test, y_test = load_dataset(name)

    assert X_train.dtype == np.float32 and X_test.dtype == np.float32
    assert X_train.shape == (n_train, n_ch, L)
    assert X_test.shape == (n_test, n_ch, L)
    assert y_train.dtype == np.int64 and y_test.dtype == np.int64
    assert y_train.shape == (n_train,) and y_test.shape == (n_test,)
    assert np.isfinite(X_train).all() and np.isfinite(X_test).all()

    # every class present on both sides, 2 classes per task by construction
    assert sorted(np.unique(y_train).tolist()) == list(range(n_classes))
    assert sorted(np.unique(y_test).tolist()) == list(range(n_classes))
    assert DATASETS[name]["classes_per_task"] == 2

    if n_val is not None:
        X_val, y_val = load_val_set(name)
        assert X_val.shape == (n_val, n_ch, L) and X_val.dtype == np.float32
        assert y_val.shape == (n_val,)
    else:
        assert load_val_set(name) is None


def test_label_counts_match_benchmark():
    # Guard against silently swapped/reordered pickles.
    counts = {}
    for name in EXPECTED:
        _, y_train, _, y_test = load_dataset(name)
        counts[name] = (np.bincount(y_train).tolist(), np.bincount(y_test).tolist())
    assert counts["har"][0][:3] == [1106, 965, 894]
    assert counts["uwave"][0][:3] == [108, 96, 96]
    assert counts["dailysports"][0][0] == 360 and counts["dailysports"][1][0] == 120
    assert min(counts["wisdm"][0]) > 500
    assert counts["grabmyo"][0][0] + counts["grabmyo"][1][0] == 3010


@pytest.mark.parametrize("name", sorted(DATASETS))
def test_class_order_is_benchmark_permutation(name):
    C = DATASETS[name]["n_classes"]
    runs = [class_order(name, run=r) for r in range(5)]
    for order in runs:
        assert sorted(order) == list(range(C))
    # seed+run reproduces the benchmark draw; distinct runs get distinct orders
    assert class_order(name, run=1, seed=1234) == class_order(name, run=0, seed=1235)
    assert len({tuple(o) for o in runs}) == 5


def test_known_orders_and_splits():
    assert class_order("uwave", run=0) == [2, 1, 6, 0, 4, 5, 3, 7]
    assert class_order("har", run=0) == [2, 1, 5, 0, 4, 3]
    assert preset_order("uwave") == [0, 2, 1, 3, 4, 6, 5, 7]

    order = class_order("uwave", run=0)
    assert task_classes("uwave", order, "all") == [[2, 1], [6, 0], [4, 5], [3, 7]]
    assert task_classes("uwave", order, "exp") == task_classes("uwave", order, "all")

    order = class_order("dailysports", run=0)
    assert len(task_classes("dailysports", order, "val")) == 3
    assert len(task_classes("dailysports", order, "exp")) == 6
    flat = [c for t in task_classes("dailysports", order, "all") for c in t]
    assert flat == order

    with pytest.raises(ValueError):
        task_classes("har", [0, 0, 1, 2, 3, 4])


def test_zscore_convention():
    X_train, _, X_test, _ = load_dataset("har")
    mean, std = zscore_fit(X_train)
    assert mean.shape == (X_train.shape[1],) and std.shape == mean.shape
    Xn = zscore_apply(X_train, mean, std)
    assert np.allclose(Xn.mean(axis=(0, 2)), 0, atol=1e-5)
    assert np.allclose(Xn.std(axis=(0, 2)), 1, atol=2e-3)
    # frozen stats, applied unchanged to test
    Xt = zscore_apply(X_test, mean, std)
    assert Xt.dtype == np.float32 and Xt.shape == X_test.shape
