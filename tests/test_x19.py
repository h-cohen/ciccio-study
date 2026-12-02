"""Spec x19_calibration tests.

Leak contracts:
1. Task-0 row selection returns only rows whose labels are task-0 classes.
2. Every calibration (C1/C2/C3) and every frozen statistic (standardiser +
   PCA) receives task-0 fit rows only; non-task-0 labels raise.
3. C4 calibration reads zero GrabMyo rows and states its external sources.
4. The L1 MiniRocket ``fit`` receives exactly the task-0 fit rows.
5. Per-class heads are order invariant: batch vs task-by-task fitting gives
   identical components/scores for the GMM and the MLP autoencoder.
"""

from __future__ import annotations

import numpy as np
import pytest

from src import x19_calibration as x19
from src.tscil_data import class_order, task_classes


def _task0():
    order = class_order("grabmyo", 0)
    t0 = np.sort(task_classes("grabmyo", order, "all")[0])
    return order, t0


def test_task0_rows_carry_only_task0_labels():
    _order, t0 = _task0()
    other = [c for c in range(16) if c not in t0]
    y = np.repeat(np.asarray(list(t0) + other[:2], dtype=np.int64), 5)
    rows, got, _o, _t = x19.task0_rows_and_classes(y, "grabmyo", 0)
    np.testing.assert_array_equal(got, t0)
    assert rows.size == 10
    assert np.isin(y[rows], t0).all()
    assert not np.isin(y[rows], other).any()


def test_frozen_stats_use_task0_fit_rows_only():
    rng = np.random.default_rng(7)
    P = rng.standard_normal((400, 24)).astype(np.float32)
    y = np.repeat(np.arange(4, dtype=np.int64), 100)
    rows0 = np.flatnonzero(y < 2)

    mean1, std1, proj1 = x19.fit_task0_stats(P, rows0, y, [0, 1], 8, seed=0)
    Q = P.copy()
    Q[200:] = (rng.standard_normal((200, 24)) * 50.0 + 3.0).astype(np.float32)
    mean2, std2, proj2 = x19.fit_task0_stats(Q, rows0, y, [0, 1], 8, seed=0)
    np.testing.assert_array_equal(mean1, mean2)
    np.testing.assert_array_equal(std1, std2)
    np.testing.assert_array_equal(proj1.V, proj2.V)
    np.testing.assert_array_equal(proj1.mean, proj2.mean)

    bad_rows = np.arange(400)          # contains labels 2 and 3
    with pytest.raises(AssertionError):
        x19.fit_task0_stats(P, bad_rows, y, [0, 1], 8, seed=0)


def test_calibration_rejects_non_task0_labels():
    _order, t0 = _task0()
    other = [c for c in range(16) if c not in t0][0]
    rng = np.random.default_rng(11)
    A = rng.standard_normal((20, 84, 32)).astype(np.float32)
    _tr, params = x19.mini_params(A.shape, n_kernels=84, seed=0)
    bad = np.array([t0[0], other] * 10, dtype=np.int64)
    for scheme in ("C1", "C2", "C3"):
        with pytest.raises(AssertionError):
            x19.calibrate_biases(params, A, scheme, 0, y_cal=bad,
                                 task0_classes=t0)
    good = np.array([t0[0], t0[1]] * 10, dtype=np.int64)
    b = x19.calibrate_biases(params, A, "C2", 0, y_cal=good,
                             task0_classes=t0)
    assert b.shape == (84,) and np.isfinite(b).all()


def test_c4_reads_zero_grabmyo_rows():
    calls = []

    def fake_loader(name):
        calls.append(name)
        assert name != "grabmyo"
        channels = {"har": 9, "wisdm": 3}[name]
        length = {"har": 128, "wisdm": 200}[name]
        X = np.random.default_rng(0).standard_normal(
            (4, channels, length)).astype(np.float32)
        y = np.zeros(4, dtype=np.int64)
        return X, y, X, y

    with pytest.raises(AssertionError):
        x19.external_calibration(("grabmyo", "har"), loader=fake_loader)
    assert "grabmyo" not in calls

    A28, srcs = x19.external_calibration(("har", "wisdm"), per_dataset=3,
                                         loader=fake_loader)
    assert srcs == ["har", "wisdm"]
    assert "grabmyo" not in calls and A28.shape[1:] == (28, 128)

    from src import x4_grabmyo as x4

    A84 = x4.emg_channels(A28)
    _tr, params = x19.mini_params(A84.shape, n_kernels=84, seed=0)
    b = x19.calibrate_biases(params, A84, "C4", 0, y_cal=None,
                             external_datasets=srcs)
    assert b.shape == (84,) and np.isfinite(b).all()
    with pytest.raises(AssertionError):
        x19.calibrate_biases(params, A84, "C4", 0, y_cal=None,
                            external_datasets=("grabmyo",))


def test_l1_minirocket_fit_receives_only_task0_rows(monkeypatch):
    import aeon.transformations.collection.convolution_based as cb

    seen: dict = {}

    class SpyMiniRocket(cb.MiniRocket):
        def fit(self, X, y=None):
            arr = np.asarray(X)
            seen["rows"] = np.rint(arr[:, 0, 0]).astype(np.int64).copy()
            seen["n"] = arr.shape[0]
            return super().fit(X, y)

    monkeypatch.setattr(cb, "MiniRocket", SpyMiniRocket)

    _order, t0 = _task0()
    rng = np.random.default_rng(3)
    n = 80
    y = rng.choice(t0, size=n).astype(np.int64)
    X = np.zeros((n, 28, 32), dtype=np.float32)
    A = [np.zeros((n, 84, 32), dtype=np.float32) for _ in range(3)]
    A[0][:, 0, 0] = np.arange(n)       # encodes the original row index
    extras = [np.zeros((n, 3), dtype=np.float32) for _ in range(3)]
    blocks = {"y_fit": y, "y_val": y[:5], "y_tst": y[:5]}
    K, _meta = x19.build_variant_kernels(
        blocks, (A[0], A[1], A[2]), extras, "L1", 0, threads=1, dry=True)
    rows, _t0, _o, _t = x19.task0_rows_and_classes(y, "grabmyo", 0)
    assert seen["n"] == rows.size
    assert np.isin(seen["rows"], rows).all()
    assert np.isin(y[seen["rows"]], t0).all()
    assert K[0].shape[0] == n and np.isfinite(K[0]).all()


def _blobs(n_per=90, p=8, n_classes=4, seed=21):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c in range(n_classes):
        A = rng.standard_normal((p, p)) * 0.25
        cov = A @ A.T + 0.5 * np.eye(p)
        X.append(rng.multivariate_normal(np.full(p, 1.5 * c), cov, size=n_per))
        y.append(np.full(n_per, c))
    return np.vstack(X), np.concatenate(y)


def test_gmm_batch_equals_task_by_task():
    X, y = _blobs()

    def fit(order):
        head = x19.PerClassGMM(4, K=3, seed=0, max_iter=10)
        for c in order:
            head.fit_class(int(c), X[y == c], y[y == c])
        return head

    batch = fit([0, 1, 2, 3])
    tasks = fit([2, 0, 3, 1])
    assert batch.fitted == tasks.fitted == [0, 1, 2, 3]
    for c in range(4):
        np.testing.assert_array_equal(batch.head.weights[c],
                                      tasks.head.weights[c])
        np.testing.assert_array_equal(batch.head.means[c],
                                      tasks.head.means[c])
        np.testing.assert_array_equal(batch.head.chols[c],
                                      tasks.head.chols[c])
    np.testing.assert_array_equal(batch.scores(X), tasks.scores(X))


def test_ae_batch_equals_task_by_task():
    X, y = _blobs(n_per=40, p=6, n_classes=3, seed=5)

    def fit(order):
        head = x19.PerClassAE(3, d=6, seed=0, device="cpu", hidden=4,
                              latent=2, epochs=3, patience=2, batch=8)
        for c in order:
            head.fit_class(int(c), X[y == c], y[y == c])
        return head

    batch = fit([0, 1, 2])
    tasks = fit([2, 0, 1])
    assert batch.fitted == tasks.fitted == [0, 1, 2]
    np.testing.assert_allclose(batch.scores(X), tasks.scores(X),
                               rtol=0.0, atol=1e-6)
    assert batch.state_bytes() == tasks.state_bytes()
