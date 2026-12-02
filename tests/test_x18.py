"""Spec x18_clean tests.

Two contracts are checked:

1. V2 MiniRocket is fitted on the task-0 fit rows only: a spy around
   ``aeon``'s ``MiniRocket.fit`` recovers which rows were passed (row index
   encoded in ``X[:, 0, 0]``) and asserts every label is a task-0 label.
2. The frozen standardiser + PCA read only task-0 rows: perturbing every
   non-task-0 fit row leaves them bit-identical.
3. The per-class GMM is order invariant: batch fitting and task-by-task
   fitting produce identical components and scores (x17 contract, re-checked
   through the x18 head factory).
"""

from __future__ import annotations

import numpy as np
import pytest

from src import x18_clean as x18


def test_frozen_stats_use_task0_fit_rows_only():
    rng = np.random.default_rng(7)
    P = rng.standard_normal((400, 24)).astype(np.float32)
    rows0 = np.arange(80)

    mean1, std1, proj1 = x18.fit_frozen_task0(P, rows0, 8, seed=0)

    Q = P.copy()
    Q[80:] = (rng.standard_normal((320, 24)) * 50.0 + 3.0).astype(np.float32)
    mean2, std2, proj2 = x18.fit_frozen_task0(Q, rows0, 8, seed=0)
    np.testing.assert_array_equal(mean1, mean2)
    np.testing.assert_array_equal(std1, std2)
    np.testing.assert_array_equal(proj1.V, proj2.V)
    np.testing.assert_array_equal(proj1.mean, proj2.mean)

    R = P.copy()
    R[:80] = (rng.standard_normal((80, 24)) + 5.0).astype(np.float32)
    mean3, _, _ = x18.fit_frozen_task0(R, rows0, 8, seed=0)
    assert not np.array_equal(mean1, mean3)


def test_v2_minirocket_fit_receives_only_task0_rows(monkeypatch):
    import aeon.transformations.collection.convolution_based as cb

    seen: dict = {}

    class SpyMiniRocket(cb.MiniRocket):
        def fit(self, X, y=None):
            arr = np.asarray(X)
            seen["rows"] = np.rint(arr[:, 0, 0]).astype(np.int64).copy()
            seen["shape"] = arr.shape
            return super().fit(X, y)

    monkeypatch.setattr(cb, "MiniRocket", SpyMiniRocket)

    rng = np.random.default_rng(3)
    n, C, L = 120, 4, 32
    X = rng.standard_normal((n, C, L)).astype(np.float32)
    X[:, 0, 0] = np.arange(n)          # encodes the original row index
    y = np.repeat([0, 1, 2, 3], [40, 20, 30, 30]).astype(np.int64)
    rows0 = np.flatnonzero(np.isin(y, [0, 1]))
    assert rows0.size == 60

    Z = x18.build_minirocket_v2(X, y, (X,), rows0, [0, 1],
                                n_kernels=84, seed=0)

    assert seen["rows"].size == rows0.size
    assert np.isin(seen["rows"], rows0).all()
    assert np.isin(y[seen["rows"]], [0, 1]).all()
    assert Z[0].shape == (n, 84) and np.isfinite(Z[0]).all()

    with pytest.raises(AssertionError):
        x18.build_minirocket_v2(X, y, (X,), np.arange(90), [0, 1],
                                n_kernels=84, seed=0)


def _blobs(n_per=120, p=10, n_classes=4, seed=21):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c in range(n_classes):
        A = rng.standard_normal((p, p)) * 0.25
        cov = A @ A.T + 0.5 * np.eye(p)
        X.append(rng.multivariate_normal(np.full(p, 1.5 * c), cov,
                                         size=n_per))
        y.append(np.full(n_per, c))
    return np.vstack(X), np.concatenate(y)


def _fit(order, X, y, **kw):
    head = x18.make_head(int(y.max()) + 1, **kw)
    for c in order:
        head.fit_class(int(c), X[y == c])
    return head


def test_full_gmm_identical_batch_vs_task_by_task():
    X, y = _blobs()
    kw = {"K": 3, "seed": 0, "max_iter": 10}
    batch = _fit([0, 1, 2, 3], X, y, **kw)
    tasks = _fit([2, 0, 3, 1], X, y, **kw)
    assert batch.fitted == tasks.fitted == [0, 1, 2, 3]
    for c in range(4):
        np.testing.assert_array_equal(batch.weights[c], tasks.weights[c])
        np.testing.assert_array_equal(batch.means[c], tasks.means[c])
        np.testing.assert_array_equal(batch.chols[c], tasks.chols[c])
        np.testing.assert_array_equal(batch.logdets[c], tasks.logdets[c])
    np.testing.assert_array_equal(batch.scores(X), tasks.scores(X))
    assert batch.state_bytes() == tasks.state_bytes()


def test_class_order_matches_protocol():
    from src.tscil_data import class_order

    for dataset, n_classes in (("grabmyo", 16), ("wisdm", 18)):
        for o in range(5):
            got = class_order(dataset, o)
            want = list(np.random.RandomState(1234 + o)
                        .permutation(n_classes))
            assert got == want
