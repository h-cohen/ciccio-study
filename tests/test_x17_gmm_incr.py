"""Spec x17_gmm_incr tests.

The per-class full-covariance GMM must be identical whether the classes are
fitted in one batch or arrive task by task in a different order: every GMM is
fitted from its own class rows only and has no shared state.
"""

from __future__ import annotations

import numpy as np

from src import x14_heads as x14
from src import x17_gmm_incr as x17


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
    head = x14.GMMHead(int(y.max()) + 1, "full", **kw)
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


def test_summary_metrics():
    a = np.full((3, 3), np.nan)
    a[0, 0] = 100.0
    a[1, :2] = [80.0, 90.0]
    a[2, :] = [70.0, 85.0, 95.0]
    out = x17.summarize(a, [100.0, 85.0, 80.0])
    assert abs(out["final_acc"] - (70 + 85 + 95) / 3) < 1e-12
    assert abs(out["pooled_acc"] - 80.0) < 1e-12
    assert abs(out["avg_inc_acc"] - (100 + 85 + 80) / 3) < 1e-12
    assert abs(out["forgetting"] - (30 + 5 + 0) / 3) < 1e-12
    assert out["per_task_final"] == [70.0, 85.0, 95.0]
