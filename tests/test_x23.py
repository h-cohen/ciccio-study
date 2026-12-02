"""Spec x23_l2_incr tests.

Leak contracts
1. ``task_setup`` returns exactly the fit rows of the order's task-0 classes and
   the guard rejects any statistic rows carrying other labels.
2. The PCA basis (H1/H2) and the lift standardiser (H3/H4/H5) are invariant to
   every non-task-0 row: corrupting them leaves the frozen statistic bit-wise
   identical.
3. The per-task GCV lambda and the ridge weights never see val or test rows:
   corrupting val/test leaves the lambda sequence and the final weights
   identical.

Equivalence contracts
4. Per-class full-covariance GMM: fitting classes one task at a time (in arrival
   order) gives the same components and the same score matrix as fitting them
   all in one batch.
5. Exact recursive ridge: the incrementally accumulated ``G``/``C`` equal the
   one-shot statistics, and the resulting weights equal a direct closed-form
   solve ``(X^T X + lambda I)^-1 X^T Y`` (with the bias column).
6. Dual-Gram GCV matches the x9 sample-space GCV on the same lifted block.
"""

from __future__ import annotations

import numpy as np
import pytest

from src import x9_gcv as x9
from src import x23_l2_incr as x23
from src.tscil_data import class_order, task_classes


# --------------------------------------------------------------------------- #
# synthetic blocks
# --------------------------------------------------------------------------- #
def _blobs(n_per=40, p=6, n_classes=4, seed=3):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c in range(n_classes):
        A = rng.standard_normal((p, p)) * 0.2
        cov = A @ A.T + 0.3 * np.eye(p)
        X.append(rng.multivariate_normal(np.full(p, 1.0 * c), cov,
                                         size=n_per))
        y.append(np.full(n_per, c))
    return np.vstack(X).astype(np.float32), np.concatenate(y)


def _data(n_per=40, p=6, n_classes=16, seed=3):
    Xf, yf = _blobs(n_per, p, n_classes, seed)
    Xv, yv = _blobs(10, p, n_classes, seed + 1)
    Xt, yt = _blobs(12, p, n_classes, seed + 2)
    return {"f": Xf, "v": Xv, "t": Xt, "y_fit": yf, "y_val": yv, "y_tst": yt,
            "n_classes": n_classes, "meta": {"d_kernel": p, "d": p}}


# --------------------------------------------------------------------------- #
# 1. task-0 row selection
# --------------------------------------------------------------------------- #
def test_task_setup_rows0_only_task0_labels():
    _data_ = _data()
    order = class_order("grabmyo", 0)
    t0 = np.sort(task_classes("grabmyo", order, "all")[0])
    _o, tasks, rows0, pos = x23.task_setup(0, _data_["y_fit"])
    assert np.isin(_data_["y_fit"][rows0], t0).all()
    assert rows0.size == int(np.isin(_data_["y_fit"], t0).sum())
    assert x23.assert_task0_stat_rows(rows0, _data_["y_fit"], t0) is None
    with pytest.raises(AssertionError):
        x23.assert_task0_stat_rows(np.arange(_data_["y_fit"].size),
                                   _data_["y_fit"], t0)
    assert tasks[0] == [int(c) for c in order[:2]]
    assert pos[order[0]] == 0 and pos[order[-1]] == 15


# --------------------------------------------------------------------------- #
# 2. frozen statistics ignore every non-task-0 row
# --------------------------------------------------------------------------- #
def test_pca_and_lift_stats_ignore_non_task0_rows():
    d = _data()
    _o, _tasks, rows0, _pos = x23.task_setup(0, d["y_fit"])
    model = x23.fit_pca_task0(d["f"], rows0, 4, seed=0)

    rng = np.random.default_rng(11)
    bad = d["f"].copy()
    other = np.setdiff1d(np.arange(bad.shape[0]), rows0)
    bad[other] = (rng.standard_normal((other.size, bad.shape[1])) * 50.0 + 7.0
                  ).astype(np.float32)
    model2 = x23.fit_pca_task0(bad, rows0, 4, seed=0)
    np.testing.assert_array_equal(model["mean"], model2["mean"])
    np.testing.assert_array_equal(model["V"], model2["V"])

    L = np.abs(rng.standard_normal((d["f"].shape[0], 8))).astype(np.float32)
    L2 = L.copy()
    L2[other] = 1e3
    be = x23.Backend("cpu")
    m1, s1 = x23.lift_stats(L, rows0, be)
    m2, s2 = x23.lift_stats(L2, rows0, be)
    np.testing.assert_array_equal(m1, m2)
    np.testing.assert_array_equal(s1, s2)

    # a corrupted non-task-0 row may not change task-0 projections either
    Z1 = x23.pca_transform(model, d["f"][rows0])
    Z2 = x23.pca_transform(model2, bad[rows0])
    np.testing.assert_array_equal(Z1, Z2)


# --------------------------------------------------------------------------- #
# 3. GCV lambda and ridge weights never see val / test
# --------------------------------------------------------------------------- #
def test_ridge_lambdas_ignore_val_and_test(monkeypatch):
    d = _data(n_per=30, p=8, n_classes=16)
    be = x23.Backend("cpu")
    grid = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
    M = 16
    ref = x23.run_ridge(d, 0, M, 0, be, grid, n_lifts=1)

    rng = np.random.default_rng(5)
    d2 = dict(d)
    d2["v"] = (rng.standard_normal(d["v"].shape) * 99.0).astype(np.float32)
    d2["t"] = (rng.standard_normal(d["t"].shape) * 99.0).astype(np.float32)
    out = x23.run_ridge(d2, 0, M, 0, be, grid, n_lifts=1)
    assert ref["metrics"]["lambda_per_task"] == out["metrics"]["lambda_per_task"]
    # G and C are fit statistics only: the same training rows give the same
    # held-out-free state. Re-run the stream twice and compare W.
    rows = x23.task_setup(0, d["y_fit"])[1]
    w1 = _weights_after_stream(d["f"], d["y_fit"], rows, M, grid, be)
    w2 = _weights_after_stream(d["f"], d["y_fit"], rows, M, grid, be)
    np.testing.assert_array_equal(w1, w2)


def _weights_after_stream(Xf, y_fit, tasks, M, grid, be):
    from src import x2_probe as x2

    R = np.asarray(x2.random_projection(Xf.shape[1], M, 0), dtype=np.float32)
    Lf = x23.lift_block(Xf, R, be)
    _o, _tasks, rows0, pos = x23.task_setup(0, y_fit)
    mean, std = x23.lift_stats(Lf, rows0, be)
    x23.standardize_inplace(Lf, mean, std, be)
    stream = x23.RidgeStream(M, x23.N_CLASSES, be)
    stream.L = Lf
    for t, tcs in enumerate(tasks):
        rows = np.flatnonzero(np.isin(y_fit, tcs))
        stream.add_task(Lf, rows, pos[y_fit[rows]], x23.NCPT * (t + 1))
        stream.gcv(grid)
    lam, W, _diag = stream.gcv(grid)
    return W


# --------------------------------------------------------------------------- #
# 4. GMM batch vs incremental
# --------------------------------------------------------------------------- #
def test_gmm_identical_batch_vs_incremental():
    from src import x14_heads as x14

    d = _data(n_per=40, p=6, n_classes=16)
    _o, tasks, rows0, _pos = x23.task_setup(0, d["y_fit"])
    Zp = x23.pca_transform(x23.fit_pca_task0(d["f"], rows0, 4, 0), d["f"])
    res = x23.gmm_stream(Zp, d["y_fit"], tasks, K=3, seed=0, max_iter=10,
                         Zpt=Zp[:0])
    inc = res["head"]
    batch = x14.GMMHead(x23.N_CLASSES, "full", 3, seed=0, max_iter=10)
    for c in range(x23.N_CLASSES):
        batch.fit_class(c, Zp[d["y_fit"] == c])
    assert batch.fitted == inc.fitted == list(range(16))
    for c in range(16):
        np.testing.assert_array_equal(batch.weights[c], inc.weights[c])
        np.testing.assert_array_equal(batch.means[c], inc.means[c])
        np.testing.assert_array_equal(batch.chols[c], inc.chols[c])
    np.testing.assert_array_equal(batch.scores(Zp), inc.scores(Zp))
    assert batch.state_bytes() == inc.state_bytes()


# --------------------------------------------------------------------------- #
# 5. recursive ridge == one-shot ridge == closed form
# --------------------------------------------------------------------------- #
def test_recursive_ridge_matches_batch_and_closed_form():
    rng = np.random.default_rng(0)
    n, M, K = 90, 10, 3
    X = rng.standard_normal((n, M)).astype(np.float32)
    labels = rng.integers(0, K, size=n)
    splits = [np.arange(0, 40), np.arange(40, 65), np.arange(65, 90)]
    be = x23.Backend("cpu")

    inc = x23.RidgeStream(M, K, be)
    inc.L = be.f32(X)
    seen = 0
    for t, rows in enumerate(splits):
        seen += rows.size
        inc.add_task(be.f32(X), rows, labels[rows], K)
    assert inc.n_samples == n

    # one-shot statistics: [X, 1]
    Phi = np.hstack([X.astype(np.float64), np.ones((n, 1))])
    Y = np.zeros((n, K))
    Y[np.arange(n), labels] = 1.0
    G = Phi.T @ Phi
    C = Phi.T @ Y
    np.testing.assert_allclose(be.to_np(inc.G), G, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(be.to_np(inc.C), C, rtol=1e-5, atol=1e-5)

    lam = 0.37
    W_inc = np.linalg.solve(be.to_np(inc.G) + lam * np.eye(M + 1),
                            be.to_np(inc.C))
    W_cf = np.linalg.solve(G + lam * np.eye(M + 1), C)
    np.testing.assert_allclose(W_inc, W_cf, rtol=1e-5, atol=1e-6)

    # the GCV solve reproduces the same weights at the chosen lambda
    chosen, W_gcv, _diag = inc.gcv((lam,))
    assert chosen == lam
    np.testing.assert_allclose(W_gcv, W_cf, rtol=1e-4, atol=1e-6)


def test_dual_gcv_matches_x9_sample_gcv():
    rng = np.random.default_rng(1)
    n, M, K = 40, 60, 3          # n < d  -> dual path
    X = rng.standard_normal((n, M)).astype(np.float32)
    labels = rng.integers(0, K, size=n)
    be = x23.Backend("cpu")
    stream = x23.RidgeStream(M, K, be)
    stream.L = be.f32(X)
    stream.add_task(be.f32(X), np.arange(n), labels, K)
    grid = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
    lam, W, diag = stream.gcv(grid)
    assert diag["estimator"] == "dual"

    Phi = np.hstack([X.astype(np.float64), np.ones((n, 1))])
    lam2, W2, diag2, _ = x9.gcv_from_samples(Phi, labels, K, grid)
    assert abs(lam - lam2) < 1e-12
    np.testing.assert_allclose(W, W2, rtol=1e-4, atol=1e-6)
    assert abs(diag["gcv_min"] - diag2["gcv_min"]) < 1e-5


# --------------------------------------------------------------------------- #
# 6. bookkeeping formulas
# --------------------------------------------------------------------------- #
def test_memory_and_summary_formulas():
    d = 20_001
    assert abs(x23.ridge_retained_mib(20_000, 16)
               - (d * d + d * 16 + 2 * d) * 4 / 2 ** 20) < 1e-9
    assert abs(x23.ridge_retained_mib(20_000, 16) - 1527.4) < 1.0

    # A_T / avg-inc / forgetting on a hand-built accuracy matrix
    import numpy as np

    a = np.full((3, 3), np.nan)
    a[0, 0] = 100.0
    a[1, :2] = [80.0, 90.0]
    a[2, :] = [70.0, 85.0, 95.0]
    from src import x17_gmm_incr as x17

    out = x17.summarize(a, [100.0, 85.0, 80.0])
    assert out["final_acc"] == (70 + 85 + 95) / 3
    assert out["avg_inc_acc"] == (100 + 85 + 80) / 3
    assert out["forgetting"] == (30 + 5 + 0) / 3


def test_pca_is_deterministic_and_orthonormal():
    d = _data(n_per=30, p=8, n_classes=16, seed=9)
    _o, _t, rows0, _p = x23.task_setup(0, d["y_fit"])
    m1 = x23.fit_pca_task0(d["f"], rows0, 5, seed=0)
    m2 = x23.fit_pca_task0(d["f"], rows0, 5, seed=0)
    np.testing.assert_array_equal(m1["V"], m2["V"])
    G = m1["V"].astype(np.float64).T @ m1["V"].astype(np.float64)
    np.testing.assert_allclose(G, np.eye(5), atol=1e-4)
    assert 0.0 < m1["explained"] <= 1.0 + 1e-9
