"""Spec x14_nonlinear_heads tests (TDD).

H1: the class-subspace residual must be exactly zero for points that lie in the
fitted class subspace, and the argmin score must identify the right class.
Order invariance: every per-class model (H1 subspace, H2 prototypes, H3 GMM)
must be bit-identical whether the classes are fitted all at once or arrive
task by task in a different order -- per-class statistics are computed once,
from that class's rows only.
H2: k-means++ / Lloyd is deterministic given the seed.
"""

from __future__ import annotations

import numpy as np

from src import x14_heads as x14


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _subspace_class(n, p, r, mu_scale, seed):
    """Rows lying exactly in an r-dim affine subspace of R^p."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((p, r)))
    B = Q[:, :r]
    S = rng.standard_normal((n, r)) * rng.uniform(0.5, 2.0, size=(1, r))
    mu = mu_scale * rng.standard_normal(p)
    return mu + S @ B.T, mu, B


def _blobs(n_per=120, p=12, n_classes=3, seed=0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c in range(n_classes):
        A = rng.standard_normal((p, p)) * 0.2
        cov = A @ A.T + 0.4 * np.eye(p)
        X.append(rng.multivariate_normal(np.full(p, 2.0 * c), cov, size=n_per))
        y.append(np.full(n_per, c))
    return np.vstack(X), np.concatenate(y)


# --------------------------------------------------------------------------- #
# H1: residual is zero on the class subspace
# --------------------------------------------------------------------------- #
def test_h1_residual_zero_in_class_subspace():
    p, r, n = 30, 4, 200
    X, mu, B = _subspace_class(n, p, r, mu_scale=1.0, seed=1)

    head = x14.SubspaceHead(n_classes=1, r=r)
    head.fit_class(0, X)

    # fitted basis spans the same subspace (up to sign / rotation)
    assert head.U[0].shape == (p, r)
    proj = head.U[0] @ head.U[0].T
    ref = B @ B.T
    np.testing.assert_allclose(proj, ref, atol=1e-8)

    # residual is exactly the squared distance to the class subspace -> 0
    resid = head.residuals(X)
    assert resid.shape == (n, 1)
    assert np.abs(resid[:, 0]).max() < 1e-9 * max(1.0, np.abs(X).max() ** 2)

    # points outside the subspace get a strictly positive residual
    rng = np.random.default_rng(2)
    off = X[:5] + 0.5 * rng.standard_normal((5, p))
    assert (head.residuals(off)[:, 0] > 1e-6).all()


def test_h1_scores_pick_the_right_class():
    X0, _, _ = _subspace_class(150, 24, 3, 1.0, seed=3)
    X1, _, _ = _subspace_class(150, 24, 3, 1.0, seed=4)
    head = x14.SubspaceHead(n_classes=2, r=3)
    head.fit_class(0, X0)
    head.fit_class(1, X1)
    s = head.scores(np.vstack([X0[:10], X1[:10]]))
    assert s.shape == (20, 2)
    assert np.array_equal(s.argmax(1), np.r_[np.zeros(10, int), np.ones(10, int)])
    # score = -residual (higher is better)
    np.testing.assert_allclose(s[:, 0], -head.residuals(np.vstack([X0[:10],
                                                                  X1[:10]]))[:, 0])


def test_h1_r_is_capped_at_rank():
    X, _, _ = _subspace_class(60, 10, 3, 1.0, seed=5)
    head = x14.SubspaceHead(n_classes=1, r=64)   # r > p and r > rank
    head.fit_class(0, X)
    assert head.U[0].shape == (10, 10)


# --------------------------------------------------------------------------- #
# order invariance: one batch vs across tasks
# --------------------------------------------------------------------------- #
def _fit_order(cls, X, y, order, **kw):
    head = cls(n_classes=int(y.max()) + 1, **kw)
    for c in order:
        head.fit_class(c, X[y == c])
    return head


def test_h1_per_class_models_identical_across_task_orders():
    X, y = _blobs(seed=6)
    a = _fit_order(x14.SubspaceHead, X, y, [0, 1, 2], r=3)
    b = _fit_order(x14.SubspaceHead, X, y, [2, 0, 1], r=3)
    for c in range(3):
        np.testing.assert_array_equal(a.mu[c], b.mu[c])
        np.testing.assert_array_equal(a.U[c], b.U[c])
    np.testing.assert_array_equal(a.scores(X), b.scores(X))


def test_h2_per_class_models_identical_across_task_orders():
    X, y = _blobs(seed=7)
    a = _fit_order(x14.PrototypeHead, X, y, [0, 1, 2], kind="euclid", k=4, seed=0)
    b = _fit_order(x14.PrototypeHead, X, y, [1, 2, 0], kind="euclid", k=4, seed=0)
    for c in range(3):
        np.testing.assert_array_equal(a.centers[c], b.centers[c])
    np.testing.assert_array_equal(a.scores(X), b.scores(X))


def test_h3_per_class_models_identical_across_task_orders():
    X, y = _blobs(n_per=100, seed=8)
    a = _fit_order(x14.GMMHead, X, y, [0, 1, 2], kind="diag", K=3, seed=0)
    b = _fit_order(x14.GMMHead, X, y, [2, 1, 0], kind="diag", K=3, seed=0)
    for c in range(3):
        np.testing.assert_array_equal(a.means[c], b.means[c])
        np.testing.assert_array_equal(a.weights[c], b.weights[c])
        np.testing.assert_array_equal(a.vars[c], b.vars[c])
    np.testing.assert_array_equal(a.scores(X), b.scores(X))


def test_stats_accumulator_batch_vs_chunks():
    """ClassStats-style additive moments: same result one batch vs chunks."""
    X, y = _blobs(seed=9)
    Xc = X[y == 1]
    one = x14.AdditiveStats(X.shape[1]).add(Xc)
    parts = np.array_split(np.arange(Xc.shape[0]), 4)
    many = x14.AdditiveStats(X.shape[1])
    for p in parts:
        many.add(Xc[p])
    np.testing.assert_allclose(one.mean, many.mean, atol=1e-12)
    np.testing.assert_allclose(one.cov, many.cov, atol=1e-12)


# --------------------------------------------------------------------------- #
# H2: k-means deterministic with seed
# --------------------------------------------------------------------------- #
def test_kmeans_deterministic_with_seed():
    rng = np.random.default_rng(10)
    X = rng.standard_normal((500, 8))
    c1, l1, i1 = x14.kmeans(X, k=7, seed=123, max_iter=100)
    c2, l2, i2 = x14.kmeans(X, k=7, seed=123, max_iter=100)
    np.testing.assert_array_equal(c1, c2)
    np.testing.assert_array_equal(l1, l2)
    assert i1 == i2

    c3, _, _ = x14.kmeans(X, k=7, seed=124, max_iter=100)
    assert not np.array_equal(c1, c3)


def test_kmeans_scores_are_nearest_centroid():
    rng = np.random.default_rng(11)
    X = rng.standard_normal((300, 5))
    head = x14.PrototypeHead(n_classes=2, kind="euclid", k=3, seed=0)
    head.fit_class(0, X)
    head.fit_class(1, X + 10.0)
    s = head.scores(X)
    assert np.array_equal(s.argmax(1), np.zeros(X.shape[0], int))
    d = ((X[:, None, :] - head.centers[0][None]) ** 2).sum(-1).min(1)
    np.testing.assert_allclose(s[:, 0], -d, atol=1e-9)


# --------------------------------------------------------------------------- #
# H3 sanity
# --------------------------------------------------------------------------- #
def test_gmm_separates_blobs_and_scores_finite():
    X, y = _blobs(n_per=150, seed=12)
    for kind in ("diag", "full"):
        head = _fit_order(x14.GMMHead, X, y, [0, 1, 2], kind=kind, K=2, seed=0)
        s = head.scores(X)
        assert s.shape == (X.shape[0], 3) and np.isfinite(s).all()
        assert (s.argmax(1) == y).mean() > 0.95, kind


# --------------------------------------------------------------------------- #
# projections / fusion plumbing
# --------------------------------------------------------------------------- #
def test_random_projector_is_data_free_and_linear():
    rng = np.random.default_rng(13)
    X = rng.standard_normal((40, 16))
    proj = x14.Projector(kind="rnd", p=5, seed=3)
    proj.fit(X[:7])                      # ignored by the random projection
    A = proj.transform(X)
    B = X @ x14.x2.random_projection(16, 5, 3)
    np.testing.assert_allclose(A, B, atol=1e-6)


def test_fuse_scores_selects_weight_on_val():
    rng = np.random.default_rng(14)
    n, C = 200, 3
    y = rng.integers(0, C, size=n)
    good = np.eye(C)[y] + 0.01 * rng.standard_normal((n, C))
    bad = rng.standard_normal((n, C))
    out = x14.fuse_scores(good, good, [bad], [bad], y, y,
                          w_grid=np.linspace(0, 1, 5))
    assert out["w"] >= 0.5
    assert out["val_acc"] == 100.0
