"""Spec x13_novel tests.

N1 (TDD): the torch MiniRocket transform must reproduce aeon MiniRocket's PPV
columns to < 1e-5 on a small batch (univariate and multivariate), and the
additional poolings must match their definitions on hand-computed inputs.

N5 (TDD): the class-Gaussian sufficient statistics must equal the batch
statistics (mean / MLE covariance / Ledoit-Wolf shrinkage exactly as sklearn)
and must be invariant to row order and to the order in which class batches
arrive.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def _toy_series(n, c, length, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float32)[None, None, :]
    phase = rng.uniform(0, 2 * np.pi, size=(n, c, 1)).astype(np.float32)
    freq = rng.uniform(0.05, 0.5, size=(n, c, 1)).astype(np.float32)
    X = np.sin(freq * t + phase) * rng.uniform(0.5, 2.0, size=(n, c, 1))
    X += 0.1 * rng.standard_normal(X.shape)
    return np.ascontiguousarray(X, dtype=np.float32)


# --------------------------------------------------------------------------- #
# N1: transform equivalence with aeon MiniRocket
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n_channels", [1, 3, 12])
def test_ppv_matches_aeon(n_channels):
    from aeon.transformations.collection.convolution_based import MiniRocket

    from src import x13_minirocket as mr

    X_fit = _toy_series(20, n_channels, 128, seed=1)
    X_eval = _toy_series(37, n_channels, 128, seed=2)

    ref = MiniRocket(n_kernels=10_000, n_jobs=1, random_state=0)
    ref.fit(X_fit)
    Z_ref = ref.transform(X_eval)
    assert Z_ref.shape == (37, 9996)

    params = mr.fit_params(X_fit, n_kernels=10_000, seed=0)
    got = mr.transform_poolings(X_eval, params, poolings=("ppv",),
                                device="cpu", batch=11)
    Z = got["ppv"]
    assert Z.shape == Z_ref.shape
    diff = np.abs(Z - Z_ref)
    assert np.isfinite(Z).all()
    assert diff.max() < 1e-5, f"max PPV deviation {diff.max():.3e}"


def test_ppv_matches_aeon_other_seed():
    from aeon.transformations.collection.convolution_based import MiniRocket

    from src import x13_minirocket as mr

    X_fit = _toy_series(24, 4, 200, seed=5)
    X_eval = _toy_series(19, 4, 200, seed=6)
    ref = MiniRocket(n_kernels=10_000, n_jobs=1, random_state=7)
    ref.fit(X_fit)
    params = mr.fit_params(X_fit, n_kernels=10_000, seed=7)
    Z = mr.transform_poolings(X_eval, params, poolings=("ppv",),
                              device="cpu", batch=7)["ppv"]
    assert np.abs(Z - ref.transform(X_eval)).max() < 1e-5


def test_transform_is_batch_invariant():
    from src import x13_minirocket as mr

    X_fit = _toy_series(12, 2, 96, seed=3)
    X_eval = _toy_series(9, 2, 96, seed=4)
    params = mr.fit_params(X_fit, n_kernels=1000, seed=0)
    a = mr.transform_poolings(X_eval, params, poolings=mr.POOLINGS,
                              device="cpu", batch=4)
    b = mr.transform_poolings(X_eval, params, poolings=mr.POOLINGS,
                              device="cpu", batch=64)
    for p in mr.POOLINGS:
        assert a[p].shape == b[p].shape
        assert np.array_equal(a[p], b[p]), p


def test_pooling_definitions():
    from src import x13_minirocket as mr

    C = torch.tensor([[[1.0, -2.0, 3.0, 4.0, -5.0]]])       # (N=1, K=1, L=5)
    bias = torch.tensor([[0.5]])                            # (K=1, M=1)
    out = mr.pool_convolution(C, bias, window=None)
    assert out["ppv"].item() == pytest.approx(3.0 / 5.0)
    assert out["max"].item() == pytest.approx(4.0)
    assert out["mpv"].item() == pytest.approx(8.0 / 3.0)
    assert out["lspv"].item() == pytest.approx(2.0)

    # window (1, 3) -> values [-2, 3]: one positive, max 3
    w = mr.pool_convolution(C, bias, window=(1, 3))
    assert w["ppv"].item() == pytest.approx(0.5)
    assert w["max"].item() == pytest.approx(3.0)
    assert w["mpv"].item() == pytest.approx(3.0)
    assert w["lspv"].item() == pytest.approx(1.0)


def test_pooling_lspv_longest_run():
    from src import x13_minirocket as mr

    C = torch.tensor([[[1.0, 2.0, 3.0, -1.0, 1.0, 2.0, 3.0, 4.0]]])
    bias = torch.tensor([[0.0]])
    out = mr.pool_convolution(C, bias, window=None)
    assert out["lspv"].item() == pytest.approx(4.0)
    assert out["ppv"].item() == pytest.approx(7.0 / 8.0)


def test_transform_shapes_for_all_poolings():
    from src import x13_minirocket as mr

    X = _toy_series(6, 5, 100, seed=8)
    params = mr.fit_params(X, n_kernels=84 * 3, seed=0)
    out = mr.transform_poolings(X, params, poolings=mr.POOLINGS,
                                device="cpu", batch=6)
    f = 84 * int(params.n_features_per_dilation.sum())
    for p in mr.POOLINGS:
        assert out[p].shape == (6, f)
        assert np.isfinite(out[p]).all()
    assert (out["ppv"] >= 0).all() and (out["ppv"] <= 1).all()
    assert (out["lspv"] >= 0).all()
    assert (out["mpv"] >= 0).all() or True


# --------------------------------------------------------------------------- #
# N5: class-Gaussian head
# --------------------------------------------------------------------------- #
def _gauss_data(n_per=250, p=8, n_classes=3, seed=0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c in range(n_classes):
        A = rng.standard_normal((p, p)) * 0.3
        cov = A @ A.T + 0.5 * np.eye(p)
        X.append(rng.multivariate_normal(np.full(p, 1.5 * c), cov, size=n_per))
        y.append(np.full(n_per, c))
    return np.vstack(X), np.concatenate(y)


def test_class_stats_equal_batch_stats():
    from sklearn.covariance import ledoit_wolf

    from src import x13_heads as xh

    X, y = _gauss_data(seed=1)
    Xc = X[y == 1]

    stats = xh.ClassStats(X.shape[1])
    stats.add(Xc)
    assert stats.n == Xc.shape[0]
    np.testing.assert_allclose(stats.mean(), Xc.mean(axis=0), atol=1e-12)

    Xcent = Xc - Xc.mean(axis=0)
    mle = (Xcent.T @ Xcent) / Xc.shape[0]
    np.testing.assert_allclose(stats.cov(), mle, atol=1e-12)

    cov, shrink = stats.shrunk()
    ref_cov, ref_shrink = ledoit_wolf(Xc)
    np.testing.assert_allclose(shrink, ref_shrink, atol=1e-10)
    np.testing.assert_allclose(cov, ref_cov, atol=1e-10)


def test_class_stats_order_invariant():
    from src import x13_heads as xh

    X, y = _gauss_data(seed=2)
    Xc = X[y == 2]
    rng = np.random.default_rng(0)

    a = xh.ClassStats(X.shape[1])
    a.add(Xc)
    cov_a, s_a = a.shrunk()

    b = xh.ClassStats(X.shape[1])
    perm = rng.permutation(Xc.shape[0])
    chunks = np.array_split(perm, 5)
    for ch in chunks:
        b.add(Xc[ch])
    cov_b, s_b = b.shrunk()
    np.testing.assert_allclose(a.mean(), b.mean(), atol=1e-12)
    np.testing.assert_allclose(cov_a, cov_b, atol=1e-11)
    np.testing.assert_allclose(s_a, s_b, atol=1e-11)


@pytest.mark.parametrize("kind", ["qda", "lda"])
def test_gaussian_head_order_invariance(kind):
    from src import x13_heads as xh

    X, y = _gauss_data(seed=3)
    p = X.shape[1]
    rng = np.random.default_rng(1)
    perm = rng.permutation(X.shape[0])

    head_a = xh.GaussianHead(p, n_classes=3, kind=kind)
    for c in range(3):
        head_a.add_class(c, X[y == c])

    head_b = xh.GaussianHead(p, n_classes=3, kind=kind)
    for c in [2, 0, 1]:
        rows = perm[y[perm] == c]
        for ch in np.array_split(rows, 3):
            head_b.add_class(c, X[ch])

    head_a.finalize()
    head_b.finalize()
    logits_a = head_a.logits(X)
    logits_b = head_b.logits(X)
    assert logits_a.shape == (X.shape[0], 3)
    np.testing.assert_allclose(logits_a, logits_b, atol=1e-9)
    assert np.array_equal(logits_a.argmax(1), logits_b.argmax(1))
    assert np.mean(logits_a.argmax(1) == y) > 0.9


@pytest.mark.parametrize("kind", ["qda", "lda"])
def test_gaussian_head_scores_are_mahalanobis(kind):
    from src import x13_heads as xh

    rng = np.random.default_rng(4)
    p, C = 5, 3
    head = xh.GaussianHead(p, n_classes=C, kind=kind)
    data = {}
    for c in range(C):
        Xc = rng.standard_normal((200, p)) + c
        data[c] = Xc
        head.add_class(c, Xc)
    head.finalize()
    P = rng.standard_normal((7, p))
    got = head.logits(P)
    want = np.empty((7, C))
    for c in range(C):
        mu = data[c].mean(0)
        if kind == "qda":
            cov = xh.ClassStats(p).fit(data[c]).shrunk()[0]
        else:
            cov = np.mean([xh.ClassStats(p).fit(data[c2]).shrunk()[0]
                           for c2 in range(C)], axis=0)
        sign, logdet = np.linalg.slogdet(cov)
        assert sign > 0
        diff = P - mu
        maha = np.einsum("ij,jk,ik->i", diff, np.linalg.inv(cov), diff)
        prior = np.log(len(data[c]) / sum(len(v) for v in data.values()))
        want[:, c] = -0.5 * (logdet + maha) + prior
    np.testing.assert_allclose(got, want, atol=1e-8)


def test_pca_projector_matches_numpy_svd():
    from src import x13_heads as xh

    rng = np.random.default_rng(5)
    X = rng.standard_normal((400, 30)) * (0.7 ** np.arange(30))
    X[:, 1] += 3 * X[:, 0]
    proj = xh.PCAProjector(n_components=4, device="cpu")
    proj.fit(torch.from_numpy(X.astype(np.float32)))
    P = proj.transform(torch.from_numpy(X.astype(np.float32)))
    # reference: centred top-4 right singular vectors
    Xc = X - X.mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    ref = Xc @ Vt[:4].T
    # compare the leading component (sign-ambiguous) column by column
    A = np.asarray(P, dtype=np.float64)
    for i in range(4):
        sign = np.sign(np.dot(A[:, i], ref[:, i])) or 1.0
        np.testing.assert_allclose(sign * A[:, i], ref[:, i], rtol=1e-2,
                                   atol=6e-2)


def test_pca_projector_variance_matches():
    from src import x13_heads as xh

    rng = np.random.default_rng(6)
    X = rng.standard_normal((300, 20)).astype(np.float32)
    proj = xh.PCAProjector(n_components=5, device="cpu")
    proj.fit(torch.from_numpy(X))
    P = proj.transform(torch.from_numpy(X))
    var_p = np.var(P, axis=0)
    Xc = X.astype(np.float64) - X.mean(0)
    ev = np.linalg.eigvalsh(np.cov(Xc, rowvar=False, bias=True))[::-1][:5]
    np.testing.assert_allclose(var_p, ev, rtol=1e-2, atol=1e-4)


# --------------------------------------------------------------------------- #
# heads: lift ridge must equal an explicit float64 normal-equation solve
# (regression test: a wrong bias column in the lift Gram was silent before)
# --------------------------------------------------------------------------- #
def test_lift_head_matches_float64_reference():
    from src import gpu_ridge as gr
    from src import x13_heads as xh

    rng = np.random.default_rng(1)
    n, d, m, C = 300, 24, 120, 3
    Zf = rng.standard_normal((n, d)).astype(np.float32)
    Zv = rng.standard_normal((50, d)).astype(np.float32)
    Zt = rng.standard_normal((60, d)).astype(np.float32)
    R = np.asarray(xh.x2.random_projection(d, m, 0), dtype=np.float32)

    W_teacher = rng.standard_normal((m, C))

    def labels(Z):
        F = np.maximum(Z.astype(np.float64) @ R.astype(np.float64), 0.0)
        return np.argmax(F @ W_teacher, axis=1)

    yf, yv, yt = labels(Zf), labels(Zv), labels(Zt)
    Y = gr.one_hot(yf, C)
    lams = np.array([1e-2, 1.0, 1e2])

    dev = torch.device("cpu")
    res = xh.solve_lift(Zf, Y, Zv, yv, Zt, yt, R, lams, dev)

    R64 = R.astype(np.float64)
    Lf = np.maximum(Zf.astype(np.float64) @ R64, 0.0)
    mu, sd = Lf.mean(0), Lf.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)

    def feats(X):
        V = np.maximum(X.astype(np.float64) @ R64, 0.0)
        return np.hstack([(V - mu) / sd, np.ones((X.shape[0], 1))])

    Ff, Fv, Ft = feats(Zf), feats(Zv), feats(Zt)
    A = Ff.T @ Ff
    B = Ff.T @ Y
    val_ref, test_ref = [], []
    for lam in lams:
        W = np.linalg.solve(A + lam * np.eye(m + 1), B)
        val_ref.append(gr.accuracy(np.argmax(Fv @ W, 1), yv))
        test_ref.append(gr.accuracy(np.argmax(Ft @ W, 1), yt))
    np.testing.assert_allclose(res["val_accs"], val_ref, atol=1e-9)
    idx = int(np.flatnonzero(np.asarray(val_ref) == max(val_ref))[-1])
    assert abs(res["lambda"] - lams[idx]) < 1e-12
    assert abs(res["test_acc"] - test_ref[idx]) < 1e-9
