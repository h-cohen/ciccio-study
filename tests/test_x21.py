"""Spec x21_trainfree_adapt tests.

Contracts:

1. Every fitted statistic (ZCA whitening, Frechet mean, PCANet PCA filters,
   pooling quantiles, the data-free ranking of layer-1 maps, standardization,
   PCA) reads only the task-0 fit rows it is handed: perturbing every other fit
   row leaves the statistic (and the val/test features) bit-identical, and a
   guard rejects rows whose labels are not task-0 labels.
2. No training: the probe-E random network is evaluated without autograd; no
   optimizer can be instantiated and ``backward``/``autograd.grad`` raise.
3. Batch-vs-incremental equality of the per-class GMM head and of the ridge
   sufficient statistics / solution.
"""

from __future__ import annotations

import numpy as np
import pytest

from src import x21_feats as f21
from src import x21_heads as h21


# --------------------------------------------------------------------------- #
# synthetic blocks
# --------------------------------------------------------------------------- #
def toy_blocks(n_per=24, C=4, L=48, n_classes=4, seed=0):
    rng = np.random.default_rng(seed)
    n = n_per * n_classes
    X = rng.standard_normal((n, C, L)).astype(np.float32)
    y = np.repeat(np.arange(n_classes), n_per).astype(np.int64)
    out = {}
    for split, count in (("fit", n), ("val", 40), ("tst", 40)):
        if split == "fit":
            out["X_fit"], out["y_fit"] = X, y
        else:
            out[f"X_{split}"] = rng.standard_normal(
                (count, C, L)).astype(np.float32)
            out[f"y_{split}"] = (np.arange(count) % n_classes).astype(np.int64)
    out["n_classes"] = n_classes
    return out


def _rows0(blocks, tasks0):
    return np.flatnonzero(np.isin(blocks["y_fit"], tasks0))


def _perturb_outside(blocks, rows0, scale=100.0, seed=5):
    rng = np.random.default_rng(seed)
    b = {k: (v.copy() if isinstance(v, np.ndarray) else v)
         for k, v in blocks.items()}
    mask = np.ones(b["X_fit"].shape[0], dtype=bool)
    mask[rows0] = False
    b["X_fit"][mask] = (rng.standard_normal(b["X_fit"][mask].shape)
                        * scale + 3.0).astype(np.float32)
    return b


def _same_features(P1, P2, rows0=None):
    """Val/test blocks must not depend on any non-task-0 fit row."""
    for split in ("val", "tst"):
        np.testing.assert_array_equal(P1[split], P2[split])
    if rows0 is not None:
        np.testing.assert_array_equal(P1["fit"][rows0], P2["fit"][rows0])
    assert P1["d"] == P2["d"]


# --------------------------------------------------------------------------- #
# 1. task-0-only fitted statistics
# --------------------------------------------------------------------------- #
def test_zca_uses_only_task0_rows():
    blocks = toy_blocks()
    tasks0 = [0, 1]
    rows0 = _rows0(blocks, tasks0)
    W1, mu1 = f21.fit_zca_task0(blocks["X_fit"], blocks["y_fit"], rows0,
                                tasks0)
    b2 = _perturb_outside(blocks, rows0)
    W2, mu2 = f21.fit_zca_task0(b2["X_fit"], b2["y_fit"], rows0, tasks0)
    np.testing.assert_array_equal(W1, W2)
    np.testing.assert_array_equal(mu1, mu2)
    assert W1.shape == (4, 4)
    np.testing.assert_allclose(W1, W1.T, atol=1e-5)   # symmetric inverse sqrt


def test_zca_guard_rejects_non_task0_labels():
    blocks = toy_blocks()
    rows = np.arange(60)          # spans classes 0, 1 and 2
    with pytest.raises(AssertionError):
        f21.fit_zca_task0(blocks["X_fit"], blocks["y_fit"], rows, [0, 1])


def test_probe_a_val_tst_ignore_non_task0_fit_rows(monkeypatch):
    blocks = toy_blocks(C=4, L=48, n_per=16)
    tasks0 = [0, 1]
    rows0 = _rows0(blocks, tasks0)
    cfg = {"mini_kernels": 32, "rocket_kernels": 32, "threads": 1,
           "seed": 0, "dry": True}
    P1 = f21.probe_A(blocks, blocks["y_fit"], rows0, tasks0, cfg)
    P2 = f21.probe_A(_perturb_outside(blocks, rows0), blocks["y_fit"], rows0,
                     tasks0, cfg)
    for name in P1:
        _same_features(P1[name], P2[name], rows0)


def test_probe_b_features_use_only_task0_reference():
    blocks = toy_blocks()
    tasks0 = [0, 1]
    rows0 = _rows0(blocks, tasks0)
    cfg = {"n_bands": 2, "mean_iters": 3}
    P1 = f21.probe_B(blocks, blocks["y_fit"], rows0, tasks0, cfg)
    P2 = f21.probe_B(_perturb_outside(blocks, rows0), blocks["y_fit"], rows0,
                     tasks0, cfg)
    for name in P1:
        _same_features(P1[name], P2[name], rows0)
    assert P1["B_frechet"]["d"] == 3 * (4 * 5 // 2)


def test_probe_c_filters_and_quantiles_use_only_task0_rows():
    blocks = toy_blocks(C=4, L=40, n_per=20)
    tasks0 = [0, 1]
    rows0 = _rows0(blocks, tasks0)[:40]
    cfg = {"patch_lengths": (9,), "n_filters": 6, "n_thresholds": 5,
           "seed": 0}
    P1 = f21.probe_C(blocks, blocks["y_fit"], rows0, tasks0, cfg)
    P2 = f21.probe_C(_perturb_outside(blocks, rows0), blocks["y_fit"], rows0,
                     tasks0, cfg)
    for name in P1:
        _same_features(P1[name], P2[name], rows0)
    assert P1["C9"]["d"] == 2 * 6 * (5 + 1)


def test_probe_d_features_use_only_task0_reference():
    blocks = toy_blocks(C=4, L=48, n_per=16)
    tasks0 = [0, 1]
    rows0 = _rows0(blocks, tasks0)
    cfg = {"grid": [(3, 2)], "max_gap": 2}
    P1 = f21.probe_D(blocks, blocks["y_fit"], rows0, tasks0, cfg)
    P2 = f21.probe_D(_perturb_outside(blocks, rows0), blocks["y_fit"], rows0,
                     tasks0, cfg)
    for name in P1:
        if name.startswith("_"):
            assert P1[name] == P2[name]
            continue
        _same_features(P1[name], P2[name], rows0)
    assert P1["D_raw"]["d"] == 4 * 18      # (J*Q) + 3 pairs * Q^2


def test_probe_e_variance_ranking_uses_only_task0_rows(monkeypatch):
    blocks = toy_blocks(C=4, L=40, n_per=16)
    tasks0 = [0, 1]
    rows0 = _rows0(blocks, tasks0)
    cfg = {"layer1_kernels": 32, "keep_maps": 8, "layer2_kernels": 16,
           "seed": 0, "threads": 1}
    P1 = f21.probe_E(blocks, blocks["y_fit"], rows0, tasks0, cfg)
    P2 = f21.probe_E(_perturb_outside(blocks, rows0), blocks["y_fit"], rows0,
                     tasks0, cfg)
    for name in P1:
        if name.startswith("_"):
            continue
        _same_features(P1[name], P2[name], rows0)
    assert P1["E"]["d"] == 2 * 16


def test_standardizer_and_pca_use_only_task0_rows():
    rng = np.random.default_rng(7)
    P = rng.standard_normal((400, 24)).astype(np.float32)
    rows0 = np.arange(80)
    mean1, std1, proj1 = h21.fit_frozen_task0(P, rows0, 8, seed=0)
    Q = P.copy()
    Q[80:] = (rng.standard_normal((320, 24)) * 50.0 + 3.0).astype(np.float32)
    mean2, std2, proj2 = h21.fit_frozen_task0(Q, rows0, 8, seed=0)
    np.testing.assert_array_equal(mean1, mean2)
    np.testing.assert_array_equal(std1, std2)
    np.testing.assert_array_equal(proj1.V, proj2.V)
    np.testing.assert_array_equal(proj1.mean, proj2.mean)


# --------------------------------------------------------------------------- #
# 2. no training / no autograd
# --------------------------------------------------------------------------- #
def test_no_backprop_or_optimizer(monkeypatch):
    import torch

    def _boom(*a, **k):
        raise AssertionError("backprop/optimizer use is forbidden")

    monkeypatch.setattr(torch.Tensor, "backward", _boom)
    monkeypatch.setattr(torch.autograd, "grad", _boom)
    monkeypatch.setattr(torch.optim.Optimizer, "__init__", _boom)

    blocks = toy_blocks(C=4, L=40, n_per=16)
    tasks0 = [0, 1]
    rows0 = _rows0(blocks, tasks0)
    cfg = {"layer1_kernels": 32, "keep_maps": 8, "layer2_kernels": 16,
           "seed": 0, "threads": 1}
    P = f21.probe_E(blocks, blocks["y_fit"], rows0, tasks0, cfg)
    for split in ("fit", "val", "tst"):
        assert np.isfinite(P["E"][split]).all()
    # The random network is only expressed through numpy arrays on return.
    assert isinstance(P["E"]["fit"], np.ndarray)
    assert P["E"]["fit"].dtype == np.float32


# --------------------------------------------------------------------------- #
# 3. batch vs incremental heads
# --------------------------------------------------------------------------- #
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


def test_gmm_batch_equals_incremental():
    from src import x18_clean as x18

    X, y = _blobs()
    kw = {"K": 3, "seed": 0, "max_iter": 10}
    batch = h21.make_gmm_head(4, **kw)
    for c in range(4):
        batch.fit_class(c, X[y == c])
    inc = h21.make_gmm_head(4, **kw)
    for c in [2, 0, 3, 1]:
        inc.fit_class(c, X[y == c])
    assert batch.fitted == inc.fitted == [0, 1, 2, 3]
    for c in range(4):
        np.testing.assert_array_equal(batch.weights[c], inc.weights[c])
        np.testing.assert_array_equal(batch.means[c], inc.means[c])
        np.testing.assert_array_equal(batch.chols[c], inc.chols[c])
        np.testing.assert_array_equal(batch.logdets[c], inc.logdets[c])
    np.testing.assert_array_equal(batch.scores(X), inc.scores(X))
    assert batch.state_bytes() == inc.state_bytes()
    assert x18.make_head is not None


def test_fast_ridge_gcv_matches_exact_reference():
    """The float32/GPU GCV path picks the same lambda as exact float64."""
    from src import x9_gcv as x9

    rng = np.random.default_rng(3)
    grid = np.logspace(-3, 4, 25)

    # primal: n > d (full-rank Gram)
    n, d, K = 120, 60, 3
    Phi = rng.standard_normal((n, d))
    labels = rng.integers(0, K, n)
    G, C, m = h21.ridge_sufficient_from_blocks([(Phi, labels)], K)
    lam_f, W_f, _ = h21.ridge_gcv_primal(G, C, m, grid)
    S, U = np.linalg.eigh(G)
    B = U.T @ C
    cur = x9._curves_from_spectrum(S, B, m, grid)
    i_e = int(np.argmin(cur["gcv"]))
    lam_e = float(grid[i_e])
    W_e = U @ (B / (S + lam_e)[:, None])
    assert abs(np.log10(lam_f) - np.log10(lam_e)) <= 0.3
    np.testing.assert_allclose(W_f, W_e, rtol=0, atol=1e-4)
    assert np.isfinite(W_f).all()

    # same objective evaluated as the true residual (stable at small lambda)
    Y = np.zeros((n, K))
    Y[np.arange(n), labels] = 1.0
    lam_r, W_r, _ = h21.ridge_gcv_primal(G, C, m, grid, Phi=Phi, Y=Y)
    assert abs(np.log10(lam_r) - np.log10(lam_e)) <= 0.3
    np.testing.assert_allclose(W_r, W_e, rtol=0, atol=1e-4)

    # dual: n < d (underdetermined ridge)
    n2, d2 = 70, 200
    Phi2 = rng.standard_normal((n2, d2))
    lab2 = rng.integers(0, K, n2)
    lam_f2, W_f2, _ = h21.ridge_gcv_dual(Phi2, lab2, K, grid)
    Y = np.zeros((n2, K))
    Y[np.arange(n2), lab2] = 1.0
    Kmat = Phi2 @ Phi2.T
    s, V = np.linalg.eigh(Kmat)
    pos = s > s.max() * 1e-10
    Sp = s[pos]
    Vp = V[:, pos]
    Gv = Vp.T @ Y
    B2 = np.sqrt(Sp)[:, None] * Gv
    cur2 = x9._curves_from_spectrum(Sp, B2, n2, grid)
    lam_e2 = float(grid[int(np.argmin(cur2["gcv"]))])
    assert abs(np.log10(lam_f2) - np.log10(lam_e2)) <= 0.3
    W_e2 = Phi2.T @ (Vp @ (Gv / (Sp + lam_e2)[:, None]))
    np.testing.assert_allclose(W_f2, W_e2, rtol=0, atol=1e-5)
    assert W_f2.shape == (d2, K)


def test_ridge_sufficient_stats_batch_equals_incremental():
    rng = np.random.default_rng(0)
    Xin = [rng.standard_normal((60, 7)) for _ in range(3)]
    yin = [np.full(60, c, dtype=np.int64) for c in (0, 1, 2)]
    G_b, C_b, n_b = h21.ridge_sufficient_from_blocks(
        [(P, y) for P, y in zip(Xin, yin)], n_classes=3)
    G_i = np.zeros_like(G_b)
    C_i = np.zeros_like(C_b)
    n_i = 0
    for P, y in zip(Xin, yin):
        g, c, m = h21.ridge_sufficient_from_blocks([(P, y)], n_classes=3)
        G_i += g
        C_i += c
        n_i += m
    np.testing.assert_allclose(G_b, G_i, rtol=0, atol=1e-10)
    np.testing.assert_allclose(C_b, C_i, rtol=0, atol=1e-10)
    assert n_b == n_i == 180

    lam = 1.0
    W_b = h21.ridge_solve(G_b, C_b, lam)
    W_i = h21.ridge_solve(G_i, C_i, lam)
    np.testing.assert_allclose(W_b, W_i, rtol=0, atol=1e-8)
    assert W_b.shape == (7, 3)
