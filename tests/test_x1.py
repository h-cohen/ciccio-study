"""Tests for src/x1_offline.py (spec x1_offline)."""

import numpy as np

from src import x1_offline as x1


def _toy(n=120, d=12, k=4, seed=0):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, d))
    labels = rng.integers(0, k, size=n)
    Y = np.zeros((n, k))
    Y[np.arange(n), labels] = 1.0
    return Z, Y


def _direct_solve(Z, Y, lam):
    Zb = np.hstack([Z, np.ones((Z.shape[0], 1))])
    G = Zb.T @ Zb
    C = Zb.T @ Y
    return np.linalg.solve(G + lam * np.eye(G.shape[0]), C)


def test_eigh_solve_matches_direct_solve():
    """The one-eigendecomposition solve equals a direct solve for one lambda."""
    Z, Y = _toy()
    ridge = x1.OfflineRidge(Z, Y)
    lam = 0.37
    W = ridge.solve_all([lam])[0]
    W_direct = _direct_solve(Z, Y, lam)
    rel = np.linalg.norm(W - W_direct) / np.linalg.norm(W_direct)
    assert rel < 1e-10, rel
    Zb = np.hstack([Z, np.ones((Z.shape[0], 1))])
    assert np.array_equal(Zb @ W > 0, Zb @ W_direct > 0)


def test_eigh_solve_matches_direct_solve_grid():
    """Every lambda in the standard grid matches the direct solve."""
    Z, Y = _toy(seed=1)
    ridge = x1.OfflineRidge(Z, Y)
    for lam, W in zip(x1.GRID_STD, ridge.solve_all(x1.GRID_STD)):
        W_direct = _direct_solve(Z, Y, float(lam))
        assert np.linalg.norm(W - W_direct) / np.linalg.norm(W_direct) < 1e-10


def test_dual_matches_primal():
    """The dual (Gram) path gives the same weights as the primal path."""
    Z, Y = _toy(n=60, d=8, k=3, seed=2)
    primal = x1.OfflineRidge(Z, Y, max_primal_d=10_000)
    dual = x1.OfflineRidge(Z, Y, max_primal_d=5)  # d + 1 = 9 > 5
    assert primal.mode == "primal" and dual.mode == "dual"
    for lam, Wp, Wd in zip(x1.GRID_STD, primal.solve_all(x1.GRID_STD),
                           dual.solve_all(x1.GRID_STD)):
        assert np.linalg.norm(Wp - Wd) / np.linalg.norm(Wp) < 1e-10


def test_standardization_matches_spec():
    """Mean/std over all fit data (ddof=0), std < 1e-8 -> 1."""
    phi = np.array([
        [1.0, 0.0, 5.0, 1e-9],
        [3.0, 0.0, 7.0, 2e-9],
        [5.0, 0.0, 9.0, 3e-9],
    ])
    mean, std = x1.standardize_all(phi)
    assert np.allclose(mean, phi.mean(axis=0))
    # ddof=0: column 0 is [1, 3, 5] -> std = sqrt(8/3), NOT the ddof=1 value
    assert np.isclose(std[0], np.sqrt(8.0 / 3.0))
    # near-constant column 3: raw std ~ 8e-10 < 1e-8 -> replaced by 1
    assert std[1] == 1.0 and std[3] == 1.0

    Z = x1.standardize_apply(phi, mean, std)
    assert np.allclose(Z[:, [0, 2]].mean(axis=0), 0.0)
    assert np.allclose(Z[:, [0, 2]].std(axis=0), 1.0)
    assert np.allclose(Z[:, 1], 0.0)


def test_bias_column_matches_spec():
    """A constant 1 column is appended, so d' = d + 1."""
    Z = np.arange(12, dtype=np.float64).reshape(4, 3)
    Zb = x1.add_bias(Z)
    assert Zb.shape == (4, 4)
    assert np.array_equal(Zb[:, :-1], Z)
    assert np.array_equal(Zb[:, -1], np.ones(4))


def test_gram_matches_direct():
    """Chunked G = Zb^T Zb equals the dense computation."""
    Z, _ = _toy(n=53, d=7, seed=3)
    G = x1.gram_with_bias(Z, chunk=10)
    Zb = np.hstack([Z, np.ones((Z.shape[0], 1))])
    assert np.allclose(G, Zb.T @ Zb, rtol=0, atol=1e-10)


def test_lambda_selection_ties_go_to_larger_lambda():
    grid = np.array([1e-3, 1e-2, 1e-1, 1.0])
    accs = [5.0, 7.0, 7.0, 3.0]
    idx = x1.select_lambda(accs, grid)
    assert grid[idx] == 1e-1


def test_edge_flag():
    grid = x1.GRID_STD
    assert x1.on_grid_edge(0, grid)
    assert x1.on_grid_edge(len(grid) - 1, grid)
    assert not x1.on_grid_edge(1, grid)


def test_pooled_and_macro_accuracy():
    pred = np.array([0, 0, 1, 1, 2, 2])
    target = np.array([0, 1, 1, 1, 0, 2])
    pooled = x1.accuracy_pooled(pred, target)
    macro = x1.accuracy_macro(pred, target)
    assert np.isclose(pooled, 100.0 * 4 / 6)
    # class 0: 1/2, class 1: 2/3, class 2: 1/1
    assert np.isclose(macro, 100.0 * (0.5 + 2.0 / 3.0 + 1.0) / 3)
