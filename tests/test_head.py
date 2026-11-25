"""Tests for the exact recursive ridge head."""

import numpy as np
import pytest

from src.head import (
    LAMBDA_GRID,
    RecursiveRidge,
    accuracy,
    add_bias,
    select_lambda,
    standardize_apply,
    standardize_fit,
)


def _random_task(rng, n, d, labels, n_seen):
    Phi = rng.standard_normal((n, d))
    y = rng.choice(np.asarray(labels), size=n)
    return Phi, y, n_seen


def test_recursive_updates_equal_batched_gram():
    rng = np.random.default_rng(0)
    d, n_classes = 7, 6
    head = RecursiveRidge(d, n_classes)
    blocks = []
    for t in range(3):
        Phi, y, n_seen = _random_task(rng, 11, d, [2 * t, 2 * t + 1], 2 * (t + 1))
        head.update(Phi, y, n_seen_after=n_seen)
        blocks.append((Phi, y, n_seen))

    Phi_all = np.vstack([b[0] for b in blocks])
    Y_all = np.vstack([np.eye(n_classes)[b[1]] for b in blocks])
    np.testing.assert_allclose(head.G, Phi_all.T @ Phi_all, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(head.C, Phi_all.T @ Y_all, rtol=1e-12, atol=1e-12)
    assert head.n_seen == n_classes == head.C.shape[1]


def test_label_expansion_does_not_touch_earlier_columns():
    rng = np.random.default_rng(1)
    d = 5
    head_a = RecursiveRidge(d, 4)
    head_b = RecursiveRidge(d, 4)
    Phi0, y0, _ = _random_task(rng, 9, d, [0, 1], 2)
    Phi1, y1, _ = _random_task(rng, 9, d, [2, 3], 4)

    head_a.update(Phi0, y0, 2)
    head_a.update(Phi1, y1, 4)
    head_b.update(Phi0, y0, 2)
    # all-zero columns for unseen classes must not change seen-class weights
    head_b.C = np.hstack([head_b.C, np.zeros((d, 2))])
    head_b.n_seen = 4
    head_b.G += Phi1.T @ Phi1
    lam = 0.7
    Wa, Wb = head_a.solve(lam), head_b.solve(lam)
    np.testing.assert_allclose(Wa[:, :2], Wb[:, :2], rtol=1e-12, atol=1e-12)

    # solving with only the first two C columns reproduces the same columns
    head_old = RecursiveRidge(d, 2)
    head_old.G = head_a.G.copy()
    head_old.C = head_a.C[:, :2].copy()
    head_old.n_seen = 2
    np.testing.assert_allclose(head_a.solve(lam)[:, :2], head_old.solve(lam),
                               rtol=1e-12, atol=1e-12)


def test_solve_all_matches_single_solves():
    rng = np.random.default_rng(2)
    d, n_classes = 6, 4
    head = RecursiveRidge(d, n_classes)
    Phi, y, _ = _random_task(rng, 20, d, [0, 1], 2)
    head.update(Phi, y, 2)
    Phi, y, _ = _random_task(rng, 20, d, [2, 3], 4)
    head.update(Phi, y, 4)
    Ws = head.solve_all(LAMBDA_GRID)
    assert len(Ws) == len(LAMBDA_GRID)
    for lam, W in zip(LAMBDA_GRID, Ws):
        np.testing.assert_allclose(W, head.solve(lam), rtol=1e-10, atol=1e-10)


def test_standardization_and_bias():
    rng = np.random.default_rng(3)
    Phi = rng.standard_normal((50, 4))
    Phi[:, 2] = 0.5  # constant feature -> std < 1e-8 replaced by 1
    mean, std = standardize_fit(Phi)
    assert np.isclose(std[2], 1.0) and mean[2] == 0.5
    Z = standardize_apply(Phi, mean, std)
    np.testing.assert_allclose(Z.mean(axis=0), 0, atol=1e-12)
    assert np.allclose(Z.std(axis=0)[[0, 1, 3]], 1, atol=1e-12)
    Zb = add_bias(Z)
    assert Zb.shape == (50, 5) and np.all(Zb[:, -1] == 1.0)


def test_lambda_ties_choose_larger_lambda():
    grid = np.array([1e-3, 1e-2, 1.0])
    assert select_lambda([90.0, 91.5, 91.5], grid) == 2
    assert select_lambda([70.0, 70.0, 70.0], grid) == 2
    assert select_lambda([95.0, 90.0, 91.0], grid) == 0


def test_accuracy_and_predict():
    head = RecursiveRidge(3, 2)
    Phi = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    head.update(Phi, np.array([0, 1]), 2)
    pred = head.predict(Phi, head.solve(1.0))
    np.testing.assert_array_equal(pred, np.array([0, 1]))
    assert accuracy(pred, np.array([0, 1])) == 100.0


def test_update_rejects_out_of_range_labels():
    head = RecursiveRidge(4, 4)
    Phi = np.ones((3, 4))
    with pytest.raises(AssertionError):
        head.update(Phi, np.array([0, 3]), n_seen_after=2)
    with pytest.raises(AssertionError):
        head.update(Phi[:, :2], np.array([0, 1, 0]), n_seen_after=2)
