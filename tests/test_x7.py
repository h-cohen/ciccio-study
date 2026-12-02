"""Tests for src/x7_kernel_ceiling.py (spec x7_kernel_ceiling)."""

import json

import numpy as np
import pytest

from src import x7_kernel_ceiling as x7


def _toy(n=30, d=10, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    return scale * rng.standard_normal((n, d))


# --------------------------------------------------------------- arc-cosine
def test_arc_cosine_kernel_is_symmetric_and_psd():
    A = _toy(n=40, d=12, seed=1)
    K = x7.arc_cosine_kernel(A, A)
    assert K.shape == (40, 40)
    assert np.allclose(K, K.T, rtol=0.0, atol=1e-12)
    evals = np.linalg.eigvalsh(0.5 * (K + K.T))
    scale = max(1.0, float(np.abs(evals).max()))
    assert evals.min() >= -1e-10 * scale, evals.min()


def test_arc_cosine_kernel_matches_relu_random_features():
    A = _toy(n=6, d=5, seed=2)
    B = _toy(n=5, d=5, seed=3, scale=1.3)
    K = x7.arc_cosine_kernel(A, B)
    K_mc = x7.relu_kernel_mc(A, B, m=x7.MC_M, seed=0)
    rel = np.linalg.norm(K - K_mc) / np.linalg.norm(K)
    assert rel < 0.02, f"relative Frobenius error {rel:.4f} >= 2%"
    # a single entry, same check
    rel_entry = abs(K[0, 0] - K_mc[0, 0]) / abs(K[0, 0])
    assert rel_entry < 0.02


def test_arc_cosine_kernel_self_diagonal_closed_form():
    A = _toy(n=8, d=7, seed=4)
    K = x7.arc_cosine_kernel(A, A)
    n2 = np.einsum("ij,ij->i", A, A)
    assert np.allclose(np.diag(K), n2 / (2.0 * A.shape[1]), atol=1e-12)
    # scaling both arguments scales the kernel
    K2 = x7.arc_cosine_kernel(3.0 * A, 3.0 * A)
    assert np.allclose(K2, 9.0 * K, atol=1e-10)


def test_arc_cosine_kernel_orthogonal_and_antipodal_limits():
    a = np.array([[1.0, 0.0]])
    b = np.array([[0.0, 1.0]])
    c = np.array([[-1.0, 0.0]])
    K_orth = x7.arc_cosine_kernel(a, b)
    K_anti = x7.arc_cosine_kernel(a, c)
    assert np.allclose(K_orth, 1.0 / (2.0 * np.pi * 2.0), atol=1e-12)
    assert np.allclose(K_anti, 0.0, atol=1e-12)


# ---------------------------------------------------------------------- RBF
def test_rbf_kernel_unit_diagonal_and_psd():
    A = _toy(n=25, d=6, seed=5)
    gamma = 0.3
    K = x7.rbf_kernel(A, A, gamma)
    assert K.shape == (25, 25)
    assert np.allclose(np.diag(K), 1.0, atol=1e-12)
    assert np.allclose(K, K.T, rtol=0.0, atol=1e-12)
    evals = np.linalg.eigvalsh(K)
    assert evals.min() >= -1e-10 * max(1.0, evals.max())


def test_median_sqdist_matches_bruteforce():
    A = _toy(n=120, d=4, seed=6)
    got = x7.median_sqdist(A, n_sub=120, seed=0)
    d2 = np.sum((A[:, None, :] - A[None, :, :]) ** 2, axis=2)
    want = float(np.median(d2[np.triu_indices(A.shape[0], k=1)]))
    assert np.isclose(got, want, rtol=1e-6, atol=0.0)
    # deterministic and subset-limited
    assert got == x7.median_sqdist(A, n_sub=120, seed=0)
    sub = x7.median_sqdist(A, n_sub=50, seed=0)
    assert np.isfinite(sub) and sub > 0.0


# ------------------------------------------------- dual vs primal ridge
def test_dual_ridge_scores_equal_primal_on_linear_kernel():
    rng = np.random.default_rng(7)
    n, d, k = 50, 4, 3
    X_fit = rng.standard_normal((n, d))
    X_tst = rng.standard_normal((11, d))
    Y = np.zeros((n, k))
    Y[np.arange(n), rng.integers(0, k, size=n)] = 1.0
    for lam in (0.05, 0.7, 12.0):
        K_fit = X_fit @ X_fit.T
        K_tst = X_tst @ X_fit.T
        dual = x7.dual_ridge_scores(K_fit, Y, K_tst, lam)
        primal = x7.primal_ridge_scores(X_fit, Y, X_tst, lam)
        assert dual.shape == primal.shape == (11, k)
        assert np.allclose(dual, primal, rtol=1e-8, atol=1e-8), lam


def test_dual_ridge_scores_matches_eigendecomposition_definition():
    rng = np.random.default_rng(8)
    A = rng.standard_normal((20, 5))
    Y = rng.standard_normal((20, 2))
    lam = 0.3
    K = A @ A.T
    want = np.linalg.solve(K + lam * np.eye(20), Y)
    got = x7.dual_ridge_scores(K, Y, np.eye(20), lam)
    assert np.allclose(got, want, rtol=1e-10, atol=1e-10)


# ------------------------------------------------------- lambda / g choice
def test_fit_kernel_grid_picks_best_val_lambda():
    rng = np.random.default_rng(9)
    n, k = 60, 3
    y = rng.integers(0, k, size=n)
    Y = np.zeros((n, k))
    Y[np.arange(n), y] = 1.0
    A = rng.standard_normal((n, 4))
    K = x7.arc_cosine_kernel(A, A)
    grid = np.logspace(-3, 3, 7)
    out = x7.fit_kernel_grid(K, Y, K, y, K, y, lambdas=grid)
    accs = np.asarray(out["val_accs"])
    assert out["val_acc"] == pytest.approx(float(accs.max()))
    assert out["lambda"] == pytest.approx(float(grid[np.flatnonzero(
        accs == accs.max())[-1]]))
    assert out["edge"] == (out["lambda_idx"] in (0, grid.size - 1))
    assert out["time_sec"]["eigh"] >= 0.0
    assert out["min_eig"] >= -1e-8 * max(1.0, float(abs(out["max_eig"])))


def test_fit_kernel_grid_rejects_non_psd():
    rng = np.random.default_rng(10)
    A = rng.standard_normal((20, 3))
    K = A @ A.T
    K[0, 0] -= 10.0  # clearly indefinite
    Y = np.eye(20)
    with pytest.raises(AssertionError):
        x7.fit_kernel_grid(K, Y, K, np.arange(20), K, np.arange(20))


# ------------------------------------------------------------------ report
def test_write_report_table_edge_flags_and_line_cap(tmp_path):
    raw = tmp_path / "raw_x7"
    base = {
        "seed": 0, "dry_run": False, "d": 10626, "n_fit": 100,
        "val_acc": 70.0, "test_acc": 71.5, "macro_test": 70.0,
        "lambda": 1.0, "edge": False, "time_sec": {"total": 100.0},
    }
    for dataset in ("grabmyo", "wisdm"):
        for g in (None, 0.25, 0.5, 1.0, 2.0, 4.0):
            kernel = "k1" if g is None else "k2"
            run_id = x7._run_id(dataset, kernel, 0, False, g)
            d = raw / run_id
            d.mkdir(parents=True)
            (d / "metrics.json").write_text(json.dumps({
                **base, "run_id": run_id, "dataset": dataset,
                "kernel": kernel, "g": g,
                "edge": g == 4.0, "lambda": 3.162e4 if g == 4.0 else 1.0,
            }))
    dry = raw / "grabmyo_k1_s0_dry"
    dry.mkdir(parents=True)
    (dry / "metrics.json").write_text(json.dumps(
        {**base, "run_id": "grabmyo_k1_s0_dry", "dataset": "grabmyo",
         "kernel": "k1", "g": None, "dry_run": True}))
    out = x7.write_report(tmp_path, tmp_path / "x7_report.md")
    text = out.read_text()
    assert len(text.splitlines()) <= 15
    assert "| grabmyo | K1 arc-cosine | — | 1 | 70.00 | 71.50 | 100s |" in text
    assert "| grabmyo | K1 arc-cosine | — |" in text
    assert text.count("| grabmyo |") == 6   # one set of rows, dry skipped
    assert text.count("*") >= 2             # edge flags on the g=4 rows


def test_parse_kernels():
    assert x7.parse_kernels("k1,k2") == ["k1", "k2"]
    assert x7.parse_kernels("k2") == ["k2"]
    with pytest.raises(ValueError):
        x7.parse_kernels("k3")


def test_run_id_labels():
    assert x7._run_id("grabmyo", "k1", 0, False) == "grabmyo_k1_s0"
    assert x7._run_id("wisdm", "k2", 0, True, 0.5) == "wisdm_k2_g0.5_s0_dry"
