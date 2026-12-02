"""Tests for src/x2_probe.py (spec x2_probe)."""

import numpy as np

from src import x1_offline as x1
from src import x2_probe as x2


def _toy(n=64, d=8, k=3, seed=0):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, d))
    labels = rng.integers(0, k, size=n)
    Y = np.zeros((n, k))
    Y[np.arange(n), labels] = 1.0
    return Z, Y


def _tiny_cfg(mini=50, m=(20,)):
    return {
        "dry_run": True,
        "threads": 1,
        "results_dir": "/tmp/opencode/x2_test_results",
        "scale": {"mini": mini, "bank": mini, "p1_m": m},
        "aeon_version": "test",
    }


# --------------------------------------------------------------------- lift
def test_random_projection_shape_and_scale():
    d, m = 32, 50
    R = x2.random_projection(d, m, seed=7)
    assert R.shape == (d, m)
    # entries N(0, 1/d): std ~ 1/sqrt(d)
    assert abs(float(R.std()) - 1.0 / np.sqrt(d)) < 0.02


def test_random_lift_is_deterministic_and_seeded():
    rng = np.random.default_rng(0)
    Phi = rng.standard_normal((20, 16))
    A = x2.random_lift(Phi, m=40, seed=3)
    B = x2.random_lift(Phi, m=40, seed=3)
    C = x2.random_lift(Phi, m=40, seed=4)
    assert A.shape == (20, 40) and np.array_equal(A, B)
    assert not np.array_equal(A, C)
    assert (A >= 0).all() and (A == 0).sum() > 0


# ---------------------------------------------------------- derived channels
def test_derivative_channels_shape_and_padding():
    X = np.arange(12, dtype=np.float32).reshape(1, 1, 12)
    dx = x2.derivative_channels(X)
    assert dx.shape == X.shape
    assert np.array_equal(dx[0, 0, :-1], np.ones(11, dtype=np.float32))
    assert dx[0, 0, -1] == dx[0, 0, -2]  # last difference repeated (pad 1)


def test_derivative_channels_batched():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((5, 3, 20)).astype(np.float32)
    dx = x2.derivative_channels(X)
    assert dx.shape == X.shape
    assert np.allclose(dx[:, :, 1:-1], X[:, :, 2:] - X[:, :, 1:-1])


def test_envelope_channels_constant_and_shape():
    X = np.full((2, 3, 16), -2.0, dtype=np.float32)
    amp, env = x2.envelope_channels(X, window=8)
    assert amp.shape == env.shape == X.shape
    assert np.allclose(amp, 2.0)
    assert np.allclose(env, 2.0)  # moving average of a constant


def test_envelope_channels_window_average():
    X = np.zeros((1, 1, 16), dtype=np.float32)
    X[0, 0, 8] = 1.0
    _, env = x2.envelope_channels(X, window=8)
    # 8-sample centered window -> 1/8 at the peak, 4 samples to each side
    assert np.isclose(env[0, 0, 8], 1.0 / 8.0)
    assert np.isclose(env[0, 0, 5], 1.0 / 8.0)
    assert np.isclose(env[0, 0, 4], 0.0)


# ------------------------------------------------------------- normalisation
def test_zscore_channels_uses_fit_statistics():
    rng = np.random.default_rng(2)
    Xf = rng.standard_normal((40, 4, 30)).astype(np.float32) * 3.0 + 5.0
    Xv = rng.standard_normal((10, 4, 30)).astype(np.float32) * 3.0 + 5.0
    Xt = Xv.copy()
    F, V, T = x2.zscore_channels(Xf, Xv, Xt)
    assert F.shape == Xf.shape and V.shape == Xv.shape and T.shape == Xt.shape
    # fit channels: mean 0, std 1 across samples and time
    assert np.allclose(F.mean(axis=(0, 2)), 0.0, atol=1e-5)
    assert np.allclose(F.std(axis=(0, 2)), 1.0, atol=1e-5)
    # val/test use the frozen fit statistics (not their own)
    assert np.allclose(V, (Xv.astype(np.float64)
                           - Xf.astype(np.float64).mean(axis=(0, 2), keepdims=True))
                     / Xf.astype(np.float64).std(axis=(0, 2), keepdims=True),
                     atol=1e-5)


# ----------------------------------------------------------- ridge equivalence
def test_dual_matches_primal_on_lifted_tiny_data():
    Z, Y = _toy(n=60, d=8, k=3, seed=5)
    L = x2.random_lift(Z, m=12, seed=0)
    primal = x1.OfflineRidge(L, Y, max_primal_d=10_000)
    dual = x1.OfflineRidge(L, Y, max_primal_d=5)  # 13 > 5 -> dual
    assert primal.mode == "primal" and dual.mode == "dual"
    for lam, Wp, Wd in zip(x1.GRID_STD, primal.solve_all(x1.GRID_STD),
                           dual.solve_all(x1.GRID_STD)):
        assert np.linalg.norm(Wp - Wd) / np.linalg.norm(Wp) < 1e-10


# ------------------------------------------------------------ probe pipelines
def test_probe_feature_shapes():
    rng = np.random.default_rng(3)
    Xf = rng.standard_normal((10, 3, 64)).astype(np.float32)
    Xv = rng.standard_normal((6, 3, 64)).astype(np.float32)
    Xt = rng.standard_normal((7, 3, 64)).astype(np.float32)
    cfg = _tiny_cfg(mini=50)
    d0 = None
    for probe, variant in (("P0", None), ("P1", "M20"), ("P3a", None),
                           ("P3b", None), ("P4", None), ("P2", None),
                           ("P5", None)):
        Bf, Bv, Bt, meta = x2.probe_features(
            probe, "wisdm", Xf, Xv, Xt, seed=0, cfg=cfg, variant=variant)
        assert Bf.shape[0] == 10 and Bv.shape[0] == 6 and Bt.shape[0] == 7
        assert Bf.shape[1] == Bv.shape[1] == Bt.shape[1]
        assert np.isfinite(Bf).all()
        if d0 is None:
            d0 = Bf.shape[1]
        if probe == "P1":
            assert Bf.shape[1] == 20
        if probe == "P5":
            assert meta["max_primal_d"] == 10 - 1  # dual when n_fit < d + 1
        if probe in ("P0", "P2", "P3a", "P3b", "P4"):
            assert Bf.shape[1] == d0  # MiniRocket 10k -> same count in dry mode


def test_probe_features_deterministic():
    rng = np.random.default_rng(4)
    Xf = rng.standard_normal((10, 3, 64)).astype(np.float32)
    Xv = rng.standard_normal((5, 3, 64)).astype(np.float32)
    Xt = rng.standard_normal((5, 3, 64)).astype(np.float32)
    cfg = _tiny_cfg(mini=50)
    a = x2.probe_features("P1", "wisdm", Xf, Xv, Xt, 0, cfg, variant="M20")[0]
    b = x2.probe_features("P1", "wisdm", Xf, Xv, Xt, 0, cfg, variant="M20")[0]
    assert np.array_equal(a, b)


# ----------------------------------------------------------------- reporting
def test_p6_selection_uses_val_only():
    results = [
        {"probe": "P1", "variant": "M10000", "val_acc_ext": 71.0, "acc_ext": 10.0},
        {"probe": "P2", "variant": None, "val_acc_ext": 73.0, "acc_ext": 99.0},
        {"probe": "P4", "variant": None, "val_acc_ext": 72.0, "acc_ext": 1.0},
    ]
    chosen = x2.select_p6(results)
    assert [c["probe"] for c in chosen] == ["P2", "P4"]


def test_write_report_skips_dry_and_marks_edges(tmp_path):
    import json

    run = tmp_path / "raw_x2" / "wisdm_P0_s0"
    run.mkdir(parents=True)
    base = {
        "run_id": "wisdm_P0_s0", "dataset": "wisdm", "probe": "P0",
        "variant": None, "p6_sources": None, "dry_run": False, "d": 9996,
        "n_kernels": 10000, "lambda_ext": 1000.0, "edge_ext": True,
        "val_acc_ext": 70.0, "acc_ext": 69.5, "acc_std": 69.0,
        "macro_ext": 69.0, "macro_std": 68.0, "lambda_std": 100.0,
        "time_sec": {"total": 12.0},
    }
    (run / "metrics.json").write_text(json.dumps(base))
    dry = tmp_path / "raw_x2" / "wisdm_P0_s0_dry"
    dry.mkdir(parents=True)
    (dry / "metrics.json").write_text(json.dumps({**base, "dry_run": True}))
    out = x2.write_report(tmp_path, tmp_path / "report.md")
    text = out.read_text()
    assert "wisdm" in text and "9996" in text and "1000*" in text
    assert text.count("| wisdm |") == 1  # dry run skipped
