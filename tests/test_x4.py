"""Tests for src/x4_grabmyo.py (spec x4_grabmyo)."""

import json

import numpy as np
import pytest

from src import x4_grabmyo as x4


def _toy_X(n=12, C=4, L=64, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, C, L)).astype(np.float32)


def _tiny_cfg(**over):
    cfg = {
        "dry_run": False,
        "threads": 1,
        "results_dir": "/tmp/opencode/x4_test_results",
        "scale": {"mini": 50, "lift_m": 60},
        "aeon_version": "test",
    }
    cfg.update(over)
    return cfg


# ------------------------------------------------------------ derived blocks
def test_emg_channels_shape_and_values():
    X = _toy_X()
    A = x4.emg_channels(X)
    assert A.shape == (12, 3 * 4, 64)
    n, C, L = X.shape
    assert np.allclose(A[:, :C], X)
    assert np.allclose(A[:, C:2 * C], np.abs(X))
    assert np.isfinite(A).all()
    # envelope of a constant signal equals the constant
    const = np.full((2, 3, 32), -2.0, dtype=np.float32)
    env = x4.emg_channels(const)[:, 6:9]
    assert np.allclose(env, 2.0)


def test_classic_emg_features_shape_and_finite():
    X = _toy_X(n=9, C=5, L=128)
    F = x4.classic_emg_features(X)
    assert F.shape == (9, 8 * 5)
    assert np.isfinite(F).all()


def test_classic_emg_features_known_constant_signal():
    c = 0.5
    X = np.full((2, 3, 64), c, dtype=np.float32)
    F = x4.classic_emg_features(X).reshape(2, 3, 8)
    assert np.allclose(F[..., 0], np.log(c ** 2 + x4.LOG_EPS))
    assert np.allclose(F[..., 1], abs(c))
    assert np.allclose(F[..., 2], 0.0)          # waveform length
    assert np.allclose(F[..., 3], 0.0)          # zero-crossing rate
    assert np.all(F[..., 5:] < -20.0)           # empty FFT bands -> log(eps)


def test_cov_tangent_features_shape_and_finite():
    X = _toy_X(n=7, C=4, L=64)
    F = x4.cov_tangent_features(X)
    assert F.shape == (7, 4 * 5 // 2) == (7, 10)
    assert np.isfinite(F).all()
    # channel scaling changes the tangent features (they are not normalised away)
    F2 = x4.cov_tangent_features(X * 2.0)
    assert not np.allclose(F, F2)


# ------------------------------------------------------------- SPD matrix log
def test_logm_of_spd_matrix_is_symmetric_and_inverts_expm():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((5, 6, 6))
    C = A @ np.swapaxes(A, 1, 2) + 2.0 * np.eye(6)
    logC = x4.matrix_log_spd(C)
    assert logC.shape == C.shape
    assert np.allclose(logC, np.swapaxes(logC, 1, 2), atol=1e-12)
    # exp(log C) == C (symmetric exponential via eigendecomposition)
    evals, evecs = np.linalg.eigh(logC)
    back = (evecs * np.exp(evals)[..., None, :]) @ np.swapaxes(evecs, 1, 2)
    assert np.allclose(back, C, atol=1e-10)


def test_logm_identity_is_zero():
    C = np.stack([np.eye(4), np.eye(4)])
    assert np.allclose(x4.matrix_log_spd(C), 0.0, atol=1e-14)


def test_logm_rejects_non_spd():
    C = np.diag([1.0, -2.0])
    with pytest.raises(AssertionError):
        x4.matrix_log_spd(C)


# --------------------------------------------------------- probe composition
def test_probe_feature_dims_and_finiteness():
    Xf, Xv, Xt = _toy_X(10), _toy_X(6, seed=1), _toy_X(7, seed=2)
    cfg = _tiny_cfg()
    C = Xf.shape[1]
    d_mini = None
    for probe in ("Q1", "Q2", "Q3"):
        Pf, Pv, Pt, meta = x4.probe_features(probe, "grabmyo", Xf, Xv, Xt, 0, cfg)
        assert Pf.shape[0] == 10 and Pv.shape[0] == 6 and Pt.shape[0] == 7
        assert Pf.shape[1] == Pv.shape[1] == Pt.shape[1] == meta["d"]
        assert np.isfinite(Pf).all() and np.isfinite(Pv).all() and np.isfinite(Pt).all()
        if probe == "Q1":
            d_mini = meta["d"]
            assert meta["block_dims"]["n_input_channels"] == 3 * C
        elif probe == "Q2":
            assert meta["d"] == d_mini + 8 * C
        else:
            assert meta["d"] == d_mini + 8 * C + C * (C + 1) // 2


def test_probe_features_standardised_and_deterministic():
    Xf, Xv, Xt = _toy_X(20), _toy_X(8, seed=1), _toy_X(8, seed=2)
    cfg = _tiny_cfg()
    Pf, _, _, _ = x4.probe_features("Q2", "grabmyo", Xf, Xv, Xt, 0, cfg)
    # per-block standardization on fit data -> zero mean, unit std per column
    # (the concatenated block is standardized again by the head; blocks here are
    #  individually standardized, so the union of columns has mean 0 / std 1)
    assert np.allclose(Pf.mean(axis=0), 0.0, atol=1e-10)
    std = Pf.std(axis=0)
    assert np.allclose(std[std > 0.0], 1.0, atol=1e-10)
    Pa, _, _, _ = x4.probe_features("Q2", "grabmyo", Xf, Xv, Xt, 0, cfg)
    assert np.array_equal(Pf, Pa)


def test_lift_features_shape_deterministic_nonnegative():
    rng = np.random.default_rng(7)
    Pf = rng.standard_normal((10, 5))
    Pv = rng.standard_normal((6, 5))
    Pt = rng.standard_normal((7, 5))
    m = 25
    Lf, Lv, Lt = x4.lift_features(Pf, Pv, Pt, m, 0)
    assert Lf.shape == (10, m) and Lv.shape == (6, m) and Lt.shape == (7, m)
    assert (Lf >= 0).all() and (Lf == 0).sum() > 0
    assert np.isfinite(Lf).all()
    Lf2, _, _ = x4.lift_features(Pf, Pv, Pt, m, 0)
    assert np.array_equal(Lf, Lf2)


# ------------------------------------------------------ Q4 selection + report
def test_select_best_base_uses_val_only_and_probe_order():
    rows = [
        {"dataset": "grabmyo", "probe": "Q1", "val_acc_ext": 60.0, "acc_ext": 99.0,
         "dry_run": False},
        {"dataset": "grabmyo", "probe": "Q2", "val_acc_ext": 70.0, "acc_ext": 1.0,
         "dry_run": False},
        {"dataset": "grabmyo", "probe": "Q3", "val_acc_ext": 65.0, "acc_ext": 2.0,
         "dry_run": False},
        {"dataset": "wisdm", "probe": "Q3", "val_acc_ext": 99.0, "acc_ext": 99.0,
         "dry_run": False},
    ]
    assert x4.select_best_base(rows, "grabmyo") == "Q2"
    rows[1]["val_acc_ext"] = 60.0  # tie with Q1 and Q3 -> earlier probe
    rows[2]["val_acc_ext"] = 60.0
    assert x4.select_best_base(rows, "grabmyo") == "Q1"
    with pytest.raises(ValueError):
        x4.select_best_base(rows[:1], "grabmyo")


def test_write_report_table_and_edge_flags(tmp_path):
    run = tmp_path / "raw_x4" / "grabmyo_Q3_s0"
    run.mkdir(parents=True)
    base = {
        "run_id": "grabmyo_Q3_s0", "dataset": "grabmyo", "probe": "Q3",
        "base_probe": None, "seed": 0, "dry_run": False, "d": 10626, "m": None,
        "solver": "primal", "lambda_ext": 3.162e4, "edge_ext": True,
        "val_acc_ext": 66.0, "acc_ext": 67.0, "acc_std": 66.5, "macro_ext": 65.0,
        "macro_std": 64.0, "lambda_std": 100.0, "time_sec": {"total": 900.0},
    }
    (run / "metrics.json").write_text(json.dumps(base))
    q4 = tmp_path / "raw_x4" / "wisdm_Q4_s0"
    q4.mkdir(parents=True)
    (q4 / "metrics.json").write_text(json.dumps(
        {**base, "run_id": "wisdm_Q4_s0", "dataset": "wisdm", "probe": "Q4",
         "base_probe": "Q3", "m": 20000, "d": 20000, "lambda_ext": 1000.0,
         "edge_ext": False}))
    dry = tmp_path / "raw_x4" / "grabmyo_Q1_s0_dry"
    dry.mkdir(parents=True)
    (dry / "metrics.json").write_text(json.dumps(
        {**base, "run_id": "grabmyo_Q1_s0_dry", "probe": "Q1", "dry_run": True}))
    out = x4.write_report(tmp_path, tmp_path / "x4_report.md")
    text = out.read_text()
    assert "| grabmyo | Q3 | 10626 | 66.00 | 67.00 | 3.162e+04* | 900s |" in text
    assert "| wisdm | Q4 lift M=20000 on Q3 | 20000 |" in text
    assert text.count("| grabmyo |") == 1  # dry run skipped
    assert len(text.splitlines()) <= 20


def test_parse_probes_order_and_range():
    assert x4.parse_probes("Q1-Q3") == ["Q1", "Q2", "Q3"]
    assert x4.parse_probes("Q4,Q2") == ["Q2", "Q4"]
    with pytest.raises(ValueError):
        x4.parse_probes("Q9")
