"""Tests for src/x5_perchannel.py (spec x5_perchannel)."""

import json

import numpy as np
import pytest

from src import x2_probe as x2
from src import x5_perchannel as x5


def _toy_X(n=10, C=4, L=64, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, C, L)).astype(np.float32)


def _tiny_cfg(**over):
    cfg = {
        "dry_run": False,
        "threads": 1,
        "results_dir": "/tmp/opencode/x5_test_results",
        "scale": {"kernels": 84, "lift_m": 40},
        "aeon_version": "test",
    }
    cfg.update(over)
    return cfg


# ------------------------------------------------------------- input series
def test_series_channels_x_and_x_env():
    X = _toy_X()
    assert np.array_equal(x5.series_channels(X, "x"), X)
    A = x5.series_channels(X, "x_env")
    C = X.shape[1]
    assert A.shape == (X.shape[0], 2 * C, X.shape[2])
    assert np.array_equal(A[:, :C], X)
    # second half is the |x| moving average (window 8), not |x| itself
    assert np.allclose(A[:, C:], x2.envelope_channels(X)[1])
    const = np.full((2, 3, 32), -2.0, dtype=np.float32)
    assert np.allclose(x5.series_channels(const, "x_env")[:, 3:], 2.0)
    assert np.isfinite(A).all()
    with pytest.raises(AssertionError):
        x5.series_channels(X, "nope")


# ------------------------------------------------ per-channel feature shapes
def test_perchannel_shape_is_channels_times_per_channel_d():
    Xf, Xv, Xt = _toy_X(10), _toy_X(6, seed=1), _toy_X(7, seed=2)
    Zf, Zv, Zt, d1 = x5.perchannel_features(Xf, Xv, Xt, 84, 0)
    C = Xf.shape[1]
    assert d1 > 0 and Zf.shape == (10, C * d1)
    assert Zv.shape == (6, C * d1) and Zt.shape == (7, C * d1)
    assert np.isfinite(Zf).all() and np.isfinite(Zv).all() and np.isfinite(Zt).all()


def test_perchannel_features_are_deterministic_and_channelwise():
    Xf, Xv, Xt = _toy_X(9), _toy_X(5, seed=1), _toy_X(6, seed=2)
    Zf, Zv, Zt, d1 = x5.perchannel_features(Xf, Xv, Xt, 84, 0)
    Rf, Rv, Rt, d1b = x5.perchannel_features(Xf, Xv, Xt, 84, 0)
    assert d1 == d1b
    assert np.array_equal(Zf, Rf) and np.array_equal(Zv, Rv) and np.array_equal(Zt, Rt)
    # feature block c is exactly the univariate fit on channel c alone
    for c in (0, Xf.shape[1] - 1):
        Sf, Sv, St, dc = x5.perchannel_features(
            Xf[:, c:c + 1], Xv[:, c:c + 1], Xt[:, c:c + 1], 84, 0)
        assert dc == d1
        sl = slice(c * d1, (c + 1) * d1)
        assert np.array_equal(Zf[:, sl], Sf)
        assert np.array_equal(Zv[:, sl], Sv)
        assert np.array_equal(Zt[:, sl], St)


def test_seed_changes_features():
    Xf, Xv, Xt = _toy_X(8), _toy_X(4, seed=1), _toy_X(4, seed=2)
    Zf, _, _, _ = x5.perchannel_features(Xf, Xv, Xt, 84, 0)
    Wf, _, _, _ = x5.perchannel_features(Xf, Xv, Xt, 84, 1)
    assert not np.array_equal(Zf, Wf)


# --------------------------------------------------------- probe composition
def test_probe_features_r1_r2_dims():
    Xf, Xv, Xt = _toy_X(10, C=3), _toy_X(6, C=3, seed=1), _toy_X(7, C=3, seed=2)
    cfg = _tiny_cfg()
    C = Xf.shape[1]
    for probe, n_series in (("R1", C), ("R2", 2 * C)):
        Pf, Pv, Pt, meta = x5.probe_features(probe, "grabmyo", Xf, Xv, Xt, 0, cfg)
        assert Pf.shape[0] == 10 and Pv.shape[0] == 6 and Pt.shape[0] == 7
        d = meta["d"]
        assert Pf.shape[1] == Pv.shape[1] == Pt.shape[1] == d
        assert meta["n_series"] == n_series
        assert d == n_series * meta["per_channel_d"]
        assert np.isfinite(Pf).all() and np.isfinite(Pv).all() and np.isfinite(Pt).all()
        if probe == "R2":
            assert meta["series_kind"] == "x_env"
        else:
            assert meta["series_kind"] == "x"


# ------------------------------------------------------ selection and report
def test_select_best_base_uses_val_only_and_probe_order():
    rows = [
        {"dataset": "grabmyo", "probe": "R1", "val_acc_ext": 60.0, "acc_ext": 99.0,
         "dry_run": False},
        {"dataset": "grabmyo", "probe": "R2", "val_acc_ext": 70.0, "acc_ext": 1.0,
         "dry_run": False},
        {"dataset": "wisdm", "probe": "R2", "val_acc_ext": 99.0, "acc_ext": 99.0,
         "dry_run": False},
    ]
    assert x5.select_best_base(rows, "grabmyo") == "R2"
    rows[1]["val_acc_ext"] = 60.0  # tie -> earlier probe
    assert x5.select_best_base(rows, "grabmyo") == "R1"
    with pytest.raises(ValueError):
        x5.select_best_base(rows[1:2], "grabmyo")


def test_write_report_table_and_edge_flags(tmp_path):
    run = tmp_path / "raw_x5" / "grabmyo_R1_s0"
    run.mkdir(parents=True)
    base = {
        "run_id": "grabmyo_R1_s0", "dataset": "grabmyo", "probe": "R1",
        "base_probe": None, "seed": 0, "dry_run": False, "d": 23520, "m": None,
        "solver": "primal", "lambda_ext": 3.162e4, "edge_ext": True,
        "val_acc_ext": 66.0, "acc_ext": 67.0, "acc_std": 66.5, "macro_ext": 65.0,
        "macro_std": 64.0, "lambda_std": 100.0, "time_sec": {"total": 900.0},
    }
    (run / "metrics.json").write_text(json.dumps(base))
    r3 = tmp_path / "raw_x5" / "grabmyo_R3_s0"
    r3.mkdir(parents=True)
    (r3 / "metrics.json").write_text(json.dumps(
        {**base, "run_id": "grabmyo_R3_s0", "probe": "R3", "base_probe": "R1",
         "m": 20000, "d": 20000, "lambda_ext": 1000.0, "edge_ext": False}))
    dry = tmp_path / "raw_x5" / "grabmyo_R2_s0_dry"
    dry.mkdir(parents=True)
    (dry / "metrics.json").write_text(json.dumps(
        {**base, "run_id": "grabmyo_R2_s0_dry", "probe": "R2", "dry_run": True}))
    out = x5.write_report(tmp_path, tmp_path / "x5_report.md")
    text = out.read_text()
    assert "| grabmyo | R1 | 23520 | 66.00 | 67.00 | 3.162e+04* | 900s |" in text
    assert "| grabmyo | R3 lift M=20000 on R1 | 20000 |" in text
    assert text.count("| grabmyo |") == 2  # dry run skipped
    assert len(text.splitlines()) <= 20


def test_parse_probes_order_and_range():
    assert x5.parse_probes("R1-R4") == ["R1", "R2", "R3", "R4"]
    assert x5.parse_probes("R4,R2") == ["R2", "R4"]
    with pytest.raises(ValueError):
        x5.parse_probes("R9")
