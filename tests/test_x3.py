"""Tests for src/x3_wide_lift.py (spec x3_wide_lift)."""

import json

import numpy as np
import pytest

from src import x1_offline as x1
from src import x3_wide_lift as x3


def _toy(n=64, d=8, k=3, seed=0):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, d))
    labels = rng.integers(0, k, size=n)
    Y = np.zeros((n, k))
    Y[np.arange(n), labels] = 1.0
    return Z, Y


def _tiny_cfg(**over):
    cfg = {
        "dry_run": True,
        "threads": 1,
        "results_dir": "/tmp/opencode/x3_test_results",
        "scale": {"mini": 50, "m": 60},
        "aeon_version": "test",
    }
    cfg.update(over)
    return cfg


# ------------------------------------------------------------- solver choice
def test_primal_gram_size_mib_fp32():
    assert x3.primal_gram_mib(20_000) == pytest.approx(1525.88, rel=1e-4)
    assert x3.primal_gram_mib(40_000) == pytest.approx(6103.52, rel=1e-4)
    assert x3.primal_gram_mib(80_000) == pytest.approx(24414.06, rel=1e-4)


def test_solver_rule_is_primal_iff_m_le_n_fit():
    assert x3.choose_max_primal_d(20_000, 28_888) >= 20_001  # primal
    assert x3.choose_max_primal_d(40_000, 28_888) < 40_001   # dual
    assert x3.choose_max_primal_d(28_888, 28_888) >= 28_889  # boundary: primal

    rng = np.random.default_rng(0)
    Y = np.zeros((12, 3))
    Y[np.arange(12), rng.integers(0, 3, size=12)] = 1.0
    Zp = rng.standard_normal((12, 10))
    Zd = rng.standard_normal((12, 40))
    primal = x1.OfflineRidge(Zp, Y, max_primal_d=x3.choose_max_primal_d(10, 12))
    dual = x1.OfflineRidge(Zd, Y, max_primal_d=x3.choose_max_primal_d(40, 12))
    assert primal.mode == "primal" and dual.mode == "dual"


# ------------------------------------------------- dual == primal on tiny lift
def test_dual_matches_primal_on_tiny_lifted_data():
    Z, Y = _toy(n=60, d=8, k=3, seed=5)
    M = 12
    L = x2_lift(Z, M, seed=0)
    assert M <= L.shape[0]  # primal allowed
    primal = x1.OfflineRidge(L, Y, max_primal_d=M + 1)
    dual = x1.OfflineRidge(L, Y, max_primal_d=0)  # forced dual (n x n kernel)
    assert primal.mode == "primal" and dual.mode == "dual"
    for lam, Wp, Wd in zip(x1.GRID_STD, primal.solve_all(x1.GRID_STD),
                           dual.solve_all(x1.GRID_STD)):
        assert np.linalg.norm(Wp - Wd) / np.linalg.norm(Wp) < 1e-10
    for lam in x1.GRID_EXT:
        Wp = primal.solve_all([lam])[0]
        Wd = dual.solve_all([lam])[0]
        assert np.array_equal(x1.predict(L, Wp), x1.predict(L, Wd))


def x2_lift(Z, m, seed):
    """The x2 P1 lift, imported rather than reimplemented."""
    from src import x2_probe as x2

    return x2.random_lift(Z, m, seed)


def test_lift_block_shapes_deterministic_and_nonnegative():
    rng = np.random.default_rng(3)
    Xf = rng.standard_normal((10, 3, 64)).astype(np.float32)
    Xv = rng.standard_normal((6, 3, 64)).astype(np.float32)
    Xt = rng.standard_normal((7, 3, 64)).astype(np.float32)
    m = 20
    Af, Av, At, meta = x3.lift_block("grabmyo", Xf, Xv, Xt, m, 0, "tscil", 50)
    Bf, Bv, Bt, _ = x3.lift_block("grabmyo", Xf, Xv, Xt, m, 0, "tscil", 50)
    assert Af.shape == (10, m) and Av.shape == (6, m) and At.shape == (7, m)
    assert (Af >= 0).all() and (Af == 0).sum() > 0
    assert np.array_equal(Af, Bf) and np.array_equal(At, Bt)
    assert meta["m"] == m and meta["n_kernels"] == 50 and meta["d_mini"] > 0


def test_lift_block_identity_and_tscil_differ_on_grabmyo():
    rng = np.random.default_rng(4)
    Xf = rng.standard_normal((10, 28, 64)).astype(np.float32)
    Xv = rng.standard_normal((5, 28, 64)).astype(np.float32)
    Xt = rng.standard_normal((5, 28, 64)).astype(np.float32)
    Lf_t, _, _, _ = x3.lift_block("grabmyo", Xf, Xv, Xt, 20, 0, "tscil", 50)
    Lf_i, _, _, _ = x3.lift_block("grabmyo", Xf, Xv, Xt, 20, 0, "identity", 50)
    assert Lf_t.shape == Lf_i.shape == (10, 20)
    assert not np.array_equal(Lf_t, Lf_i)


# --------------------------------------------------------- step 4 + report
def test_step4_norm_uses_val_only_and_step_order():
    rows = [
        {"step": 1, "dataset": "grabmyo", "input_norm": "tscil",
         "val_acc_ext": 64.0, "acc_ext": 99.0, "dry_run": False},
        {"step": 2, "dataset": "grabmyo", "input_norm": "identity",
         "val_acc_ext": 66.0, "acc_ext": 1.0, "dry_run": False},
    ]
    assert x3.pick_step4_norm(rows) == "identity"
    rows[1]["val_acc_ext"] = 64.0  # tie -> step 1
    assert x3.pick_step4_norm(rows) == "tscil"
    with pytest.raises(ValueError):
        x3.pick_step4_norm(rows[:1])


def test_write_report_skips_dry_and_marks_edges(tmp_path):
    run = tmp_path / "raw_x3" / "wisdm_M40000_tscil_s0"
    run.mkdir(parents=True)
    base = {
        "run_id": "wisdm_M40000_tscil_s0", "step": 3, "dataset": "wisdm",
        "input_norm": "tscil", "m": 40000, "seed": 0, "dry_run": False,
        "solver": "dual", "n_kernels": 10000, "d_mini": 9996,
        "primal_gram_mib_fp32": 6103.5, "lambda_ext": 1000.0,
        "edge_ext": True, "val_acc_ext": 80.0, "acc_ext": 79.5,
        "acc_std": 79.0, "macro_ext": 79.0, "macro_std": 78.0,
        "lambda_std": 100.0, "time_sec": {"total": 3600.0},
    }
    (run / "metrics.json").write_text(json.dumps(base))
    dry = tmp_path / "raw_x3" / "wisdm_M800_dry"
    dry.mkdir(parents=True)
    (dry / "metrics.json").write_text(json.dumps(
        {**base, "run_id": "wisdm_M800_dry", "dry_run": True}))
    out = x3.write_report(tmp_path, tmp_path / "x3_report.md")
    text = out.read_text()
    assert "| wisdm | tscil | 40000 | 80.00 | 79.50 | 1000* |" in text
    assert "6104" in text
    assert text.count("| wisdm |") == 1  # dry run skipped
    assert len(text.splitlines()) <= 25
