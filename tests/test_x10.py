"""Tests for src/x10_mrh.py (spec x10_multirocket_hydra).

Feature shapes, determinism, finite values, dual/primal and dual-GCV
equivalence with x9, one tiny offline and one tiny incremental run, and the
report writer.
"""

import json

import numpy as np
import pytest

from src import x10_mrh as x10
from src import x9_gcv as x9
from src.head import add_bias


def _cfg(tmp_path=None, **over):
    cfg = {
        "dry_run": True,
        "threads": 1,
        "workers": 1,
        "scale": {
            "mr_kernels": 200,
            "hydra_kernels": 2,
            "hydra_groups": {"HY128": 8, "HY256": 16},
            "lift_m": 40,
            "lift_m_best": 60,
        },
        "results_dir": str(tmp_path or "/tmp/opencode/x10_test_results"),
        "aeon_version": "test",
        "git_hash": "test",
        "git_dirty": True,
    }
    cfg.update(over)
    return cfg


def _toy_ncl(n_classes=6, per=20, C=3, L=64, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(n_classes), per)
    X = (rng.standard_normal((y.size, C, L))
         + 0.2 * y[:, None, None]).astype(np.float32)
    yt = np.repeat(np.arange(n_classes), 8)
    Xt = (rng.standard_normal((yt.size, C, L))
          + 0.2 * yt[:, None, None]).astype(np.float32)
    return X, y, Xt, yt


# --------------------------------------------------------------- constants
def test_constants_and_grid():
    assert x10.SEED == 0
    assert np.allclose(x10.GRID, np.logspace(-6, 7, 27))
    assert x10.EXTRACTORS == ("MR", "HY128", "HY256", "MRH")
    assert x10.NORMS == ("tscil", "identity")
    assert x10.LIFT_M == 20000 and x10.LIFT_M_BEST == 40000
    assert x10.AEON_MR_KERNELS_DEFAULT == 6250


# ------------------------------------------------------- extractor features
def test_extract_blocks_shapes_and_finite():
    X, y, Xt, yt = _toy_ncl(C=3, L=200)
    scale = _cfg()["scale"]
    Xf, Xv = X[:80], X[:40]
    expect = {"MR": 1344, "HY128": 160, "HY256": 320, "MRH": 1344 + 160}
    for name in x10.EXTRACTORS:
        Z, meta = x10.extract_blocks(name, Xf, Xv, Xt, "wisdm", "identity",
                                     False, 0, scale, "HY128")
        assert len(Z) == 3
        d = expect[name]
        assert Z[0].shape == (Xf.shape[0], d)
        assert Z[1].shape == (Xv.shape[0], d)
        assert Z[2].shape == (Xt.shape[0], d)
        assert meta["d"] == d and sum(meta["d_per_extractor"]) == d
        assert meta["n_input_channels"] == 3
        assert all(np.isfinite(z).all() for z in Z)
        # env channels triple the input channel count, not the feature width
        Z2, meta2 = x10.extract_blocks(name, Xf, Xv, Xt, "wisdm", "identity",
                                       True, 0, scale, "HY128")
        assert meta2["n_input_channels"] == 9
        assert Z2[0].shape[1] == d


def test_extract_blocks_deterministic():
    X, y, Xt, yt = _toy_ncl(C=3, L=128)
    scale = _cfg()["scale"]
    for name in ("MR", "HY128"):
        Z1, _ = x10.extract_blocks(name, X[:60], X[:30], Xt, "wisdm",
                                   "tscil", True, 0, scale, "HY128")
        Z2, _ = x10.extract_blocks(name, X[:60], X[:30], Xt, "wisdm",
                                   "tscil", True, 0, scale, "HY128")
        Z3, _ = x10.extract_blocks(name, X[:60], X[:30], Xt, "wisdm",
                                   "tscil", True, 1, scale, "HY128")
        for a, b in zip(Z1, Z2):
            assert np.array_equal(a, b)
        assert not np.array_equal(Z1[0], Z3[0])


def test_extras_blocks_shapes_and_finite():
    X, y, Xt, yt = _toy_ncl(C=3, L=64)
    A = [X[:40], X[:20], Xt]
    stats = x10.extras_stats(A[0])
    outs = [x10.extras_apply(a, stats) for a in A]
    # classic 8 per channel + cov upper triangle C(C+1)/2
    d = 8 * 3 + 3 * 4 // 2
    assert outs[0].shape == (40, d) and outs[2].shape == (Xt.shape[0], d)
    assert all(np.isfinite(o).all() for o in outs)


def test_lift_blocks_shapes_deterministic_finite():
    X, y, Xt, yt = _toy_ncl(C=3, L=32)
    Z = [X[:40].reshape(40, -1).astype(np.float64),
         X[:20].reshape(20, -1).astype(np.float64),
         Xt.reshape(Xt.shape[0], -1).astype(np.float64)]
    m = x10.LIFT_BLOCK + 100  # exercises more than one column block
    L1 = x10.lift_blocks(Z, m, 0)
    L2 = x10.lift_blocks(Z, m, 0)
    L3 = x10.lift_blocks(Z, m, 1)
    for a, b in zip(L1, L2):
        assert a.shape[1] == m and np.isfinite(a).all() and (a >= 0).all()
        assert np.array_equal(a, b)
    assert not np.array_equal(L1[0], L3[0])
    assert L1[0].shape == (40, m) and L1[2].shape == (Xt.shape[0], m)


# ----------------------------------------------------------- ridge heads
def test_offline_dual_matches_primal():
    rng = np.random.default_rng(0)
    n, d, k = 40, 60, 3
    Zf = rng.standard_normal((n, d))
    Zv = rng.standard_normal((15, d))
    yv = rng.integers(0, k, size=15)
    Zt = rng.standard_normal((17, d))
    yt = rng.integers(0, k, size=17)
    Y = np.zeros((n, k))
    Y[np.arange(n), rng.integers(0, k, size=n)] = 1.0
    grid = np.logspace(-3, 4, 9)

    dual = x10.offline_solve(Zf, Y, Zv, yv, Zt, yt, grid)
    assert dual["solver"] == "dual"
    ridge = x10.x1.OfflineRidge(Zf, Y, max_primal_d=d + 1)
    assert ridge.mode == "primal"
    Ws = ridge.solve_all([float(x) for x in grid])
    accs = [x10.accuracy(x10.x1.predict(Zv, W), yv) for W in Ws]
    assert np.allclose(dual["val_accs"], accs, atol=1e-10)
    idx = int(np.argmax(accs))
    pred = x10.x1.predict(Zt, Ws[idx])
    assert dual["test_acc"] == pytest.approx(
        float(100.0 * np.mean(pred == yt)), abs=1e-10)


def test_dual_gcv_matches_x9():
    rng = np.random.default_rng(3)
    n, d, k = 30, 41, 3
    Phi = add_bias(rng.standard_normal((n, d)))
    labels = rng.integers(0, k, size=n)
    grid = np.logspace(-3, 7, 13)

    lam, W, diag, _ = x10._dual_gcv(Phi, labels, k, grid)
    lam9, W9, diag9, _ = x9.gcv_from_samples(Phi, labels, k, grid)
    cur9 = x9.dual_curves(Phi, labels, k, grid)
    assert lam == pytest.approx(lam9)
    assert np.isclose(diag["rss"], cur9["rss"][diag["lambda_idx"]], rtol=1e-8)
    assert np.allclose(W, W9, rtol=1e-8, atol=1e-10)
    assert diag["lambda_idx"] == int(np.argmin(cur9["gcv"]))
    assert np.isclose(diag["gcv_min"], float(np.min(cur9["gcv"])), rtol=1e-8)


# ------------------------------------------------------------- tiny runs
def test_tiny_stage1_run(tmp_path, monkeypatch):
    monkeypatch.setattr(x10, "_append_results_jsonl", lambda metrics: None)
    cfg = _cfg(tmp_path)
    spec = x10.stage1_spec(cfg, "grabmyo", "MR", "identity", False, False, "A")
    data = _toy_ncl(n_classes=16, per=12, C=3, L=128)
    m = x10.run_stage1(spec, data=data)
    assert m["run_id"] == "grabmyo__MR__identity__env0__pl__A"
    assert m["d"] == 1344 and m["solver"] == "dual"
    assert 0.0 <= m["val_acc"] <= 100.0 and 0.0 <= m["test_acc"] <= 100.0
    assert m["lambda"] in [float(x) for x in x10.GRID]
    assert np.isfinite(m["val_accs"]).all()
    run_dir = tmp_path / "raw_x10" / "stage1" / m["run_id"]
    assert (run_dir / "metrics.json").is_file()
    assert (run_dir / "config.json").is_file()
    # resume path (data from the process cache, as in the forked driver)
    x10._DATA["grabmyo"] = data
    try:
        again = x10.run_stage1(spec)
    finally:
        x10._DATA.pop("grabmyo", None)
    assert again["timestamp"] == m["timestamp"]


def test_tiny_stage1_head_b_run(tmp_path, monkeypatch):
    monkeypatch.setattr(x10, "_append_results_jsonl", lambda metrics: None)
    cfg = _cfg(tmp_path)
    spec = x10.stage1_spec(cfg, "grabmyo", "HY128", "identity", True, True,
                           "B20k")
    data = _toy_ncl(n_classes=16, per=12, C=3, L=128)
    m = x10.run_stage1(spec, data=data)
    assert m["head"] == "B20k" and m["extras"] is True
    assert m["d"] == cfg["scale"]["lift_m"]
    assert m["d_pre"] > m["d"]
    assert 0.0 <= m["val_acc"] <= 100.0 and np.isfinite(m["test_acc"])


def test_tiny_incremental_run(tmp_path, monkeypatch):
    monkeypatch.setattr(x10, "_append_results_jsonl", lambda metrics: None)
    cfg = _cfg(tmp_path)
    base = {"dataset": "uwave", "extractor": "MR", "norm": "identity",
            "env": True, "extras": False, "head": "A", "mrh_groups": "HY128"}
    spec = x10.stage2_spec(cfg, base, 0)
    data = _toy_ncl(n_classes=8, per=15, C=3, L=64)
    m = x10.run_incremental(spec, data=data)
    assert m["stage"] == 2 and m["n_tasks"] == 4
    assert len(m["lambdas_per_task"]) == 4
    assert all(lam in [float(x) for x in x9.GCV_GRID]
               for lam in m["lambdas_per_task"])
    assert len(m["acc_matrix"]) == 4
    for t, row in enumerate(m["acc_matrix"]):
        assert len(row) == 4
        assert all(row[j] is None for j in range(t + 1, 4))
        assert all(np.isfinite(row[j]) for j in range(t + 1))
    assert 0.0 <= m["final_acc"] <= 100.0
    assert np.isfinite([m["avg_inc_acc"], m["avg_forgetting"],
                        m["oracle_final_acc"], m["val_acc_final"]]).all()
    run_dir = tmp_path / "raw_x10" / "stage2" / m["run_id"]
    assert (run_dir / "metrics.json").is_file()


# ----------------------------------------------------------------- report
def test_report_writer(tmp_path):
    raw = tmp_path / "raw_x10" / "stage1"
    rows = [
        ("grabmyo", "MR", "identity", False, False, "A", 49728, 70.0, 71.0, 100.0),
        ("grabmyo", "MR", "identity", False, True, "B20k", 20000, 74.0, 75.0, 10.0),
        ("wisdm", "HY128", "tscil", True, False, "A", 10240, 60.0, 61.0, 1.0),
    ]
    for ds, ex, norm, env, extras, head, d, val, test, lam in rows:
        rid = x10.stage1_run_id(ds, ex, norm, env, extras, head)
        p = raw / rid
        p.mkdir(parents=True)
        (p / "metrics.json").write_text(json.dumps({
            "stage": 1, "run_id": rid, "dataset": ds, "extractor": ex,
            "norm": norm, "env": env, "extras": extras, "head": head, "d": d,
            "val_acc": val, "test_acc": test, "lambda": lam, "edge": False,
            "dry_run": False, "time_sec": {"total": 5.0}}))
    # a dry row must be ignored
    dry = raw / "grabmyo__MR__tscil__env0__pl__A"
    dry.mkdir(parents=True)
    (dry / "metrics.json").write_text(json.dumps({
        "stage": 1, "run_id": "x", "dataset": "grabmyo", "extractor": "MR",
        "norm": "tscil", "env": False, "extras": False, "head": "A", "d": 1,
        "val_acc": 1.0, "test_acc": 1.0, "lambda": 1.0, "edge": False,
        "dry_run": True, "time_sec": {"total": 1.0}}))
    path = x10.write_report(tmp_path, tmp_path / "x10_report.md")
    text = path.read_text()
    assert "| 1 | grabmyo | MR | identity | 0 | 1 | B20k | 20000 | 74.00 |" in text
    assert "| 1 | wisdm | HY128 | tscil | 1 | 0 | A | 10240 | 60.00 |" in text
    assert "VAL sweep grabmyo" in text
    assert "Stage 2: pending" in text


def test_pick_variant_and_best():
    rows = []
    for norm, env, val in (("tscil", False, 60.0), ("tscil", True, 61.0),
                           ("identity", False, 70.0), ("identity", True, 70.0)):
        rows.append({"stage": 1, "dataset": "grabmyo", "extractor": "HY128",
                     "norm": norm, "env": env, "extras": False, "head": "A",
                     "val_acc": val, "test_acc": val, "lambda": 1.0,
                     "edge": False, "d": 10, "time_sec": {"total": 1.0}})
    best = x10.pick_variant(rows, "grabmyo", "HY128")
    # tie on 70.0 goes to identity/env-off (earlier in PICK_ORDER)
    assert best["norm"] == "identity" and best["env"] is False
    assert x10.pick_best(rows, "grabmyo")["val_acc"] == 70.0
