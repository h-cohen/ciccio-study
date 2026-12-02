"""Tests for src/x9_gcv.py (spec x9_gcv).

Spec unit test: GCV RSS and df from the recursive sufficient statistics equal
the direct computation on tiny data, and the argmin matches a brute-force GCV.
"""

import json

import numpy as np
import pytest

from src import x9_gcv as x9
from src.head import RecursiveRidge, add_bias


def _tiny_cfg(**over):
    cfg = {
        "dry_run": True,
        "threads": 1,
        "scale": {"mini": 30, "lift_m": 24},
        "results_dir": "/tmp/opencode/x9_test_results",
        "aeon_version": "test",
        "git_hash": "test",
        "git_dirty": True,
    }
    cfg.update(over)
    return cfg


def _toy_data(n_classes=8, per_class=40, C=3, L=64, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(n_classes), per_class)
    X = (rng.standard_normal((y.size, C, L)) + 0.1 * y[:, None, None]).astype(np.float32)
    yt = np.repeat(np.arange(n_classes), 10)
    Xt = (rng.standard_normal((yt.size, C, L)) + 0.1 * yt[:, None, None]).astype(np.float32)
    return X, y, Xt, yt


def _stats(n=40, d_raw=6, n_classes=3, seed=0):
    """One-task recursive state from tiny random features and one-hot targets."""
    rng = np.random.default_rng(seed)
    Phi = add_bias(rng.standard_normal((n, d_raw)))
    labels = rng.integers(0, n_classes, size=n)
    head = RecursiveRidge(Phi.shape[1], n_classes)
    head.update(Phi, labels, n_seen_after=n_classes)
    Y = np.zeros((n, n_classes))
    Y[np.arange(n), labels] = 1.0
    return head, Phi, Y, labels


def _direct_fit(Phi, Y, lam):
    """Direct ridge fit; residual sum of squares and hat-matrix trace."""
    d = Phi.shape[1]
    A = Phi.T @ Phi + float(lam) * np.eye(d)
    W = np.linalg.solve(A, Phi.T @ Y)
    rss = float(np.sum((Y - Phi @ W) ** 2))
    df = float(np.trace(Phi @ np.linalg.solve(A, Phi.T)))
    return W, rss, df


# ------------------------------------------------------------ spec unit test
def test_gcv_rss_df_match_direct_computation():
    head, Phi, Y, _ = _stats()
    grid = np.array([1e-2, 0.3, 1.0, 10.0, 100.0])
    cur = x9.gcv_curves(head, grid)
    n = Phi.shape[0]
    for i, lam in enumerate(grid):
        _, rss, df = _direct_fit(Phi, Y, lam)
        assert np.isclose(cur["rss"][i], rss, rtol=1e-8, atol=1e-10)
        assert np.isclose(cur["df"][i], df, rtol=1e-8, atol=1e-10)
        assert np.isclose(cur["gcv"][i], n * rss / (n - df) ** 2, rtol=1e-8)


def test_gcv_argmin_matches_bruteforce():
    head, Phi, Y, _ = _stats(seed=3)
    grid = np.logspace(-3, 7, 41)
    cur = x9.gcv_curves(head, grid)
    n = Phi.shape[0]
    brute = np.array([n * _direct_fit(Phi, Y, lam)[1]
                      / (n - _direct_fit(Phi, Y, lam)[2]) ** 2 for lam in grid])
    assert np.isfinite(cur["gcv"]).all() and (cur["gcv"] > 0).all()
    assert int(np.argmin(cur["gcv"])) == int(np.argmin(brute))


def test_gcv_rss_stable_when_underdetermined_small_lambda():
    """n < d and an interpolating fit: RSS is the tiny residual, not O(n) noise.

    The direct float64 solve is itself inaccurate here (condition number
    ~ s_max/lambda), so the reference is the spec's literal formula evaluated
    in longdouble, where the cancellation is harmless.
    """
    rng = np.random.default_rng(5)
    n, d_raw = 25, 60
    Phi = add_bias(rng.standard_normal((n, d_raw)))
    labels = (np.arange(n) >= 13).astype(np.int64)
    head = RecursiveRidge(Phi.shape[1], 2)
    head.update(Phi, labels, n_seen_after=2)
    grid = np.logspace(-6, 2, 9)
    cur = x9.gcv_curves(head, grid)

    S, U = np.linalg.eigh(head.G)
    B = (U.T @ head.C).astype(np.longdouble)
    B2 = B * B
    for i, lam in enumerate(grid):
        lam_ld = np.longdouble(lam)
        inv = np.longdouble(1.0) / (S.astype(np.longdouble) + lam_ld)
        S_ld = S.astype(np.longdouble)
        rss_ld = np.longdouble(n) - np.sum(
            B2 * (2 * inv - S_ld * inv * inv)[:, None])
        df_ld = np.sum(S_ld * inv)
        assert np.isclose(cur["rss"][i], float(rss_ld), rtol=1e-6, atol=1e-12), lam
        assert np.isclose(cur["df"][i], float(df_ld), rtol=1e-8, atol=1e-10), lam


def test_gcv_solve_returns_ridge_solution_at_selected_lambda():
    head, Phi, Y, _ = _stats(seed=1)
    grid = np.logspace(-3, 7, 41)
    lam, W, diag, decomp = x9.gcv_solve(head, grid, keep_decomp=True)
    assert lam in [float(x) for x in grid]
    assert diag["gcv_min"] == float(np.min(x9.gcv_curves(head, grid)["gcv"]))
    W_direct, _, _ = _direct_fit(Phi, Y, lam)
    assert np.linalg.norm(W - W_direct) / np.linalg.norm(W_direct) < 1e-8
    # the retained decomposition reproduces the same solution
    assert np.linalg.norm(x9.solution_from_decomp(decomp, lam) - W) < 1e-10


def test_dual_gcv_matches_primal():
    """The n x n sample-space eigensystem gives the same GCV as the d x d one."""
    rng = np.random.default_rng(7)
    n, d_raw, n_classes = 30, 50, 3
    Phi = add_bias(rng.standard_normal((n, d_raw)))
    labels = rng.integers(0, n_classes, size=n)
    head = RecursiveRidge(Phi.shape[1], n_classes)
    head.update(Phi, labels, n_seen_after=n_classes)
    Y = np.zeros((n, n_classes))
    Y[np.arange(n), labels] = 1.0
    grid = np.logspace(-3, 7, 13)

    primal = x9.gcv_curves(head, grid)
    lam, W, diag, decomp = x9.gcv_from_samples(
        Phi, labels, n_classes, grid, keep_decomp=True)
    dual = x9.dual_curves(Phi, labels, n_classes, grid)
    assert diag["estimator"] == "dual"
    assert np.allclose(primal["rss"], dual["rss"], rtol=1e-8, atol=1e-12)
    assert np.allclose(primal["gcv"], dual["gcv"], rtol=1e-6)
    assert np.allclose(primal["df"], dual["df"], rtol=1e-8, atol=1e-12)
    assert int(np.argmin(primal["gcv"])) == diag["lambda_idx"]
    assert lam in [float(x) for x in grid]
    W_direct, _, _ = _direct_fit(Phi, Y, lam)
    assert np.linalg.norm(W - W_direct) / np.linalg.norm(W_direct) < 1e-8
    assert np.linalg.norm(x9.solution_from_decomp(decomp, lam) - W) / \
        np.linalg.norm(W) < 1e-10


# ---------------------------------------------------- recursive == joint (tiny run)
def test_tiny_run_per_task_lambdas_and_joint_equivalence():
    cfg = _tiny_cfg(debug=True)
    metrics, dbg = x9.run_protocol("uwave", 0, 0, cfg, method="lift",
                                   data=_toy_data())
    assert metrics["method"] == "lift" and metrics["dry_run"] is True
    assert metrics["input_norm"] in x9.x6.NORMS
    assert len(metrics["lambdas_per_task"]) == 4
    assert all(lam in [float(x) for x in x9.GCV_GRID]
               for lam in metrics["lambdas_per_task"])
    assert len(metrics["acc_matrix"]) == 4
    for t, row in enumerate(metrics["acc_matrix"]):
        assert len(row) == 4 and all(row[j] is None for j in range(t + 1, 4))
        assert all(np.isfinite(row[j]) for j in range(t + 1))
    assert 0.0 <= metrics["final_acc"] <= 100.0
    assert dbg["n_seen_after"][-1] == 8

    # final head = joint ridge on all stacked fit data at that task's lambda
    Phi = np.vstack([b[0] for b in dbg["fit_blocks"]])
    labels = np.concatenate([b[1] for b in dbg["fit_blocks"]])
    Y = np.zeros((Phi.shape[0], dbg["n_classes"]))
    Y[np.arange(labels.size), labels] = 1.0
    W_joint, _, _ = _direct_fit(Phi, Y, dbg["lambda_final"])
    rel = np.linalg.norm(dbg["W_final"] - W_joint) / np.linalg.norm(W_joint)
    assert rel < 1e-6


def test_tiny_run_c1_method_shapes():
    cfg = _tiny_cfg()
    metrics, _ = x9.run_protocol("uwave", 0, 0, cfg, method="c1",
                                 data=_toy_data())
    assert metrics["method"] == "c1"
    assert metrics["d"] == metrics["d_raw"] > 0
    assert metrics["d_prime"] == metrics["d"] + 1
    assert len(metrics["lambdas_per_task"]) == 4
    assert 0.0 <= metrics["final_acc"] <= 100.0
    assert np.isfinite(metrics["avg_inc_acc"])


# ---------------------------------------------------------------- outputs
def test_run_one_writes_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(x9, "_append_results_jsonl", lambda metrics: None)
    cfg = _tiny_cfg(results_dir=str(tmp_path))
    m = x9.run_one("uwave", "lift", 0, 0, cfg, data=_toy_data())
    run_dir = tmp_path / "raw_x9" / "uwave_lift_o0_s0_dry"
    assert (run_dir / "metrics.json").is_file()
    assert (run_dir / "config.json").is_file()
    saved = json.loads((run_dir / "metrics.json").read_text())
    cfg_saved = json.loads((run_dir / "config.json").read_text())
    assert saved["run_id"] == "uwave_lift_o0_s0_dry" == m["run_id"]
    assert cfg_saved["input_norm"] == saved["input_norm"]
    assert cfg_saved["method"] == "lift"

    again = x9.run_one("uwave", "lift", 0, 0, cfg)
    assert again["timestamp"] == m["timestamp"]


def test_report_compares_methods_to_x6_and_c1(tmp_path):
    raw = tmp_path / "raw_x9"
    rows = [
        ("wisdm", "lift", 0, [1.0, 10.0], 80.0, 84.0, 7.0),
        ("wisdm", "lift", 1, [100.0, 1000.0], 76.0, 82.0, 9.0),
        ("wisdm", "c1", 0, [1e4, 1e4], 64.0, 75.0, 14.0),
        ("grabmyo", "c1", 0, [1e5], 50.0, 70.0, 15.0),
    ]
    for dataset, method, o, lams, fin, inc, forg in rows:
        d = raw / f"{dataset}_{method}_o{o}_s0"
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps({
            "run_id": f"{dataset}_{method}_o{o}_s0", "dataset": dataset,
            "method": method, "order_idx": o, "seed": 0, "dry_run": False,
            "input_norm": "tscil", "lambdas_per_task": lams,
            "final_acc": fin, "avg_inc_acc": inc, "avg_forgetting": forg,
        }))
    dry = raw / "wisdm_lift_o0_s0_dry"
    dry.mkdir(parents=True)
    (dry / "metrics.json").write_text(json.dumps({
        "run_id": "wisdm_lift_o0_s0_dry", "dataset": "wisdm", "method": "lift",
        "order_idx": 0, "seed": 0, "dry_run": True, "input_norm": "tscil",
        "lambdas_per_task": [1.0], "final_acc": 1.0, "avg_inc_acc": 1.0,
        "avg_forgetting": 0.0,
    }))
    x6 = tmp_path / "raw_x6" / "wisdm_o0_s0"
    x6.mkdir(parents=True)
    (x6 / "metrics.json").write_text(json.dumps({
        "run_id": "wisdm_o0_s0", "dataset": "wisdm", "order_idx": 0,
        "seed": 0, "dry_run": False, "final_acc": 78.0,
    }))
    agg = tmp_path / "agg"
    agg.mkdir()
    (agg / "main.csv").write_text(
        "dataset,cond,final_acc_mean\nwisdm,C1,65.77\ngrabmyo,C1,51.0\n")
    path = x9.write_report(tmp_path, tmp_path / "x9_report.md")
    text = path.read_text()
    assert "| wisdm | lift | 0 | 1, 10 | 80.00 |" in text
    assert "wisdm_lift_o0_s0_dry" not in text
    assert "78.00" in text            # x6 reference mean
    assert "65.77" in text            # C1 reference
    assert "| wisdm | lift | 2" not in text
    assert "80.02" in text and "82.46" in text   # TRACE references
