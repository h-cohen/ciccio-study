"""Tests for src/x6_incremental.py (spec x6_incremental)."""

import json

import numpy as np
import pytest

from src import x2_probe as x2
from src import x6_incremental as x6
from src.head import add_bias, standardize_fit


def _tiny_cfg(**over):
    cfg = {
        "dry_run": True,
        "threads": 1,
        "scale": {"mini": 30, "lift_m": 24},
        "results_dir": "/tmp/opencode/x6_test_results",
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


def _joint_solution(blocks, n_classes, lam):
    """Independent joint ridge solve on the stacked lifted fit features."""
    Phi = np.vstack([b[0] for b in blocks])
    labels = np.concatenate([b[1] for b in blocks])
    Y = np.zeros((Phi.shape[0], n_classes), dtype=np.float64)
    Y[np.arange(labels.size), labels] = 1.0
    G = Phi.T @ Phi
    C = Phi.T @ Y
    W = np.linalg.solve(G + float(lam) * np.eye(Phi.shape[1]), C)
    return W, G, C


# ------------------------------------------------- recursive == joint (unit)
def test_recursive_equals_joint_on_lifted_features():
    rng = np.random.default_rng(0)
    n_tasks, n_per_task, d_raw, m = 3, 40, 9, 16
    P = rng.standard_normal((n_tasks * n_per_task, d_raw))
    mean, std = standardize_fit(P[:n_per_task])          # task-0 fit statistics
    R = x2.random_projection(d_raw, m, 0)
    L = x6.lift_features(P, mean, std, R)
    assert L.shape == (n_tasks * n_per_task, m) and (L >= 0).all()

    blocks, n_seen = [], []
    for t in range(n_tasks):
        sl = slice(t * n_per_task, (t + 1) * n_per_task)
        labels = rng.integers(2 * t, 2 * t + 2, size=n_per_task)
        blocks.append((add_bias(L[sl]), labels))
        n_seen.append(2 * (t + 1))

    lam = 0.7
    head, Ws = x6.fit_incremental(blocks, 2 * n_tasks, n_seen, lam)
    assert [W.shape for W in Ws] == [(m + 1, 2), (m + 1, 4), (m + 1, 6)]

    W_joint, G, C = _joint_solution(blocks, 2 * n_tasks, lam)
    rec = Ws[-1]
    rel = np.linalg.norm(rec - W_joint) / np.linalg.norm(W_joint)
    assert rel < 1e-6
    Phi = np.vstack([b[0] for b in blocks])
    assert np.allclose(head.G, G, rtol=0.0, atol=1e-10)
    assert np.allclose(head.C, C, rtol=0.0, atol=1e-10)
    assert np.array_equal(head.predict(Phi, rec), np.argmax(Phi @ W_joint, axis=1))


# ------------------------------------------- recursive == joint (tiny run)
def test_tiny_run_recursive_equals_joint():
    cfg = _tiny_cfg(debug=True)
    metrics, dbg = x6.run_protocol("uwave", 0, 0, cfg, data=_toy_data())

    assert metrics["dataset"] == "uwave" and metrics["dry_run"] is True
    assert metrics["input_norm"] in x6.NORMS
    assert metrics["lambda"] in [float(x) for x in x6.LAMBDAS]
    assert metrics["d"] == 24 and metrics["d_prime"] == 25
    assert len(metrics["acc_matrix"]) == len(metrics["acc_per_task"]) == 4
    for t, row in enumerate(metrics["acc_matrix"]):
        assert len(row) == 4 and all(row[j] is None for j in range(t + 1, 4))
        assert all(np.isfinite(row[j]) for j in range(t + 1))
    assert 0.0 <= metrics["final_acc"] <= 100.0
    assert metrics["avg_forgetting"] >= -1e-9
    assert metrics["memory_mib"]["float64"] > metrics["memory_mib"]["float32"] > 0
    assert dbg["n_seen_after"][-1] == 8

    # recursive state after the last task == joint ridge on the stacked blocks
    W_joint, G, C = _joint_solution(dbg["fit_blocks"], dbg["n_classes"], dbg["lambda"])
    rel = np.linalg.norm(dbg["W_final"] - W_joint) / np.linalg.norm(W_joint)
    assert rel < 1e-6
    assert np.allclose(G, G.T)


# -------------------------------------------------------------- features
def test_frozen_task0_statistics_and_determinism():
    rng = np.random.default_rng(1)
    P0 = rng.standard_normal((30, 7))
    P1 = rng.standard_normal((11, 7)) * 3.0
    mean, std = standardize_fit(P0)
    R = x2.random_projection(7, 12, 0)
    L0a = x6.lift_features(P0, mean, std, R)
    L0b = x6.lift_features(P0, mean, std, R)
    L1 = x6.lift_features(P1, mean, std, R)
    assert np.array_equal(L0a, L0b)          # deterministic lift
    assert L0a.shape == (30, 12) and L1.shape == (11, 12)
    assert (L0a >= 0).all() and (L1 >= 0).all()
    assert (L0a > 0).any()                   # ReLU is not all-zero
    # applying the frozen task-0 statistics is not the same as refitting them
    m1, s1 = standardize_fit(P1)
    assert not np.allclose(m1, mean)

    # different seeds give different lifts
    L0c = x6.lift_features(P0, mean, std, x2.random_projection(7, 12, 1))
    assert not np.array_equal(L0a, L0c)


def test_raw_features_dims_and_shapes():
    from src import features as feat
    from src import x3_wide_lift as x3
    from src import x4_grabmyo as x4

    X = _toy_data(C=4)[0][:16]
    tr = feat.make_transform("C1", 0, 20, n_jobs=1)
    A = x3._input_norm("identity", X, "uwave")
    feat.fit_transform(tr, x4.emg_channels(A))
    P = x6.raw_features(tr, A)
    d_mini = int(np.asarray(tr.transform(x4.emg_channels(A))).shape[1])
    assert P.shape == (16, d_mini + 8 * 4 + 4 * 5 // 2)
    assert np.isfinite(P).all()
    # the covariance block is data free and independent of a refit transform
    assert np.array_equal(P[:, d_mini + 8 * 4:], x4.cov_tangent_features(A))


def test_one_hot_and_pose():
    y = np.array([0, 1, 1, 0])
    Y = x6.one_hot(y, 2)
    assert Y.shape == (4, 2) and np.array_equal(Y.sum(axis=1), np.ones(4))
    assert np.array_equal(np.argmax(Y, axis=1), y)
    with pytest.raises(AssertionError):
        x6.one_hot(np.array([2]), 2)


# ---------------------------------------------------------------- outputs
def test_run_one_writes_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(x6, "_append_results_jsonl", lambda metrics: None)
    cfg = _tiny_cfg(results_dir=str(tmp_path))
    m = x6.run_one("uwave", 0, 0, cfg, data=_toy_data())
    run_dir = tmp_path / "raw_x6" / "uwave_o0_s0_dry"
    assert (run_dir / "metrics.json").is_file()
    assert (run_dir / "config.json").is_file()
    saved = json.loads((run_dir / "metrics.json").read_text())
    cfg_saved = json.loads((run_dir / "config.json").read_text())
    assert saved["run_id"] == "uwave_o0_s0_dry" == m["run_id"]
    assert cfg_saved["input_norm"] == saved["input_norm"]
    assert cfg_saved["lambda"] == saved["lambda"]
    assert cfg_saved["early_stop_used"] is False
    assert cfg_saved["notes"].startswith("bias column kept")

    # resume: an identical request returns the stored metrics without rerunning
    again = x6.run_one("uwave", 0, 0, cfg)
    assert again["timestamp"] == m["timestamp"]


def test_report_skips_dry_and_compares_to_c1(tmp_path):
    raw = tmp_path / "raw_x6"
    rows = [
        ("wisdm", 0, "identity", 100.0, 62.0, 78.0, 12.0),
        ("wisdm", 1, "identity", 1000.0, 66.0, 80.0, 10.0),
        ("grabmyo", 0, "identity", 1e7, 51.0, 70.0, 15.0),
    ]
    for dataset, o, norm, lam, fin, inc, forg in rows:
        d = raw / f"{dataset}_o{o}_s0"
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps({
            "run_id": f"{dataset}_o{o}_s0", "dataset": dataset, "order_idx": o,
            "seed": 0, "dry_run": False, "input_norm": norm, "lambda": lam,
            "lambda_grid": [1e-3, 1e7], "final_acc": fin, "avg_inc_acc": inc,
            "avg_forgetting": forg,
        }))
    dry = raw / "wisdm_o0_s0_dry"
    dry.mkdir(parents=True)
    (dry / "metrics.json").write_text(json.dumps({
        "run_id": "wisdm_o0_s0_dry", "dataset": "wisdm", "order_idx": 0,
        "seed": 0, "dry_run": True, "input_norm": "tscil", "lambda": 1.0,
        "lambda_grid": [1e-3, 1e7], "final_acc": 1.0, "avg_inc_acc": 1.0,
        "avg_forgetting": 0.0,
    }))
    agg = tmp_path / "agg"
    agg.mkdir()
    (agg / "main.csv").write_text(
        "dataset,cond,final_acc_mean\nwisdm,C1,65.766484\ngrabmyo,C1,56.165331\n")

    path = x6.write_report(tmp_path, tmp_path / "rep.md")
    text = path.read_text()
    lines = text.splitlines()
    assert len(lines) <= 20
    assert "| wisdm | 0 | identity | 100 |" in text
    assert "| grabmyo | 0 | identity | 1e+07* |" in text
    assert "wisdm_o0_s0_dry" not in text
    assert "| wisdm | 64.00 | 2.83 | 65.77 | 80.02 |" in text
    assert "| grabmyo | 51.00 | nan | 56.17 | 82.46 |" in text
    assert x6.read_c1("wisdm", tmp_path) == pytest.approx(65.766484)
    assert x6.read_c1("har", tmp_path) is None


def test_parse_int_list_and_seed_guard():
    assert x6.parse_int_list("0-4") == [0, 1, 2, 3, 4]
    assert x6.parse_int_list("4,2") == [2, 4]
    with pytest.raises(ValueError):
        x6.parse_int_list(",")
    with pytest.raises(SystemExit):
        x6.main(["--seed", "1"])
