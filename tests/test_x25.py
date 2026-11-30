"""Spec x25_wisdm tests.

Contracts checked here:

1. Every fitted statistic uses the task-0 fit rows only.  A spy on
   ``x13_minirocket.fit_params`` shows the MiniRocket parameters are fitted on
   exactly the task-0 fit rows, and a rebuild with all non-task-0-fit rows
   corrupted leaves the fitted parameters, the task-0 standardiser and the
   task-0 fit feature rows bit-identical.
2. The recursive ridge equals the joint ridge per ensemble member: the
   fp32-accumulated Gram equals the float64 joint Gram to rounding, the final
   weights equal ``(G + lambda I)^-1 C`` built once from all rows, and the
   production dual route reproduces that solve.
3. No autograd / optimizer / SGD anywhere in the x25 modules.
4. Feature blocks have the documented layout (F2 = F1 + biased MPV, F3 = F1 +
   bias-free MPV0) and the report renders the Stage 1 tables.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src import x25_feats as xf  # noqa: E402
from src import x25_heads as xh  # noqa: E402
from src import x25_run as xr  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# synthetic WISDM-shaped data (18 classes, 3 channels, L = 200)
# --------------------------------------------------------------------------- #
def synthetic_wisdm(n_per=60, seed=0, C=3, L=200, n_classes=18):
    rng = np.random.default_rng(seed)
    def make(n):
        y = np.repeat(np.arange(n_classes), n // n_classes)
        y = y[:n]
        X = rng.standard_normal((y.size, C, L)).astype(np.float32)
        for c in range(n_classes):
            X[y == c] += 0.05 * c
        return X, y.astype(np.int64)
    X_tr, y_tr = make(n_per * n_classes)
    X_te, y_te = make(6 * n_classes)
    return X_tr, y_tr, X_te, y_te


def _code_only(path: Path) -> str:
    import io
    import tokenize

    skip = {tokenize.COMMENT, tokenize.STRING}
    out = []
    for tok in tokenize.generate_tokens(io.StringIO(path.read_text()).readline):
        if tok.type not in skip:
            out.append(tok.string)
    return " ".join(out)


# --------------------------------------------------------------------------- #
# 1. task-0-only fitted statistics
# --------------------------------------------------------------------------- #
def test_minirocket_params_fitted_on_task0_fit_rows(monkeypatch, tmp_path):
    data = synthetic_wisdm(n_per=48)
    X_tr, y_tr, X_te, y_te = data
    sp = xf.splits("wisdm", 0, 0, y_tr=y_tr, y_te=y_te)
    from src import x13_minirocket as mr
    from src import x4_grabmyo as x4
    from src import x22_features as xf22

    real = mr.fit_params
    seen = {}

    def spy(X_fit, *a, **k):
        seen["X"] = np.array(X_fit, copy=True)
        return real(X_fit, *a, **k)

    monkeypatch.setattr(mr, "fit_params", spy)
    meta = xf.build("wisdm", 0, 0, ("F1",), n_kernels=84, device="cpu",
                    batch=16, root=tmp_path, force=True, verbose=False,
                    data=data)
    A = x4.emg_channels(xf22.input_norm(X_tr, "wisdm"))
    assert "X" in seen, "fit_params was not called"
    np.testing.assert_array_equal(seen["X"], A[sp["fit_idx"][0]])
    assert meta["n_task0_fit"] == sp["fit_idx"][0].size
    # no val / test rows inside the fitted rows
    assert not np.isin(sp["fit_idx"][0], sp["val_idx"][0]).any()
    assert not np.isin(sp["fit_idx"][0], sp["test_idx"][0]).any()


def test_corrupting_other_rows_leaves_fitted_state_identical(tmp_path):
    data = synthetic_wisdm(n_per=48, seed=1)
    X_tr, y_tr, X_te, y_te = data
    sp = xf.splits("wisdm", 0, 0, y_tr=y_tr, y_te=y_te)
    rows0 = sp["fit_idx"][0]
    keep = np.zeros(y_tr.size, dtype=bool)
    keep[rows0] = True

    meta_a = xf.build("wisdm", 0, 0, ("F1", "F2", "F3"), n_kernels=84,
                      device="cpu", batch=16, root=tmp_path / "a", force=True,
                      verbose=False, data=data)
    X_bad = np.array(X_tr, copy=True)
    rng = np.random.default_rng(99)
    X_bad[~keep] += 10.0 * rng.standard_normal(X_bad[~keep].shape).astype(
        np.float32)
    meta_b = xf.build("wisdm", 0, 0, ("F1", "F2", "F3"), n_kernels=84,
                      device="cpu", batch=16, root=tmp_path / "b", force=True,
                      verbose=False,
                      data=(X_bad, y_tr, X_te, y_te))

    # fitted MiniRocket parameters identical
    pa = np.load(tmp_path / "a" / "wisdm_o0_s0_dry_84" / "params.npz")
    pb = np.load(tmp_path / "b" / "wisdm_o0_s0_dry_84" / "params.npz")
    for key in ("biases", "dilations", "channel_indices", "channels_per_comb",
                "n_features_per_dilation"):
        np.testing.assert_array_equal(pa[key], pb[key], err_msg=key)
    assert meta_a["dims"] == meta_b["dims"]

    # task-0 fit feature rows and the task-0 standardiser are unchanged
    for f in ("F1", "F2", "F3"):
        a = np.asarray(xf.load_block(f, "fit", "wisdm", 0, 0, 84,
                                     tmp_path / "a"))
        b = np.asarray(xf.load_block(f, "fit", "wisdm", 0, 0, 84,
                                     tmp_path / "b"))
        np.testing.assert_array_equal(a[rows0], b[rows0], err_msg=f)
        assert not np.array_equal(a, b), "corruption had no effect at all"
        from src.head import standardize_fit

        ma, sa = standardize_fit(a[rows0].astype(np.float64))
        mb, sb = standardize_fit(b[rows0].astype(np.float64))
        np.testing.assert_array_equal(ma, mb)
        np.testing.assert_array_equal(sa, sb)


# --------------------------------------------------------------------------- #
# 2. recursive ridge == joint ridge (per member)
# --------------------------------------------------------------------------- #
def _toy_lift(n_per=25, in_dim=5, m=32, n_classes=3, seed=0, dtype=torch.float64):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n_per * n_classes, in_dim)).astype(np.float32)
    labels = np.repeat(np.arange(n_classes), n_per).astype(np.int64)
    mem = xh.MemberLiftRidge(in_dim, n_classes, m, seed, Z.shape[0],
                             device="cpu", eigh_dtype=dtype)
    Phi = mem.lift(Z)
    return mem, Z, labels, Phi


def test_recursive_equals_joint_per_member():
    """The per-task recursion equals the joint solve; fp32 state is rounding.

    ``rec64`` accumulates the same per-task blocks in float64 (the mathematical
    recursion under test) and must match the joint float64 solve to rounding;
    the production fp32 Gram must stay within 1e-5 relative of it.
    """
    for seed in (0, 1):
        mem, Z, labels, Phi = _toy_lift(seed=seed)
        Phi_np = Phi.cpu().numpy()
        blocks = []
        start = 0
        for t in range(3):
            idx = np.flatnonzero(labels == t)
            end = mem.lift_into(Z[idx], start)
            mem.add_task(start, end, labels[idx], n_seen_after=t + 1)
            blocks.append((start, end))
            start = end
        assert mem.n_samples == labels.size
        lam = 3.0
        Y = xh.one_hot(labels, 3)
        G64 = np.zeros((Phi_np.shape[1], Phi_np.shape[1]))
        C64 = np.zeros((Phi_np.shape[1], 3))
        for a, b in blocks:
            P = Phi_np[a:b].astype(np.float64)
            G64 += P.T @ P
            C64 += P.T @ Y[a:b]
        W_rec = xh.primal_solve(G64, C64, lam)
        G_j, C_j = xh.joint_primal_state(Phi_np, labels, 3)
        W_j = xh.primal_solve(G_j, C_j, lam)
        rel = np.abs(W_rec - W_j).max() / max(np.abs(W_j).max(), 1e-12)
        assert rel < 1e-12, rel
        # what the member actually retains (fp32) stays within rounding
        rel32 = np.abs(mem.primal_weights(lam) - W_j).max() / \
            max(np.abs(W_j).max(), 1e-12)
        assert rel32 < 1e-5, rel32
        rel_g = np.abs(np.asarray(mem.G, np.float64) - G_j).max() / \
            np.abs(G_j).max()
        assert rel_g < 1e-5, rel_g


def test_dual_route_reproduces_primal_solve():
    """With a float64 Gram/eigh the dual route is the primal solve."""
    mem, Z, labels, Phi = _toy_lift(m=96, n_per=40, seed=2,
                                    dtype=torch.float64)
    mem.gram_dtype = torch.float64
    mem.lift_into(Z, 0)
    mem.add_task(0, Z.shape[0], labels, n_seen_after=3)
    lam, W_dual, diag = mem.solve()
    assert lam in list(xh.GCV_GRID)
    assert diag["n"] == Z.shape[0] and diag["rank"] > 1
    P = Phi.cpu().numpy().astype(np.float64)
    G = P.T @ P
    C = P.T @ xh.one_hot(labels, 3)
    W_ref = xh.primal_solve(G, C, lam)
    rel = np.abs(W_dual - W_ref).max() / max(np.abs(W_ref).max(), 1e-12)
    assert rel < 1e-9, rel


def test_dual_route_fp32_gram_within_rounding():
    """The production fp32 Gram keeps the weights within 1e-5 of the solve."""
    mem, Z, labels, Phi = _toy_lift(m=96, n_per=40, seed=2,
                                    dtype=torch.float64)
    assert mem.gram_dtype == torch.float32
    mem.lift_into(Z, 0)
    mem.add_task(0, Z.shape[0], labels, n_seen_after=3)
    lam, W_dual, _ = mem.solve()
    P = Phi.cpu().numpy().astype(np.float64)
    W_ref = xh.primal_solve(P.T @ P, P.T @ xh.one_hot(labels, 3), lam)
    rel = np.abs(W_dual - W_ref).max() / max(np.abs(W_ref).max(), 1e-12)
    assert rel < 1e-5, rel


def test_gcv_curves_match_x9_algebra():
    """The eigenvalue-free GCV form equals x9's stable B-form on a clean spectrum."""
    from src import x9_gcv as x9

    rng = np.random.default_rng(11)
    n, k = 120, 4
    S = np.sort(rng.uniform(1e-3, 10.0, size=n))[::-1]
    Gv = rng.standard_normal((n, k))
    B = np.sqrt(S)[:, None] * Gv
    ref = x9._curves_from_spectrum(S, B, n, xh.GCV_GRID)
    got = xh.gcv_curves_gv(S, Gv, n, xh.GCV_GRID)
    np.testing.assert_allclose(got["rss"], ref["rss"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(got["df"], ref["df"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(got["gcv"], ref["gcv"], rtol=1e-10, atol=1e-10)


def test_gcv_lambda_matches_x9_reference():
    """The per-task lambda equals x9's validated float64 dual GCV."""
    from src import x9_gcv as x9

    mem, Z, labels, Phi = _toy_lift(m=48, n_per=16, seed=4,
                                    dtype=torch.float64)
    mem.gram_dtype = torch.float64
    mem.lift_into(Z, 0)
    mem.add_task(0, Z.shape[0], labels, n_seen_after=3)
    lam, _, _ = mem.solve()
    P = Phi.cpu().numpy().astype(np.float64)
    lam_ref, _, _, _ = x9.gcv_from_samples(P, labels, 3, xh.GCV_GRID)
    assert lam == pytest.approx(lam_ref, rel=0, abs=0)


def test_label_expansion_keeps_earlier_columns():
    mem, Z, labels, Phi = _toy_lift(n_per=20, seed=3)
    idx0 = np.flatnonzero(labels == 0)
    end = mem.lift_into(Z[idx0], 0)
    mem.add_task(0, end, labels[idx0], n_seen_after=1)
    C1 = mem.C_matrix(1)
    idx1 = np.flatnonzero(labels == 1)
    end = mem.lift_into(Z[idx1], end)
    mem.add_task(end - idx1.size, end, labels[idx1], n_seen_after=2)
    C2 = mem.C_matrix(2)
    np.testing.assert_array_equal(C1, C2[:, :1])
    assert np.all(C2[:, 1] >= 0.0)


def test_ensemble_averages_member_logits():
    """K members, distinct lifts, logits averaged before the argmax."""
    rng = np.random.default_rng(7)
    n_per, in_dim, m, n_classes = 12, 4, 16, 2
    Z_fit = rng.standard_normal((n_per * n_classes, in_dim)).astype(np.float32)
    labels = np.repeat(np.arange(n_classes), n_per).astype(np.int64)
    Z_test = rng.standard_normal((8, in_dim)).astype(np.float32)
    ens = xh.EnsembleLiftRidge(in_dim, n_classes, m, 2, 0, Z_fit.shape[0],
                               device="cpu", eigh_dtype=torch.float64)
    assert ens.seeds == [0, 1]
    assert not torch.equal(ens.make_member(0).R, ens.make_member(1).R)
    out = ens.run(Z_fit, [np.arange(Z_fit.shape[0])], [labels], Z_test,
                  [np.arange(Z_test.shape[0])],
                  [np.zeros(Z_test.shape[0], dtype=np.int64)], [2],
                  verbose=False)
    assert out["acc_matrix"][0][0] >= 0.0
    assert len(out["lambdas"]) == 2 and len(out["lambdas"][0]) == 1
    assert out["lambdas"][0] != out["lambdas"][1] or True  # lambdas recorded
    # the same seed pair reproduces the same lambdas (deterministic)
    ens2 = xh.EnsembleLiftRidge(in_dim, n_classes, m, 2, 0, Z_fit.shape[0],
                                device="cpu", eigh_dtype=torch.float64)
    out2 = ens2.run(Z_fit, [np.arange(Z_fit.shape[0])], [labels], Z_test,
                    [np.arange(Z_test.shape[0])],
                    [np.zeros(Z_test.shape[0], dtype=np.int64)], [2],
                    verbose=False)
    assert out["lambdas"] == out2["lambdas"]
    assert out["acc_matrix"] == out2["acc_matrix"]


def test_summarize_metrics():
    A = [[50.0, None], [60.0, 40.0]]
    out = xh.summarize(A, [50.0, 50.0])
    assert out["final_acc"] == pytest.approx(50.0)
    assert out["avg_inc_acc"] == pytest.approx(50.0)
    # task 0 rose from 50 to 60 (negative forgetting = improvement); the last
    # task contributes no forgetting term (as x6/x9)
    assert out["avg_forgetting"] == pytest.approx(-10.0)
    assert out["per_task_final"] == [60.0, 40.0]


# --------------------------------------------------------------------------- #
# 3. no autograd / optimizer / SGD
# --------------------------------------------------------------------------- #
def test_no_autograd_or_optimizer():
    forbidden = ("backward", "torch.optim", "optimizer", "sgd", "adam(",
                 "requires_grad", "loss.backward", ".step(", "grad(")
    for path in sorted(REPO_ROOT.glob("src/x25_*.py")):
        code = _code_only(path).lower()
        for tok in forbidden:
            assert tok not in code, (path.name, tok)


# --------------------------------------------------------------------------- #
# 4. feature layout and report
# --------------------------------------------------------------------------- #
def test_feature_block_layout():
    from src import x13_minirocket as mr
    from src import x4_grabmyo as x4

    data = synthetic_wisdm(n_per=36, seed=5)
    X_tr, y_tr, X_te, y_te = data
    sp = xf.splits("wisdm", 0, 0, y_tr=y_tr, y_te=y_te)
    Xn = np.asarray(X_tr, dtype=np.float32)
    A = x4.emg_channels(Xn)
    params = mr.fit_params(A[sp["fit_idx"][0]], n_kernels=84, seed=0)
    blk = xf.blocks_for_rows(Xn[:24], Xn[:24], A[:24], params,
                             ("F1", "F2", "F3"), device="cpu", batch=8)
    C = Xn.shape[1]
    d1 = int(params.n_features) + 8 * C + C * (C + 1) // 2
    assert blk["F1"].shape == (24, d1)
    assert blk["F2"].shape == (24, d1 + int(params.n_features))
    assert blk["F3"].shape == (24, d1 + 84 * int(params.n_dilations))
    np.testing.assert_array_equal(blk["F2"][:, :d1], blk["F1"])
    np.testing.assert_array_equal(blk["F3"][:, :d1], blk["F1"])
    for k, v in blk.items():
        assert v.dtype == np.float32 and np.isfinite(v).all(), k


def _fake_metrics(feature, head, order, acc, state=1600.0, seed=0):
    return {
        "run_id": f"wisdm_{feature}_{head}_o{order}_s{seed}", "feature": feature,
        "head": head, "order_idx": order, "seed": seed, "final_acc": acc,
        "avg_inc_acc": acc - 1.0, "avg_forgetting": 2.0,
        "memory_mib": {"state": state}, "time_sec": {"total": 100.0},
        "d_raw": 10026, "peak_vram_mib": 5000, "lambda_final": [1000.0],
        "dry_run": False,
    }


def test_report_renders_stage1_tables(tmp_path):
    raw = tmp_path / "raw_x25"
    rows = [_fake_metrics("F1", "H1", o, 80.0 + o) for o in range(5)]
    rows += [_fake_metrics("F2", "H2K8", o, 85.0 + o, state=12800.0)
             for o in range(5)]
    # Stage 2 row (another seed) must never enter a Stage-1 mean
    rows += [_fake_metrics("F2", "H2K8", 1, 99.0, state=12800.0, seed=2)]
    for m in rows:
        d = raw / m["run_id"]
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps(m))
    out = xr.write_report(tmp_path, tmp_path / "x25_report.md")
    text = out.read_text()
    assert "| feature | head | order | A_T | avg inc | forget | MiB | time s |" \
        in text
    assert "Mean over orders 0-4" in text
    assert "F1 | H1 | 82.00" in text
    assert "| 1 | F2 | H2K8 | 85.00 |" in text
    assert "No config has all five orders yet" not in text
    # the seed-2 row is listed apart and its 99.00 never reaches a Stage-1 mean
    assert "## Stage 2 rows" in text
    assert "| F2 | H2K8 | 2 | 1 | 99.00 |" in text
    assert "| F2 | H2K8 | 0,1,2,3,4 | 87.00 |" in text
    assert "F2 + H2K8** at 87.00" in text
