"""Spec x26_dualhead tests.

Contracts checked here:

1. The z-scoring and the rank fusion of the combination rules have no fitted
   state: they are per-sample functions, so a row's fused scores never depend
   on which other rows are in the batch.
2. The rules are what the spec says: rank fusion uses ``-(rank_G + rank_R)``
   with ties broken by ``s_R``; R2 is the 0.5/0.5 z-score fusion; R3's
   endpoints equal R0a / R0b; R5 is the log-posterior sum with ``tau``; R1
   ties go to B-R; R3's weight grid ties go to the smaller ``w``.
3. The fast MiniRocket convolution of ``src/x26_rocket.py`` reproduces the
   reference implementations: MPV0 against ``n2_method.pool_mpv0`` and
   PPV/MPV against ``x13_minirocket.transform_poolings``.
4. The two branches reproduce the pre-registered per-run numbers to +-0.05:
   B-G GrabMyo order 0 seed 0 = 88.31 (N2) and B-R WISDM order 0 seed 0 =
   82.57 (N3).  These are the two slow tests.
5. No autograd / optimiser / SGD in the new modules.
"""

from __future__ import annotations

import io
import tokenize
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src import x26_rules as rules  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
X26_MODULES = ("x26_rules.py", "x26_rocket.py", "x26_bg.py", "x26_br.py",
               "x26_run.py")


# --------------------------------------------------------------------------- #
# 1. no fitted state
# --------------------------------------------------------------------------- #
def test_zscore_has_no_fitted_state():
    rng = np.random.default_rng(0)
    S = rng.standard_normal((9, 4))
    Z = rules.zscore_rows(S)
    assert np.allclose(Z.mean(axis=1), 0.0, atol=1e-12)
    assert np.allclose(Z.std(axis=1), 1.0, atol=1e-12)
    alone = np.stack([rules.zscore_rows(S[i:i + 1])[0] for i in range(9)])
    np.testing.assert_array_equal(Z, alone)
    # a different batch with the same row gives the same transform
    other = np.vstack([S, rng.standard_normal((5, 4)) * 100.0])
    np.testing.assert_array_equal(rules.zscore_rows(other)[:9], Z)


def test_zscore_sd_floor():
    S = np.array([[3.0, 3.0], [1.0, 2.0]])
    Z = rules.zscore_rows(S)
    np.testing.assert_array_equal(Z[0], [0.0, 0.0])
    assert np.isfinite(Z).all()


def test_rank_fusion_no_fitted_state_and_tiebreak():
    s_g = np.array([[1.0, 2.0, 3.0], [5.0, 0.0, 1.0]])
    s_r = np.array([[3.0, 1.0, 2.0], [0.0, 2.0, 1.0]])
    F = rules.rank_fusion(s_g, s_r)
    alone = np.stack([rules.rank_fusion(s_g[i:i + 1], s_r[i:i + 1])[0]
                      for i in range(2)])
    np.testing.assert_array_equal(F, alone)
    # ranks (1 = best) G [3,2,1], R [1,3,2] -> sums [4,5,3] -> class 2 wins
    assert int(np.argmax(F[0])) == 2
    # exact tie in the rank sum [3,3]: s_R decides -> class 1 (s_R = 2.0)
    tie_g = np.array([[2.0, 1.0]])
    tie_r = np.array([[1.0, 2.0]])
    assert rules.ranks_rows(tie_g).tolist() == [[1, 2]]
    assert rules.ranks_rows(tie_r).tolist() == [[2, 1]]
    assert int(np.argmax(rules.rank_fusion(tie_g, tie_r)[0])) == 1


# --------------------------------------------------------------------------- #
# 2. the rules are the spec's formulas
# --------------------------------------------------------------------------- #
def test_r2_is_half_zscore_sum():
    rng = np.random.default_rng(1)
    g, r = rng.standard_normal((7, 3)), rng.standard_normal((7, 3))
    ref = 0.5 * rules.zscore_rows(g) + 0.5 * rules.zscore_rows(r)
    np.testing.assert_allclose(rules.fuse("R2", g, r), ref, atol=1e-14)


def test_r3_endpoints_equal_branch_rules():
    rng = np.random.default_rng(2)
    g, r = rng.standard_normal((11, 4)), rng.standard_normal((11, 4))
    np.testing.assert_array_equal(
        np.argmax(rules.fuse("R3", g, r, w=1.0), axis=1),
        np.argmax(rules.fuse("R0a", g, r), axis=1))
    np.testing.assert_array_equal(
        np.argmax(rules.fuse("R3", g, r, w=0.0), axis=1),
        np.argmax(rules.fuse("R0b", g, r), axis=1))
    np.testing.assert_array_equal(
        np.argmax(rules.fuse("R3", g, r, w=0.5), axis=1),
        np.argmax(rules.fuse("R2", g, r), axis=1))


def test_r5_is_log_posterior_sum():
    rng = np.random.default_rng(3)
    g, r = rng.standard_normal((5, 6)) * 3.0, rng.standard_normal((5, 6))
    tau = float(np.std(g))
    ref = rules.log_softmax_rows(g) + rules.log_softmax_rows(r / tau)
    np.testing.assert_allclose(rules.fuse("R5", g, r, tau=tau), ref,
                              atol=1e-14)
    # softmax rows sum to one
    p = np.exp(rules.log_softmax_rows(g))
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-14)


def test_selection_rules():
    seen = np.array([3, 7])
    y = np.array([3, 7, 3, 7])
    perfect = np.array([[5.0, 0.0], [0.0, 5.0], [5.0, 0.0], [0.0, 5.0]])
    bad = np.zeros((4, 2))
    assert rules.select_branch(bad, perfect, seen, y)["branch"] == "R"
    assert rules.select_branch(perfect, bad, seen, y)["branch"] == "G"
    # exact tie -> B-R
    tie = rules.select_branch(perfect, perfect.copy(), seen, y)
    assert tie["branch"] == "R" and tie["val_acc_G"] == tie["val_acc_R"]
    # R3 weight: w = 1 is perfect and w = 0 is anti-correlated; w = .5 ties
    # every row (both z-scores cancel), so the best is w = .75 (smallest of
    # the tied 0.75 / 1.0, the grid tie rule)
    anti = 1.0 - perfect
    sel = rules.select_weight(perfect, anti, seen, y)
    assert sel["w"] == 0.75 and sel["val_acc"] == 100.0
    # all weights tie at 100: smallest w wins
    sel2 = rules.select_weight(perfect, 2.0 * perfect, seen, y)
    assert sel2["w"] == 0.0


def test_accuracy_matrix_and_summarize():
    y = np.array([0, 1, 2, 3])
    test_idx = [np.array([0, 1]), np.array([2, 3])]
    seen = [np.array([0, 1]), np.array([0, 1, 2, 3])]
    preds = [np.array([0, 1, 2, 3]), np.array([0, 1, 2, 3])]
    out = rules.summarize(preds, seen, test_idx, y)
    assert out["final_acc"] == 100.0
    assert out["avg_inc_acc"] == 100.0
    assert out["forgetting"] == 0.0
    preds_bad = [np.array([1, 0, 2, 3]), np.array([1, 0, 2, 3])]
    out2 = rules.summarize(preds_bad, seen, test_idx, y)
    assert out2["final_acc"] == 50.0
    assert out2["acc_matrix"][0][0] == 0.0


# --------------------------------------------------------------------------- #
# 3. fast convolution == reference implementations
# --------------------------------------------------------------------------- #
def _toy_mr(n_fit=24, n_eval=10, C=4, L=48, seed=0, n_kernels=252):
    from src import x13_minirocket as mr

    rng = np.random.default_rng(seed)
    X_fit = rng.standard_normal((n_fit, C, L)).astype(np.float32)
    X_eval = rng.standard_normal((n_eval, C, L)).astype(np.float32)
    params = mr.fit_params(X_fit, n_kernels=int(n_kernels), seed=int(seed))
    return X_fit, X_eval, params


def test_fast_mpv0_matches_n2_reference():
    from src import n2_method as n2
    from src import x26_rocket as xrocket

    X_fit, X_eval, params = _toy_mr()
    ref = n2.pool_mpv0({"fit": X_eval, "val": X_eval[:2], "tst": X_eval[:2]},
                       252, 0, "cpu", X_fit, batch=8)["fit"]
    got = xrocket.mpv0(X_eval, params, device="cpu", batch=8)
    assert got.shape == ref.shape
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)


def test_fast_ppv_mpv_matches_aeon_reference():
    from src import x13_minirocket as mr
    from src import x26_rocket as xrocket

    _X_fit, X_eval, params = _toy_mr()
    ref = mr.transform_poolings(X_eval, params, poolings=("ppv", "mpv"),
                                device="cpu", batch=8)
    got = xrocket.ppv_mpv(X_eval, params, device="cpu", batch=8)
    for p in ("ppv", "mpv"):
        assert got[p].shape == ref[p].shape == (X_eval.shape[0],
                                                params.n_features)
        np.testing.assert_allclose(got[p], ref[p], rtol=1e-5, atol=1e-5)


def test_fast_conv_matches_x22_blocks():
    from src import x22_rocket as rk22
    from src import x26_rocket as xrocket

    _X_fit, X_eval, params = _toy_mr()
    xb = torch.from_numpy(np.ascontiguousarray(X_eval))
    ref = torch.cat(rk22.k1_conv_biasfree(xb, params, torch.device("cpu")),
                    dim=1)
    got = torch.cat(xrocket.conv_blocks(xb, params), dim=1)
    assert got.shape == ref.shape
    np.testing.assert_allclose(got.numpy(), ref.numpy(), rtol=1e-5, atol=1e-5)


# --------------------------------------------------------------------------- #
# 3b. the chunked Gram update equals the x25 add_task
# --------------------------------------------------------------------------- #
def test_add_task_chunked_equals_reference():
    from src import x25_heads as xh
    from src import x26_br as br

    rng = np.random.default_rng(0)
    Z = rng.standard_normal((9, 5)).astype(np.float32)
    lab = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0])

    def fresh():
        mem = xh.MemberLiftRidge(5, 2, 6, 0, 9, device="cpu")
        mem.lift_into(Z[:6], 0)
        mem.lift_into(Z[6:], 6)
        return mem

    ref = fresh()
    ref.add_task(0, 6, lab[:6], 2)
    ours = fresh()
    br._add_task(ours, 0, 6, lab[:6], 2, chunk=3)
    assert ours.n_samples == ref.n_samples == 6
    assert ours.n_seen == ref.n_seen == 2
    np.testing.assert_array_equal(ours.labels, ref.labels)
    np.testing.assert_allclose(ours.G, ref.G, rtol=1e-6, atol=1e-6)
    # second task on top
    ref.add_task(6, 9, lab[6:], 2)
    br._add_task(ours, 6, 9, lab[6:], 2, chunk=3)
    np.testing.assert_allclose(ours.G, ref.G, rtol=1e-6, atol=1e-6)


# --------------------------------------------------------------------------- #
# 5. no gradient training anywhere
# --------------------------------------------------------------------------- #
def test_no_backprop_or_optimiser():
    banned = (".backward(", "torch.optim", "optimizer", "autograd.grad",
              "SGD(", "Adam(")
    for name in X26_MODULES:
        path = REPO_ROOT / "src" / name
        assert path.is_file(), path
        code = []
        with open(path) as fh:
            for tok in tokenize.generate_tokens(fh.readline):
                if tok.type in (tokenize.COMMENT, tokenize.STRING):
                    continue
                code.append(tok.string)
        text = " ".join(code)
        for token in banned:
            assert token not in text, f"{name}: {token}"


# --------------------------------------------------------------------------- #
# 4. branch reproduction (slow: real data, the spec's +-0.05 requirement)
# --------------------------------------------------------------------------- #
@pytest.mark.slow
def test_bg_reproduces_n2_grabmyo_o0_s0():
    from src import x26_bg as bg

    out = bg.run_bg("grabmyo", 0, 0, device="cpu", verbose=False)
    assert out["d_raw"] == 1260
    assert out["n_tst"] == 12040
    from src import x26_rules as r

    y = out["y_test"]
    tasks = out["tasks"]
    test_idx = [np.flatnonzero(np.isin(y, t)) for t in tasks]
    seen = [np.asarray(s) for s in out["seen_steps"]]
    preds = [s[np.argmax(S, axis=1)] for s, S in zip(seen, out["scores"])]
    a_t = r.summarize(preds, seen, test_idx, y)["final_acc"]
    assert abs(a_t - 88.31) <= 0.05, f"B-G GrabMyo o0 s0 = {a_t:.4f}"


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(),
                    reason="the N3 reference 82.57 was produced with "
                           "torch 2.5.1+cu121 (gpu/ venv); the CPU fp32 "
                           "eigensolver selects different GCV lambdas "
                           "(see x26_report.md, 83.26 on CPU)")
def test_br_reproduces_n3_wisdm_o0_s0():
    from src import x26_br as br

    out = br.run_br("wisdm", 0, 0, device="cuda:0", verbose=False)
    assert out["d_raw"] == 20022
    assert out["n_tst"] == 6062
    from src import x26_rules as r

    y = out["y_test"]
    tasks = out["tasks"]
    test_idx = [np.flatnonzero(np.isin(y, t)) for t in tasks]
    seen = [np.asarray(s) for s in out["seen_steps"]]
    preds = [s[np.argmax(S, axis=1)] for s, S in zip(seen, out["scores"])]
    a_t = r.summarize(preds, seen, test_idx, y)["final_acc"]
    assert abs(a_t - 82.57) <= 0.05, f"B-R WISDM o0 s0 = {a_t:.4f}"
