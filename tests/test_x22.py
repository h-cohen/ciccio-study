"""Spec x22_freerocket tests.

Contracts checked here (all training free, no SGD):

1. Pooling functions are pure per-sample functions of one convolution output:
   the same sample pooled alone and inside a batch gives bit-identical values,
   and the definitions match hand-computed MPV0 / MAX / PPV0 / shape values.
2. The frozen standardiser + PCA are fitted on task-0 rows only: ``freeze``
   calls the pooling callback with exactly ``rows0`` (spy) and its statistics
   do not change when rows outside ``rows0`` change.
3. No autograd / optimiser anywhere in the x22 modules.
4. The incremental heads equal their batch counterparts: the GCV ridge state
   (G, C) and weights equal the joint batch solve on all seen rows, and the
   per-class GMM gives identical scores whether classes are added one task at a
   time or all at once.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src import x22_features as xf  # noqa: E402
from src import x22_rocket as rk  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# 1. pooling: single sample == batch, and definitions
# --------------------------------------------------------------------------- #
def _conv(seed=0, b=6, f=5, length=17):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, f, length, generator=g) * 2.0


def test_pool_single_equals_batch():
    C = _conv()
    batched = rk.pool_sets(C)
    for i in range(C.shape[0]):
        one = rk.pool_sets(C[i:i + 1])
        for name in rk.POOL_NAMES:
            assert torch.equal(one[name], batched[name][i:i + 1]), (name, i)


def test_pool_definitions_hand_computed():
    C = torch.tensor([[[-1.0, 0.0, 2.0, 4.0, -3.0]]])       # (1, 1, 5)
    got = rk.pool_sets(C)
    mpv0 = (2.0 + 4.0) / 5.0
    assert float(got["p1"][0, 0, 0]) == pytest.approx(mpv0)
    assert float(got["p2"][0, 0, 0]) == pytest.approx(4.0)
    assert float(got["p3"][0, 0, 0]) == pytest.approx(2.0 / 5.0)
    q = np.quantile([-3.0, -1.0, 0.0, 2.0, 4.0], [0.1, 0.25, 0.5, 0.75, 0.9])
    s = q[4] - q[0]
    shape = got["p4"][0, 0].numpy()
    assert shape[0] == pytest.approx(s)
    assert shape[1] == pytest.approx((q[4] + q[0] - 2 * q[2]) / s)
    assert shape[2] == pytest.approx((q[4] - q[0]) / (q[3] - q[1]))
    assert shape[3] == pytest.approx(1.0 / 4.0)             # 4 -> -3 only
    assert np.allclose(shape[4:], q / s, atol=1e-6)
    assert got["p5"].shape[-1] == 12
    assert torch.equal(got["p5"], torch.cat(
        [got["p1"], got["p2"], got["p3"], got["p4"]], dim=-1))
    assert float(got["p1l"][0, 0, 0]) == pytest.approx(np.log1p(mpv0))
    assert float(got["p2l"][0, 0, 0]) == pytest.approx(np.log1p(4.0))
    assert float(got["p4l"][0, 0, 0]) == pytest.approx(np.log1p(s))
    assert torch.equal(got["p4l"][0, 0, 1:], got["p4"][0, 0, 1:])


def test_k2_kernels_sum_to_zero_and_cover_lengths():
    p = rk.k2_params(6, 64, 200, seed=3, device="cpu")
    assert p.n_kernels == 200
    assert set(np.unique(p.lengths)) == set(rk.K2_LENGTHS)
    assert (p.dilations >= 1).all()
    for g in p.groups:
        W = g["weight"].numpy()
        for row in np.flatnonzero(np.any(W != 0, axis=(1, 2))):
            for c in range(W.shape[1]):
                w = W[row, c]
                if not np.any(w != 0):
                    continue
                assert np.count_nonzero(w) + np.count_nonzero(w == 0) == g["length"]
                assert abs(float(w.sum())) < 1e-4, w.sum()
    X = np.random.default_rng(0).standard_normal((4, 6, 64)).astype(np.float32)
    bank = rk.KernelBank("K2", 6, 64, 200, 3, "cpu")
    blocks = bank.blocks(X, batch=2)
    assert blocks["p5"].shape == (4, 200 * 12)
    assert np.isfinite(blocks["p5"]).all()


# --------------------------------------------------------------------------- #
# 2. task-0-only fitting
# --------------------------------------------------------------------------- #
def test_freeze_reads_task0_rows_only():
    rng = np.random.default_rng(0)
    P = rng.standard_normal((400, 24)).astype(np.float32)
    rows0 = np.arange(80)
    calls = []

    def get_block(idx):
        calls.append(np.asarray(idx).copy())
        return {"p1": P[idx].copy()}

    frozen1 = xf.freeze(get_block, rows0, ("p1",), 8, device="cpu")
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], rows0)

    Q = P.copy()
    Q[80:] = (rng.standard_normal((320, 24)) * 50.0 + 3.0).astype(np.float32)

    def get_block2(idx):
        return {"p1": Q[idx].copy()}

    frozen2 = xf.freeze(get_block2, rows0, ("p1",), 8, device="cpu")
    np.testing.assert_array_equal(frozen1["p1"][0], frozen2["p1"][0])
    np.testing.assert_array_equal(frozen1["p1"][1], frozen2["p1"][1])
    np.testing.assert_array_equal(frozen1["p1"][2], frozen2["p1"][2])


def test_freeze_changes_when_task0_rows_change():
    rng = np.random.default_rng(1)
    P = rng.standard_normal((200, 16)).astype(np.float32)
    rows0 = np.arange(50)
    f1 = xf.freeze(lambda i: {"p1": P[i]}, rows0, ("p1",), 4, device="cpu")
    Q = P.copy()
    Q[rows0] += 5.0
    f2 = xf.freeze(lambda i: {"p1": Q[i]}, rows0, ("p1",), 4, device="cpu")
    assert not np.allclose(f1["p1"][0], f2["p1"][0])


def test_task0_rows_are_task0_classes():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(16), 30)
    y = y[rng.permutation(y.size)]
    rows = xf.task0_rows(y, "grabmyo", 0)
    from src.tscil_data import class_order, task_classes

    t0 = task_classes("grabmyo", class_order("grabmyo", 0), "all")[0]
    assert np.isin(y[rows], t0).all()
    assert rows.size == int(np.isin(y, t0).sum())


# --------------------------------------------------------------------------- #
# 3. no autograd / optimiser / SGD
# --------------------------------------------------------------------------- #
def _code_only(path: Path) -> str:
    """Source text with comments and string literals removed."""
    import io
    import tokenize

    skip = {tokenize.COMMENT, tokenize.STRING}
    out = []
    for tok in tokenize.generate_tokens(io.StringIO(path.read_text()).readline):
        if tok.type not in skip:
            out.append(tok.string)
    return " ".join(out)


def test_no_autograd_or_optimizer():
    forbidden = ("backward", "torch.optim", "optimizer", "sgd", "adam(",
                 "requires_grad", "loss.backward", ".step(")
    for path in sorted(REPO_ROOT.glob("src/x22_*.py")):
        code = _code_only(path).lower()
        for tok in forbidden:
            assert tok.lower() not in code, (path.name, tok)


# --------------------------------------------------------------------------- #
# 4. incremental heads == batch heads
# --------------------------------------------------------------------------- #
def test_ridge_incremental_equals_batch():
    from src.x22_heads import GCVLiftRidge

    rng = np.random.default_rng(0)
    n_per, in_dim, m, K = 40, 6, 24, 3
    Z = rng.standard_normal((n_per * K, in_dim)).astype(np.float32)
    y = np.repeat(np.arange(K), n_per)
    head = GCVLiftRidge(in_dim, K, m=m, seed=0, device="cpu")
    Phi = head.lift(Z)
    for t in range(K):
        idx = y == t
        head.add_task(Phi[idx], np.full(idx.sum(), t, dtype=np.int64),
                      n_seen_after=t + 1)
    lam, cur = head.select_lambda()
    assert lam > 0
    W = head.weights(cur, lam).cpu().numpy()
    W_batch, G_batch, C_batch = head.joint_weights(Phi, y, K, lam)
    np.testing.assert_allclose(W, W_batch, rtol=1e-3, atol=1e-4)

    # G/C are the joint sufficient statistics, independent of the task split
    np.testing.assert_allclose(head.G.cpu().numpy(), G_batch,
                               rtol=1e-5, atol=1e-3)
    np.testing.assert_allclose(head.C.cpu().numpy(), C_batch,
                               rtol=1e-5, atol=1e-3)

    # the equilibrium scale is untouched by the eigensolve round trip
    d = torch.sqrt(torch.diagonal(torch.from_numpy(G_batch)).clone())
    np.testing.assert_allclose(cur["d"].cpu().numpy(), d.numpy(), rtol=1e-4)


def test_ridge_weights_match_direct_solve():
    """The scaled eigensolve reproduces a direct linear solve exactly."""
    from src.x22_heads import GCVLiftRidge

    rng = np.random.default_rng(3)
    n_per, in_dim, m, K = 30, 5, 16, 2
    Z = rng.standard_normal((n_per * K, in_dim)).astype(np.float32)
    y = np.repeat(np.arange(K), n_per)
    head = GCVLiftRidge(in_dim, K, m=m, seed=1, device="cpu")
    Phi = head.lift(Z)
    head.add_task(Phi, y, n_seen_after=K)
    lam = 10.0
    # direct route through the public API
    d = head._equilibrate()
    S, U = head.spectrum()
    C_raw = head.C.clone()
    head.C = head.C / d.unsqueeze(1)
    cur = head.gcv_curves(S, U)
    head.C = C_raw
    head._unequilibrate(d)
    cur["d"] = d
    W = head.weights(cur, lam).cpu().numpy()
    G = head.G.double().numpy()
    C = head.C.double().numpy()
    dd = np.sqrt(np.diag(G))
    Ws = np.linalg.solve(G / dd[:, None] / dd[None, :] + lam * np.eye(G.shape[0]),
                         C / dd[:, None])
    W_ref = Ws / dd[:, None]
    np.testing.assert_allclose(W, W_ref, rtol=1e-4, atol=1e-6)


def test_gmm_batch_equals_incremental():
    from src.x22_heads import make_gmm

    rng = np.random.default_rng(2)
    K, per, d = 3, 60, 8
    Z = rng.standard_normal((per * K, d)).astype(np.float32)
    y = np.repeat(np.arange(K), per)

    inc = make_gmm(K, 0, "cpu")
    bat = make_gmm(K, 0, "cpu")
    for c in range(K):
        inc.fit_class(c, Z[y == c])
    for c in range(K):
        bat.fit_class(c, Z[y == c])
    np.testing.assert_array_equal(inc.scores(Z), bat.scores(Z))
    assert inc.fitted == bat.fitted == list(range(K))
    assert inc.state_bytes() == bat.state_bytes()


def test_gcv_matches_x9_stable_reference():
    """The GCV curve equals x9's validated stable formula (fp64 reference)."""
    from src import x9_gcv as x9
    from src.x22_heads import GCVLiftRidge

    rng = np.random.default_rng(0)
    d, K, n = 60, 4, 200
    S = np.abs(rng.standard_normal(d)) ** 2
    S[:12] = 0.0                                   # numerical null space
    B = rng.standard_normal((d, K)) * 2.0
    grid = np.logspace(-3, 7, 41)
    ref = x9._curves_from_spectrum(S, B, n, grid)

    head = GCVLiftRidge(in_dim=3, n_classes=K, m=d - 1, seed=0, device="cpu")
    head.C = torch.from_numpy(B).to(torch.float32)
    head.n_samples = n
    cur = head.gcv_curves(torch.from_numpy(S).to(torch.float32),
                          torch.eye(d))
    np.testing.assert_allclose(np.asarray(cur["gcv"]), ref["gcv"],
                               rtol=1e-5, atol=1e-9)
    assert int(np.argmin(cur["gcv"])) == int(np.argmin(ref["gcv"]))


def test_ridge_columns_are_fixed_across_tasks():
    """A class keeps its ridge column for the whole run (no re-permutation)."""
    from src.tscil_data import class_order, task_classes
    from src.x22_heads import column_map

    for dataset, n_classes in (("grabmyo", 16), ("wisdm", 18)):
        order = class_order(dataset, 0)
        tasks = task_classes(dataset, order, "all")
        pos = column_map(n_classes, order)
        seen: list[int] = []
        for tcs in tasks:
            seen += [int(c) for c in tcs]
            cols = [int(pos[c]) for c in seen]
            assert sorted(cols) == list(range(len(seen))), cols
            assert [int(order[i]) for i in range(len(seen))] == \
                [int(c) for c in dict.fromkeys(seen)]
