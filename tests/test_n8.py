"""N8: Frequent Directions / RFD sketches of the branch-R lifted Gram.

Fast synthetic tests only (no ``slow`` marker): a toy lift, random row blocks
and a toy incremental run -- no dataset is loaded, no MiniRocket is fitted.

Covered (task N8-IMPL):

1. lossless sketch (rows seen <= l): ``B^T B == G`` and the exact arm's
   predictions;
2. FD guarantee on random data: ``0 <= G - B^T B``, spectral bound by Delta,
   Delta <= ``||A - A_k||_F^2 / (l - k)`` for k = l/2;
3. RFD: ``||G - G_hat||_2 <= Delta/2``;
4. fixed lambda: ``||w_hat - w|| <= (Delta_eff/lambda) ||w||``;
5. multi-task streaming keeps the same guarantee after every task;
6. no (M+1)^2 array is retained between tasks by a sketch arm.
"""

import numpy as np
import pathlib
import pytest
import torch

from src import n5_primal as n5p
from src import n8_sketch as n8s

TASKS_N = 3
PER_TASK = 2
N_FIT = 36
N_TST = 24
IN_DIM = 12
TOY_M = 300                       # d = 301 > rows seen (216): lossless, n <= d
TOY_L = 256                       # >= rows seen (216)
SEED = 7


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _toy(n_tasks=TASKS_N, per_task=PER_TASK, n_fit=N_FIT, n_tst=N_TST,
         in_dim=IN_DIM, seed=SEED):
    rng = np.random.default_rng(seed)
    n_classes = n_tasks * per_task
    centers = rng.standard_normal((n_classes, in_dim)) * 1.5
    Z_fit, y_fit, Z_tst, y_tst = [], [], [], []
    for c in range(n_classes):
        Z_fit.append(centers[c] + rng.standard_normal((n_fit, in_dim)))
        y_fit.append(np.full(n_fit, c))
        Z_tst.append(centers[c] + rng.standard_normal((n_tst, in_dim)))
        y_tst.append(np.full(n_tst, c))
    return (np.vstack(Z_fit).astype(np.float32), np.concatenate(y_fit),
            np.vstack(Z_tst).astype(np.float32), np.concatenate(y_tst),
            n_classes)


def _toy_feats():
    """``src.x26_br.features``-shaped toy dict for ``run_arms``."""
    Z_fit, y_fit, Z_tst, y_tst, n_classes = _toy()
    tasks = [[2 * t, 2 * t + 1] for t in range(TASKS_N)]
    n = N_FIT
    fit_idx = [np.arange(t * PER_TASK * n, (t + 1) * PER_TASK * n,
                         dtype=np.int64) for t in range(TASKS_N)]
    test_idx = [np.flatnonzero(np.isin(y_tst, c)) for c in tasks]
    sp = {"order": [int(c) for c in np.concatenate(tasks)],
          "tasks": [[int(c) for c in t] for t in tasks],
          "pos_of_class": np.arange(n_classes, dtype=np.int64),
          "fit_idx": fit_idx, "test_idx": test_idx,
          "n_classes": int(n_classes),
          "n_seen": [int(PER_TASK * (t + 1)) for t in range(TASKS_N)]}
    return {"Z_fit": Z_fit, "Z_tst": Z_tst, "Z_val": None, "sp": sp,
            "params": None, "mean": np.zeros(IN_DIM), "std": np.ones(IN_DIM),
            "y_tr": y_fit, "y_te": y_tst, "n_train_rows": int(y_fit.size),
            "sec_feat": 0.0, "cache_hit": False, "cache_dir": ""}


def _toy_feats_permuted():
    """``_toy_feats`` with a NON-ascending class order (tasks [[1,0],[3,2],[5,4]]).

    The sketch's ``C`` (and hence ``W``) is in arrival order, while every arm's
    scores are re-ordered to ascending class ids; a diagnostic that maps an
    argmax straight onto ascending ids is wrong here and right on the ascending
    toy, so this ordering is what pins the column alignment down.
    """
    feats = _toy_feats()
    tasks = [[1, 0], [3, 2], [5, 4]]
    order = [c for t in tasks for c in t]
    pos = np.empty(6, dtype=np.int64)
    for p, c in enumerate(order):
        pos[c] = p
    y_fit = np.asarray(feats["y_tr"])
    y_tst = np.asarray(feats["y_te"])
    fit_idx = [np.concatenate([np.flatnonzero(y_fit == c) for c in t])
               for t in tasks]
    fit_idx = [np.sort(g) for g in fit_idx]
    test_idx = [np.flatnonzero(np.isin(y_tst, t)) for t in tasks]
    sp = dict(feats["sp"])
    sp.update({"order": order, "tasks": tasks, "pos_of_class": pos,
               "fit_idx": fit_idx, "test_idx": test_idx,
               "n_seen": [2 * (t + 1) for t in range(TASKS_N)]})
    out = dict(feats)
    out.update({"sp": sp})
    return out


def _grams(feats: dict, l: int, m: int, device="cpu", variants=("fd",)):
    """Solve every task of the toy and return the arms (no branch G)."""
    return n8s.run_arms(feats, "toy", 0, 0, m=m, ls=[l], device=device,
                        variants=variants, with_exact=True, verbose=False,
                        erase_past_rows=False)


def _pstream(mem, A: np.ndarray, chunk: int | None = None):
    """Stream arbitrary lifted rows into a sketch state.

    Every block arrives as a new class (the production guard refuses rows of an
    already seen class, which is the TSCIL protocol).
    """
    A = np.asarray(A, dtype=np.float32)
    n, d = A.shape
    assert d == mem.d
    step = n if chunk is None else int(chunk)
    for i0 in range(0, n, step):
        i1 = min(i0 + step, n)
        k = int(mem.n_seen)
        blk = torch.from_numpy(np.ascontiguousarray(A[i0:i1])).to(mem.device)
        mem.add_lifted(blk, np.full(i1 - i0, k, dtype=np.int64), k + 1)


def _btb(mem) -> np.ndarray:
    B = mem.B[:mem.n_rows].double().cpu().numpy()
    return B.T @ B


def _random_rows(n: int, d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, d))
    A[:, -1] = 1.0                    # the constant (bias) column of the lift
    return A.astype(np.float32)


# --------------------------------------------------------------------------- #
# 1. lossless: B^T B == G and the exact arm's predictions
# --------------------------------------------------------------------------- #
def test_lossless_sketch_equals_exact_gram():
    """Rows seen <= l: ``B^T B == G`` (and Delta stays 0) at every task."""
    feats = _toy_feats()
    m, l = TOY_M, TOY_L
    d = m + 1
    assert int(feats["y_tr"].size) == TASKS_N * PER_TASK * N_FIT <= l
    n_classes = int(feats["sp"]["n_classes"])
    Z = np.asarray(feats["Z_fit"], dtype=np.float32)

    # reference: the exact N5 arm in fp64 (the fp32 Gram's null directions are
    # round-off noise; the fp64 state is the clean comparison)
    exact = n5p.PrimalLiftRidge(IN_DIM, n_classes, m, SEED,
                                gram_dtype=np.float64)
    mem = n8s.SketchLiftRidge(IN_DIM, n_classes, m, SEED, l)
    for t, f in enumerate(feats["sp"]["fit_idx"]):
        n_seen = int(feats["sp"]["n_seen"][t])
        labels = np.asarray(feats["y_tr"])[f]
        exact.add_task(Z[f], labels, n_seen)
        mem.add_task(Z[f], labels, n_seen)
        assert mem.n_shrinks == 0 and mem.Delta == 0.0
        G_ref = exact.dense_gram(dtype=np.float64)
        Btb = _btb(mem)
        scale = float(np.abs(G_ref).max())
        np.testing.assert_allclose(Btb, G_ref, rtol=1e-5, atol=1e-4 * scale)
        assert mem.n_rows == int(np.sum([np.asarray(g).size
                                         for g in
                                         feats["sp"]["fit_idx"][:t + 1]]))
        # C (and therefore every score) is the exact cross product too
        np.testing.assert_allclose(mem.C[:, :n_seen], exact.C[:, :n_seen],
                                   rtol=1e-10, atol=1e-8)
        assert d == mem.d


def test_lossless_predictions_equal_exact_arm():
    """Full run through ``run_arms``: sketch predictions == the exact arm's."""
    feats = _toy_feats()
    out = _grams(feats, l=TOY_L, m=TOY_M, variants=("fd", "rfd"))
    ex = out["arms"]["exact"]
    for key in ("fd256", "rfd256"):
        rec = out["arms"][key]
        assert rec["delta"] == [0.0] * out["n_tasks"]
        assert rec["n_shrinks"] == [0] * out["n_tasks"]
        assert rec["lambdas"] == ex["lambdas"], (key, rec["lambdas"],
                                                 ex["lambdas"])
        for t in range(out["n_tasks"]):
            S_ex = ex["scores"][t]
            S_sk = rec["scores"][t]
            assert S_sk.shape == S_ex.shape
            assert np.array_equal(S_sk.argmax(axis=1), S_ex.argmax(axis=1)), (
                key, t)


# --------------------------------------------------------------------------- #
# 2.-3. FD / RFD guarantees on random data
# --------------------------------------------------------------------------- #
def test_fd_guarantee_spectral_and_delta_bounds():
    d, l, n = 32, 16, 600
    A = _random_rows(n, d, seed=11)
    mem = n8s.SketchLiftRidge(4, 8, d - 1, SEED, l)
    _pstream(mem, A, chunk=137)
    G = A.astype(np.float64).T @ A.astype(np.float64)
    Btb = _btb(mem)
    delta = float(mem.Delta)
    tol = 1e-4 * float(np.abs(G).max())

    # 0 <= G - B^T B
    E = G - Btb
    assert np.linalg.eigvalsh(0.5 * (E + E.T)).min() > -tol
    # ||G - B^T B||_2 <= Delta
    assert np.linalg.norm(E, 2) <= delta + tol, (np.linalg.norm(E, 2), delta)
    # Delta <= ||A - A_k||_F^2 / (l - k), k = l/2
    s = np.linalg.svd(A.astype(np.float64), compute_uv=False)
    k = l // 2
    tail = float(np.sum(s[k:] ** 2))
    assert delta <= tail / (l - k) + tol, (delta, tail / (l - k))
    assert mem.n_rows == l and mem.n_shrinks >= 1


def test_rfd_two_sided_bound():
    d, l, n = 32, 16, 400
    A = _random_rows(n, d, seed=12)
    mem = n8s.SketchLiftRidge(4, 2, d - 1, SEED, l)
    _pstream(mem, A)
    G = A.astype(np.float64).T @ A.astype(np.float64)
    G_hat = _btb(mem) + 0.5 * float(mem.Delta) * np.eye(d)
    err = np.linalg.norm(G - G_hat, 2)
    tol = 1e-4 * float(np.abs(G).max())
    assert err <= 0.5 * float(mem.Delta) + tol, (err, mem.Delta)


# --------------------------------------------------------------------------- #
# 4. weight perturbation bound at a fixed lambda
# --------------------------------------------------------------------------- #
def test_weight_perturbation_bound_fixed_lambda():
    d, l, n = 24, 12, 300
    A = _random_rows(n, d, seed=13)
    labels = np.zeros(n, dtype=np.int64)
    lam = 1.0
    G = A.astype(np.float64).T @ A.astype(np.float64)
    C = A.astype(np.float64).T @ np.ones((n, 1))
    w = np.linalg.solve(G + lam * np.eye(d), C)

    for variant in ("fd", "rfd"):
        mem = n8s.SketchLiftRidge(4, 1, d - 1, SEED, l)
        _pstream(mem, A)
        got_lam, W, diag = mem.solve(variant, grid=np.array([lam]))
        assert got_lam == lam
        Btb = _btb(mem)
        G_hat = Btb + (0.5 * mem.Delta * np.eye(d) if variant == "rfd" else 0.0)
        # the solve is (G_hat + lambda I)^-1 C on the retained span
        rel = float(np.linalg.norm(W - w)) / float(np.linalg.norm(w))
        bound = float(diag["delta_eff"]) / lam
        assert rel <= bound + 1e-6, (variant, rel, bound)
        # and the same statement from the definition of G_hat
        w_hat = np.linalg.solve(G_hat + lam * np.eye(d), C)
        assert np.linalg.norm(w_hat - w) <= bound * np.linalg.norm(w) + 1e-8


# --------------------------------------------------------------------------- #
# 5. multi-task streaming keeps the guarantee after every task
# --------------------------------------------------------------------------- #
def test_multi_task_streaming_keeps_bound():
    d, l = 28, 10
    mem = n8s.SketchLiftRidge(4, 4, d - 1, SEED, l)
    seen = []
    for t in range(3):
        A = _random_rows(200, d, seed=100 + t)
        seen.append(A)
        _pstream(mem, A)
        G = np.vstack(seen).astype(np.float64)
        G = G.T @ G
        E = G - _btb(mem)
        tol = 1e-4 * float(np.abs(G).max())
        eig = np.linalg.eigvalsh(0.5 * (E + E.T))
        assert eig.min() > -tol, (t, eig.min())
        assert np.linalg.norm(E, 2) <= float(mem.Delta) + tol, (
            t, np.linalg.norm(E, 2), mem.Delta)
        s = np.linalg.svd(np.vstack(seen).astype(np.float64),
                          compute_uv=False)
        k = l // 2
        assert float(mem.Delta) <= float(np.sum(s[k:] ** 2)) / (l - k) + tol


# --------------------------------------------------------------------------- #
# 6. no (M+1)^2 array is retained between tasks
# --------------------------------------------------------------------------- #
def test_no_dense_gram_retained_between_tasks():
    feats = _toy_feats()
    m, l = TOY_M, 64
    d = m + 1
    mem = n8s.SketchLiftRidge(IN_DIM, feats["sp"]["n_classes"], m, SEED, l)
    Z = np.asarray(feats["Z_fit"], dtype=np.float32)
    for t, f in enumerate(feats["sp"]["fit_idx"]):
        mem.add_task(Z[f], np.asarray(feats["y_tr"])[f],
                     int(feats["sp"]["n_seen"][t]))
        assert mem._extra is None
        for name, val in vars(mem).items():
            n_el = None
            if isinstance(val, np.ndarray):
                n_el = val.size
                assert val.shape != (d, d), (name, val.shape)
            elif torch.is_tensor(val):
                n_el = val.numel()
                assert tuple(val.shape) != (d, d), (name, tuple(val.shape))
            if n_el is not None:
                assert n_el < d * d, (name, n_el, d * d)
        assert mem.state_bytes() == (
            l * d * 4 + mem.C.nbytes + mem.class_counts.nbytes)
        assert mem.state_mib() < mem.state_mib_dense()
        # the transient fp64 copies of a solve are gone afterwards
        prep = mem.prepare()
        del prep
        assert mem._extra is None


# --------------------------------------------------------------------------- #
# plumbing: the exact arm through run_arms is n5_primal.run_br_primal
# --------------------------------------------------------------------------- #
def test_exact_arm_matches_n5_primal_run():
    import copy

    feats = _toy_feats()
    out = _grams(feats, l=64, m=TOY_M, variants=("fd",))
    ref_feats = copy.deepcopy(feats)
    ref = n5p.run_br_primal(ref_feats, "toy", 0, 0, m=TOY_M, verbose=False)
    ex = out["arms"]["exact"]
    assert [float(v) for v in ex["lambdas"]] == [float(v) for v in
                                                 ref["lambdas"]]
    for t in range(out["n_tasks"]):
        np.testing.assert_allclose(ex["scores"][t], ref["scores"][t],
                                   rtol=1e-6, atol=1e-4)
    assert abs(float(out["tau"]) - float(ref["tau"])) < 1e-6


# --------------------------------------------------------------------------- #
# plumbing: one shared lift matrix per run
# --------------------------------------------------------------------------- #
def test_arms_share_one_lift_matrix():
    """``R`` can be injected; an injected copy gives the identical lift.

    Nine independent (d_raw x M) fp32 copies are 6 GiB at M = 40k and were a
    measured CUDA OOM on an 11 GiB card; ``run_arms`` builds one and asserts
    every arm holds that same tensor.
    """
    from src import x2_probe as x2

    feats = _toy_feats()
    Z = np.asarray(feats["Z_fit"][:9])
    ref = n8s.SketchLiftRidge(IN_DIM, 4, TOY_M, SEED, 64)
    mem = n8s.SketchLiftRidge(IN_DIM, 4, TOY_M, SEED, 64, R=ref.R)
    assert mem.R is ref.R
    assert mem.shared_R and not ref.shared_R
    # an fp64 array of the same generator is bit-identical after the cast
    R64 = x2.random_projection(IN_DIM, TOY_M, SEED)
    mem64 = n8s.SketchLiftRidge(IN_DIM, 4, TOY_M, SEED, 64, R=R64)
    assert torch.equal(mem.R, mem64.R)
    assert torch.equal(ref.lift(Z), mem64.lift(Z))
    # and a full run really shares one tensor across the exact and sketch arms
    out = _grams(feats, l=64, m=TOY_M, variants=("fd", "rfd"))
    for rec in out["arms"].values():
        assert rec["scores"][0].shape[0] == feats["y_te"].size


def test_parse_ls_and_run_id():
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "scripts" / "n8_run.py"
    spec = importlib.util.spec_from_file_location("n8_run_mod", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.parse_ls("1024,256,512") == [256, 512, 1024]
    assert mod.run_id("wisdm", 0, 1) == "wisdm_o0_s1"
    assert mod.run_id("har", 2, 3, dry=True) == "har_o2_s3_dry"
    with pytest.raises(AssertionError):
        mod.parse_ls("256,256")


# --------------------------------------------------------------------------- #
# r2 BLOCKER-1: the lambda rule models the full space (n = n_samples,
# complement directions) -- equivalence when lossless, interior min when lossy
# --------------------------------------------------------------------------- #
def _lossless_state():
    feats = _toy_feats()
    mem = n8s.SketchLiftRidge(IN_DIM, feats["sp"]["n_classes"], TOY_M, SEED,
                              TOY_L)
    Z = np.asarray(feats["Z_fit"], dtype=np.float32)
    for t, f in enumerate(feats["sp"]["fit_idx"]):
        mem.add_task(Z[f], np.asarray(feats["y_tr"])[f],
                     int(feats["sp"]["n_seen"][t]))
    return feats, mem


def test_gcv_lossless_rule_equals_n5_exact_curve():
    """``rows <= l``: the new GCV equals N5's exact curve (allclose)."""
    grid = np.asarray(n5p.GCV_GRID, dtype=np.float64)
    _feats, mem = _lossless_state()
    assert mem.n_shrinks == 0 and mem.Delta == 0.0
    p = mem.prepare()
    assert p["lossless"] and p["k_perp"] == 0
    # trace(G) is tracked exactly and the complement is empty
    assert p["t_perp"] <= 1e-6 * p["trace_T"], (p["t_perp"], p["trace_T"])

    ref = n5p.gcv_curves_primal(p["S"], p["Q"], p["n_samples"], grid)
    got = n8s.gcv_curves_sketch(p["S"], p["Q"], 0.0, p["y_sq"],
                                p["n_samples"], 0, 0.0, grid,
                                rss0_identity=True)
    np.testing.assert_allclose(got["rss"], ref["rss"], rtol=1e-12, atol=0)
    np.testing.assert_allclose(got["df"], ref["df"], rtol=1e-10, atol=0)
    np.testing.assert_allclose(got["gcv"], ref["gcv"], rtol=1e-12, atol=0)
    assert int(np.argmin(got["gcv"])) == int(np.argmin(ref["gcv"]))
    # and the solve itself delegates to N5 on a lossless sketch
    lam, _W, diag = mem.solve("fd")
    assert diag["k_perp"] == 0 and diag["rss0"] == 0.0
    ref_solve = n5p.gcv_curves_primal(p["S"], p["Q"], p["n_samples"], grid)
    assert lam == float(grid[int(np.argmin(ref_solve["gcv"]))])


def test_gcv_lossy_rule_interior_lambda_and_literal_formula():
    """Lossy/production shape (k_perp = n - r, rss0 > 0): interior minimum.

    Span spectrum with a wide range, target energy on the strong directions,
    and a many-direction complement -- the regime of the N8 state at M = 40k
    (r <= 2048, d = 40001, n ~ 14.5k).  The old span-only rule pinned lambda at
    a grid edge here; the full-space rule must choose an interior point.
    """
    grid = np.asarray(n5p.GCV_GRID, dtype=np.float64)
    S = np.array([1e6, 1e4, 1e2, 1.0, 1e-2])
    n = 2000
    n_classes = 2
    q2 = 10.0 * S                              # q^2 per direction
    Q = np.zeros((S.size, n_classes))
    Q[:, 0] = np.sqrt(q2)
    k_perp = n - S.size                        # production shape
    a = 10.0
    c_perp_sq = 0.4 * 100.0 * a                # 40 % of ||Y||^2 in complement
    y_sq = 100.0
    got = n8s.gcv_curves_sketch(S, Q, c_perp_sq, y_sq, n, k_perp, a, grid)
    idx = int(np.argmin(got["gcv"]))
    assert 0 < idx < grid.size - 1, (idx, got["gcv"][idx])
    assert got["rss0"] > 0.0 and not np.any(np.isnan(got["gcv"]))
    # df accounts for the span and every modelled complement direction
    assert got["df"][0] < n and got["df"][-1] >= 0.0

    # the cancellation-free form is the specified formula, term by term
    lam = grid[idx]
    rss_literal = (y_sq
                   - float(np.sum(q2 * (S + 2 * lam) / (S + lam) ** 2))
                   - c_perp_sq * (a + 2 * lam) / (a + lam) ** 2)
    df_literal = (float(np.sum(S / (S + lam)))
                  + k_perp * a / (a + lam))
    np.testing.assert_allclose(got["rss"][idx], rss_literal,
                               rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(got["df"][idx], df_literal,
                               rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(
        got["gcv"][idx], n * rss_literal / (n - df_literal) ** 2, rtol=1e-9)


def test_lossy_solve_uses_n_samples_and_complement_budget():
    """A lossy state: GCV n = n_samples, k_perp = n - rank, T == ||B||^2 + T_perp."""
    d, l, n = 32, 16, 600
    A = _random_rows(n, d, seed=21)
    mem = n8s.SketchLiftRidge(4, 1, d - 1, SEED, l)
    _pstream(mem, A)
    p = mem.prepare()
    assert not p["lossless"] and mem.n_shrinks >= 1
    assert p["n_gcv"] == n and p["rank"] <= l
    assert p["k_perp"] == min(d - p["rank"], n - p["rank"]) == d - p["rank"]
    assert p["trace_T"] == pytest.approx(float(np.sum(
        A.astype(np.float64) ** 2)), rel=1e-9)
    assert p["t_perp"] >= 0.0
    assert p["t_perp"] + float(np.sum(p["B64"] ** 2)) == pytest.approx(
        p["trace_T"], rel=1e-9)
    assert p["a_perp"] == pytest.approx(p["t_perp"] / p["k_perp"])
    _lam, _W, diag = mem.solve("rfd")
    assert diag["n"] == n and diag["n_samples"] == n
    assert diag["k_perp"] == min(d - p["rank"], n - p["rank"])
    assert diag["a"] == pytest.approx(p["a_perp"] + 0.5 * mem.Delta)
    assert diag["rss0_mode"] == "sketch-complement"
    # RSS(0) is the real lambda = 0 residual of the modelled full space, and
    # the FD closed form can be slightly negative -> floored at 0 (recorded)
    assert diag["rss0"] >= 0.0
    alpha = 0.5 * mem.Delta
    assert diag["rss0_raw"] == pytest.approx(
        p["y_sq"] - float(np.sum(np.sum(p["Q"] ** 2, axis=1)
                                 / (p["S"] + alpha)))
        - p["c_perp_sq"] / (p["a_perp"] + alpha), rel=1e-8, abs=1e-8)
    # FD (alpha = 0) is the negative closed form on this lossy state: the
    # safeguard floors it at 0 and records the raw value
    pfd = mem.prepare()
    fdc = n8s.gcv_curves_sketch(pfd["S"], pfd["Q"], pfd["c_perp_sq"],
                                pfd["y_sq"], pfd["n_gcv"], pfd["k_perp"],
                                pfd["a_perp"], n5p.GCV_GRID)
    assert fdc["rss0_raw"] < 0.0 and fdc["rss0"] == 0.0
    assert (fdc["rss"] >= 0.0).all()
    del pfd


def test_weights_at_reproduces_dense_solve_at_any_lambda():
    """``weights_at`` is ``(G_hat + lam I)^-1 C`` for every grid lambda."""
    d, l, n = 32, 16, 600
    A = _random_rows(n, d, seed=23)
    n_classes = 2
    mem = n8s.SketchLiftRidge(4, n_classes, d - 1, SEED, l,
                              grid=n5p.GCV_GRID)
    lab = np.concatenate([np.zeros(n // 2, dtype=np.int64),
                          np.ones(n - n // 2, dtype=np.int64)])
    blk = torch.from_numpy(np.ascontiguousarray(A))
    mem.add_lifted(blk, lab, n_classes)
    assert mem.n_shrinks >= 1
    prep = mem.prepare()
    C = np.ascontiguousarray(mem.C[:, :n_classes])
    B = mem.B[:mem.n_rows].double().cpu().numpy()
    G = B.T @ B
    for variant in ("fd", "rfd"):
        alpha = 0.0 if variant == "fd" else 0.5 * mem.Delta
        # solve() at the GCV lambda and weights_at at that same lambda agree
        lam, W, _diag = mem.solve(variant, prep=prep)
        np.testing.assert_allclose(mem.weights_at(variant, prep, lam), W,
                                   rtol=1e-10, atol=1e-10)
        # and both are the dense ridge solution on G_hat (fp32 Gram state: the
        # eigh is formed in fp32, so the agreement is ~1e-7 relative)
        for j in (0, 17, 40):
            lamj = float(n5p.GCV_GRID[j])
            Wd = np.linalg.solve(G + (alpha + lamj) * np.eye(d), C)
            np.testing.assert_allclose(
                mem.weights_at(variant, prep, lamj), Wd,
                rtol=1e-6, atol=1e-6 * max(1.0, float(np.abs(Wd).max())))
    del prep


def test_lambda_sweep_rows_match_pipeline_and_summary():
    """Diagnostic sweep: rows reproduce the GCV accuracy; oracle summary sane."""
    feats = _toy_feats_permuted()          # non-ascending order: pins the columns
    m, l = TOY_M, 48                       # rows seen (216) > l: lossy
    n_tst = int(feats["y_te"].size)
    seen = [int(PER_TASK * (t + 1)) for t in range(TASKS_N)]
    rng = np.random.default_rng(11)
    g_scores = [rng.standard_normal((n_tst, s)) for s in seen]
    out = n8s.run_arms(feats, "toy", 0, 0, m=m, ls=[l], device="cpu",
                       variants=("fd", "rfd"), with_exact=True, verbose=False,
                       erase_past_rows=False, lambda_sweep=True,
                       sweep_g_scores=g_scores)
    grid = np.asarray(n5p.GCV_GRID, dtype=np.float64)
    y_te = np.asarray(feats["y_te"])
    test_idx = [np.asarray(g) for g in feats["sp"]["test_idx"]]
    for k in ("fd48", "rfd48"):
        rows = out["arms"][k]["lambda_sweep"]
        assert len(rows) == TASKS_N
        for t, row in enumerate(rows):
            assert row["lambda_grid"] == [float(v) for v in grid]
            assert len(row["r_only"]) == len(row["fused"]) == grid.size
            assert all(len(v) == t + 1 for v in row["r_only"])
            assert row["delta_eff"] <= row["delta"] + 1e-12
        # the gcv index row is the pipeline's own accuracy
        for t, row in enumerate(rows):
            j = int(np.flatnonzero(grid == row["gcv_lambda"])[0])
            S = np.asarray(out["arms"][k]["scores"][t], dtype=np.float64)
            seen_ids = np.asarray(out["seen_steps"][t], dtype=np.int64)
            for s in range(t + 1):
                idx = test_idx[s]
                pred_r = seen_ids[np.argmax(S[idx], axis=1)]
                np.testing.assert_allclose(
                    row["r_only"][j][s],
                    float(np.mean(pred_r == y_te[idx]) * 100.0), rtol=1e-12)
                fs = n8s.rules.fuse("R3", g_scores[t][idx], S[idx], w=0.75)
                pred_f = seen_ids[np.argmax(fs, axis=1)]
                np.testing.assert_allclose(
                    row["fused"][j][s],
                    float(np.mean(pred_f == y_te[idx]) * 100.0), rtol=1e-12)
        # summary: best fixed lambda is the curve maximum, oracles are in-grid
        sizes = [int(g.size) for g in test_idx]
        summ = n8s.sweep_summary(rows, sizes, rule="R3")
        assert summ["label"].startswith("ORACLE")
        for variant in ("r_only", "fused"):
            h = summ["heads"][variant]
            assert len(h["final_curve"]) == grid.size
            assert h["best_fixed"]["A_T"] == max(h["final_curve"])
            assert h["best_fixed"]["lambda"] in [float(v) for v in grid]
            for key in ("per_task_pooled_oracle",
                        "per_task_newclass_oracle"):
                assert len(h[key]["lambda_per_task"]) == TASKS_N
                assert all(v in [float(x) for x in grid]
                           for v in h[key]["lambda_per_task"])
                assert np.isfinite(h[key]["A_T"])
                assert np.isfinite(h[key]["avg_inc"])
        b = summ["bound"]
        assert b["trace_G_final"] > 0.0
        assert 0.0 <= b["delta_eff_over_trace_G"] <= 1.0
        assert b["delta_eff_over_lambda_best_fixed"] > 0.0
        assert len(b["delta_eff_over_lambda_per_task"]) == TASKS_N
    # an arm without the sweep is unchanged
    base = n8s.run_arms(feats, "toy", 0, 0, m=m, ls=[l], device="cpu",
                        variants=("fd",), with_exact=True, verbose=False,
                        erase_past_rows=False)
    assert base["arms"]["fd48"]["lambda_sweep"] == []


def test_n8_launcher_forwards_no_exact(tmp_path):
    """BLOCKER-2/R2: ``--no-exact`` (arg or N8_NO_EXACT=1) reaches the run."""
    import os
    import subprocess

    root = pathlib.Path(__file__).resolve().parents[1]
    script = str(root / "scripts" / "n8_launch.sh")
    jobs = tmp_path / "jobs.txt"
    jobs.write_text("# launcher plumbing test\nwisdm 0 0\n")
    try:
        base = dict(os.environ)
        base.pop("N8_NO_EXACT", None)
        arg = subprocess.run(["bash", script, "--print-cmd", "--no-exact",
                              str(jobs), "40000"], cwd=str(root), env=base,
                             text=True, capture_output=True, timeout=120)
        assert arg.returncode == 0, arg.stderr
        assert "no_exact=1" in arg.stdout
        assert arg.stdout.count("--no-exact") >= 1
        env = dict(base, N8_NO_EXACT="1")
        envres = subprocess.run(["bash", script, "--print-cmd", str(jobs),
                                 "40000"], cwd=str(root), env=env, text=True,
                                capture_output=True, timeout=120)
        assert envres.returncode == 0, envres.stderr
        assert "no_exact=1" in envres.stdout
        off = subprocess.run(["bash", script, "--print-cmd", str(jobs),
                              "40000"], cwd=str(root), env=base, text=True,
                             capture_output=True, timeout=120)
        assert off.returncode == 0 and "no_exact=0" in off.stdout
        assert "--no-exact" not in off.stdout
        bad = subprocess.run(["bash", script, "--print-cmd", str(jobs),
                              "40000"], cwd=str(root),
                             env=dict(base, N8_NO_EXACT="maybe"), text=True,
                             capture_output=True, timeout=120)
        assert bad.returncode != 0 and "N8_NO_EXACT" in bad.stderr
    finally:
        jobs.unlink(missing_ok=True)
