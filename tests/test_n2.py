"""Spec PREREG_N2 tests.

Contracts checked here (all training free, no gradient, no optimiser):

1. Whitening, the per-feature standardiser and the PCA read only the task-0
   fit rows they are handed: perturbing every other fit row leaves them
   bit-identical, and the label guard rejects rows of other tasks.
2. MPV0 pooling has no fitted state: a sample pooled alone and inside a batch
   gives the same features, and the fast MPV0 path equals the x24 reference.
3. Per-class mixtures are identical whether the classes are fitted in the
   incremental order or in a batch: scores are bit-identical, for variant A
   and variant B, and equal a direct x14 ``GMMHead`` fit.
4. The K policy follows the pre-registration: variant A K = min(32, n_c/10),
   variant B picks from {4, 8, 16, 32, 64} under the same cap.
5. No autograd / optimiser in either new module.
"""

from __future__ import annotations

import json
import tokenize
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src import n2_method as n2  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


def toy_blocks(n_per=24, C=4, L=48, n_classes=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_per * n_classes, C, L)).astype(np.float32)
    y = np.repeat(np.arange(n_classes), n_per).astype(np.int64)
    out = {"X_fit": X, "y_fit": y, "n_classes": n_classes}
    for split, count in (("val", 32), ("tst", 32)):
        out[f"X_{split}"] = rng.standard_normal(
            (count, C, L)).astype(np.float32)
        out[f"y_{split}"] = (np.arange(count) % n_classes).astype(np.int64)
    return out


def toy_projection(n=400, d=24, n_classes=4, seed=0):
    rng = np.random.default_rng(seed)
    P = rng.standard_normal((n, d)).astype(np.float32)
    y = (np.arange(n) % n_classes).astype(np.int64)
    return P, y


# --------------------------------------------------------------------------- #
# 1. task-0-only fitting, with the label guard
# --------------------------------------------------------------------------- #
def test_whitening_reads_task0_rows_only():
    from src import x21_feats as f21

    b = toy_blocks()
    tasks0 = [0, 1]
    rows0 = n2.task0_rows(b["y_fit"], tasks0)
    W1, mu1 = n2.fit_whitening(b["X_fit"], b["y_fit"], rows0, tasks0)

    c = toy_blocks()
    rng = np.random.default_rng(5)
    c["X_fit"][rows0.size:] = (
        rng.standard_normal(c["X_fit"][rows0.size:].shape) * 50.0 + 3.0
    ).astype(np.float32)
    W2, mu2 = n2.fit_whitening(c["X_fit"], c["y_fit"], rows0, tasks0)
    np.testing.assert_array_equal(W1, W2)
    np.testing.assert_array_equal(mu1, mu2)

    # only the task-0 rows matter: changing them changes the whitening
    d = toy_blocks()
    d["X_fit"][rows0] *= 3.0
    W3, _ = n2.fit_whitening(d["X_fit"], d["y_fit"], rows0, tasks0)
    assert not np.allclose(W1, W3)

    # rows carrying a non-task-0 label are rejected by the guard
    bad = np.flatnonzero(b["y_fit"] != 0)[:rows0.size]
    with pytest.raises(AssertionError):
        n2.fit_whitening(b["X_fit"], b["y_fit"], bad, tasks0)
    with pytest.raises(AssertionError):
        f21.fit_zca_task0(b["X_fit"], b["y_fit"],
                          np.arange(b["y_fit"].size), tasks0)


def test_projection_reads_task0_rows_only_and_checks_labels():
    P, y = toy_projection()
    tasks0 = [0, 1]
    rows0 = n2.task0_rows(y, tasks0)
    mean1, std1, V1 = n2.fit_projection(P, rows0, y, tasks0, 8)

    Q = P.copy()
    rng = np.random.default_rng(7)
    Q[np.setdiff1d(np.arange(Q.shape[0]), rows0)] = (
        rng.standard_normal((Q.shape[0] - rows0.size, Q.shape[1])) * 50.0
        + 3.0).astype(np.float32)
    mean2, std2, V2 = n2.fit_projection(Q, rows0, y, tasks0, 8)
    np.testing.assert_array_equal(mean1, mean2)
    np.testing.assert_array_equal(std1, std2)
    np.testing.assert_array_equal(V1, V2)

    R = P.copy()
    R[rows0] += 5.0
    mean3, _, _ = n2.fit_projection(R, rows0, y, tasks0, 8)
    assert not np.allclose(mean1, mean3)

    # rows whose labels are not task-0 labels are rejected before fitting
    bad = np.arange(rows0.size)
    assert not np.isin(y[bad], tasks0).all()
    with pytest.raises(AssertionError):
        n2.fit_projection(P, bad, y, tasks0, 8)


# --------------------------------------------------------------------------- #
# 2. MPV0 pooling: no fitted state, equals the x24 reference
# --------------------------------------------------------------------------- #
def _toy_chans(n=4, C=6, L=64, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, C, L)).astype(np.float32)
    return {"fit": X, "val": X[:2], "tst": X[2:]}


def test_mpv0_pooling_has_no_fitted_state():
    chans = _toy_chans()
    fit_rows = chans["fit"][:2]
    full = n2.pool_mpv0(chans, 84, 3, "cpu", fit_rows, batch=4)
    for i in range(chans["fit"].shape[0]):
        one = {s: chans[s][i:i + 1] for s in ("fit", "val", "tst")}
        got = n2.pool_mpv0(one, 84, 3, "cpu", fit_rows, batch=1)
        np.testing.assert_allclose(got["fit"][0], full["fit"][i],
                                   rtol=0.0, atol=1e-5)
    # pooling must not depend on which other rows are present
    rev = {s: chans[s][::-1] for s in ("fit", "val", "tst")}
    back = n2.pool_mpv0(rev, 84, 3, "cpu", fit_rows, batch=4)
    np.testing.assert_allclose(back["fit"][::-1], full["fit"],
                               rtol=0.0, atol=1e-5)


def test_mpv0_matches_x24_reference_pooling():
    from src import x22_rocket as rk
    from src import x24_combo as x24

    chans = _toy_chans()
    fit_rows = chans["fit"][:2]
    got = n2.pool_mpv0(chans, 84, 3, "cpu", fit_rows, batch=2)
    bank = rk.KernelBank("K1", 6, 64, 84, 3, "cpu", fit_rows=fit_rows)
    ref = x24.pool_blocks(bank, chans["fit"], ("p1",), batch=2)["p1"]
    np.testing.assert_allclose(got["fit"], ref, rtol=0.0, atol=1e-5)


# --------------------------------------------------------------------------- #
# 3. per-class K policy (pre-registered)
# --------------------------------------------------------------------------- #
def test_variant_a_k_and_variant_b_grid():
    assert n2.variant_a_k(1805) == 32
    assert n2.variant_a_k(320) == 32
    assert n2.variant_a_k(74) == 7
    assert n2.variant_a_k(12) == 1

    assert n2.bic_candidates(1805) == (4, 8, 16, 32, 64)
    assert n2.bic_candidates(288) == (4, 8, 16)
    assert n2.bic_candidates(74) == (4,)
    assert n2.bic_candidates(30) == (3,)       # cap below the grid
    for n_c in (74, 120, 288, 863, 1805):
        assert all(k <= n2.class_cap(n_c) for k in n2.bic_candidates(n_c))
        assert n2.variant_a_k(n_c) <= n2.class_cap(n_c)


# --------------------------------------------------------------------------- #
# 4. incremental mixtures == batch mixtures
# --------------------------------------------------------------------------- #
def _toy_mixture_data(n_classes=4, n_per=60, p=5, n_tst=120, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((n_classes, p)) * 2.0
    Z = np.vstack([centres[c] + rng.standard_normal((n_per, p))
                   for c in range(n_classes)]).astype(np.float32)
    y = np.repeat(np.arange(n_classes), n_per).astype(np.int64)
    Zt = rng.standard_normal((n_tst, p)).astype(np.float32)
    return Z, y, Zt


@pytest.mark.parametrize("variant", ["A", "B"])
def test_per_class_mixture_incremental_equals_batch(variant):
    from src import x14_heads as x14

    Z, y, Zt = _toy_mixture_data()
    n_classes = int(y.max()) + 1

    inc = n2.PerClassMix(n_classes, variant, seed=0)
    scores_inc = []
    for c in range(n_classes):
        inc.fit_class(c, Z[y == c])
        scores_inc.append(inc.scores(Zt))
    batch = n2.PerClassMix(n_classes, variant, seed=0)
    for c in (3, 0, 2, 1):
        batch.fit_class(c, Z[y == c])
    np.testing.assert_array_equal(inc.scores(Zt), batch.scores(Zt))
    for j, s in enumerate(scores_inc):
        assert s.shape == (Zt.shape[0], j + 1)
    np.testing.assert_array_equal(inc.predict(Zt), batch.predict(Zt))

    # each class equals a direct x14 GMMHead fit with that class's K
    ref = x14.GMMHead(n_classes, "full", inc.ks[0], seed=0, max_iter=n2.MAX_ITER,
                      device="cpu")
    ref.fit_class(0, Z[y == 0])
    np.testing.assert_array_equal(inc.scores(Zt)[:, 0], ref.scores(Zt)[:, 0])
    if variant == "A":
        assert all(k == n2.variant_a_k((y == c).sum())
                   for c, k in inc.ks.items())
    else:
        assert all(k in n2.bic_candidates((y == c).sum())
                   for c, k in inc.ks.items())
        assert inc.bic and all(inc.bic[c] for c in inc.fitted)


@pytest.mark.parametrize("variant", ["A", "B"])
def test_run_incremental_matches_batch_head(variant):
    from src import x14_heads as x14

    rng = np.random.default_rng(0)
    n_classes, n_per, p = 6, 40, 6
    Z = rng.standard_normal((n_classes * n_per, p)).astype(np.float32)
    y_fit = np.repeat(np.arange(n_classes), n_per).astype(np.int64)
    Zt = rng.standard_normal((240, p)).astype(np.float32)
    y_tst = (np.arange(240) % n_classes).astype(np.int64)
    Zd = {"fit": Z, "val": Zt, "tst": Zt}

    out = n2.run_incremental(Zd, y_fit, y_tst, "har", 0, variant, 0,
                             n_classes, device="cpu")
    assert out["n_classes"] == n_classes and out["n_tasks"] == 3
    assert 0.0 <= out["final_acc"] <= 100.0
    assert out["K_selection"] == ("fixed_cap" if variant == "A" else "bic")

    mix = n2.PerClassMix(n_classes, variant, seed=0)
    for c in range(n_classes):
        mix.fit_class(c, Z[y_fit == c])
    a = np.full((3, 3), np.nan)
    for t, tcs in enumerate(out_task_classes("har", 0)):
        pred = mix.predict(Zt)
        for s in range(t + 1):
            idx = np.flatnonzero(np.isin(y_tst, out_task_classes("har", 0)[s]))
            a[t, s] = x14.accuracy(pred[idx], y_tst[idx])
    finals = a[2]
    assert out["final_acc"] == pytest.approx(float(np.mean(finals)), abs=1e-9)


def out_task_classes(dataset, order_idx):
    _order, tasks = n2.dataset_tasks(dataset, order_idx)
    return tasks


def test_mib_accounts_for_mixtures_and_projection():
    Z, y, _Zt = _toy_mixture_data()
    mix = n2.PerClassMix(int(y.max()) + 1, "A", seed=0)
    for c in range(int(y.max()) + 1):
        mix.fit_class(c, Z[y == c])
    run = {"state_bytes": mix.state_bytes()}
    mean = np.zeros(10, dtype=np.float32)
    std = np.ones(10, dtype=np.float32)
    V = np.zeros((20, 10), dtype=np.float32)
    mib = n2.retained_mib(run, (mean, std, V))
    expected = (mix.state_bytes() + (mean.size + std.size + V.size) * 4) / 2 ** 20
    assert mib == pytest.approx(expected)


# --------------------------------------------------------------------------- #
# 5. no autograd / optimiser / SGD
# --------------------------------------------------------------------------- #
def _code_only(path: Path) -> str:
    skip = {tokenize.COMMENT, tokenize.STRING}
    out = []
    with path.open() as fh:
        for tok in tokenize.generate_tokens(fh.readline):
            if tok.type not in skip:
                out.append(tok.string)
    return " ".join(out)


def test_no_autograd_or_optimizer():
    forbidden = ("backward", "torch.optim", "optimizer", "sgd", "adam(",
                 "requires_grad", ".step(")
    for name in ("n2_method.py", "n2_run.py"):
        code = _code_only(REPO_ROOT / "src" / name).lower()
        for tok in forbidden:
            assert tok not in code, (name, tok)


# --------------------------------------------------------------------------- #
# 6. report from a partial confirmatory sweep (regression: assert n > 1)
# --------------------------------------------------------------------------- #
def _confirm_row(dataset, variant, order, seed, final_acc):
    return {
        "run_id": f"{dataset}_{variant}_o{order}_s{seed}",
        "dataset": dataset, "variant": variant,
        "order": int(order), "seed": int(seed),
        "final_acc": float(final_acc),
        "avg_inc_acc": float(final_acc) - 1.0,
        "forgetting": 1.0, "retained_mib": 0.5, "time_sec": 10.0,
        "K_mean": 4.0, "exploration_seen": False,
        "status": "ok", "dry": False,
    }


def test_report_from_partial_confirm_sweep(tmp_path, monkeypatch):
    """One order on disk must not crash dataset_stats / render_report.

    render_report runs from the scheduler after every completed job, so
    while a confirmatory sweep has produced rows for fewer than 2 orders
    of a (dataset, variant) cell, that cell is reported as pending rather
    than raising ``assert n > 1`` (the crash that aborted the first
    confirm attempt from src/n2_run.py:374).
    """
    from src import n2_run as runner

    root = tmp_path / "raw_n2"
    for variant, acc in (("A", 83.40), ("B", 86.35)):
        d = root / f"har_{variant}_o1_s1"
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(
            json.dumps(_confirm_row("har", variant, 1, 1, acc)) + "\n")
    monkeypatch.setattr(runner, "RESULTS_DIR", root)
    monkeypatch.setattr(runner, "DRY_RESULTS_DIR", tmp_path / "raw_n2_dry")
    report = tmp_path / "n2_report.md"
    monkeypatch.setattr(runner, "REPORT", report)

    rows = runner.load_metrics(dry=False)
    assert len(rows) == 2
    stats = runner.dataset_stats(rows)
    for variant in ("A", "B"):
        rec = stats[("har", variant)]
        assert rec["ci"] is None and rec["verdict"] == "pending"
        assert rec["order_means"] == {1: pytest.approx(
            83.40 if variant == "A" else 86.35)}
    # the 5-dataset mean needs >= 2 orders as well
    assert runner.five_dataset_stats(stats, "A") is None

    path = runner.render_report(verbose=False)
    text = path.read_text()
    assert "pending (1/5 orders)" in text
    assert "83.40" in text and "86.35" in text
    # the other datasets are simply pending
    assert "| uwave | A | 0 |" in text

    # the pre-registered statistics themselves still fail fast
    with pytest.raises(AssertionError):
        runner.ci95_order_means({1: 83.40})


# --------------------------------------------------------------------------- #
# 7. N2-owned PCA (src/n2_pca): GrabMyo regression
#
# torch 2.5.1's CPU float32 torch.linalg.eigh aborts on every symmetric
# matrix from n = 2895 rows up ("linalg.eigh: Argument 8 has illegal
# value", oneMKL "Parameter 8 was incorrect on entry to SSYEVD"), which
# killed all 50 GrabMyo runs (task-0 Grams n ~ 3210-3611; the other four
# datasets have n <= 2004).  fit_pca_cpu64 is the float64 NumPy CPU twin
# of x22_features.fit_pca.
# --------------------------------------------------------------------------- #
def _planted_spectrum_matrix(seed=0, n=300, d=64, rank=6, noise=0.5):
    """Small matrix with well-separated top eigenvalues.

    A non-degenerate spectrum makes the PCA basis unique, so a 1e-5
    comparison against the float32 torch references is meaningful; with a
    degenerate tail (e.g. pure noise) the tail columns are an arbitrary
    orthonormal basis of the degenerate subspace in every implementation
    and cannot be compared column by column.
    """
    rng = np.random.default_rng(seed)
    loadings = np.linalg.qr(rng.standard_normal((d, rank)))[0]
    scales = np.asarray((30.0, 20.0, 12.0, 7.0, 4.0, 2.0))[:rank]
    Z = (rng.standard_normal((n, rank)) * scales[None, :]) @ loadings.T
    return (Z + rng.standard_normal((n, d)) * noise).astype(np.float32)


def _align_signs(V_ref: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Per-column sign of V_ref flipped so it matches V's convention."""
    signs = np.sign((V_ref * V).sum(axis=0))
    signs[signs == 0] = 1.0
    return V_ref * signs


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []))
def test_pca_cpu64_matches_x22_pca(device):
    """N2 PCA == x22_features.fit_pca (the GPU version, and the CPU
    float32 torch version) to 1e-5 on a small matrix, up to the per-column
    sign that no eigensolver fixes."""
    from src import n2_pca
    from src import x22_features as xf

    Z0 = _planted_spectrum_matrix()
    V_ref = xf.fit_pca(Z0, 4, device=device)
    V_new = n2_pca.fit_pca_cpu64(Z0, 4)
    assert V_new.shape == V_ref.shape == (64, 4)
    np.testing.assert_allclose(_align_signs(V_ref, V_new), V_new,
                               rtol=0.0, atol=1e-5)


def test_pca_cpu64_rejects_nan_and_inf():
    """The N2 PCA asserts a finite input and a finite Gram."""
    from src import n2_pca

    Z0 = np.ones((64, 8), dtype=np.float32)
    Z0[3, 5] = np.nan
    with pytest.raises(AssertionError):
        n2_pca.fit_pca_cpu64(Z0, 4)
    Z0[3, 5] = np.inf
    with pytest.raises(AssertionError):
        n2_pca.fit_pca_cpu64(Z0, 4)


@pytest.mark.slow
def test_pca_cpu64_grabmyo_sized_succeeds():
    """GrabMyo-sized input succeeds on the N2 CPU float64 path.

    3611 task-0 fit rows x 9996 raw features, p = 64: the Gram size whose
    float32 torch eigh crashed all 50 GrabMyo confirmatory runs.
    """
    from src import n2_pca

    rng = np.random.default_rng(12)
    Z0 = rng.standard_normal((3611, 9996)).astype(np.float32)
    V = n2_pca.fit_pca_cpu64(Z0, 64)
    assert V.shape == (9996, 64) and np.isfinite(V).all()
    np.testing.assert_allclose(np.sqrt((V ** 2).sum(axis=0)), 1.0,
                               rtol=0.0, atol=1e-5)


def test_fit_projection_matches_x24_fit_frozen_small():
    """End to end: the N2 projection equals the x24/x22 float32 route that
    the 200 non-GrabMyo confirmatory runs used (same standardiser, PCA to
    1e-5 up to per-column signs)."""
    from src import x24_combo as x24

    P = _planted_spectrum_matrix(seed=1, n=400, d=24)
    y = (np.arange(400) % 4).astype(np.int64)
    tasks0 = [0, 1]
    rows0 = n2.task0_rows(y, tasks0)
    mean, std, V = n2.fit_projection(P, rows0, y, tasks0, 4)
    mean_ref, std_ref, V_ref = x24.fit_frozen(P, rows0, 4, device="cpu")
    np.testing.assert_array_equal(mean, mean_ref)
    np.testing.assert_array_equal(std, std_ref)
    assert V.shape == V_ref.shape
    np.testing.assert_allclose(_align_signs(V_ref, V), V,
                               rtol=0.0, atol=1e-5)

