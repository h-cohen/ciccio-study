"""Spec x16_rosa tests (TDD): the three tests of experiments/specs/x16_rosa.md.

1. Exact equivalence: per-class atlases (centroids, bases, scales) and all
   predictions are bit-identical whether all classes are fitted in one batch or
   class by class across tasks, with the same seeds.
2. A point in the span of a patch's basis around its centroid has residual 0
   (< 1e-6) and is assigned to that class.
3. Determinism with a fixed seed; shapes; memory accounting formula
   k (p + p r + 1) floats per class (fp32).
"""

from __future__ import annotations

import numpy as np

from src import rosa


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _blobs(n_per=150, p=16, n_classes=4, seed=0):
    """Multi-modal class data: every class is a mixture of 3 blobs."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c in range(n_classes):
        for j in range(3):
            centre = rng.standard_normal(p) * 3.0
            A = rng.standard_normal((p, p)) * 0.3
            cov = A @ A.T + 0.5 * np.eye(p)
            X.append(rng.multivariate_normal(centre, cov, size=n_per // 3))
        y.append(np.full(X[-1].shape[0] * 3, c))
    return np.vstack(X), np.concatenate(y)


def _patch_class(n_per=60, p=12, r=3, n_patches=3, seed=1):
    """Class rows lying exactly in ``n_patches`` affine r-subspaces of R^p."""
    rng = np.random.default_rng(seed)
    mus, bases, rows = [], [], []
    for _ in range(n_patches):
        Q, _ = np.linalg.qr(rng.standard_normal((p, r)))
        B = Q[:, :r]
        mu = 3.0 * rng.standard_normal(p)
        S = rng.standard_normal((n_per, r))
        rows.append(mu + S @ B.T)
        mus.append(mu)
        bases.append(B)
    return np.vstack(rows), mus, bases


def _atlas_arrays(atlas):
    """Hashable view of every fitted atlas parameter, for exact comparison."""
    out = {}
    for c in atlas.fitted:
        out[c] = [(p["mu"].copy(), p["U"].copy(), float(p["s"]))
                  for p in atlas.patches[c]]
    return out


# --------------------------------------------------------------------------- #
# 1. batch vs incremental: exact equality
# --------------------------------------------------------------------------- #
def test_batch_vs_incremental_exact_equivalence():
    p, n_classes = 16, 4
    Z, y = _blobs(n_per=150, p=p, n_classes=n_classes, seed=0)
    Z = Z.astype(np.float64)
    k, r = 4, 3

    batch = rosa.RosaAtlas(n_classes=n_classes, k=k, r=r, seed=0)
    batch.fit_all(Z, y)

    incr = rosa.RosaAtlas(n_classes=n_classes, k=k, r=r, seed=0)
    for c in (2, 0, 3, 1):                      # classes arrive task by task
        incr.fit_class(c, Z[y == c])

    assert batch.fitted == incr.fitted == [0, 1, 2, 3]
    a_batch, a_incr = _atlas_arrays(batch), _atlas_arrays(incr)
    for c in range(n_classes):
        assert len(a_batch[c]) == len(a_incr[c])
        for (mu_b, U_b, s_b), (mu_i, U_i, s_i) in zip(a_batch[c], a_incr[c]):
            np.testing.assert_array_equal(mu_b, mu_i)
            np.testing.assert_array_equal(U_b, U_i)
            assert s_b == s_i

    rng = np.random.default_rng(99)
    probe = rng.standard_normal((500, p)) * 3.0
    S_batch = batch.scores(probe)
    S_incr = incr.scores(probe)
    np.testing.assert_array_equal(S_batch, S_incr)
    np.testing.assert_array_equal(batch.predict(probe), incr.predict(probe))
    assert batch.state_bytes() == incr.state_bytes()

    # refitting a class from the same rows is idempotent (no update rule)
    before = _atlas_arrays(incr)
    incr.fit_class(1, Z[y == 1])
    after = _atlas_arrays(incr)
    for (mu_b, U_b, s_b), (mu_a, U_a, s_a) in zip(before[1], after[1]):
        np.testing.assert_array_equal(mu_b, mu_a)
        np.testing.assert_array_equal(U_b, U_a)
        assert s_b == s_a


# --------------------------------------------------------------------------- #
# 2. residual is zero for a point in a patch's basis span
# --------------------------------------------------------------------------- #
def test_residual_zero_in_patch_span():
    n_classes, k, r = 3, 3, 3
    Z, y = _blobs(n_per=120, p=12, n_classes=n_classes, seed=3)
    atlas = rosa.RosaAtlas(n_classes=n_classes, k=k, r=r, seed=0)
    atlas.fit_all(Z, y)
    assert all(len(atlas.patches[c]) == k for c in range(n_classes))
    assert all(p["U"].shape[1] <= r for c in range(n_classes)
               for p in atlas.patches[c])

    single, mus, bases = _patch_class(p=12, r=r, seed=5)
    one = rosa.RosaAtlas(n_classes=1, k=3, r=r, seed=0)
    one.fit_class(0, single)
    assert len(one.patches[0]) == 3

    rng = np.random.default_rng(7)
    for patch in one.patches[0]:
        assert patch["U"].shape == (12, r)
        a = rng.standard_normal(r)
        z = patch["mu"] + patch["U"] @ a
        D = z[None, :] - patch["mu"][None, :]
        resid = D - (D @ patch["U"]) @ patch["U"].T
        assert float((resid ** 2).sum()) < 1e-6
        assert float(rosa.patch_residual(z[None, :], patch["mu"],
                                         patch["U"])[0]) < 1e-6
        # the score of the owning class is ~0 and it wins
        S = one.scores(z[None, :])
        assert S.shape == (1, 1) and abs(float(S[0, 0])) < 1e-6


# --------------------------------------------------------------------------- #
# Extra (regression): fallback variants keep the argmax convention (sign flip)
# --------------------------------------------------------------------------- #
def test_fallback_variants_argmax_direction():
    p, n_classes, k, r = 16, 4, 2, 3
    Z, y = _blobs(n_per=150, p=p, n_classes=n_classes, seed=2)
    atlas = rosa.RosaAtlas(n_classes=n_classes, k=k, r=r, seed=0)
    atlas.fit_all(Z, y)
    pat = atlas.patch_scores(Z)
    d2 = atlas.centroid_dist2(Z)

    # tiny T / small h approach the base (min-residual / nearest-centroid) score
    base = rosa.aggregate_patches(pat, "base")
    fb1 = rosa.aggregate_patches(pat, "fb1", 1e-3)
    fb2 = rosa.aggregate_parzen(d2, 1e-3)
    assert float(np.mean(fb1.argmax(1) == base.argmax(1))) > 0.99
    assert float(np.mean(fb2.argmax(1) == base.argmax(1))) > 0.95
    # and on separable synthetic data the fallbacks are well above chance
    assert float(np.mean(atlas.labels_from(fb1) == y) * 100) > 50.0
    assert float(np.mean(atlas.labels_from(fb2) == y) * 100) > 50.0


# --------------------------------------------------------------------------- #
# 3. determinism, shapes, memory accounting
# --------------------------------------------------------------------------- #
def test_determinism_shapes_memory():
    p, n_classes, k, r = 20, 3, 5, 4
    Z, y = _blobs(n_per=240, p=p, n_classes=n_classes, seed=11)

    a1 = rosa.RosaAtlas(n_classes=n_classes, k=k, r=r, seed=42)
    a2 = rosa.RosaAtlas(n_classes=n_classes, k=k, r=r, seed=42)
    a1.fit_all(Z, y)
    a2.fit_all(Z, y)

    rng = np.random.default_rng(0)
    probe = rng.standard_normal((300, p))
    np.testing.assert_array_equal(a1.predict(probe), a2.predict(probe))
    np.testing.assert_array_equal(a1.scores(probe), a2.scores(probe))
    assert a1.state_bytes() == a2.state_bytes()

    # shapes
    assert len(a1.fitted) == n_classes
    for c in range(n_classes):
        assert len(a1.patches[c]) == k       # n_c/20 cap does not bind here
        for patch in a1.patches[c]:
            assert patch["mu"].shape == (p,)
            assert patch["U"].shape == (p, r)
            assert np.isfinite(patch["s"]) and patch["s"] > 0.0
    S = a1.scores(probe)
    assert S.shape == (300, n_classes) and np.isfinite(S).all()
    assert a1.predict(probe).shape == (300,)

    # memory: k (p + p r + 1) fp32 floats per class
    formula = n_classes * k * (p + p * r + 1) * 4
    assert a1.state_bytes() == formula
    assert rosa.memory_bytes(p=p, k=k, r=r, n_classes=n_classes) == formula
    mib = rosa.memory_bytes(p=p, k=k, r=r, n_classes=n_classes) / 2 ** 20
    assert np.isclose(a1.memory_mib(), mib)
    # projection R is p x d fp32 and regenerable from its seed
    assert rosa.projection_bytes(p=p, d=100) == p * 100 * 4
