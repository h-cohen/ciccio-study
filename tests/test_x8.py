"""Quick tests for src/x8_width_curve.py (spec x8_width_curve).

Covers the only new numerical machinery: the chunked accumulation of the dual
lift Gram, the prefix-consistency of the blockwise Gaussian lift, and the ORF
block construction.  All toy sizes, no data loaded.
"""

import numpy as np

from src import x8_width_curve as x8


def _toy(d=5, n_fit=7, n_val=3, n_tst=4, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((n_fit, d)), rng.standard_normal((n_val, d)),
            rng.standard_normal((n_tst, d)))


def test_chunked_lift_gram_equals_direct():
    Zf, Zv, Zt = _toy()
    d = Zf.shape[1]
    m, chunk, seed = 13, 5, 2
    assert m % chunk != 0  # exercises the partial final block

    R = x8.lift_R(d, m, seed, chunk)
    Lf = np.maximum(Zf @ R, 0.0)
    Lv = np.maximum(Zv @ R, 0.0)
    Lt = np.maximum(Zt @ R, 0.0)

    G_ff, G_vf, G_tf = x8.accumulate_lift_grams(
        Zf, Zv, Zt, x8.lift_block_iter(d, m, seed, chunk), [m])
    assert np.allclose(G_ff, Lf @ Lf.T, rtol=1e-12, atol=1e-12)
    assert np.allclose(G_vf, Lv @ Lf.T, rtol=1e-12, atol=1e-12)
    assert np.allclose(G_tf, Lt @ Lf.T, rtol=1e-12, atol=1e-12)


def test_chunked_lift_gram_multi_checkpoint_is_prefix():
    Zf, Zv, Zt = _toy()
    d = Zf.shape[1]
    m, chunk, seed = 12, 4, 5
    seen = []

    def cb(mm, G_ff, G_vf, G_tf, _sec):
        seen.append((mm, G_ff.copy()))

    x8.accumulate_lift_grams(Zf, Zv, Zt,
                             x8.lift_block_iter(d, m, seed, chunk),
                             [4, 8, m], on_checkpoint=cb)
    assert [mm for mm, _ in seen] == [4, 8, 12]
    for mm, G_ff in seen:
        R = x8.lift_R(d, mm, seed, chunk)
        Lf = np.maximum(Zf @ R, 0.0)
        assert np.allclose(G_ff, Lf @ Lf.T, rtol=1e-12, atol=1e-12)


def test_lift_R_block_prefix_consistency():
    d, seed, chunk = 6, 3, 4
    small = x8.lift_R(d, 8, seed, chunk)
    large = x8.lift_R(d, 13, seed, chunk)
    assert np.array_equal(small, large[:, :8])
    # N(0, 1/d) scaling
    assert abs(float(small.std()) * np.sqrt(d) - 1.0) < 0.5


def test_orf_R_orthogonal_blocks_and_row_norms():
    d, m, seed = 6, 18, 4   # 3 full blocks
    R = x8.orf_R(d, m, seed)
    assert R.shape == (d, m) and np.isfinite(R).all()
    scale = 1.0 / np.sqrt(3.0)
    for b in range(3):
        Q = R[:, b * d:(b + 1) * d]
        assert np.allclose(Q.T @ Q, scale ** 2 * np.eye(d), atol=1e-10)
    # full concatenation has unit row norms (N(0, 1/d) row scale)
    assert np.allclose(np.einsum("ij,ij->i", R, R), 1.0, atol=1e-10)


def test_orf_R_partial_last_block():
    d, m, seed = 5, 8, 1
    R = x8.orf_R(d, m, seed)
    assert R.shape == (d, m) and np.isfinite(R).all()
