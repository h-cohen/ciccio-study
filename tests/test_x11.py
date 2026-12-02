"""Tests for src/x11_rocket.py (spec x11_rocket_max).

Rocket output shape (2 * n_kernels), verified PPV/MAX column order (PPV in
[0, 1] on even columns), seed determinism, and the report header ordering note.
"""

import numpy as np

from src import x11_rocket as x11


def _toy(n=48, C=3, L=64, seed=0):
    rng = np.random.default_rng(seed)
    X = (rng.standard_normal((n, C, L)) * 3.0 + 1.5).astype(np.float32)
    return X


def test_constants():
    assert x11.SEED == 0
    assert x11.N_KERNELS == 10_000
    assert x11.LIFT_M == 20_000 and x11.LIFT_M_BEST == 40_000
    assert np.allclose(x11.GRID, np.logspace(-6, 7, 27))
    assert "even columns" in x11.COLUMN_ORDER_NOTE
    assert "odd columns" in x11.COLUMN_ORDER_NOTE


def test_rocket_raw_shape_is_2n_and_ppv_columns_in_unit_interval():
    X = _toy()
    n_kernels = 32
    Z, meta = x11.rocket_raw(X[:30], X[30:40], X[40:], n_kernels, 0, 1)
    d = 2 * n_kernels
    assert meta["d"] == d and meta["n_kernels"] == n_kernels
    assert Z[0].shape == (30, d)
    assert Z[1].shape == (40 - 30, d)
    assert Z[2].shape == (48 - 40, d)
    # even columns are PPV and lie in [0, 1]; odd columns are MAX
    even = Z[0][:, 0::2]
    assert even.shape[1] == n_kernels
    assert float(even.min()) >= 0.0 and float(even.max()) <= 1.0

    ppv = x11.pooling_split(Z, "ppv")
    mx = x11.pooling_split(Z, "max")
    assert ppv[0].shape == (30, n_kernels)
    assert mx[0].shape == (30, n_kernels)
    assert np.array_equal(ppv[0], even)
    assert np.array_equal(mx[0], Z[0][:, 1::2])
    assert float(mx[0].max()) > 1.0  # MAX is not a proportion


def test_rocket_raw_deterministic_with_seed():
    X = _toy()
    Z1, _ = x11.rocket_raw(X[:30], X[30:40], X[40:], 32, 0, 1)
    Z2, _ = x11.rocket_raw(X[:30], X[30:40], X[40:], 32, 0, 1)
    Z3, _ = x11.rocket_raw(X[:30], X[30:40], X[40:], 32, 1, 1)
    for a, b in zip(Z1, Z2):
        assert np.array_equal(a, b)
    assert not np.array_equal(Z1[0], Z3[0])


def test_pooling_split_rejects_unknown_kind():
    X = _toy()
    Z, _ = x11.rocket_raw(X[:10], X[10:20], X[20:30], 8, 0, 1)
    try:
        x11.pooling_split(Z, "mean")
    except AssertionError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected an AssertionError")


def test_report_header_states_column_order(tmp_path):
    path = tmp_path / "x11_report.md"
    x11.init_report(path, 16, dry=False)
    text = path.read_text()
    assert "even columns" in text and "PPV" in text
    assert "odd columns" in text and "MAX" in text
    assert "| run | features | d | head | val | test | lambda (edge) | time |" in text
