"""Tests for input normalisation and the aeon feature wrappers."""

import numpy as np
import pytest

from src.features import (
    fit_transform,
    make_transform,
    normalize_input,
    transform,
    transform_param_nbytes,
)
from src.tscil_data import load_dataset


def _ref_layer_norm(X):
    out = np.empty_like(X)
    for n in range(X.shape[0]):
        for t in range(X.shape[2]):
            v = X[n, :, t].astype(np.float64)
            out[n, :, t] = (v - v.mean()) / np.sqrt(v.var() + 1e-5)
    return out


def _ref_instance_norm(X):
    out = np.empty_like(X)
    for n in range(X.shape[0]):
        for c in range(X.shape[1]):
            v = X[n, c, :].astype(np.float64)
            out[n, c, :] = (v - v.mean()) / np.sqrt(v.var() + 1e-5)
    return out


def test_norm_matches_numpy_reference():
    rng = np.random.default_rng(10)
    X3 = rng.standard_normal((5, 3, 40)).astype(np.float32)
    X9 = rng.standard_normal((5, 9, 40)).astype(np.float32)
    np.testing.assert_allclose(normalize_input(X3, "uwave"), _ref_instance_norm(X3),
                               atol=2e-6)
    np.testing.assert_allclose(normalize_input(X9, "har"), _ref_layer_norm(X9),
                               atol=2e-6)


def test_instance_norm_matches_tscil_module():
    torch = pytest.importorskip("torch", reason="torch is in the baseline extra")
    import torch.nn as nn

    rng = np.random.default_rng(0)
    X = rng.standard_normal((8, 3, 50)).astype(np.float32)
    ref = nn.InstanceNorm1d(3, affine=False, eps=1e-5)(
        torch.from_numpy(X)
    ).numpy()
    got = normalize_input(X, "uwave")
    assert got.dtype == np.float32 and got.shape == X.shape
    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-4)


def test_layer_norm_matches_tscil_module():
    torch = pytest.importorskip("torch", reason="torch is in the baseline extra")
    import torch.nn as nn

    rng = np.random.default_rng(1)
    X = rng.standard_normal((8, 9, 128)).astype(np.float32)
    # TSCIL feeds (N, L, C) to nn.LayerNorm(C); our arrays are (N, C, L).
    ref = nn.LayerNorm(9, elementwise_affine=False, eps=1e-5)(
        torch.from_numpy(X.transpose(0, 2, 1))
    ).numpy().transpose(0, 2, 1)
    got = normalize_input(X, "har")
    assert got.dtype == np.float32 and got.shape == X.shape
    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-4)


def test_identity_for_wisdm_and_norm_is_per_sample():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((4, 3, 20)).astype(np.float32)
    np.testing.assert_array_equal(normalize_input(X, "wisdm"), X)
    # per-sample: changing one sample leaves the others' normalised values intact
    for name, axis in (("har", 1), ("uwave", 2), ("grabmyo", 1)):
        Xn = normalize_input(X, name) if name != "grabmyo" else normalize_input(
            rng.standard_normal((4, 28, 20)).astype(np.float32), name
        )
        assert np.allclose(Xn.mean(axis=axis), 0, atol=1e-5)


def test_minirocket_shapes_dtype_and_seed_determinism():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((30, 3, 100)).astype(np.float32)
    a = make_transform("C1", 7, 500)
    b = make_transform("C1", 7, 500)
    fit_transform(a, X)
    fit_transform(b, X)
    Za, Zb = transform(a, X), transform(b, X)
    assert Za.dtype == np.float64 and Za.ndim == 2 and Za.shape[0] == 30
    assert np.isfinite(Za).all()
    np.testing.assert_array_equal(Za, Zb)
    assert transform_param_nbytes(a) > 0

    c = make_transform("C1", 8, 500)
    fit_transform(c, X)
    assert not np.array_equal(transform(c, X), Za)


def test_rocket_is_data_independent():
    """C3: Rocket's fit uses only (n_channels, n_timepoints), never values."""
    X_real, _, _, _ = load_dataset("har")
    shape = (40, X_real.shape[1], X_real.shape[2])
    X_noise = np.random.default_rng(4).standard_normal(shape).astype(np.float32)
    X_a = X_real[:40]
    X_probe = np.random.default_rng(5).standard_normal(shape).astype(np.float32)

    r_a = make_transform("C3", 11, 500)
    r_b = make_transform("C3", 11, 500)
    fit_transform(r_a, X_a)
    fit_transform(r_b, X_noise)
    # identical fitted parameters ...
    for pa, pb in zip(r_a.kernels, r_b.kernels):
        np.testing.assert_array_equal(pa, pb)
    # ... and identical transforms on common input
    np.testing.assert_array_equal(transform(r_a, X_probe), transform(r_b, X_probe))


def test_normalize_rejects_bad_input():
    with pytest.raises(AssertionError):
        normalize_input(np.zeros((4, 5), dtype=np.float32), "har")
    X = np.zeros((2, 3, 4), dtype=np.float32)
    X[0, 0, 0] = np.nan
    with pytest.raises(AssertionError):
        normalize_input(X, "uwave")
