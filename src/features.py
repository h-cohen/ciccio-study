"""Per-sample input normalisation and random-kernel feature wrappers.

Input normalisation reproduces the non-trainable layers of the official TSCIL
implementation (``third_party/TSCIL/models/base.py`` L14-19), which receives
series in ``(N, L, C)`` layout:

* ``uwave``     : InstanceNorm over time, per sample and channel
                  (``TransposedInstanceNorm1d`` -> ``nn.InstanceNorm1d``,
                  affine=False, eps=1e-5).
* ``har``, ``dailysports``, ``grabmyo`` : LayerNorm over channels, per sample and
                  time step (``nn.LayerNorm``, affine=False, eps=1e-5).
* ``wisdm``     : identity.

Our arrays are ``(N, C, L)``, so the same operations are a reduction over axis 2
(instance norm) and axis 1 (layer norm).  torch uses the biased variance, which
is numpy's default (``ddof=0``).

Feature wrappers call aeon's multivariate ``MiniRocket`` / ``Rocket``.  aeon names
the kernel count ``n_kernels`` (the spec's ``num_kernels``).  ``Rocket`` is
instantiated with ``normalise=False``: the protocol already applies the TSCIL
per-sample norm above, and an additional per-instance normalisation inside the
transform would be a second, unregistered normalisation (see impl report).
"""

from __future__ import annotations

import numpy as np

EPS = 1e-5

NORM_BY_DATASET = {
    "har": "layer",
    "uwave": "instance",
    "dailysports": "layer",
    "wisdm": "none",
    "grabmyo": "layer",
}

CONDITIONS = ("C1", "C2", "C3")


def _layer_norm_channels(X: np.ndarray) -> np.ndarray:
    """Per-sample, per-time-step normalisation over channels (TSCIL LayerNorm)."""
    mean = X.mean(axis=1, keepdims=True)
    var = X.var(axis=1, keepdims=True)
    return (X - mean) / np.sqrt(var + EPS)


def _instance_norm_time(X: np.ndarray) -> np.ndarray:
    """Per-sample, per-channel normalisation over time (TSCIL InstanceNorm)."""
    mean = X.mean(axis=2, keepdims=True)
    var = X.var(axis=2, keepdims=True)
    return (X - mean) / np.sqrt(var + EPS)


def normalize_input(X: np.ndarray, dataset: str) -> np.ndarray:
    """Apply the dataset's fixed TSCIL input normalisation to ``(N, C, L)``.

    Non-fitted: nothing is estimated from the data, so train/val/test all get
    the identical transform.
    """
    X = np.asarray(X, dtype=np.float32)
    assert X.ndim == 3, f"expected (N, C, L), got {X.shape}"
    assert np.isfinite(X).all(), "non-finite input"
    kind = NORM_BY_DATASET[dataset]
    if kind == "none":
        return X
    if kind == "layer":
        return _layer_norm_channels(X)
    return _instance_norm_time(X)


def make_transform(cond: str, seed: int, n_kernels: int, n_jobs: int = 1):
    """Build an unfitted aeon transform for one feature condition."""
    assert cond in CONDITIONS, f"unknown condition {cond!r}"
    if cond in ("C1", "C2"):
        from aeon.transformations.collection.convolution_based import MiniRocket

        return MiniRocket(n_kernels=n_kernels, n_jobs=n_jobs, random_state=seed)
    from aeon.transformations.collection.convolution_based import Rocket

    # normalise=False: the TSCIL input norm is applied by normalize_input().
    return Rocket(n_kernels=n_kernels, normalise=False, n_jobs=n_jobs, random_state=seed)


def fit_transform(tr, X: np.ndarray) -> None:
    """Fit the kernel parameters in place; asserts the expected input rank."""
    X = np.asarray(X, dtype=np.float32)
    assert X.ndim == 3, f"expected (N, C, L), got {X.shape}"
    assert np.isfinite(X).all(), "non-finite fit input"
    tr.fit(X)


def transform(tr, X: np.ndarray) -> np.ndarray:
    """Transform ``(N, C, L)`` float32 input to float64 ``(N, n_features)``."""
    X = np.asarray(X, dtype=np.float32)
    assert X.ndim == 3, f"expected (N, C, L), got {X.shape}"
    assert np.isfinite(X).all(), "non-finite transform input"
    Z = np.asarray(tr.transform(X), dtype=np.float64)
    assert Z.ndim == 2 and Z.shape[0] == X.shape[0], f"bad feature shape {Z.shape}"
    assert np.isfinite(Z).all(), "non-finite features"
    return Z


def transform_param_nbytes(tr) -> int:
    """Bytes of the fitted kernel arrays in their native dtype."""
    total = 0
    for name in ("parameters", "kernels"):
        obj = getattr(tr, name, None)
        if obj is None:
            continue
        for arr in obj if isinstance(obj, (tuple, list)) else (obj,):
            if isinstance(arr, np.ndarray):
                total += int(arr.nbytes)
    return total
