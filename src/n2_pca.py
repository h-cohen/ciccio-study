"""N2-owned PCA basis: float64 CPU twin of ``x22_features.fit_pca``.

Why this module exists (regression of the first N2 confirmatory sweep): all
50 GrabMyo runs aborted in ``x22_features.fit_pca`` (the route N2 used via
``x24_combo.fit_frozen``) with

    Intel oneMKL ERROR: Parameter 8 was incorrect on entry to SSYEVD.
    RuntimeError: linalg.eigh: Argument 8 has illegal value

torch 2.5.1's CPU float32 ``torch.linalg.eigh`` (oneMKL 2024.2) aborts on
every symmetric matrix from n = 2895 rows up: the LWORK (LAPACK argument 8)
that torch passes is rejected by that oneMKL build.  The failure is purely
size-driven -- clean random data fails at n >= 2895 and succeeds below --
so it is not NaN/Inf in the Gram and not the dtype by itself.  N2 fits its
PCA on the task-0 fit rows: GrabMyo's task-0 Gram has n ~ 3210-3611 rows and
always crosses the threshold, while the other four N2 datasets have
n <= 2004 task-0 fit rows and never hit it.

The fix: the identical PCA route -- Gram of the already-standardised
task-0 rows, symmetric eigendecomposition, the ``p_eff`` largest eigenpairs,
``V = Z^T U / sqrt(S)`` with ``p_eff = min(p, n - 1, d)`` -- computed in
float64 on the CPU with NumPy's LAPACK, which handles those sizes, plus
NaN/Inf assertions on the input and the Gram.  No hyperparameter of
``PREREG_N2.md`` changes: the same task-0 rows, the same p = 64.

``tests/test_n2.py`` pins the contract: the basis agrees with
``x22_features.fit_pca`` (the GPU version and the CPU float32 torch
version) to 1e-5 on a small matrix with a non-degenerate spectrum, the
input/gram NaN/Inf guards fire, and a GrabMyo-sized input (3611 task-0
rows, d = 9996 raw features) succeeds.
"""

from __future__ import annotations

import numpy as np


def fit_pca_cpu64(Z0: np.ndarray, p: int) -> np.ndarray:
    """(d, p_eff) PCA basis of already-standardised rows, float64 on CPU.

    Numerically the same PCA as ``x22_features.fit_pca(Z0, p)``: the Gram of
    the rows is eigendecomposed, the ``p_eff = min(p, n - 1, d)`` largest
    eigenpairs are kept (descending, eigenvalues clamped at 0), and the
    basis is ``V = Z^T U / sqrt(max(S, 1e-12))``.  Computed in float64 with
    NumPy's LAPACK, which -- unlike torch 2.5.1's CPU float32 eigh on
    oneMKL 2024.2 -- accepts GrabMyo-sized Grams.
    """
    Z0 = np.asarray(Z0)
    assert Z0.ndim == 2 and Z0.shape[0] > 1 and Z0.shape[1] > 0, Z0.shape
    assert np.isfinite(Z0).all(), "PCA input has NaN/Inf entries"
    n, d = Z0.shape
    p_eff = int(min(int(p), n - 1, d))
    assert p_eff > 0, (p, n, d)
    Z = np.ascontiguousarray(Z0, dtype=np.float64)
    gram = Z @ Z.T
    assert gram.shape == (n, n)
    assert np.isfinite(gram).all(), "Gram matrix has NaN/Inf entries"
    S, U = np.linalg.eigh(gram)            # ascending eigenvalues
    S = S[::-1][:p_eff].clip(min=0.0)      # descending, non-negative
    U = U[:, ::-1][:, :p_eff]
    V = (Z.T @ U) / np.sqrt(np.clip(S, 1e-12, None))[None, :]
    V = V.astype(np.float32)
    assert V.shape == (d, p_eff)
    assert np.isfinite(V).all()
    return V
