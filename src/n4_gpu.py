"""N4: memory-safe exact GCV solve for the GrabMyo B-R branch.

The unchanged x25 solve (``src.x25_heads.MemberLiftRidge.solve``) needs, for
``n`` fit rows and a lift of width ``M = 40 000``:

    phi        n x (M+1)      float32 on the GPU (GrabMyo: 28 888 x 40 001
                               = 4.62 GiB),
    test_phi   n_test x (M+1) float32 on the GPU (1.8 GiB),
    K = phi phi^T             n x n float32 (n = 28 888 -> 3.11 GiB),
    eigh(K) workspace         cuSOLVER asks for 3 n^2 float32 (9.3 GiB at
                               n = 28 888),
    U.double()                n x n float64 (6.2 GiB).

With phi, test_phi and K resident, the eigensolver workspace alone exceeds the
10.57 GiB usable on the RTX 2080 Ti; adding ``U.double()`` makes it worse.
That is why x26 pinned the GrabMyo B-R branch to CPU (80 min per run).

This solve computes exactly the same quantities with the same dtypes, the same
lambda grid and the same GCV formulas, but schedules memory so that no two
full-size temporaries are resident at once:

* the lifted fit buffer (only needed for ``W = Phi^T coef``) is moved to host
  RAM before the eigensolver and restored afterwards;
* ``eigh`` runs on the GPU when its workspace fits (``16 n^2`` bytes is the
  empirical requirement of K + workspace) and otherwise on scipy's host
  LAPACK eigensolver (``evr`` driver) on a float64 copy of K -- the torch
  wheel's float32 ``SSYEVD`` crashes the process at large GrabMyo ``n``
  (see :func:`_eigh_cpu`);
* ``V^T Y`` and the dual coefficients are accumulated over row chunks in
  float64 instead of materialising ``U.double()`` on the GPU;
* ``W = Phi^T coef`` is accumulated on the host in the same float64 chunk
  order as x25 (the result is a float64 numpy array, exactly what x25
  returns).

Nothing else changes: feature extraction, lifting, Gram accumulation and
scoring still run on the GPU.  Installed only in the N4 worker process, only
for the GrabMyo GPU runs, via ``install_memory_safe_solve()``; no existing
source file is modified.
"""

from __future__ import annotations

import time

import numpy as np
import torch

# ---- eigensolver routing ------------------------------------------------ #
# CPU: every CPU eigendecomposition goes through scipy's MRRR driver on a
# float64 copy.  ``evr`` (syevr) needs only O(n) workspace, so no n^2
# workspace block and no LAPACK lwork argument is involved.
CPU_EIGH_ROUTE = "cpu-scipy"
EIGH_CPU_DRIVER = "evr"

# GPU: cuSOLVER syevd is attempted only for small problems where the empirical
# K + workspace footprint (16 n^2 bytes) fits comfortably in free VRAM.
# Larger n goes to the CPU scipy route; the GrabMyo solves that crashed the
# torch-2.5.1+cu121 wheel (n >= 21 667) are far above this cap.
GPU_EIGH_ROUTE = "cuda"
GPU_EIGH_BYTES_PER_ELEM = 16
GPU_EIGH_HEADROOM_BYTES = 256 << 20
GPU_EIGH_FREE_FRACTION = 0.88
GPU_EIGH_MAX_N = 16384


def eigh_route(n: int, device_type: str, free_bytes: int | None = None) -> str:
    """Pure routing decision: ``'cuda'`` (cuSOLVER) or ``'cpu-scipy'``.

    ``n`` is asserted positive.  ``free_bytes`` is only needed for a cuda
    device and is looked up from torch when omitted (kept out of the pure
    decision so tests can exercise it without a GPU).
    """
    assert int(n) > 0, n
    if device_type != "cuda":
        return CPU_EIGH_ROUTE
    if int(n) > GPU_EIGH_MAX_N:
        return CPU_EIGH_ROUTE
    if free_bytes is None:
        free_bytes = int(torch.cuda.mem_get_info()[0])
    need = GPU_EIGH_BYTES_PER_ELEM * int(n) * int(n) + GPU_EIGH_HEADROOM_BYTES
    if need <= int(GPU_EIGH_FREE_FRACTION * int(free_bytes)):
        return GPU_EIGH_ROUTE
    return CPU_EIGH_ROUTE


def _eigh_cpu(Kc):
    """scipy ``evr`` eigh on a float64 host copy; float32 in, float32 out.

    The torch-2.5.1+cu121 wheel's Intel MKL ``SSYEVD`` rejects its workspace
    (parameter 8) for large float32 ``n`` -- observed at n = 21 668 and
    n = 28 888.  The documented minimum ``1 + 6n + 2n^2`` does NOT overflow
    int32 at those sizes (it would need n > 32 768), so the rejection is a
    wheel-specific workspace-sizing defect, not an int32 overflow.  MKL's
    ``xerbla`` prints the error and terminates the process inside the LAPACK
    call, so an exception-based fallback can never observe this failure; the
    route must avoid ``SSYEVD`` altogether.  ``syevr`` has O(n) workspace.
    """
    a = np.asarray(Kc.detach().cpu().numpy())
    assert a.ndim == 2 and a.shape[0] == a.shape[1], a.shape
    n = int(a.shape[0])
    assert np.issubdtype(a.dtype, np.floating), a.dtype
    a64 = np.ascontiguousarray(a, dtype=np.float64)
    import scipy.linalg as sla

    w, v = sla.eigh(a64, driver=EIGH_CPU_DRIVER, check_finite=False)
    del a64
    assert w.shape == (n,), w.shape
    assert v.shape == (n, n), v.shape
    assert np.isfinite(w).all(), "non-finite eigenvalues from scipy eigh"
    S = torch.from_numpy(np.ascontiguousarray(w, dtype=a.dtype))
    U = torch.from_numpy(np.asarray(v, dtype=a.dtype, order="C"))
    del w, v
    assert S.shape == (n,) and U.shape == (n, n)
    assert S.dtype == Kc.dtype and U.dtype == Kc.dtype
    assert bool(torch.isfinite(U).all()), \
        "non-finite eigenvectors from scipy eigh"
    return (S, U), CPU_EIGH_ROUTE


def _eigh(Kd, n: int):
    """GPU eigh when K + workspace fit in the free video memory, else CPU."""
    route = eigh_route(n, Kd.device.type)
    if route == GPU_EIGH_ROUTE:
        try:
            S, U = torch.linalg.eigh(Kd)
            assert S.shape == (n,) and U.shape == (n, n)
            return S, U, GPU_EIGH_ROUTE
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
    Kc = Kd.cpu()
    torch.cuda.empty_cache()
    (S, U), tag = _eigh_cpu(Kc)
    del Kc
    return S, U, tag


def solve_memory_safe(self, grid=None, chunk: int = 2048):
    """Drop-in replacement for ``MemberLiftRidge.solve`` (same outputs)."""
    from src.x25_heads import gcv_curves_gv, one_hot

    assert self.gram_dtype != torch.float64, \
        "memory-safe solve is implemented for the fp32 Gram path only"
    grid = self.grid if grid is None else np.asarray(grid, dtype=np.float64)
    n = int(self.n_samples)
    assert n > 1 and self.n_seen > 0
    t0 = time.perf_counter()
    Phi = self.phi[:n]

    # ---- K = Phi Phi^T (same fp32 matmul as x25) ------------------------ #
    try:
        K = Phi @ Phi.T
    except torch.OutOfMemoryError:                       # n >= ~27k
        saved = self.phi
        self.phi = saved.cpu()
        del saved, Phi
        torch.cuda.empty_cache()
        Phi = self.phi[:n]
        K = Phi @ Phi.T
        del Phi
    Kd = K.to(self.eigh_dtype)
    assert Kd.shape == (n, n)
    del K

    # ---- eigensolver: GPU if it fits, else CPU -------------------------- #
    saved = self.phi
    self.phi = saved.cpu()
    del saved, Phi
    torch.cuda.empty_cache()
    S, U, eigh_dev = _eigh(Kd, n)
    S = S.clamp(min=0.0)
    assert float(S.max()) > 0.0
    del Kd
    torch.cuda.empty_cache()

    # ---- dual spectrum, chunked float64 accumulation -------------------- #
    dev_str = "cuda" if eigh_dev == "cuda" else "cpu"
    dev = torch.device(dev_str)
    Y = torch.from_numpy(one_hot(self.labels_seen(), self.n_seen)).to(dev)
    Gv = torch.zeros((n, self.n_seen), dtype=torch.float64, device=dev)
    for i0 in range(0, n, int(chunk)):
        i1 = min(i0 + int(chunk), n)
        Gv += U[i0:i1].double().T @ Y[i0:i1]
    Sd = S.double()
    curves = gcv_curves_gv(Sd, Gv, n, grid, device=dev_str)
    idx = int(np.argmin(curves["gcv"]))
    lam = float(grid[idx])
    v = Gv / (Sd + lam).unsqueeze(1)
    coef = torch.zeros((n, self.n_seen), dtype=torch.float64, device=dev)
    for i0 in range(0, n, int(chunk)):
        i1 = min(i0 + int(chunk), n)
        coef[i0:i1] = U[i0:i1].double() @ v
    del U, Gv, v, Y
    torch.cuda.empty_cache()

    # ---- W = Phi^T coef, fp64, on the host (x25 chunk order) ------------ #
    coef_cpu = coef.cpu()
    del coef
    W = torch.zeros((self.d, self.n_seen), dtype=torch.float64)
    phi_cpu = self.phi
    for i0 in range(0, n, 2048):                       # x25 W_CHUNK
        i1 = min(i0 + 2048, n)
        W += phi_cpu[i0:i1].double().T @ coef_cpu[i0:i1]
    assert bool(torch.isfinite(W).all())

    # ---- restore the fit buffer on the device --------------------------- #
    self.phi = phi_cpu.to(self.device)
    torch.cuda.empty_cache()

    diag = {
        "lambda": lam, "lambda_idx": idx,
        "gcv_min": float(curves["gcv"][idx]),
        "rss": float(curves["rss"][idx]), "df": float(curves["df"][idx]),
        "n": n, "n_seen": int(self.n_seen),
        "rank": int((Sd > 0).sum()),
        "estimator": "dual_gv",
        "eigh_dtype": str(self.eigh_dtype).split(".")[-1],
        "gram_dtype": str(self.gram_dtype).split(".")[-1],
        "K_solve_mib": float(n * n * 4 / 2 ** 20),
        "eigh_device": eigh_dev,
        "memory_safe": True,
    }
    self.sec["solve"] += time.perf_counter() - t0
    self.lambdas.append(lam)
    self.gcv_diags.append(diag)
    out = W.cpu().numpy()
    assert np.isfinite(out).all()
    return lam, out, diag


_INSTALLED = False


def install_memory_safe_solve() -> None:
    """Patch ``MemberLiftRidge.solve`` in this worker process only."""
    global _INSTALLED
    if _INSTALLED:
        return
    from src import x25_heads as xh

    xh.MemberLiftRidge.solve = solve_memory_safe
    _INSTALLED = True
