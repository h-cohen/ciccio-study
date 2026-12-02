"""Spec x12_gpu: GPU ridge solvers (primal / dual eigh, documented Cholesky fallback).

Heads
    ridge   standardised features -> ridge.  Primal (d' x d' Gram, one
            eigendecomposition) when d' <= n_fit, dual (n_fit x n_fit Gram)
            otherwise.
    lift    standardised features -> fixed Gaussian ReLU lift (fp32 GPU matmul,
            chunked) -> ridge on the lift (d' = M + 1, primal).
    arccos  exact arc-cosine-order-1 kernel ridge (dual).  Kernel entries are
            built from float64 inner products in row blocks and stored float32
            (the 28888 x 28888 matrix does not fit once; see the memory plan).

Protocol (identical to x4/x7): one-hot targets, lambda chosen on val over
``logspace(-3, 7, 21)`` (ties -> larger lambda, x1 convention), test used for
reporting only.  All lambdas come from ONE decomposition of the Gram/kernel.

Precision policy (spec x12_gpu)
    * eigendecomposition dtype: float64 when ``4 * n^2 * 8`` bytes (matrix +
      eigenvectors + cuSOLVER/MAGMA work space ~ 2 n^2 elements) fit in 90% of
      free VRAM, else float32.
    * when even float32 eigh does not fit (the 28888 x 28888 arc-cosine
      kernel needs 13.3 GiB), one float32 Cholesky per lambda on the GPU and a
      recorded residual check; this solves the same linear system.
    * every run records: min/max eigenvalue, relative factorisation residual
      on 256 sampled rows, and a float32-vs-float64 eigenvalue comparison on a
      2000 x 2000 principal submatrix.

GPU selection: one GPU per process; refuse a GPU already using > 500 MiB.
"""

from __future__ import annotations

import os
import subprocess
import time

import numpy as np
import torch

LAMBDA_GRID_EXT = np.logspace(-3, 7, 21)
MAX_USED_MIB = 500
LIFT_CHUNK = 4096
CHECK_ROWS = 256
CHECK_SUB = 2000
_WS_FACTOR = 2.0          # cuSOLVER syevd work space ~ 2 n^2 elements


# --------------------------------------------------------------------------- #
# device
# --------------------------------------------------------------------------- #
def gpu_memory_used_mib(gpu_id: int) -> int:
    """Used memory of one GPU as reported by nvidia-smi."""
    out = subprocess.run(
        ["nvidia-smi", "-i", str(int(gpu_id)),
         "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True).stdout.strip()
    return int(out.splitlines()[0])


def select_device(gpu_id: int, max_used_mib: int = MAX_USED_MIB):
    """Check the GPU is free, bind torch to it; return (device, info).

    The physical id (nvidia-smi numbering) is mapped through
    ``CUDA_VISIBLE_DEVICES``; torch then sees it as ``cuda:0``.
    """
    used = gpu_memory_used_mib(gpu_id)
    if used > int(max_used_mib):
        raise RuntimeError(
            f"GPU {gpu_id} already uses {used} MiB > {max_used_mib} MiB "
            f"(spec x12_gpu); pick another GPU")
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is not None and vis.strip() not in (str(int(gpu_id)),):
        raise RuntimeError(
            f"CUDA_VISIBLE_DEVICES={vis!r} conflicts with --gpu {gpu_id}")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(int(gpu_id))
    if not torch.cuda.is_available():
        raise RuntimeError("torch reports no CUDA device (use the gpu/ project)")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    free, total = torch.cuda.mem_get_info(device)
    info = {"gpu_id": int(gpu_id),
            "gpu_name": torch.cuda.get_device_name(device),
            "gpu_used_mib_before": int(used),
            "vram_free_mib": int(free // 2**20),
            "vram_total_mib": int(total // 2**20),
            "torch_version": torch.__version__,
            "torch_cuda": torch.version.cuda}
    return device, info


def _free_bytes(device) -> int:
    return int(torch.cuda.mem_get_info(device)[0])


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def standardize_np(blocks, chunk_rows: int = 8192):
    """Standardise float32 (fit, val, test) blocks with fit mean/std.

    Statistics are accumulated in float64; output stays float32 (GPU head).
    """
    Zf, Zv, Zt = (np.asarray(z, dtype=np.float32) for z in blocks)
    d = int(Zf.shape[1])
    mean = np.zeros(d, dtype=np.float64)
    sq = np.zeros(d, dtype=np.float64)
    for i in range(0, Zf.shape[0], chunk_rows):
        b = Zf[i:i + chunk_rows].astype(np.float64)
        mean += b.sum(axis=0)
        sq += np.einsum("ij,ij->j", b, b)
    mean /= float(Zf.shape[0])
    var = np.maximum(sq / float(Zf.shape[0]) - mean ** 2, 0.0)
    std = np.sqrt(var)
    std = np.where(std < 1e-8, 1.0, std)
    assert mean.shape == std.shape == (d,)
    assert np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()
    out = []
    for Z in (Zf, Zv, Zt):
        A = np.empty_like(Z, dtype=np.float32)
        for i in range(0, Z.shape[0], chunk_rows):
            A[i:i + chunk_rows] = ((Z[i:i + chunk_rows].astype(np.float64)
                                    - mean) / std).astype(np.float32)
        assert np.isfinite(A).all()
        out.append(A)
    return out[0], out[1], out[2], {"mean": mean, "std": std, "d": d}


def one_hot(y: np.ndarray, n_classes: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    Y = np.zeros((y.size, int(n_classes)), dtype=np.float64)
    Y[np.arange(y.size), y] = 1.0
    return Y


def select_lambda(accs, grid) -> int:
    """Ties -> larger lambda (x1.head.select_lambda convention)."""
    accs = np.asarray(accs, dtype=np.float64)
    grid = np.asarray(grid, dtype=np.float64)
    assert accs.shape == grid.shape and accs.size > 0
    return int(np.flatnonzero(accs == accs.max())[-1])


def accuracy(pred, target) -> float:
    pred = np.asarray(pred).reshape(-1)
    target = np.asarray(target).reshape(-1)
    assert pred.shape == target.shape and pred.size > 0
    return float(np.mean(pred == target) * 100.0)


def macro_accuracy(pred, target) -> float:
    pred = np.asarray(pred).reshape(-1)
    target = np.asarray(target).reshape(-1)
    assert pred.shape == target.shape and pred.size > 0
    return float(np.mean([np.mean(pred[target == c] == c)
                          for c in np.unique(target)]) * 100.0)


def _to_gpu(a: np.ndarray, device, dtype=torch.float32):
    t = torch.from_numpy(np.ascontiguousarray(a)).to(device=device, dtype=dtype)
    assert t.is_cuda and bool(torch.isfinite(t).all())
    return t


def _with_bias(Z: torch.Tensor) -> torch.Tensor:
    one = torch.ones(Z.shape[0], 1, device=Z.device, dtype=Z.dtype)
    return torch.cat([Z, one], dim=1)


def _gemm(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    out = A @ B
    assert bool(torch.isfinite(out).all())
    return out


def chol_solve(L: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Solve L L^T X = B without torch.cholesky_solve's hidden n^2 copy.

    ``torch.cholesky_solve`` makes a contiguous copy of the transposed factor
    (n^2 floats); at n = 28888 that copy does not fit next to L.  These two
    triangular solves need O(n k) working memory instead.
    """
    t = torch.linalg.solve_triangular(L, B, upper=False, left=True)
    x = torch.linalg.solve_triangular(L, t.T, upper=False, left=False)
    out = x.T.contiguous()
    assert out.shape == B.shape and bool(torch.isfinite(out).all())
    return out


# --------------------------------------------------------------------------- #
# eigh plan + documented checks
# --------------------------------------------------------------------------- #
def eigh_plan(n: int, device, prefer_fp64: bool = True) -> dict:
    """Pick the eigh dtype from free VRAM (matrix + vectors + work space)."""
    free = _free_bytes(device)
    budget = int(0.90 * free)
    order = [torch.float64, torch.float32] if prefer_fp64 else [torch.float32]
    est = {}
    chosen = None
    for dt in order:
        need = int((2 + _WS_FACTOR) * n * n
                   * torch.tensor([], dtype=dt).element_size())
        est[str(dt)] = need
        if chosen is None and need <= budget:
            chosen = (dt, need)
    if chosen is None:
        chosen = (torch.float32, est.get("torch.float32"))
    return {"dtype": chosen[0], "dtype_name": str(chosen[0]),
            "n": int(n), "bytes_est": int(chosen[1]),
            "bytes_est_all": est, "vram_free_bytes": free,
            "fits": bool(chosen[1] is not None and chosen[1] <= budget)}


def check_sources(mat: torch.Tensor, seed: int = 0) -> dict:
    """Sampled rows + a principal submatrix kept for the post-eigh checks."""
    n = int(mat.shape[0])
    rng = np.random.default_rng(int(seed))
    rows = np.sort(rng.choice(n, size=min(CHECK_ROWS, n), replace=False))
    sub = min(int(CHECK_SUB), n)
    idx = np.sort(rng.choice(n, size=sub, replace=False))
    r = torch.as_tensor(rows, device=mat.device)
    s = torch.as_tensor(idx, device=mat.device)
    return {"rows": mat[r].clone(), "rows_idx": rows,
            "sub": mat[s][:, s].clone(), "n": n}


def eig_checks(src: dict, U: torch.Tensor, w: torch.Tensor) -> dict:
    """Factorisation residual on sampled rows + fp32-vs-fp64 submatrix eigh."""
    rows = torch.as_tensor(src["rows_idx"], device=U.device)
    X = src["rows"]
    R = _gemm(X.to(U.dtype), U) - U[rows] * w[None, :]
    den = torch.linalg.norm(X.to(U.dtype)) * torch.linalg.norm(U)
    resid = float((torch.linalg.norm(R) / torch.clamp(den, min=1e-30)).item())
    out = {"min_eig": float(w.min().item()), "max_eig": float(w.max().item()),
           "factor_residual_rel": resid,
           "factor_check_rows": int(src["rows_idx"].size),
           "eigh_dtype_used": str(U.dtype)}
    S = src["sub"]
    if S.shape[0] >= 8:
        w32 = torch.linalg.eigvalsh(S.to(U.dtype))
        w64 = torch.linalg.eigvalsh(S.to(torch.float64))
        dev = (w32.to(torch.float64) - w64).abs().max()
        scale = float(w64.abs().max().item()) or 1.0
        out.update({"sub_eig_n": int(S.shape[0]),
                    "sub_eig_max_abs_dev": float(dev.item()),
                    "sub_eig_rel_dev": float(dev.item() / scale),
                    "sub_min_eig": float(w64.min().item()),
                    "sub_max_eig": float(w64.max().item())})
    return out


def _eigh(mat: torch.Tensor, plan: dict):
    """One symmetric eigendecomposition; returns (w, U, seconds)."""
    t0 = time.perf_counter()
    A = mat if mat.dtype == plan["dtype"] else mat.to(plan["dtype"])
    w, U = torch.linalg.eigh(A)
    sec = time.perf_counter() - t0
    assert w.shape == (A.shape[0],) and U.shape == A.shape
    assert bool(torch.isfinite(w).all()) and bool(torch.isfinite(U).all())
    return w, U, float(sec)


def _grid_from_eig(U, w, C, Vval_e, Vtst_e, y_val, y_tst, lambdas):
    """Val accuracy for every lambda from one decomposition; test at the best."""
    lambdas = np.asarray(lambdas, dtype=np.float64)
    B = _gemm(U.T, C.to(U.dtype))
    val_accs = []
    for lam in lambdas:
        S = _gemm(Vval_e * (1.0 / (w + float(lam)))[None, :], B)
        val_accs.append(accuracy(np.argmax(S.detach().cpu().numpy(), axis=1),
                                 y_val))
        del S
    idx = select_lambda(val_accs, lambdas)
    lam = float(lambdas[idx])
    S = _gemm(Vtst_e * (1.0 / (w + lam))[None, :], B)
    pred = np.argmax(S.detach().cpu().numpy(), axis=1)
    return {"lambda": lam, "lambda_idx": int(idx),
            "edge": bool(idx == 0 or idx == len(lambdas) - 1),
            "val_acc": float(val_accs[idx]),
            "val_accs": [float(a) for a in val_accs],
            "test_acc": accuracy(pred, y_tst),
            "macro_test": macro_accuracy(pred, y_tst)}


# --------------------------------------------------------------------------- #
# ridge on standardised features (primal / dual)
# --------------------------------------------------------------------------- #
def solve_ridge(Z_fit, Y, Z_val, y_val, Z_tst, y_tst, lambdas, device,
                max_primal_d=None) -> dict:
    """Standardised features -> ridge; primal eigh when d' <= n, else dual."""
    t_start = time.perf_counter()
    lambdas = np.asarray(lambdas, dtype=np.float64)
    n, d = Z_fit.shape
    k = Y.shape[1]
    dp = d + 1
    mode = "primal" if (max_primal_d is None or dp <= int(max_primal_d)) \
        else "dual"

    t0 = time.perf_counter()
    Zf = _to_gpu(Z_fit, device)
    if mode == "primal":
        G32 = _gemm(Zf.T, Zf)
        s = Zf.sum(dim=0)
        C32 = _gemm(Zf.T, _to_gpu(Y, device))
        G = torch.zeros((dp, dp), dtype=torch.float64, device=device)
        G[:d, :d] = G32.double()
        G[:d, d] = s.double()
        G[d, :d] = G[:d, d]
        G[d, d] = float(n)
        C = torch.zeros((dp, k), dtype=torch.float64, device=device)
        C[:d] = C32.double()
        C[d] = _to_gpu(Y.sum(axis=0), device, torch.float64)
        del G32, C32, Zf
    else:
        Zb = _with_bias(Zf)
        G = _gemm(Zb, Zb.T).double()
        C = _gemm(Zb, _to_gpu(Y, device)).double()
        del Zb, Zf
    t_gram = time.perf_counter() - t0

    src = check_sources(G)
    plan = eigh_plan(int(G.shape[0]), device)
    w, U, t_eigh = _eigh(G, plan)
    del G
    checks = eig_checks(src, U, w)
    del src

    t0 = time.perf_counter()
    if mode == "primal":
        Zv = _to_gpu(Z_val, device).to(U.dtype)
        Zt = _to_gpu(Z_tst, device).to(U.dtype)
        Vval = _gemm(_with_bias(Zv), U)
        Vtst = _gemm(_with_bias(Zt), U)
        del Zv, Zt
    else:
        # dual linear kernel: K_val = Zb_val Zb_fit^T, built in float32
        Zfit32 = _to_gpu(Z_fit, device)
        Zv32 = _to_gpu(Z_val, device)
        Zt32 = _to_gpu(Z_tst, device)
        Kval = _gemm(_with_bias(Zv32), _with_bias(Zfit32).T)
        Ktst = _gemm(_with_bias(Zt32), _with_bias(Zfit32).T)
        del Zfit32, Zv32, Zt32
        Vval = _gemm(Kval.to(U.dtype), U)
        Vtst = _gemm(Ktst.to(U.dtype), U)
        del Kval, Ktst
    res = _grid_from_eig(U, w, C, Vval, Vtst, y_val, y_tst, lambdas)
    t_grid = time.perf_counter() - t0
    res.update({
        "solver": f"{mode}_eigh", "mode": mode, "d": int(d), "n_fit": int(n),
        "eigh_dtype": plan["dtype_name"],
        "eigh_plan": {kk: vv for kk, vv in plan.items() if kk != "dtype"},
        "checks": checks,
        "time_sec": {"gram": float(t_gram), "eigh": float(t_eigh),
                     "grid_eval": float(t_grid),
                     "total": float(time.perf_counter() - t_start)},
    })
    return res


# --------------------------------------------------------------------------- #
# ReLU lift -> ridge
# --------------------------------------------------------------------------- #
def lift_block(Z: torch.Tensor, R: torch.Tensor, chunk: int = LIFT_CHUNK):
    """relu(Z R) for one block (rows of Z), fp32."""
    out = torch.empty((Z.shape[0], R.shape[1]), dtype=Z.dtype, device=Z.device)
    for i in range(0, Z.shape[0], chunk):
        j = min(i + chunk, Z.shape[0])
        out[i:j] = torch.relu(_gemm(Z[i:j], R))
    assert bool((out >= 0).all())
    return out


def lift_stats(Z: torch.Tensor, R: torch.Tensor):
    """Per-column mean/std of relu(Z R) over all rows (float64 accumulators)."""
    m = int(R.shape[1])
    s1 = torch.zeros(m, dtype=torch.float64, device=Z.device)
    s2 = torch.zeros(m, dtype=torch.float64, device=Z.device)
    for i in range(0, Z.shape[0], LIFT_CHUNK):
        j = min(i + LIFT_CHUNK, Z.shape[0])
        L = torch.relu(_gemm(Z[i:j], R))
        s1 += L.sum(dim=0).double()
        s2 += (L * L).sum(dim=0).double()
        del L
    n = float(Z.shape[0])
    mean = s1 / n
    var = torch.clamp(s2 / n - mean ** 2, min=0.0)
    std = torch.sqrt(var)
    std = torch.where(std < 1e-8, torch.ones_like(std), std)
    assert bool(torch.isfinite(std).all()) and bool((std > 0).all())
    return mean, std


def solve_lift_ridge(Z_fit, Y, Z_val, y_val, Z_tst, y_tst, R, lambdas,
                     device) -> dict:
    """relu(Z R) -> standardise -> ridge (primal).  Two lift passes for stats."""
    t_start = time.perf_counter()
    lambdas = np.asarray(lambdas, dtype=np.float64)
    n, d = Z_fit.shape
    m = int(R.shape[1])
    k = Y.shape[1]
    assert R.shape == (d, m) and m + 1 <= n

    t0 = time.perf_counter()
    Zf = _to_gpu(Z_fit, device)
    Rg = _to_gpu(R, device)
    mean, std = lift_stats(Zf, Rg)
    t_stats = time.perf_counter() - t0

    t0 = time.perf_counter()
    G = torch.zeros((m + 1, m + 1), dtype=torch.float32, device=device)
    C = torch.zeros((m + 1, k), dtype=torch.float32, device=device)
    bias = torch.zeros(m, dtype=torch.float32, device=device)
    for i in range(0, n, LIFT_CHUNK):
        j = min(i + LIFT_CHUNK, n)
        L = torch.relu(_gemm(Zf[i:j], Rg))
        L = (L - mean.to(torch.float32)) / std.to(torch.float32)
        G[:m, :m] += _gemm(L.T, L)
        C[:m] += _gemm(L.T, _to_gpu(Y[i:j], device))
        bias += L.sum(dim=0)             # Gram row/col of the bias feature 1
        del L
    G[:m, m] = bias
    G[m, :m] = bias
    G[m, m] = float(n)
    C[m] = _to_gpu(Y.sum(axis=0), device)
    t_lift = time.perf_counter() - t0

    src = check_sources(G)
    plan = eigh_plan(int(G.shape[0]), device)
    w, U, t_eigh = _eigh(G, plan)
    del G
    checks = eig_checks(src, U, w)
    del src

    t0 = time.perf_counter()
    Vval = []
    for i in range(0, Z_val.shape[0], LIFT_CHUNK):
        j = min(i + LIFT_CHUNK, Z_val.shape[0])
        L = torch.relu(_gemm(_to_gpu(Z_val[i:j], device), Rg))
        L = (L - mean.to(torch.float32)) / std.to(torch.float32)
        Vval.append(_gemm(_with_bias(L.to(U.dtype)), U))
        del L
    Vval = torch.cat(Vval) if len(Vval) > 1 else Vval[0]
    Vtst = []
    for i in range(0, Z_tst.shape[0], LIFT_CHUNK):
        j = min(i + LIFT_CHUNK, Z_tst.shape[0])
        L = torch.relu(_gemm(_to_gpu(Z_tst[i:j], device), Rg))
        L = (L - mean.to(torch.float32)) / std.to(torch.float32)
        Vtst.append(_gemm(_with_bias(L.to(U.dtype)), U))
        del L
    Vtst = torch.cat(Vtst) if len(Vtst) > 1 else Vtst[0]
    del Zf, Rg
    res = _grid_from_eig(U, w, C, Vval, Vtst, y_val, y_tst, lambdas)
    t_grid = time.perf_counter() - t0
    res.update({
        "solver": "primal_lift_eigh", "mode": "primal", "d": int(m),
        "n_fit": int(n), "eigh_dtype": plan["dtype_name"],
        "eigh_plan": {kk: vv for kk, vv in plan.items() if kk != "dtype"},
        "checks": checks,
        "time_sec": {"lift_stats": float(t_stats), "lift_gram": float(t_lift),
                     "eigh": float(t_eigh), "grid_eval": float(t_grid),
                     "total": float(time.perf_counter() - t_start)},
    })
    return res


# --------------------------------------------------------------------------- #
# arc-cosine kernel ridge
# --------------------------------------------------------------------------- #
def _arc_cosine_block(S: torch.Tensor, n2_a: torch.Tensor, n2_b: torch.Tensor,
                      d: int) -> torch.Tensor:
    """K1 on an fp64 inner-product block S = A B^T.

    k(a, b) = (|a| |b| / (2 pi d)) (sin t + (pi - t) cos t), t = angle(a, b).
    """
    na = torch.sqrt(n2_a)
    nb = torch.sqrt(n2_b)
    S /= na[:, None]
    S /= nb[None, :]
    S.clamp_(-1.0, 1.0)
    C = S
    T = torch.arccos(C)
    sin_t = torch.sqrt(torch.clamp(1.0 - C * C, min=0.0))
    T -= np.pi
    T *= -C
    T += sin_t
    del sin_t
    T *= (na / (2.0 * np.pi * float(d)))[:, None]
    T *= nb[None, :]
    assert bool(torch.isfinite(T).all())
    return T


def arccos_kernel_blocks(Z_fit, Z_val, Z_tst, device, row_block: int = 1024,
                         with_test: bool = True) -> dict:
    """K_fit (n x n) and K_val / K_test in float32 from float64 inner products."""
    Zf = _to_gpu(Z_fit, device, torch.float64)
    n, d = Zf.shape
    n2f = (Zf * Zf).sum(dim=1)
    K = torch.empty((n, n), dtype=torch.float32, device=device)
    for i in range(0, n, row_block):
        j = min(i + row_block, n)
        S = _gemm(Zf[i:j], Zf.T)
        K[i:j] = _arc_cosine_block(S, n2f[i:j], n2f, d).to(torch.float32)
        del S
    kv = []
    for block in (Z_val, Z_tst) if with_test else (Z_val,):
        Zb = _to_gpu(block, device, torch.float64)
        n2b = (Zb * Zb).sum(dim=1)
        out = torch.empty((Zb.shape[0], n), dtype=torch.float32, device=device)
        for i in range(0, Zb.shape[0], row_block):
            j = min(i + row_block, Zb.shape[0])
            S = _gemm(Zb[i:j], Zf.T)
            out[i:j] = _arc_cosine_block(S, n2b[i:j], n2f, d).to(torch.float32)
            del S
        kv.append(out)
        del Zb
    del Zf
    return {"K_fit": K, "K_val": kv[0],
            "K_tst": kv[1] if len(kv) > 1 else None, "d": int(d)}


def solve_kernel_ridge(K, K_val, K_tst, Y, y_val, y_tst, lambdas, device,
                       tag="kernel") -> dict:
    """Dual kernel ridge: eigh if it fits in VRAM, else per-lambda Cholesky."""
    t_start = time.perf_counter()
    lambdas = np.asarray(lambdas, dtype=np.float64)
    n = int(K.shape[0])
    Yg = _to_gpu(Y, device)
    Kval = K_val.to(device) if not K_val.is_cuda else K_val
    Ktst = K_tst.to(device) if (K_tst is not None and not K_tst.is_cuda) \
        else K_tst
    src = check_sources(K)
    plan = eigh_plan(n, device)
    w = U = None
    t_eigh = 0.0
    if plan["fits"]:
        try:
            w, U, t_eigh = _eigh(K, plan)
        except torch.cuda.OutOfMemoryError:      # plan under-estimated
            torch.cuda.empty_cache()
            plan = {**plan, "fits": False, "oom_fallback": True}
            w = U = None

    if plan["fits"]:
        del K
        checks = eig_checks(src, U, w)
        del src
        t0 = time.perf_counter()
        B = _gemm(U.T, Yg.to(U.dtype))
        Vval = _gemm(Kval.to(U.dtype), U)
        Vtst = _gemm(Ktst.to(U.dtype), U)
        val_accs = []
        for lam in lambdas:
            S = _gemm(Vval * (1.0 / (w + float(lam)))[None, :], B)
            val_accs.append(accuracy(
                np.argmax(S.detach().cpu().numpy(), axis=1), y_val))
            del S
        idx = select_lambda(val_accs, lambdas)
        lam = float(lambdas[idx])
        S = _gemm(Vtst * (1.0 / (w + lam))[None, :], B)
        pred = np.argmax(S.detach().cpu().numpy(), axis=1)
        solver = f"{tag}_dual_eigh"
        times = {"eigh": float(t_eigh), "grid_eval": time.perf_counter() - t0}
    else:
        # documented fallback: same linear system, one Cholesky per lambda
        t0 = time.perf_counter()
        torch.cuda.empty_cache()

        def _factor(mat, lam):
            """Cholesky of mat + lam I without a full copy (shift-and-restore).

            ``out=`` aliasing is not honoured by torch (it allocates anyway), so
            the diagonal is shifted on the stored matrix and restored after the
            factorisation; only one extra n x n block exists at a time.
            """
            d0 = mat.diagonal().clone()      # exact restore (fp32 add/sub loses it)
            mat.diagonal().add_(float(lam))
            try:
                return torch.linalg.cholesky(mat)
            finally:
                mat.diagonal().copy_(d0)

        val_accs = []
        for lam in lambdas:
            L = _factor(K, lam)
            alpha = chol_solve(L, Yg)
            S = _gemm(Kval, alpha)
            val_accs.append(accuracy(np.argmax(S.detach().cpu().numpy(),
                                               axis=1), y_val))
            del L, alpha, S
        idx = select_lambda(val_accs, lambdas)
        lam = float(lambdas[idx])
        L = _factor(K, lam)
        alpha = chol_solve(L, Yg)
        pred = np.argmax(_gemm(Ktst, alpha).detach().cpu().numpy(), axis=1)
        resid = float((torch.linalg.norm(
            _gemm(L, _gemm(L.T, alpha)) - Yg)
            / torch.linalg.norm(Yg)).item())
        del L, alpha, K
        S = src["sub"]
        w32 = torch.linalg.eigvalsh(S)
        w64 = torch.linalg.eigvalsh(S.to(torch.float64))
        dev = (w32.to(torch.float64) - w64).abs().max()
        checks = {"min_eig_sub": float(w64.min().item()),
                  "max_eig_sub": float(w64.max().item()),
                  "sub_eig_max_abs_dev": float(dev.item()),
                  "chol_residual_rel": resid}
        solver = f"{tag}_dual_chol"
        times = {"chol_grid": float(time.perf_counter() - t0)}
        del src

    res = {"lambda": lam, "lambda_idx": int(idx),
           "edge": bool(idx == 0 or idx == len(lambdas) - 1),
           "val_acc": float(val_accs[idx]),
           "val_accs": [float(a) for a in val_accs],
           "test_acc": accuracy(pred, y_tst),
           "macro_test": macro_accuracy(pred, y_tst)}
    res.update({"solver": solver, "n_fit": int(n),
                "eigh_dtype": plan["dtype_name"],
                "eigh_plan": {kk: vv for kk, vv in plan.items()
                              if kk != "dtype"},
                "checks": checks,
                "time_sec": {**times,
                             "total": float(time.perf_counter() - t_start)}})
    return res
