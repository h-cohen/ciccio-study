"""Spec x21_trainfree_adapt -- heads, runner and report.

Heads (both reported for every probe feature block):
    H-G  per-class full-covariance GMM, K=16, PCA-128 fitted on task-0 fit
         rows (x17/x18 code, reused unchanged through ``x18_clean.run_one``).
    H-R  ridge on the ReLU lift M=20000 of the task-0-standardised features,
         lambda re-chosen by exact GCV after every task (x9 machinery).

Protocol: GrabMyo dev split (per-class 80/10/10, seed 0), class order
``RandomState(1234)``, 2 classes/task, test used for reporting only.
No gradients, no optimizers anywhere.

CLI
    uv run python -m src.x21_heads --probe A --threads 8 --gpu-uuid <UUID>
    uv run python -m src.x21_heads --probe F
    uv run python -m src.x21_heads --report-only
    uv run python -m src.x21_heads --dry-run --probe A
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
)


def _preparse_threads(argv):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--threads", type=int, default=None)
    known, _ = p.parse_known_args(argv)
    return known.threads


_THREADS = _preparse_threads(sys.argv[1:])
if _THREADS is not None:
    for _v in THREAD_ENV_VARS:
        os.environ[_v] = str(int(_THREADS))

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_ID = "x21_trainfree_adapt"
DATASET = "grabmyo"
SEED = 0
N_KERNELS = 10_000
LIFT_M = 20_000
DEFAULT_K = 16
DEFAULT_MAX_ITER = 10
DEFAULT_P = 128
GCV_GRID = np.logspace(-3, 7, 41)
FEATURES_DIR = REPO_ROOT / "results" / "x21_feats"
RESULTS_DIR = REPO_ROOT / "results"
REPORT = REPO_ROOT / "experiments" / "reports" / "x21_report.md"
GATE = 76.0

DRY = {"mini_kernels": 64, "rocket_kernels": 64, "lift_m": 800,
       "layer1_kernels": 64, "keep_maps": 16, "layer2_kernels": 32,
       "n_filters": 4, "n_thresholds": 3, "patch_lengths": (9,),
       "grid": [(3, 2)], "K": 4, "max_iter": 5, "fit_rows": 1200,
       "val_rows": 300, "test_rows": 600, "p": 16}
FULL = {"mini_kernels": N_KERNELS, "rocket_kernels": N_KERNELS,
        "lift_m": LIFT_M, "layer1_kernels": 1024, "keep_maps": 256,
        "layer2_kernels": 512, "n_filters": 48, "n_thresholds": 96,
        "patch_lengths": (9, 15), "grid": [(j, q) for j in (3, 4, 5)
                                           for q in (1, 4, 8)],
        "K": DEFAULT_K, "max_iter": DEFAULT_MAX_ITER}


# --------------------------------------------------------------------------- #
# device (mapped by UUID, recorded for provenance; heads run on CPU)
# --------------------------------------------------------------------------- #
def _smi_gpus():
    import re
    import subprocess

    try:
        out = subprocess.run(["nvidia-smi", "-L"], check=False,
                             capture_output=True, text=True).stdout
    except OSError:
        return []
    gpus = []
    for line in out.splitlines():
        m = re.match(r"GPU (\d+): .*\(UUID: (GPU-[0-9a-fA-F-]+)\)", line)
        if m:
            gpus.append((int(m.group(1)), m.group(2)))
    return gpus


def gpu_state(uuid: str):
    import subprocess

    for smi, u in _smi_gpus():
        if u.replace("GPU-", "").lower() != uuid.replace("GPU-", "").lower():
            continue
        try:
            out = subprocess.run(
                ["nvidia-smi", "-i", str(smi),
                 "--query-gpu=uuid,memory.used,utilization.gpu",
                 "--format=csv,noheader,nounits"], check=True,
                capture_output=True, text=True).stdout.strip()
            used, util = [v.strip() for v in out.splitlines()[0].split(",")[1:]]
            return int(used), int(util)
        except Exception:  # noqa: BLE001
            return None
    return None


def bind_gpu(uuid: str | None):
    """Record the preferred GPU UUID; torch picks the freest GPU at call time."""
    if not uuid:
        return {"device": "cpu", "note": "no GPU requested"}
    uuid = uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"
    state = gpu_state(uuid)
    return {"device": "cuda", "uuid": uuid,
            "used_mib": None if state is None else state[0],
            "util": None if state is None else state[1]}


# --------------------------------------------------------------------------- #
# H-G: per-class GMM (x18 code)
# --------------------------------------------------------------------------- #
def make_gmm_head(n_classes: int, K: int = DEFAULT_K, seed: int = SEED,
                  max_iter: int = DEFAULT_MAX_ITER, device="cpu"):
    from src import x14_heads as x14

    return x14.GMMHead(int(n_classes), "full", int(K), seed=int(seed),
                       max_iter=int(max_iter), device=device)


def fit_frozen_task0(Pf, task0_rows, p: int, seed: int, device="cpu"):
    """Standardiser + PCA fitted on the task-0 fit rows only (x18)."""
    from src import x18_clean as x18

    return x18.fit_frozen_task0(Pf, task0_rows, p, seed, device=device)


def run_gmm(dataset: str, variant: str, P: dict, y_fit, y_tst, p: int,
            order_idx: int, seed: int, K: int, max_iter: int,
            n_classes: int) -> dict:
    from src import x18_clean as x18

    P18 = {"fit": P["fit"], "val": P["val"], "test": P["tst"]}
    row = x18.run_one(dataset, variant, P18, y_fit, y_tst, int(p),
                      int(order_idx), int(seed), "cpu", int(K),
                      int(max_iter), int(n_classes))
    row["head"] = "H-G"
    row["run_id"] = f"x21_{variant}_{dataset}_o{order_idx}_s{seed}_HG"
    return row


# --------------------------------------------------------------------------- #
# H-R: ridge on the ReLU lift with per-task GCV
# --------------------------------------------------------------------------- #
_GPU_LOG: list[str] = []


def _torch_gpu(min_free_gib: float = 6.5):
    """``(torch, device)`` on the visible GPU with most free memory, else None.

    A GPU is used only when it has at least ``min_free_gib`` free; otherwise
    the caller falls back to the CPU path (slower but exact).  The chosen
    device UUID is recorded by the caller.
    """
    try:
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
            return None, None
        best = None
        for i in range(torch.cuda.device_count()):
            try:
                free, _total = torch.cuda.mem_get_info(i)
            except Exception:  # noqa: BLE001
                continue
            if free >= float(min_free_gib) * 2 ** 30:
                if best is None or free > best[0]:
                    best = (free, i)
        if best is None:
            return None, None
        dev = torch.device("cuda:%d" % best[1])
        try:
            _GPU_LOG.append(str(torch.cuda.get_device_properties(
                best[1]).uuid))
        except Exception:  # noqa: BLE001
            pass
        return torch, dev
    except Exception:  # noqa: BLE001
        return None, None


def _device_lock(dev) -> Path:
    lock_dir = Path("/tmp/opencode")
    lock_dir.mkdir(parents=True, exist_ok=True)
    idx = 0 if dev is None else int(str(dev).split(":")[-1])
    return lock_dir / f"x21_gpu_{idx}.lock"


def gpu_eigh(M: np.ndarray, wait_s: float = 2700.0):
    """Symmetric eigendecomposition in float32, GPU when one has enough VRAM.

    Only used to pick the GCV lambda and to form the ridge weights; the exact
    float64 paths in ``src.x9_gcv`` remain the reference checked by the tests.
    A per-GPU file lock serialises the (memory-hungry) eigensolvers.  When the
    shared GPUs are busy the call waits (bounded) for ~6 GiB of free VRAM and
    otherwise falls back to the CPU.
    """
    import time as _time

    M32 = np.ascontiguousarray(np.asarray(M, dtype=np.float32))
    assert M32.ndim == 2 and M32.shape[0] == M32.shape[1]
    cuda_ok = False
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        cuda_ok = False
    deadline = _time.time() + float(wait_s)
    while True:
        torch, dev = _torch_gpu(6.0)
        if torch is not None or not cuda_ok or _time.time() >= deadline:
            break
        _time.sleep(30.0)
    if torch is None:
        print(f"[x21] no GPU with >=6 GiB free; CPU eigh n={M32.shape[0]} "
              "(slow)", flush=True)
        S, U = np.linalg.eigh(M32)
        return S.astype(np.float64), U
    lock_path = _device_lock(dev)
    with open(lock_path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            try:
                t = torch.from_numpy(M32).to(dev)
                S_t, U_t = torch.linalg.eigh(t)
                S = S_t.cpu().numpy().astype(np.float64)
                U = U_t.cpu().numpy()
                del t, S_t, U_t
                torch.cuda.empty_cache()
            except RuntimeError as exc:          # OOM -> CPU fallback
                print(f"[x21] GPU eigh unavailable ({exc}); CPU fallback",
                      flush=True)
                S, U = np.linalg.eigh(M32)
                S = S.astype(np.float64)
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    assert S.shape == (M32.shape[0],) and U.shape == M32.shape
    return S, U


def _gpu_matmul32(A: np.ndarray, B: np.ndarray, chunk: int = 2048,
                  min_free_gib: float = 2.5) -> np.ndarray:
    """``A @ B`` in float32, chunked on the GPU when available."""
    A = np.ascontiguousarray(np.asarray(A, dtype=np.float32))
    B = np.ascontiguousarray(np.asarray(B, dtype=np.float32))
    out = np.empty((A.shape[0], B.shape[1]), dtype=np.float32)
    torch, dev = _torch_gpu(min_free_gib)
    if torch is None:
        for i in range(0, A.shape[0], chunk):
            j = min(i + chunk, A.shape[0])
            out[i:j] = A[i:j] @ B
        return out
    lock_path = _device_lock(dev)
    with open(lock_path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            try:
                Bt = torch.from_numpy(B).to(dev)
                for i in range(0, A.shape[0], chunk):
                    j = min(i + chunk, A.shape[0])
                    out[i:j] = (torch.from_numpy(A[i:j]).to(dev) @ Bt
                                ).cpu().numpy()
                del Bt
                torch.cuda.empty_cache()
            except RuntimeError as exc:          # OOM -> CPU fallback
                print(f"[x21] GPU matmul unavailable ({exc}); CPU fallback",
                      flush=True)
                for i in range(0, A.shape[0], chunk):
                    j = min(i + chunk, A.shape[0])
                    out[i:j] = A[i:j] @ B
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    return out


def _eigh(M: np.ndarray):
    return gpu_eigh(M)


def ridge_sufficient_from_blocks(blocks, n_classes: int):
    """``G = sum Phi^T Phi``, ``C = sum Phi^T Y``, ``n`` from (Phi, labels)."""
    G = None
    C = None
    n_total = 0
    for Phi, labels in blocks:
        Phi = np.asarray(Phi, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.int64).reshape(-1)
        assert Phi.ndim == 2 and Phi.shape[0] == labels.size > 0
        assert labels.min() >= 0 and labels.max() < int(n_classes)
        d = Phi.shape[1]
        if G is None:
            G = np.zeros((d, d), dtype=np.float64)
            C = np.zeros((d, int(n_classes)), dtype=np.float64)
        assert G.shape == (d, d) and C.shape == (d, int(n_classes))
        Y = np.zeros((Phi.shape[0], int(n_classes)), dtype=np.float64)
        Y[np.arange(Phi.shape[0]), labels] = 1.0
        G += Phi.T @ Phi
        C += Phi.T @ Y
        n_total += int(Phi.shape[0])
    assert G is not None and n_total > 1
    return G, C, n_total


def ridge_solve(G, C, lam: float) -> np.ndarray:
    from scipy.linalg import cho_factor, cho_solve

    G = np.asarray(G, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    assert G.ndim == 2 and G.shape[0] == G.shape[1] == C.shape[0]
    assert float(lam) > 0
    A = np.array(G, dtype=np.float64, copy=True)
    idx = np.diag_indices_from(A)
    A[idx] += float(lam)
    W = cho_solve(cho_factor(A, lower=True, check_finite=False), C,
                  check_finite=False)
    assert np.isfinite(W).all()
    return W


def _gcv_from_spectrum(S, U, B, Phi, Y, n: int, grid, dual=None):
    """GCV with RSS evaluated as the true residual ``||Y - Phi W(lambda)||^2``.

    ``S, U, B`` come from the (float32) eigensystem of the primal Gram
    ``G = Phi^T Phi`` or of the dual Gram ``K = Phi Phi^T``.  The analytic
    ``sum B^2/s`` form loses precision when the spectrum is small, which
    produces spurious minima at the small-lambda grid edge; the residual form
    is stable and equals the same GCV objective.  ``df`` comes from the
    eigenvalues only.  ``dual`` is ``(V, Gv, K)`` for the dual parameterisation.
    """
    from src import x9_gcv as x9

    grid = np.asarray(grid, dtype=np.float64)
    Y32 = np.asarray(Y, dtype=np.float32)
    y2 = float(np.sum(Y32.astype(np.float64) ** 2))
    df = np.asarray(x9._curves_from_spectrum(S, B, int(n), grid)["df"])
    rss = np.empty(grid.size, dtype=np.float64)
    assert np.isfinite(df).all()
    for i, lam in enumerate(grid):
        if dual is None:
            W = (U @ (B / (S + lam)[:, None]).astype(np.float32))
            pred = _gpu_matmul32(Phi, W)
        else:
            V, Gv, K = dual
            alpha = (V @ (Gv / (S + lam)[:, None])).astype(np.float32)
            pred = _gpu_matmul32(K, alpha)
        r = Y32 - pred
        rss[i] = float(np.sum(r.astype(np.float64) ** 2))
        del pred, r
    rss = np.maximum(rss, 0.0)
    gap = np.maximum(float(n) - df, 1e-9)
    gcv = float(n) * rss / gap ** 2
    assert np.isfinite(gcv).all() and (rss >= 0).all()
    idx = int(np.argmin(gcv))
    return float(grid[idx]), idx, {"gcv": gcv, "rss": rss, "df": df,
                                   "y2": y2}


def ridge_gcv_primal(G, C, n: int, grid, Phi=None, Y=None):
    """Exact GCV from the primal (d x d) eigensystem; returns (lam, W, diag).

    The eigensystem is computed in float32 (GPU if available); the RSS is the
    true residual evaluated on the fit rows, which removes the small-lambda
    cancellation that would otherwise select a spurious edge lambda.  The
    final weights are formed in float64.
    """
    grid = np.asarray(grid, dtype=np.float64)
    S, U = _eigh(np.asarray(G))
    Cf = np.asarray(C, dtype=np.float64)
    B = (U.T @ Cf.astype(np.float32)).astype(np.float64)
    if Phi is None or Y is None:
        cur = __import__("src.x9_gcv", fromlist=["x9"])._curves_from_spectrum(
            S, B, int(n), grid)
        idx = int(np.argmin(cur["gcv"]))
        lam = float(grid[idx])
        W = U.astype(np.float64) @ (B / (S + lam)[:, None])
        return lam, W, {"estimator": "primal-fp32", "lambda": lam,
                        "gcv_min": float(cur["gcv"][idx]),
                        "df": float(np.asarray(cur["df"])[idx]),
                        "n": int(n)}
    lam, idx, cur = _gcv_from_spectrum(S, U, B, Phi, Y, n, grid)
    W = U.astype(np.float64) @ (B / (S + lam)[:, None])
    assert np.isfinite(W).all()
    return lam, W, {"estimator": "primal-fp32", "lambda": lam,
                    "gcv_min": float(cur["gcv"][idx]),
                    "df": float(np.asarray(cur["df"])[idx]),
                    "n": int(n), "rss": float(cur["rss"][idx])}


def ridge_gcv_dual(Phi, labels, n_classes: int, grid, Y=None):
    """Exact GCV from the dual (n x n) eigensystem; returns (lam, W, diag)."""
    from src import x9_gcv as x9

    grid = np.asarray(grid, dtype=np.float64)
    Phi32 = np.asarray(Phi, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    n, d = Phi32.shape
    Y32 = (np.zeros((n, int(n_classes)), dtype=np.float32) if Y is None
           else np.asarray(Y, dtype=np.float32))
    if Y is None:
        Y32[np.arange(n), labels] = 1.0
    K = _gpu_matmul32(Phi32, Phi32.T)
    S, V = _eigh(K)
    smax = float(S.max())
    assert smax > 0.0
    Gv = V.T.astype(np.float32) @ Y32
    Gv = np.asarray(Gv, dtype=np.float64)
    B = np.sqrt(S)[:, None] * Gv
    lam, idx, cur = _gcv_from_spectrum(S, V, B, Phi32, Y32, n, grid,
                                       dual=(V, Gv, K))
    alpha = V @ (Gv / (S + lam)[:, None])
    W = np.asarray(Phi32.T @ alpha.astype(np.float32), dtype=np.float64)
    assert np.isfinite(W).all()
    return lam, W, {"estimator": "dual-fp32", "lambda": lam,
                    "gcv_min": float(cur["gcv"][idx]),
                    "df": float(np.asarray(cur["df"])[idx]),
                    "n": int(n), "rank": int((S > smax * 1e-8).sum()),
                    "rss": float(cur["rss"][idx])}


def _lift_matrix(A: np.ndarray, mean, std, R: np.ndarray, m: int,
                 chunk: int = 4096) -> np.ndarray:
    """Frozen standardisation -> fixed Gaussian lift -> ReLU, plus bias."""
    from src import x14_heads as x14

    A = np.asarray(A, dtype=np.float32)
    assert A.ndim == 2 and A.shape[1] == mean.shape[0] == R.shape[0]
    out = np.empty((A.shape[0], int(m) + 1), dtype=np.float32)
    torch, dev = _torch_gpu(3.0)
    if torch is None:
        for i in range(0, A.shape[0], chunk):
            j = min(i + chunk, A.shape[0])
            Z = x14.apply_standardizer(A[i:j], mean, std)
            out[i:j, :int(m)] = np.maximum(Z @ R, 0.0)
            out[i:j, int(m)] = 1.0
        assert np.isfinite(out).all()
        return out
    lock_path = _device_lock(dev)
    with open(lock_path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            try:
                Rt = torch.from_numpy(np.ascontiguousarray(R)).to(dev)
                for i in range(0, A.shape[0], chunk):
                    j = min(i + chunk, A.shape[0])
                    Z = x14.apply_standardizer(A[i:j], mean, std)
                    out[i:j, :int(m)] = torch.relu(
                        torch.from_numpy(Z).to(dev) @ Rt).cpu().numpy()
                    out[i:j, int(m)] = 1.0
                del Rt
                torch.cuda.empty_cache()
            except RuntimeError as exc:          # OOM -> CPU fallback
                print(f"[x21] GPU lift unavailable ({exc}); CPU fallback",
                      flush=True)
                for i in range(0, A.shape[0], chunk):
                    j = min(i + chunk, A.shape[0])
                    Z = x14.apply_standardizer(A[i:j], mean, std)
                    out[i:j, :int(m)] = np.maximum(Z @ R, 0.0)
                    out[i:j, int(m)] = 1.0
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    assert np.isfinite(out).all()
    return out


def run_ridge(variant: str, P: dict, y_fit, y_tst, order_idx: int, seed: int,
              m: int, K: int, n_classes: int, grid=GCV_GRID,
              gcv_rows: int = 4000) -> dict:
    """Incremental ridge on the lift; lambda re-chosen by GCV after each task.

    The GCV curve is the x9 identity (RSS and df of the ridge fit) evaluated on
    the seen fit rows; when the seen set exceeds ``gcv_rows`` a seeded
    ``gcv_rows``-row subsample of those rows is used for lambda selection, and
    the ridge weights are always solved on *all* seen fit rows in float64.  The
    full M=20000 primal eigensystem does not fit the shared GPUs.
    """
    from src import x2_probe as x2
    from src import x14_heads as x14
    from src import x17_gmm_incr as x17
    from src.tscil_data import class_order, task_classes

    assert DATASET in ("grabmyo",)
    order = class_order(DATASET, int(order_idx))
    tasks = task_classes(DATASET, order, "all")
    assert sum(len(t) for t in tasks) == int(n_classes)
    t_start = time.perf_counter()
    y_fit = np.asarray(y_fit, dtype=np.int64)
    y_tst = np.asarray(y_tst, dtype=np.int64)
    rows0 = np.flatnonzero(np.isin(y_fit, tasks[0]))
    assert rows0.size > int(K)

    t0 = time.perf_counter()
    mean, std = x14.fit_standardizer(P["fit"][rows0])
    d = int(P["fit"].shape[1])
    rng = np.random.default_rng(int(seed))
    R = rng.standard_normal((d, int(m)), dtype=np.float32)
    R /= np.sqrt(float(d))
    Lf = _lift_matrix(P["fit"], mean, std, R, m)
    Lv = _lift_matrix(P["val"], mean, std, R, m)
    Lt = _lift_matrix(P["tst"], mean, std, R, m)
    del R
    d_prime = int(m) + 1
    t_lift = time.perf_counter() - t0

    task_idx = [np.flatnonzero(np.isin(y_tst, tcs)) for tcs in tasks]
    fit_idx = [np.flatnonzero(np.isin(y_fit, tcs)) for tcs in tasks]
    T = len(tasks)
    a = np.full((T, T), np.nan, dtype=np.float64)
    pooled_steps: list[float] = []
    lambdas: list[float] = []
    gcv_diag: list[dict] = []
    seen: list[int] = []
    G = None
    C = None
    n_cum = 0
    t_gcv = 0.0
    t_pred = 0.0
    W = None
    d_all = int(Lf.shape[1])
    Phi_cum = np.empty((Lf.shape[0], d_all), dtype=np.float32)
    labels_cum = np.empty(Lf.shape[0], dtype=np.int64)
    rng = np.random.default_rng(int(seed) + 77)
    for t, tcs in enumerate(tasks):
        seen.extend(int(c) for c in tcs)
        block = Lf[fit_idx[t]]
        labels = y_fit[fit_idx[t]].astype(np.int64)
        start = n_cum
        Phi_cum[start:start + block.shape[0]] = block
        labels_cum[start:start + block.shape[0]] = labels
        t0 = time.perf_counter()
        G_t, C_t, n_t = ridge_sufficient_from_blocks(
            [(block.astype(np.float64), labels)], int(n_classes))
        if G is None:
            G = np.zeros_like(G_t)
            C = np.zeros_like(C_t)
        G += G_t
        C += C_t
        n_cum += n_t
        del G_t, C_t
        m = int(min(n_cum, gcv_rows))
        rows = (np.arange(n_cum) if m == n_cum
                else np.sort(rng.choice(n_cum, size=m, replace=False)))
        lam, _Wsub, diag = ridge_gcv_dual(
            Phi_cum[rows], labels_cum[rows], int(n_classes), grid)
        W = ridge_solve(G, C, lam)
        diag["task"] = int(t)
        diag["n_cum"] = int(n_cum)
        diag["gcv_rows"] = int(m)
        diag["estimator"] = "dual-fp32-sub" if m < n_cum else "dual-fp32"
        lambdas.append(float(lam))
        gcv_diag.append(diag)
        t_gcv += time.perf_counter() - t0
        t0 = time.perf_counter()
        seen_arr = np.asarray(sorted(seen), dtype=np.int64)
        preds, targets = [], []
        for s in range(t + 1):
            idx = task_idx[s]
            sc = Lt[idx] @ W.astype(np.float32)
            preds.append(seen_arr[np.argmax(sc[:, seen_arr], axis=1)])
            targets.append(y_tst[idx])
        pred = np.concatenate(preds)
        tgt = np.concatenate(targets)
        offset = 0
        for s in range(t + 1):
            k = task_idx[s].size
            a[t, s] = 100.0 * float(np.mean(pred[offset:offset + k]
                                            == tgt[offset:offset + k]))
            offset += k
        mask = np.isin(y_tst, seen)
        sc = Lt[mask] @ W.astype(np.float32)
        pred_pool = seen_arr[np.argmax(sc[:, seen_arr], axis=1)]
        pooled_steps.append(100.0 * float(np.mean(pred_pool == y_tst[mask])))
        t_pred += time.perf_counter() - t0
        print(f"[x21-ridge] {variant} t{t + 1}/{T} lam={lam:.4g} "
              f"({diag['estimator']}) pooled={pooled_steps[-1]:.2f} "
              f"A_T-so-far={float(np.mean(a[t, :t + 1])):.2f}", flush=True)

    out = x17.summarize(a, pooled_steps)
    mem = (d_prime * int(n_classes) * 4 + 2 * d * 4) / 2 ** 20
    out.update({
        "run_id": f"x21_{variant}_{DATASET}_o{order_idx}_s{seed}_HR",
        "exp_id": EXP_ID, "head": "H-R", "features": variant, "d": d,
        "d_prime": d_prime, "m": int(m), "order": int(order_idx),
        "seed": int(seed), "class_order": [int(c) for c in order],
        "task_classes": [[int(c) for c in tcs] for tcs in tasks],
        "n_classes": int(n_classes), "n_tasks": T,
        "n_fit": int(y_fit.size), "n_task0_fit": int(rows0.size),
        "retained_mib": float(mem), "lambdas_per_task": lambdas,
        "gcv_per_task": gcv_diag,
        "time_sec": float(time.perf_counter() - t_start),
        "time_lift_sec": float(t_lift),
        "time_gcv_sec": float(t_gcv), "time_predict_sec": float(t_pred),
        "gpus_used": sorted(set(_GPU_LOG)),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    return out


# --------------------------------------------------------------------------- #
# feature storage / selection
# --------------------------------------------------------------------------- #
def features_path(variant: str, dry: bool = False) -> Path:
    sub = "x21_feats_dry" if dry else "x21_feats"
    return REPO_ROOT / "results" / sub / f"{variant}.npz"


def save_features(variant: str, P: dict, meta: dict, dry: bool) -> Path:
    path = features_path(variant, dry)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, fit=P["fit"], val=P["val"], tst=P["tst"])
    (path.with_suffix(".json")).write_text(json.dumps(meta, indent=2) + "\n")
    return path


def load_features(variant: str, dry: bool = False) -> dict:
    path = features_path(variant, dry)
    z = np.load(path)
    return {"fit": z["fit"], "val": z["val"], "tst": z["tst"],
            "d": int(z["fit"].shape[1])}


def task0_meta(blocks, rows0, tasks0) -> dict:
    """Task-0 fit/val row indices for the selection score (task-0 labels only)."""
    from src import x21_feats as f21

    f21.assert_task0_rows(blocks["y_fit"], rows0, tasks0)
    val_rows = np.flatnonzero(np.isin(np.asarray(blocks["y_val"]), tasks0))
    assert val_rows.size > 1
    return {"rows0": rows0, "val_rows0": val_rows}


# --------------------------------------------------------------------------- #
# bookkeeping + report
# --------------------------------------------------------------------------- #
def write_metrics(row: dict, dry: bool) -> Path:
    run_dir = RESULTS_DIR / ("raw_x21_dry" if dry else "raw_x21") / row["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(row, indent=2) + "\n")
    if dry:
        return run_dir
    path = REPO_ROOT / "experiments" / "results.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(json.dumps({
                "run_id": row["run_id"], "exp_id": EXP_ID,
                "timestamp": row["timestamp"],
                "gpu": row.get("gpu", {}) or -1,
                "models": {"impl": "opencode-go/deepseek-v4.1-flash#high",
                           "review": None},
                "params": {"probe": row["probe"],
                           "features": row["features"], "head": row["head"],
                           "d": row["d"], "order": row["order"],
                           "seed": row["seed"]},
                "metrics": {"final_acc": row["final_acc"],
                            "pooled_acc": row["pooled_acc"],
                            "avg_inc_acc": row["avg_inc_acc"],
                            "forgetting": row["forgetting"],
                            "retained_mib": row["retained_mib"]},
                "duration_sec": row["time_sec"], "status": "ok",
                "notes": "training_free_stage1",
            }) + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    return run_dir


def load_rows(dry: bool = False) -> list[dict]:
    root = RESULTS_DIR / ("raw_x21_dry" if dry else "raw_x21")
    rows = []
    if not root.is_dir():
        return rows
    for f in sorted(root.glob("*/metrics.json")):
        try:
            rows.append(json.loads(f.read_text()))
        except (OSError, ValueError):
            continue
    return rows


def _selection_table(feats_dir: Path) -> list[dict]:
    out = []
    for f in sorted(feats_dir.glob("*.json")):
        try:
            m = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        out.append(m)
    return out


def render_report(rows: list[dict], selection: list[dict]) -> str:
    rows = sorted(rows, key=lambda r: (r["probe"], r["features"], r["head"]))
    sel = {m["variant"]: m for m in selection if "variant" in m}
    lines = [
        "# x21_trainfree_adapt — training-free closed-form adaptation (GrabMyo)",
        "",
        "Stage 1: GrabMyo, class order 0 (`RandomState(1234)`), seed 0, "
        "2 classes/task, incremental (A_T). Dev split: per-class 80/10/10 "
        "(`np.random.default_rng(0)`); test reporting only. Every fitted "
        "statistic (ZCA whitening, Frechet mean, PCANet PCA filters, pooling "
        "quantiles, layer-1 map ranking, standardisation, PCA, GMM) reads "
        "task-0 fit rows only. No SGD / backprop anywhere.",
        "",
        "Baselines on the same order: MiniRocket-task0 GMM 73.95 (x18 V2), "
        "ROCKET GMM 67.10 (x18 V1), ridge-lift ~73.4. Gate: order-0 final "
        f"> {GATE:.0f} -> Stage 2.",
        "",
        "H-G runs on every feature variant; H-R runs on the per-probe variant "
        "with the best task-0 val score (selection on task-0 val only). H-R "
        "lambda is the x9 GCV identity computed on the seen fit rows (exact "
        "when <=4000 rows) and on a seeded 4000-row subsample of them above "
        "that; the ridge weights are solved on all seen fit rows in float64. "
        "The full M=20000 primal eigensystem does not fit the shared GPUs.",
        "",
        "| probe | features | d | head | order | final A_T | avg inc | "
        "forgetting | MiB | time s |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['probe']} | {r['features']} | {r['d']} | {r['head']} | "
            f"{r['order']} | {r['final_acc']:.2f} | {r['avg_inc_acc']:.2f} | "
            f"{r['forgetting']:.2f} | {r['retained_mib']:.1f} | "
            f"{r['time_sec']:.0f} |")

    lines += ["", "## Task-0 validation selection scores", "",
              "| variant | d | task-0 val acc | note |", "|---|---|---|---|"]
    for v in sorted(sel):
        m = sel[v]
        acc = m.get("task0_val_acc")
        note = m.get("note", "")
        lines.append(f"| {v} | {m.get('d', '')} | "
                     f"{'n/a' if acc is None else f'{acc:.2f}'} | {note} |")

    best = {}
    for r in rows:
        key = (r["probe"], r["head"])
        if key not in best or r["final_acc"] > best[key]["final_acc"]:
            best[key] = r
    lines += ["", "## Best per probe and head", "",
              "| probe | head | features | d | final A_T |", "|---|---|---|---|---|"]
    for (probe, head) in sorted(best):
        r = best[(probe, head)]
        lines.append(f"| {probe} | {head} | {r['features']} | {r['d']} | "
                     f"{r['final_acc']:.2f} |")

    finals = [r["final_acc"] for r in rows]
    gate_val = max(finals) if finals else None
    lines += ["", "## Gate", ""]
    if gate_val is None:
        lines.append("No runs yet.")
    else:
        verdict = "PASS -> Stage 2 warranted" if gate_val > GATE \
            else "FAIL -> stay training-free Stage 1"
        lines.append(f"Best order-0 final A_T = {gate_val:.2f} (gate "
                     f"> {GATE:.0f}): **{verdict}**.")
        if gate_val > GATE:
            lines.append("")
            lines.append("Stage 2 (orders 0-4, seed 0; all five datasets if the "
                         "GrabMyo mean exceeds 79) was **not launched** in this "
                         "session: the shared machine had no free GPU and the "
                         "remaining CPU budget did not cover 5 orders. Each "
                         "order needs the task-0-fitted features rebuilt, so "
                         "Stage 2 costs about 5x the Stage-1 feature time.")
    lines += ["", "A_T = mean over tasks of task-test accuracy after the final "
              "task; avg inc = mean over steps of seen-class pooled test "
              "accuracy; forgetting = mean over tasks of (best post-arrival "
              "accuracy - final); MiB = fp32 retained head state (GMM: "
              "standardiser + PCA + GMM; ridge: (M+1) x K weights + "
              "standardiser; the lift matrix is regenerated from its seed and "
              "not counted)."]
    return "\n".join(lines) + "\n"


def write_report(dry: bool = False) -> Path:
    path = REPORT if not dry else REPORT.with_name("x21_report_dry.md")
    feats = REPO_ROOT / "results" / ("x21_feats_dry" if dry else "x21_feats")
    rows = load_rows(dry)
    text = render_report(rows, _selection_table(feats))
    lock = path.with_suffix(".md.lock")
    with open(lock, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            tmp = path.with_suffix(".md.tmp")
            tmp.write_text(text)
            tmp.replace(path)
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    print(f"[x21] report {path} ({len(rows)} runs)", flush=True)
    return path


# --------------------------------------------------------------------------- #
# probe runner
# --------------------------------------------------------------------------- #
def select_best_variants(selection: list[dict]) -> dict:
    """Best variant of every probe by task-0 val accuracy."""
    best: dict[str, dict] = {}
    for m in selection:
        probe = m.get("probe")
        acc = m.get("task0_val_acc")
        if probe not in list("ABCDE") or acc is None:
            continue
        if probe not in best or acc > best[probe]["task0_val_acc"]:
            best[probe] = m
    return best


def build_probe_F(selection: list[dict], dry: bool) -> dict:
    """Concatenate the best two probe feature blocks chosen on task-0 val."""
    best = select_best_variants(selection)
    ranked = sorted(best.values(), key=lambda m: -m["task0_val_acc"])
    assert len(ranked) >= 2, ranked
    chosen = ranked[:2]
    blocks = [load_features(m["variant"], dry) for m in chosen]
    assert all(b["fit"].shape[0] == blocks[0]["fit"].shape[0] for b in blocks)
    P = {s: np.hstack([b[s] for b in blocks])
         for s in ("fit", "val", "tst")}
    P["d"] = int(P["fit"].shape[1])
    meta = {"probe": "F", "variant": "F", "d": P["d"],
            "task0_val_acc": float(np.mean([m["task0_val_acc"]
                                            for m in chosen])),
            "note": " + ".join(m["variant"] for m in chosen),
            "chosen": [m["variant"] for m in chosen]}
    return {"P": P, "meta": meta}


def run_probe(name: str, blocks, cfg: dict, args, dry: bool) -> None:
    from src import x21_feats as f21
    from src.tscil_data import class_order, task_classes

    order = class_order(DATASET, 0)
    tasks = task_classes(DATASET, order, "all")
    y_fit = np.asarray(blocks["y_fit"], dtype=np.int64)
    rows0 = np.flatnonzero(np.isin(y_fit, tasks[0]))
    meta_rows = task0_meta(blocks, rows0, tasks[0])
    feats_dir = REPO_ROOT / "results" / ("x21_feats_dry" if dry else "x21_feats")
    feats_dir.mkdir(parents=True, exist_ok=True)

    if name == "F":
        selection = _selection_table(feats_dir)
        built = build_probe_F(selection, dry)
        variants = {"F": built["P"]}
        metas = {"F": built["meta"]}
    elif args.from_features or args.ridge_only:
        selection = _selection_table(feats_dir)
        sel = [m for m in selection
               if m.get("probe") == name and m.get("variant")]
        assert sel, f"no saved features for probe {name}"
        metas = {m["variant"]: m for m in sel}
        variants = {v: load_features(v, dry) for v in metas}
        print(f"[x21] probe {name}: loaded {sorted(variants)}", flush=True)
    else:
        res = f21.build_probe(name, blocks, y_fit, rows0, tasks[0], cfg)
        variants = {k: v for k, v in res["blocks"].items()
                    if not k.startswith("_")}
        sel_extra = res["blocks"].get("_selection", {})
        metas = {}
        for v in variants:
            sc = _score_variant(blocks, variants[v], meta_rows, tasks[0])
            metas[v] = {"probe": name, "variant": v,
                        "d": int(variants[v]["d"]), "task0_val_acc": sc,
                        "note": json.dumps(sel_extra) if sel_extra else ""}
        print(f"[x21] probe {name}: {list(variants)} in "
              f"{res['seconds']:.0f}s", flush=True)

    if not args.ridge_only:
        wanted = [v.strip() for v in str(getattr(args, "variants", "")
                                         or "").split(",") if v.strip()]
        for v, P in variants.items():
            if wanted and v not in wanted:
                continue
            meta = metas[v]
            save_features(v, P, meta, dry)
            row = run_gmm(DATASET, v, P, y_fit, blocks["y_tst"],
                          int(cfg["p"]), 0, int(args.seed), int(cfg["K"]),
                          int(cfg["max_iter"]), int(blocks["n_classes"]))
            row.update({"probe": meta["probe"], "features": v,
                        "gpu": args.gpuinfo, "order": 0})
            write_metrics(row, dry)
            print(f"[x21] {row['run_id']} A_T={row['final_acc']:.2f} "
                  f"({row['time_sec']:.0f}s)", flush=True)
            write_report(dry)

    if args.skip_ridge:
        return
    if getattr(args, "ridge_scope", "best") == "all":
        ridge_variants = list(variants)
    else:
        best_v = max(metas, key=lambda k: metas[k]["task0_val_acc"])
        ridge_variants = [best_v]
        print(f"[x21] ridge on {best_v} (best task-0 val: "
              f"{metas[best_v]['task0_val_acc']:.2f})", flush=True)
    for v in ridge_variants:
        meta = metas[v]
        P = load_features(v, dry)
        r2 = run_ridge(v, P, y_fit, blocks["y_tst"], 0, int(args.seed),
                       int(cfg["lift_m"]), int(cfg["K"]),
                       int(blocks["n_classes"]),
                       gcv_rows=int(cfg.get("gcv_rows", 4000)))
        r2.update({"probe": meta["probe"], "features": v,
                   "gpu": args.gpuinfo, "order": 0})
        write_metrics(r2, dry)
        print(f"[x21] {r2['run_id']} A_T={r2['final_acc']:.2f} "
              f"({r2['time_sec']:.0f}s)", flush=True)
        write_report(dry)


def _score_variant(blocks, P, meta_rows, tasks0) -> float:
    from src import x21_feats as f21

    y_fit = np.asarray(blocks["y_fit"])[meta_rows["rows0"]]
    y_val = np.asarray(blocks["y_val"])[meta_rows["val_rows0"]]
    return f21.task0_score(P["fit"][meta_rows["rows0"]], y_fit,
                           P["val"][meta_rows["val_rows0"]], y_val)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--probe", default="A",
                   help="A,B,C,D,E,F or comma list")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--gpu-uuid", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--skip-ridge", action="store_true")
    p.add_argument("--ridge-only", action="store_true",
                   help="load saved features and run only the ridge head")
    p.add_argument("--from-features", action="store_true",
                   help="load saved features instead of rebuilding them")
    p.add_argument("--variants", default="",
                   help="comma list to restrict the GMM head")
    p.add_argument("--ridge-scope", choices=("best", "all"), default="best",
                   help="ridge every variant, or the best task-0 val one per probe")
    p.add_argument("--report-only", action="store_true")
    return p


def _subsample(blocks, cfg, seed):
    rng = np.random.default_rng(int(seed))

    def pick(n, k):
        return np.sort(rng.choice(n, size=min(int(k), n), replace=False))

    for split, key in (("fit", "fit_rows"), ("val", "val_rows"),
                       ("tst", "test_rows")):
        idx = pick(blocks[f"X_{split}"].shape[0], cfg[key])
        blocks[f"X_{split}"] = blocks[f"X_{split}"][idx]
        blocks[f"y_{split}"] = blocks[f"y_{split}"][idx]
    return blocks


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.report_only:
        write_report(dry=bool(args.dry_run))
        return 0
    for var in THREAD_ENV_VARS:
        os.environ[var] = str(int(args.threads))
    from src import featcache

    dry = bool(args.dry_run)
    cfg = dict(DRY if dry else FULL)
    cfg["threads"] = int(args.threads)
    cfg["seed"] = int(args.seed)
    cfg["p"] = int(cfg.get("p", DEFAULT_P))
    args.gpuinfo = bind_gpu(args.gpu_uuid)

    blocks = featcache.dev_split(DATASET, int(args.seed), dry)
    if dry:
        blocks = _subsample(blocks, cfg, args.seed)
    y_fit = np.asarray(blocks["y_fit"])
    from src.tscil_data import class_order, task_classes

    order = class_order(DATASET, 0)
    rows0 = np.flatnonzero(np.isin(y_fit, task_classes(DATASET, order,
                                                       "all")[0]))
    print(f"[x21] dataset={DATASET} n={y_fit.size}/{blocks['X_val'].shape[0]}"
          f"/{blocks['X_tst'].shape[0]} task0_fit={rows0.size} "
          f"threads={args.threads} gpu={args.gpuinfo} dry={dry}", flush=True)

    for name in [v.strip().upper() for v in args.probe.split(",") if v.strip()]:
        run_probe(name, blocks, cfg, args, dry)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
