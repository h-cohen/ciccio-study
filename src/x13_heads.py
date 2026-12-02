"""Spec x13_novel heads: GPU ridge variants and the N5 class-Gaussian head.

Heads
    ridge        standardised features -> ridge (primal when it fits, else the
                 same linear-kernel ridge in dual form, built column-blockwise).
    lift         standardised features -> fixed Gaussian ReLU lift (M=20000) ->
                 ridge, streamed so d up to ~40k fits in 11 GiB.
    ens          K independent lifts (M each, different seeds); separate exact
                 ridge heads; logits averaged, one shared lambda chosen on val.
    width        one lift of width M (M + 1 > n_fit), solved through its
                 n_fit x n_fit linear kernel (identical to ridge on the lift).
    qda / lda    PCA (fitted on the task-0 fit rows) + per-class Gaussian
                 statistics with Ledoit-Wolf shrinkage; QDA = per-class
                 covariance, LDA = pooled covariance.

All lambda grids are logspace(-6, 7, 27) (spec x13); lambda is chosen on val,
the test split is used for reporting only.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from src import gpu_ridge as gr
from src import x2_probe as x2

LAMBDA_GRID = np.logspace(-6, 7, 27)
LIFT_M = 20_000
LIFT_CHUNK = 4096
COL_CHUNK = 4096
M_CHUNK = 4096


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def eigh_plan_local(n: int, device) -> dict:
    """gr.eigh_plan on CUDA; float64 on CPU (tests / small offline checks)."""
    if torch.device(device).type != "cuda":
        return {"dtype": torch.float64, "dtype_name": "torch.float64",
                "n": int(n), "fits": True}
    return gr.eigh_plan(n, device)


def peak_mib(device) -> int:
    """Peak torch allocation on ``device`` (0 for a CPU device)."""
    try:
        return peak_mib(device)
    except (RuntimeError, ValueError):
        return 0


# --------------------------------------------------------------------------- #
# ridge
# --------------------------------------------------------------------------- #
def _linear_kernel_blocks(Zf, Zv, Zt, device, col_chunk: int = COL_CHUNK):
    """K = Z Z^T (+1 for the bias column) in feature-column blocks."""
    n, d = Zf.shape
    Kf = torch.zeros((n, n), dtype=torch.float32, device=device)
    Kv = torch.zeros((Zv.shape[0], n), dtype=torch.float32, device=device)
    Kt = torch.zeros((Zt.shape[0], n), dtype=torch.float32, device=device)
    t0 = time.perf_counter()
    for c0 in range(0, d, int(col_chunk)):
        c1 = min(c0 + int(col_chunk), d)
        Bf = torch.from_numpy(np.ascontiguousarray(Zf[:, c0:c1])).to(device)
        Kf += Bf @ Bf.T
        Kv += torch.from_numpy(np.ascontiguousarray(Zv[:, c0:c1])).to(device) @ Bf.T
        Kt += torch.from_numpy(np.ascontiguousarray(Zt[:, c0:c1])).to(device) @ Bf.T
        del Bf
    Kf += 1.0
    Kv += 1.0
    Kt += 1.0
    assert bool(torch.isfinite(Kf).all())
    return Kf, Kv, Kt, float(time.perf_counter() - t0)


def _chol_factor(mat: torch.Tensor, lam: float):
    """Cholesky of (mat + lam I) in place, with fp32 jitter escalation.

    Returns (L, jitter_used).  Needed because at d > n_fit the linear kernel is
    numerically low-rank for very small lambda in float32; the smallest
    resolvable regularisation is recorded instead of aborting the run.
    """
    n = int(mat.shape[0])
    diag0 = mat.diagonal().clone()
    try:
        for jit in (0.0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3):
            mat.diagonal().copy_(diag0).add_(float(lam) + jit)
            try:
                return torch.linalg.cholesky(mat), jit
            except Exception:      # noqa: BLE001  (LinAlgError / CUSOLVER)
                torch.cuda.synchronize()
                continue
    finally:
        mat.diagonal().copy_(diag0)
    raise RuntimeError("Cholesky failed even with 1e-3 jitter")


def solve_ridge_dual_linear(Kf, Kv, Kt, Y, y_val, y_tst, lambdas, device,
                            tag="linear"):
    """Dual ridge with the linear kernel, robust float32 Cholesky per lambda."""
    t_start = time.perf_counter()
    lambdas = np.asarray(lambdas, dtype=np.float64)
    n = int(Kf.shape[0])
    scale = float(Kf.diagonal().mean())
    assert np.isfinite(scale) and scale > 0
    Kf.div_(scale)
    Kv.div_(scale)
    Kt.div_(scale)
    Yg = torch.from_numpy(np.ascontiguousarray(Y, dtype=np.float32)).to(device)
    val_accs, jitters = [], []
    t0 = time.perf_counter()
    for lam in lambdas:
        L, jit = _chol_factor(Kf, float(lam) / scale)
        alpha = gr.chol_solve(L, Yg)
        S = Kv @ alpha
        val_accs.append(gr.accuracy(np.argmax(S.detach().cpu().numpy(), axis=1),
                                    y_val))
        jitters.append(float(jit * scale))
        del L, alpha, S
    t_solve = time.perf_counter() - t0
    idx = gr.select_lambda(val_accs, lambdas)
    lam = float(lambdas[idx])
    L, jit = _chol_factor(Kf, lam / scale)
    alpha = gr.chol_solve(L, Yg)
    pred = np.argmax((Kt @ alpha).detach().cpu().numpy(), axis=1)
    # residual of the system actually solved: (Kf + lam/scale I) alpha = Y
    resid = float((torch.linalg.norm(
        Kf @ alpha + (lam / scale) * alpha - Yg)
        / torch.linalg.norm(Yg)).item())
    del L, alpha
    src = gr.check_sources(Kf)
    S = src["sub"]
    w32 = torch.linalg.eigvalsh(S)
    w64 = torch.linalg.eigvalsh(S.to(torch.float64))
    dev_max = float((w32.to(torch.float64) - w64).abs().max().item())
    del src
    res = {"lambda": lam, "lambda_idx": int(idx),
           "edge": bool(idx == 0 or idx == len(lambdas) - 1),
           "val_acc": float(val_accs[idx]),
           "val_accs": [float(a) for a in val_accs],
           "test_acc": gr.accuracy(pred, y_tst),
           "macro_test": gr.macro_accuracy(pred, y_tst),
           "solver": f"{tag}_dual_chol", "n_fit": int(n),
           "eigh_dtype": "torch.float32",
           "eigh_plan": {"fits": False, "kernel_scale": scale},
           "checks": {"sub_eig_max_abs_dev_f32_f64": dev_max,
                      "chol_residual_rel": resid,
                      "chol_jitter_abs": jitters,
                      "n_jittered_lambdas": int(sum(j > 0 for j in jitters))},
           "time_sec": {"chol_grid": float(t_solve),
                        "total": float(time.perf_counter() - t_start)}}
    return res


def solve_ridge(Zf, Y, Zv, y_val, Zt, y_tst, lambdas, device) -> dict:
    """Primal ridge when d + 1 <= n_fit/2 (fits VRAM), else dual linear form."""
    n, d = Zf.shape
    t0 = time.perf_counter()
    if d + 1 <= n // 2:
        res = gr.solve_ridge(Zf, Y, Zv, y_val, Zt, y_tst, lambdas, device,
                             max_primal_d=d + 1)
        res["path"] = "primal"
        res["peak_mib"] = peak_mib(device)
        return res
    Kf, Kv, Kt, t_kernel = _linear_kernel_blocks(Zf, Zv, Zt, device)
    res = solve_ridge_dual_linear(Kf, Kv, Kt, Y, y_val, y_tst, lambdas, device)
    del Kf, Kv, Kt
    res["path"] = "dual_linear"
    res["time_sec"]["kernel_build"] = t_kernel
    res["time_sec"]["total"] = float(time.perf_counter() - t0)
    res["peak_mib"] = peak_mib(device)
    return res


# --------------------------------------------------------------------------- #
# lift
# --------------------------------------------------------------------------- #
def lift_matrix(Z: np.ndarray, R32: np.ndarray, device,
                row_chunk: int = LIFT_CHUNK, m_chunk: int = M_CHUNK):
    """L = relu(Z R) (n, M) fp32 on device + column mean/std (float64 stats)."""
    n, d = Z.shape
    m = R32.shape[1]
    assert R32.shape[0] == d
    L = torch.empty((n, m), dtype=torch.float32, device=device)
    s1 = torch.zeros(m, dtype=torch.float64, device=device)
    s2 = torch.zeros(m, dtype=torch.float64, device=device)
    for c0 in range(0, m, int(m_chunk)):
        c1 = min(c0 + int(m_chunk), m)
        Rb = torch.from_numpy(np.ascontiguousarray(R32[:, c0:c1])).to(device)
        for i0 in range(0, n, int(row_chunk)):
            i1 = min(i0 + int(row_chunk), n)
            Zb = torch.from_numpy(Z[i0:i1]).to(device)
            Lt = torch.relu(Zb @ Rb)
            L[i0:i1, c0:c1] = Lt
            s1[c0:c1] += Lt.sum(dim=0).double()
            s2[c0:c1] += (Lt * Lt).sum(dim=0).double()
            del Zb, Lt
        del Rb
    nf = float(n)
    mean = s1 / nf
    var = torch.clamp(s2 / nf - mean ** 2, min=0.0)
    std = torch.sqrt(var)
    std = torch.where(std < 1e-8, torch.ones_like(std), std)
    assert bool(torch.isfinite(std).all()) and bool((std > 0).all())
    return L, mean, std


def _lift_scores_all_lambdas(L, mean, std, Y, R32, Zv, Zt, lambdas, device):
    """One eigendecomposition of [L,1]'[L,1]; scores for every lambda.

    L is the fit-split lift matrix relu(Z_fit R); the val/test score vectors
    [lift(Z), 1] @ U are recomputed from R in column blocks (never stored).
    """
    m = int(L.shape[1])
    n = int(L.shape[0])
    mean32 = mean.to(torch.float32).unsqueeze(0)
    std32 = std.to(torch.float32).unsqueeze(0)
    L.sub_(mean32)
    L.div_(std32)
    t0 = time.perf_counter()
    G = torch.zeros((m + 1, m + 1), dtype=torch.float32, device=device)
    G[:m, :m] = L.T @ L
    G[:m, m] = L.sum(dim=0)          # Gram row/col of the bias feature 1
    G[m, :m] = G[:m, m]
    G[m, m] = float(n)
    Yg = torch.from_numpy(np.ascontiguousarray(Y, dtype=np.float32)).to(device)
    C = torch.zeros((m + 1, Yg.shape[1]), dtype=torch.float32, device=device)
    C[:m] = L.T @ Yg
    C[m] = Yg.sum(dim=0)
    del L, Yg
    t_gram = time.perf_counter() - t0
    src = gr.check_sources(G)
    plan = eigh_plan_local(m + 1, device)
    w, U, t_eigh = gr._eigh(G, plan)
    del G
    checks = gr.eig_checks(src, U, w)
    del src
    B = U.T @ C.to(U.dtype)
    del C
    lam_diag = [(1.0 / (w + float(lam))) for lam in lambdas]

    def _scores(Z):
        V = torch.zeros((Z.shape[0], m + 1), dtype=U.dtype, device=device)
        for c0 in range(0, m, M_CHUNK):
            c1 = min(c0 + M_CHUNK, m)
            Rb = torch.from_numpy(np.ascontiguousarray(R32[:, c0:c1])).to(device)
            mub, sdb = mean32[:, c0:c1], std32[:, c0:c1]
            for i0 in range(0, Z.shape[0], LIFT_CHUNK):
                i1 = min(i0 + LIFT_CHUNK, Z.shape[0])
                Zb = torch.from_numpy(np.ascontiguousarray(Z[i0:i1])).to(device)
                Lb = (torch.relu(Zb @ Rb) - mub) / sdb
                V[i0:i1] += Lb.to(U.dtype) @ U[c0:c1]
                del Zb, Lb
            del Rb
        V += U[m]
        scores = [V @ (B * dvec[:, None]) for dvec in lam_diag]
        del V
        return scores

    t0 = time.perf_counter()
    val = _scores(Zv)
    test = _scores(Zt)
    t_grid = time.perf_counter() - t0
    del U, B, lam_diag
    info = {"solver": "lift_primal_eigh", "n": int(m),
            "eigh_dtype": plan["dtype_name"],
            "eigh_plan": {k: v for k, v in plan.items() if k != "dtype"},
            "checks": checks,
            "time_sec": {"lift_gram": float(t_gram), "eigh": float(t_eigh),
                         "grid_eval": float(t_grid)}}
    return val, test, info


def _select_from_scores(val_scores, test_scores, y_val, y_tst, lambdas):
    val_accs = [gr.accuracy(np.argmax(s.detach().cpu().numpy(), axis=1), y_val)
                for s in val_scores]
    idx = gr.select_lambda(val_accs, lambdas)
    pred = np.argmax(test_scores[idx].detach().cpu().numpy(), axis=1)
    return {"lambda": float(lambdas[idx]), "lambda_idx": int(idx),
            "edge": bool(idx == 0 or idx == len(lambdas) - 1),
            "val_acc": float(val_accs[idx]),
            "val_accs": [float(a) for a in val_accs],
            "test_acc": gr.accuracy(pred, y_tst),
            "macro_test": gr.macro_accuracy(pred, y_tst)}


def solve_lift(Zf, Y, Zv, y_val, Zt, y_tst, R32, lambdas, device) -> dict:
    """Single lift (M + 1 <= n_fit): streamed exact primal ridge on relu(Z R)."""
    t_start = time.perf_counter()
    m = int(R32.shape[1])
    assert m + 1 <= Zf.shape[0], "use solve_lift_width when M + 1 > n_fit"
    L, mean, std = lift_matrix(Zf, R32, device)
    val, test, info = _lift_scores_all_lambdas(L, mean, std, Y, R32, Zv, Zt,
                                               lambdas, device)
    res = _select_from_scores(val, test, y_val, y_tst, lambdas)
    res.update({"d": m, "n_fit": int(Zf.shape[0]), "path": "lift_primal",
                "peak_mib": peak_mib(device),
                **info})
    res["time_sec"]["total"] = float(time.perf_counter() - t_start)
    return res


def solve_lift_ensemble(Zf, Y, Zv, y_val, Zt, y_tst, M, seeds, lambdas,
                        device) -> dict:
    """K independent lifts, separate ridge heads, logits averaged."""
    t_start = time.perf_counter()
    d = int(Zf.shape[1])
    K = len(seeds)
    assert K >= 1
    sum_val = sum_tst = None
    per_member = []
    for si, seed in enumerate(seeds):
        R64 = x2.random_projection(d, int(M), int(seed))
        R32 = np.asarray(R64, dtype=np.float32)
        del R64
        L, mean, std = lift_matrix(Zf, R32, device)
        val, test, info = _lift_scores_all_lambdas(L, mean, std, Y, R32, Zv,
                                                   Zt, lambdas, device)
        del R32
        if sum_val is None:
            sum_val = [v.clone() for v in val]
            sum_tst = [v.clone() for v in test]
        else:
            for i in range(len(lambdas)):
                sum_val[i] += val[i]
                sum_tst[i] += test[i]
        accs = [gr.accuracy(np.argmax(v.detach().cpu().numpy(), axis=1), y_val)
                for v in val]
        per_member.append({"seed": int(seed), "best_val": float(max(accs)),
                           "best_lambda": float(lambdas[int(np.argmax(accs))]),
                           "eigh": info["eigh_dtype"],
                           "sec": float(sum(info["time_sec"].values()))})
        del val, test, L, mean, std
        torch.cuda.empty_cache()
        print(f"[x13ens] member {si + 1}/{K} seed={seed} val={max(accs):.2f} "
              f"lam={lambdas[int(np.argmax(accs))]:.3g}", flush=True)
    val_scores = [s / float(K) for s in sum_val]
    test_scores = [s / float(K) for s in sum_tst]
    res = _select_from_scores(val_scores, test_scores, y_val, y_tst, lambdas)
    res.update({"d": int(M), "n_fit": int(Zf.shape[0]),
                "path": f"lift_ensemble_K{K}", "members": per_member,
                "peak_mib": peak_mib(device),
                "solver": f"lift_ensemble_K{K}",
                "eigh_dtype": per_member[0]["eigh"] if per_member else None,
                "checks": {}, "eigh_plan": {}})
    res["time_sec"] = {"total": float(time.perf_counter() - t_start)}
    return res


def solve_lift_width(Zf, Y, Zv, y_val, Zt, y_tst, M, seed, lambdas,
                     device) -> dict:
    """One lift of width M (M + 1 > n_fit) via its n_fit x n_fit linear kernel."""
    t_start = time.perf_counter()
    n, d = Zf.shape
    assert M + 1 > n, "use solve_lift when M + 1 <= n_fit"
    R64 = x2.random_projection(d, int(M), int(seed))
    R32 = np.asarray(R64, dtype=np.float32)
    del R64
    # pass 1: column statistics of relu(Z R) on the fit split
    s1 = torch.zeros(int(M), dtype=torch.float64, device=device)
    s2 = torch.zeros(int(M), dtype=torch.float64, device=device)
    for c0 in range(0, int(M), M_CHUNK):
        c1 = min(c0 + M_CHUNK, int(M))
        Rb = torch.from_numpy(np.ascontiguousarray(R32[:, c0:c1])).to(device)
        for i0 in range(0, n, LIFT_CHUNK):
            i1 = min(i0 + LIFT_CHUNK, n)
            Zb = torch.from_numpy(Zf[i0:i1]).to(device)
            Lt = torch.relu(Zb @ Rb)
            s1[c0:c1] += Lt.sum(dim=0).double()
            s2[c0:c1] += (Lt * Lt).sum(dim=0).double()
            del Zb, Lt
        del Rb
    nf = float(n)
    mean = s1 / nf
    var = torch.clamp(s2 / nf - mean ** 2, min=0.0)
    std = torch.where(torch.sqrt(var) < 1e-8, torch.ones_like(var),
                      torch.sqrt(var))
    mean32, std32 = mean.to(torch.float32), std.to(torch.float32)
    del s1, s2, mean, var

    # pass 2: K = L_std L_std^T (+1 bias), column-blockwise
    Kf = torch.zeros((n, n), dtype=torch.float32, device=device)
    Kv = torch.zeros((Zv.shape[0], n), dtype=torch.float32, device=device)
    Kt = torch.zeros((Zt.shape[0], n), dtype=torch.float32, device=device)
    for c0 in range(0, int(M), M_CHUNK):
        c1 = min(c0 + M_CHUNK, int(M))
        Rb = torch.from_numpy(np.ascontiguousarray(R32[:, c0:c1])).to(device)
        mub, sdb = mean32[c0:c1], std32[c0:c1]
        Lf = torch.empty((n, c1 - c0), dtype=torch.float32, device=device)
        for i0 in range(0, n, LIFT_CHUNK):
            i1 = min(i0 + LIFT_CHUNK, n)
            Zb = torch.from_numpy(Zf[i0:i1]).to(device)
            Lf[i0:i1] = (torch.relu(Zb @ Rb) - mub) / sdb
            del Zb
        Kf += Lf @ Lf.T
        for Z, K in ((Zv, Kv), (Zt, Kt)):
            Lo = torch.empty((Z.shape[0], c1 - c0), dtype=torch.float32,
                             device=device)
            for i0 in range(0, Z.shape[0], LIFT_CHUNK):
                i1 = min(i0 + LIFT_CHUNK, Z.shape[0])
                Zb = torch.from_numpy(np.ascontiguousarray(Z[i0:i1])).to(device)
                Lo[i0:i1] = (torch.relu(Zb @ Rb) - mub) / sdb
                del Zb
            K += Lo @ Lf.T
            del Lo
        del Lf, Rb
    Kf += 1.0
    Kv += 1.0
    Kt += 1.0
    del R32
    torch.cuda.empty_cache()
    res = solve_ridge_dual_linear(Kf, Kv, Kt, Y, y_val, y_tst, lambdas, device,
                                  tag=f"liftwidth{M}")
    del Kf, Kv, Kt
    res.update({"d": int(M), "n_fit": int(n), "path": f"lift_width{M}",
                "peak_mib": peak_mib(device),
                "time_sec": {**res["time_sec"],
                             "total": float(time.perf_counter() - t_start)}})
    return res


# --------------------------------------------------------------------------- #
# N5: class-Gaussian head (exemplar-free, order-invariant)
# --------------------------------------------------------------------------- #
def _ledoit_wolf_from_moments(n, mean, cov, s4, v3, sxx):
    """sklearn's Ledoit-Wolf shrinkage from additive class moments.

    Identical to ``sklearn.covariance.ledoit_wolf_shrinkage(X)`` for the same
    rows: sklearn needs only the centred MLE covariance and the sum of the
    fourth powers of the row norms (both recoverable exactly from the additive
    sums s4 = sum_i ||x_i||^4 and v3 = sum_i ||x_i||^2 x_i).
    """
    p = mean.size
    m2 = float(mean @ mean)
    tr_sxx = float(np.trace(sxx))
    s4_c = (float(s4) - 4.0 * float(mean @ v3) + 2.0 * m2 * tr_sxx
            + 4.0 * float(mean @ sxx @ mean) - 3.0 * n * m2 ** 2)
    s4_c = max(s4_c, 0.0)
    delta_ = float(np.sum(cov * cov))
    mu = float(np.trace(cov)) / p
    beta = (s4_c / n - delta_) / (p * n)
    delta = (delta_ - p * mu ** 2) / p
    if delta <= 0:
        return 0.0
    return float(min(max(beta, 0.0), delta) / delta)


class ClassStats:
    """Additive sufficient statistics of one class (order-invariant)."""

    def __init__(self, n_features: int):
        self.p = int(n_features)
        self.n = 0
        self.sx = np.zeros(self.p, dtype=np.float64)
        self.sxx = np.zeros((self.p, self.p), dtype=np.float64)
        self.s4 = 0.0
        self.v3 = np.zeros(self.p, dtype=np.float64)

    def add(self, X: np.ndarray) -> "ClassStats":
        X = np.asarray(X, dtype=np.float64)
        assert X.ndim == 2 and X.shape[1] == self.p and X.shape[0] > 0
        assert np.isfinite(X).all()
        n2 = np.einsum("ij,ij->i", X, X)
        self.n += int(X.shape[0])
        self.sx += X.sum(axis=0)
        self.sxx += X.T @ X
        self.s4 += float(np.sum(n2 * n2))
        self.v3 += n2 @ X
        return self

    def fit(self, X: np.ndarray) -> "ClassStats":
        return self.add(X)

    def mean(self) -> np.ndarray:
        assert self.n > 0
        return self.sx / float(self.n)

    def cov(self) -> np.ndarray:
        m = self.mean()
        return self.sxx / float(self.n) - np.outer(m, m)

    def shrunk(self) -> tuple[np.ndarray, float]:
        cov = self.cov()
        s = _ledoit_wolf_from_moments(self.n, self.mean(), cov, self.s4, self.v3,
                                      self.sxx)
        mu = float(np.trace(cov)) / self.p
        out = (1.0 - s) * cov + s * mu * np.eye(self.p)
        out = 0.5 * (out + out.T)
        return out, s


def _chol_logdet_solve(cov: np.ndarray):
    """Cholesky with a tiny jitter; returns (L, logdet)."""
    p = cov.shape[0]
    jitter = 0.0
    scale = float(np.trace(cov)) / p
    for _ in range(8):
        mat = cov + jitter * np.eye(p)
        try:
            L = np.linalg.cholesky(mat)
            logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
            return L, logdet
        except np.linalg.LinAlgError:
            jitter = max(jitter * 10.0, 1e-10 * max(scale, 1e-12))
    raise np.linalg.LinAlgError("covariance not positive definite")


class GaussianHead:
    """Per-class Gaussian classifier on projected features (QDA or LDA)."""

    def __init__(self, n_features: int, n_classes: int, kind: str = "qda"):
        assert kind in ("qda", "lda")
        self.p = int(n_features)
        self.n_classes = int(n_classes)
        self.kind = kind
        self.stats = {c: ClassStats(self.p) for c in range(self.n_classes)}
        self.finalized = False

    def add_class(self, c: int, X: np.ndarray) -> None:
        assert 0 <= c < self.n_classes
        self.stats[c].add(X)

    def finalize(self) -> "GaussianHead":
        present = [c for c, st in self.stats.items() if st.n > 0]
        assert len(present) == self.n_classes, present
        self.mu = np.stack([self.stats[c].mean() for c in range(self.n_classes)])
        covs = []
        for c in range(self.n_classes):
            covs.append(self.stats[c].shrunk()[0])
        self.covs = np.stack(covs)
        n_tot = float(sum(self.stats[c].n for c in range(self.n_classes)))
        self.log_prior = np.array([np.log(self.stats[c].n / n_tot)
                                   for c in range(self.n_classes)])
        if self.kind == "lda":
            w = np.array([self.stats[c].n for c in range(self.n_classes)],
                         dtype=np.float64)
            w /= w.sum()
            pooled = np.tensordot(w, self.covs, axes=(0, 0))
            pooled = 0.5 * (pooled + pooled.T)
            self.L, self.logdet = _chol_logdet_solve(pooled)
        else:
            self.Ls, self.logdets = [], []
            for c in range(self.n_classes):
                L, ld = _chol_logdet_solve(self.covs[c])
                self.Ls.append(L)
                self.logdets.append(ld)
        self.finalized = True
        return self

    def logits(self, P: np.ndarray) -> np.ndarray:
        assert self.finalized
        P = np.asarray(P, dtype=np.float64)
        assert P.ndim == 2 and P.shape[1] == self.p
        out = np.empty((P.shape[0], self.n_classes), dtype=np.float64)
        for c in range(self.n_classes):
            diff = P - self.mu[c]
            if self.kind == "lda":
                z = np.linalg.solve(self.L, diff.T)
                maha = np.einsum("ij,ij->j", z, z)
                out[:, c] = -0.5 * (self.logdet + maha) + self.log_prior[c]
            else:
                z = np.linalg.solve(self.Ls[c], diff.T)
                maha = np.einsum("ij,ij->j", z, z)
                out[:, c] = -0.5 * (self.logdets[c] + maha) + self.log_prior[c]
        assert np.isfinite(out).all()
        return out


class PCAProjector:
    """Top-p PCA directions fitted on one block (task-0 fit rows)."""

    def __init__(self, n_components: int, device="cuda:0", seed: int = 0):
        self.p = int(n_components)
        self.device = device
        self.seed = int(seed)

    def fit(self, X) -> "PCAProjector":
        if not isinstance(X, torch.Tensor):
            X = torch.from_numpy(np.ascontiguousarray(X))
        A = X.to(self.device, torch.float32)
        n, d = A.shape
        assert self.p <= min(n, d)
        torch.manual_seed(self.seed)
        U, S, V = torch.pca_lowrank(A, q=min(self.p + 10, min(n, d)),
                                    center=True, niter=4)
        self.mean = A.mean(dim=0)
        self.V = V[:, :self.p].contiguous()
        self.S = S[:self.p].contiguous()
        assert torch.isfinite(self.V).all()
        return self

    def transform(self, X) -> np.ndarray:
        if not isinstance(X, torch.Tensor):
            X = torch.from_numpy(np.ascontiguousarray(X))
        out = []
        A = X.to(self.device, torch.float32)
        for i0 in range(0, A.shape[0], 8192):
            i1 = min(i0 + 8192, A.shape[0])
            out.append(((A[i0:i1] - self.mean) @ self.V).cpu())
        P = torch.cat(out).numpy().astype(np.float64)
        assert P.shape[1] == self.p and np.isfinite(P).all()
        return P
