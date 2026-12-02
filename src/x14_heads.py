"""Spec x14_nonlinear_heads: exemplar-free nonlinear per-class heads.

Every head is *per class*: its statistics are computed once, from that class's
fit rows, when the class arrives, and are never updated.  The head therefore
has no stored samples, is forgetting-free by construction, and does not use the
task identity at test time.

Heads
    H1  class-subspace residual: per class mean mu_c and the top-r PCA basis
        U_c of the centred projected features; score = -||(I-U_c U_c^T)(z-mu_c)||^2,
        predict argmax.  ("analytic autoencoder"; no stored samples.)
    H1k same on a ReLU random-feature lift (M = 4096) of z.
    H2  per-class prototypes: seeded k-means++ centroids; score = -nearest
        distance.  Variants: Euclidean, cosine (normalised), Mahalanobis
        (whitened by a shared pooled covariance fitted on task-0 rows).
    H3  per-class Gaussian mixture: diagonal or Ledoit-Wolf-shrunk full
        covariance, K components, deterministic EM (k-means++ init).
    H4  QDA / LDA with Ledoit-Wolf shrinkage (x13 N5 reference).
    H5  score fusion: z-scored best head score + ridge-lift-20k logits, weights
        chosen on VAL only.

Features come from the x12/x13 caches by import (``src.featcache`` x4q3 and
``src.x13_probe`` N1 base ppv+max).  Standardisation uses task-0 fit rows only;
the projection P is either PCA fitted on task-0 rows or a data-free Gaussian
random projection.

CLI
    uv run --project gpu python -m src.x14_heads --mode sweep \\
        --dataset grabmyo --features x4q3 --proj pca --p 128,256,512 --gpu 0
    uv run --project gpu python -m src.x14_heads --mode incremental \\
        --dataset grabmyo --features x4q3 --proj pca --head h1 --r 8 --gpu 0

``--mode report`` rewrites experiments/reports/x14_report.md (<= 40 lines).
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
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np

from src import featcache
from src import gpu_ridge as gr
from src import x2_probe as x2
from src import x13_heads as xh
from src.tscil_data import (DATASETS, class_order, preset_order, task_classes)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_ID = "x14_nonlinear_heads"
REPORT = REPO_ROOT / "experiments" / "reports" / "x14_report.md"
REPORT_LOCK = REPO_ROOT / "experiments" / "reports" / ".x14_report.lock"
RESULTS_DIR = REPO_ROOT / "results"

LAMBDA_GRID = np.logspace(-6, 7, 27)
LIFT_M = 20_000
H1K_M = 4096
P_GRID = (128, 256, 512)
R_GRID = (8, 16, 32, 64)
K_GRID = (8, 32, 64)
GMM_K_GRID = (4, 16)
FEATURES = ("x4q3", "x13base")
SPLITS = ("fit", "val", "test")
EPS = 1e-10


# --------------------------------------------------------------------------- #
# small numeric helpers
# --------------------------------------------------------------------------- #
def accuracy(pred, target) -> float:
    pred = np.asarray(pred).reshape(-1)
    target = np.asarray(target).reshape(-1)
    assert pred.shape == target.shape and pred.size > 0
    return float(np.mean(pred == target) * 100.0)


def macro_accuracy(pred, target) -> float:
    pred = np.asarray(pred).reshape(-1)
    target = np.asarray(target).reshape(-1)
    return float(np.mean([np.mean(pred[target == c] == c)
                          for c in np.unique(target)]) * 100.0)


def fit_standardizer(X: np.ndarray):
    """Mean/std of one block (used only for task-0 fit rows by the callers)."""
    X = np.asarray(X, dtype=np.float64)
    assert X.ndim == 2 and X.shape[0] > 1
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    assert np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()
    return mean.astype(np.float32), std.astype(np.float32)


def apply_standardizer(X: np.ndarray, mean, std, chunk: int = 8192) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    out = np.empty_like(X, dtype=np.float32)
    for i in range(0, X.shape[0], chunk):
        j = min(i + chunk, X.shape[0])
        out[i:j] = (X[i:j] - mean) / std
    assert np.isfinite(out).all()
    return out


def lift_blocks(Zf, Zv, Zt, task0_rows, R, chunk: int = 4096,
                device=None):
    """relu(Z R), standardised with task-0 lift statistics; (Lf, Lv, Lt, m, s)."""
    def _lift(Z):
        Z = np.asarray(Z, dtype=np.float32)
        out = np.empty((Z.shape[0], R.shape[1]), dtype=np.float32)
        if device is not None and str(device) != "cpu":
            import torch

            W = torch.from_numpy(np.ascontiguousarray(R)).to(device)
            for i in range(0, Z.shape[0], chunk):
                j = min(i + chunk, Z.shape[0])
                A = torch.from_numpy(np.ascontiguousarray(Z[i:j])).to(device)
                out[i:j] = torch.relu(A @ W).cpu().numpy()
            del W
        else:
            for i in range(0, Z.shape[0], chunk):
                j = min(i + chunk, Z.shape[0])
                out[i:j] = np.maximum(Z[i:j] @ R, 0.0)
        return out

    L0 = _lift(Zf[task0_rows])
    mean, std = fit_standardizer(L0)
    del L0
    out = [apply_standardizer(_lift(Z), mean, std) for Z in (Zf, Zv, Zt)]
    assert out[0].shape[1] == R.shape[1]
    return out[0], out[1], out[2], mean, std


class AdditiveStats:
    """Additive per-class moments (order-invariant; batch or chunked adds)."""

    def __init__(self, n_features: int):
        self.p = int(n_features)
        self.n = 0
        self.sx = np.zeros(self.p, dtype=np.float64)
        self.sxx = np.zeros((self.p, self.p), dtype=np.float64)

    def add(self, X: np.ndarray) -> "AdditiveStats":
        X = np.asarray(X, dtype=np.float64)
        assert X.ndim == 2 and X.shape[1] == self.p and X.shape[0] > 0
        assert np.isfinite(X).all()
        self.n += int(X.shape[0])
        self.sx += X.sum(axis=0)
        self.sxx += X.T @ X
        return self

    @property
    def mean(self) -> np.ndarray:
        assert self.n > 0
        return self.sx / float(self.n)

    @property
    def cov(self) -> np.ndarray:
        m = self.mean
        return self.sxx / float(self.n) - np.outer(m, m)


def _top_basis(X: np.ndarray, r: int, device=None):
    """Per-class mean and top-r PCA basis of centred rows (exact eigh)."""
    X = np.asarray(X, dtype=np.float64)
    n, p = X.shape
    assert n > 1
    mu = X.mean(axis=0)
    Xc = X - mu
    cov = (Xc.T @ Xc) / float(n)
    r = int(min(r, p))
    if device is not None and str(device) != "cpu" and p > 1024:
        import torch

        A = torch.from_numpy(cov.astype(np.float32)).to(device)
        _, U = torch.linalg.eigh(A)
        U = torch.flip(U, dims=[1])[:, :r].cpu().numpy()
    else:
        _, U = np.linalg.eigh(cov.astype(np.float64))
        U = U[:, ::-1][:, :r]
    assert U.shape == (p, r) and np.isfinite(U).all()
    return mu, U


# --------------------------------------------------------------------------- #
# H1: class-subspace residual
# --------------------------------------------------------------------------- #
class SubspaceHead:
    """Per class: mean + top-r PCA basis; score = -subspace residual."""

    def __init__(self, n_classes: int, r: int, device=None):
        self.n_classes = int(n_classes)
        self.r = int(r)
        self.device = device
        self.mu: list = [None] * self.n_classes
        self.U: list = [None] * self.n_classes
        self.fitted: list = []

    def fit_class(self, c: int, X: np.ndarray) -> None:
        assert 0 <= c < self.n_classes
        mu, U = _top_basis(X, self.r, device=self.device)
        self.mu[c], self.U[c] = mu, U
        if c not in self.fitted:
            self.fitted.append(c)
            self.fitted.sort()

    def residuals(self, X: np.ndarray, chunk: int = 2048) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        out = np.zeros((X.shape[0], len(self.fitted)), dtype=np.float64)
        for j, c in enumerate(self.fitted):
            mu, U = self.mu[c], self.U[c]
            for i in range(0, X.shape[0], chunk):
                D = X[i:i + chunk] - mu
                tot = np.einsum("ij,ij->i", D, D)
                DU = D @ U
                prj = np.einsum("ij,ij->i", DU, DU)
                out[i:i + chunk, j] = np.maximum(tot - prj, 0.0)
        assert np.isfinite(out).all()
        return out

    def scores(self, X: np.ndarray) -> np.ndarray:
        return -self.residuals(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.fitted)[self.scores(X).argmax(axis=1)]

    def state_bytes(self) -> int:
        total = 0
        for c in self.fitted:
            total += self.mu[c].size + self.U[c].size
        return int(total * 4)


class LiftSubspaceHead(SubspaceHead):
    """H1k: H1 on a ReLU random-feature lift (M = 4096) of z."""

    def __init__(self, n_classes: int, r: int, m: int = H1K_M, seed: int = 0,
                 device=None):
        super().__init__(n_classes, r, device=device)
        self.m = int(m)
        self.seed = int(seed)
        self.W = None
        self.lift_mean = None
        self.lift_std = None

    def fit_global(self, X_task0: np.ndarray) -> None:
        X = np.asarray(X_task0, dtype=np.float32)
        self.d = int(X.shape[1])
        self.W = np.asarray(x2.random_projection(self.d, self.m, self.seed),
                            dtype=np.float32)
        assert self.W.shape == (self.d, self.m)
        if self.device is not None and str(self.device) != "cpu":
            import torch

            W = torch.from_numpy(np.ascontiguousarray(self.W)).to(self.device)
            L = torch.relu(torch.from_numpy(np.ascontiguousarray(X))
                           .to(self.device) @ W).cpu().numpy()
            del W
        else:
            L = np.maximum(X @ self.W, 0.0)
        self.lift_mean, self.lift_std = fit_standardizer(L)
        del L

    def _lift(self, X: np.ndarray, chunk: int = 4096) -> np.ndarray:
        assert self.W is not None
        X = np.asarray(X, dtype=np.float32)
        out = np.empty((X.shape[0], self.m), dtype=np.float32)
        if self.device is not None and str(self.device) != "cpu":
            import torch

            W = torch.from_numpy(np.ascontiguousarray(self.W)).to(self.device)
            for i in range(0, X.shape[0], chunk):
                j = min(i + chunk, X.shape[0])
                A = torch.from_numpy(np.ascontiguousarray(X[i:j])).to(self.device)
                out[i:j] = torch.relu(A @ W).cpu().numpy()
            del W
        else:
            for i in range(0, X.shape[0], chunk):
                j = min(i + chunk, X.shape[0])
                out[i:j] = np.maximum(X[i:j] @ self.W, 0.0)
        out = (out - self.lift_mean) / self.lift_std
        assert np.isfinite(out).all()
        return out

    def fit_class(self, c: int, X: np.ndarray) -> None:
        super().fit_class(c, self._lift(X))

    def residuals(self, X: np.ndarray, chunk: int = 2048) -> np.ndarray:
        return super().residuals(self._lift(X), chunk=chunk)

    def state_bytes(self) -> int:
        base = 0 if self.W is None else self.W.size \
            + self.lift_mean.size + self.lift_std.size
        return int((base + super().state_bytes() / 4) * 4)


# --------------------------------------------------------------------------- #
# H2: k-means prototypes
# --------------------------------------------------------------------------- #
def kmeans(X: np.ndarray, k: int, seed: int, max_iter: int = 100,
           tol: float = 1e-8):
    """Seeded k-means++ init + Lloyd; deterministic given the seed."""
    X = np.asarray(X, dtype=np.float64)
    n, p = X.shape
    k = int(min(k, n))
    rng = np.random.default_rng(int(seed))
    centers = np.empty((k, p), dtype=np.float64)
    centers[0] = X[rng.integers(n)]
    d2 = ((X - centers[0]) ** 2).sum(axis=1)
    for j in range(1, k):
        s = float(d2.sum())
        idx = int(rng.integers(n)) if s <= 0 else int(rng.choice(n, p=d2 / s))
        centers[j] = X[idx]
        d2 = np.minimum(d2, ((X - centers[j]) ** 2).sum(axis=1))
    labels = None
    inertia = 0.0
    for _ in range(int(max_iter)):
        d = (X * X).sum(axis=1)[:, None] - 2.0 * (X @ centers.T) \
            + (centers * centers).sum(axis=1)[None, :]
        new_labels = d.argmin(axis=1)
        if labels is not None and np.array_equal(new_labels, labels):
            break
        labels = new_labels
        mind = d[np.arange(n), labels]
        new_centers = centers.copy()
        for j in range(k):
            sel = labels == j
            if sel.any():
                new_centers[j] = X[sel].mean(axis=0)
            else:                       # deterministic: farthest point
                new_centers[j] = X[int(np.argmax(mind))]
        shift = float(np.abs(new_centers - centers).max())
        centers = new_centers
        if shift <= tol:
            break
    d = (X * X).sum(axis=1)[:, None] - 2.0 * (X @ centers.T) \
        + (centers * centers).sum(axis=1)[None, :]
    labels = d.argmin(axis=1)
    inertia = float(d[np.arange(n), labels].sum())
    assert centers.shape == (k, p) and labels.shape == (n,)
    return centers, labels, inertia


class PrototypeHead:
    """Per-class k-means centroids; score = -nearest distance."""

    def __init__(self, n_classes: int, kind: str, k: int, seed: int = 0):
        assert kind in ("euclid", "cosine", "mahal")
        self.n_classes = int(n_classes)
        self.kind = kind
        self.k = int(k)
        self.seed = int(seed)
        self.centers: list = [None] * self.n_classes
        self.fitted: list = []
        self.L = None               # shared whitening for Mahalanobis
        self.pooled = None

    def fit_global(self, X_task0: np.ndarray) -> None:
        """Shared pooled covariance from task-0 rows (Mahalanobis only)."""
        if self.kind != "mahal":
            return
        X = np.asarray(X_task0, dtype=np.float64)
        stats = xh.ClassStats(X.shape[1]).fit(X)
        cov, _ = stats.shrunk()
        cov = 0.5 * (cov + cov.T)
        self.pooled = cov
        try:
            self.L = np.linalg.cholesky(cov + 1e-6 * np.trace(cov)
                                        / cov.shape[0] * np.eye(cov.shape[0]))
        except np.linalg.LinAlgError:          # pragma: no cover
            self.L = np.linalg.cholesky(cov + 1e-3 * np.eye(cov.shape[0]))

    def _prepare(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if self.kind == "cosine":
            nrm = np.linalg.norm(X, axis=1, keepdims=True)
            return X / np.maximum(nrm, 1e-12)
        if self.kind == "mahal":
            assert self.L is not None, "call fit_global before fit_class"
            return np.linalg.solve(self.L, X.T).T
        return X

    def fit_class(self, c: int, X: np.ndarray) -> None:
        assert 0 <= c < self.n_classes
        Xp = self._prepare(X)
        centers, _, _ = kmeans(Xp, self.k, self.seed + c)
        self.centers[c] = centers
        if c not in self.fitted:
            self.fitted.append(c)
            self.fitted.sort()

    def _dist(self, Xp: np.ndarray, c: int, chunk: int = 2048):
        C = self.centers[c]
        out = np.empty(Xp.shape[0], dtype=np.float64)
        for i in range(0, Xp.shape[0], chunk):
            j = min(i + chunk, Xp.shape[0])
            B = Xp[i:j]
            if self.kind == "cosine":
                sim = B @ C.T
                out[i:j] = 1.0 - sim.max(axis=1)
            else:
                d = (B * B).sum(1)[:, None] - 2.0 * (B @ C.T) \
                    + (C * C).sum(1)[None, :]
                out[i:j] = np.maximum(d.min(axis=1), 0.0)
        return out

    def scores(self, X: np.ndarray) -> np.ndarray:
        Xp = self._prepare(X)
        out = np.empty((Xp.shape[0], len(self.fitted)), dtype=np.float64)
        for j, c in enumerate(self.fitted):
            out[:, j] = -self._dist(Xp, c)
        assert np.isfinite(out).all()
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.fitted)[self.scores(X).argmax(axis=1)]

    def state_bytes(self) -> int:
        total = sum(self.centers[c].size for c in self.fitted)
        if self.kind == "mahal" and self.pooled is not None:
            total += self.pooled.size
        return int(total * 4)


# --------------------------------------------------------------------------- #
# H3: per-class Gaussian mixture
# --------------------------------------------------------------------------- #
def _logsumexp(a: np.ndarray, axis: int = 1) -> np.ndarray:
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def _chol_logdet(cov: np.ndarray):
    p = cov.shape[0]
    scale = max(float(np.trace(cov)) / p, 1e-12)
    jitter = 0.0
    for _ in range(10):
        mat = cov + jitter * np.eye(p)
        try:
            L = np.linalg.cholesky(mat)
            return L, 2.0 * float(np.sum(np.log(np.diag(L))))
        except np.linalg.LinAlgError:
            jitter = max(jitter * 10.0, 1e-9 * scale)
    raise np.linalg.LinAlgError("GMM covariance not positive definite")


class GMMHead:
    """Per-class Gaussian mixture with LW-shrunk full or diagonal covariance."""

    def __init__(self, n_classes: int, kind: str, K: int, seed: int = 0,
                 max_iter: int = 20, tol: float = 5e-4, device=None):
        assert kind in ("diag", "full")
        self.n_classes = int(n_classes)
        self.kind = kind
        self.K = int(K)
        self.seed = int(seed)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.device = device
        self.weights: list = [None] * self.n_classes
        self.means: list = [None] * self.n_classes
        self.vars: list = [None] * self.n_classes
        self.chols: list = [None] * self.n_classes
        self.logdets: list = [None] * self.n_classes
        self.fitted: list = []
        self.ll: list = [None] * self.n_classes
        self._gpu: dict = {}

    def _component_logpdf(self, X, weights, means, covs):
        n, p = X.shape
        if self.kind == "diag":
            inv = 1.0 / covs                      # (K, p)
            logdet = np.sum(np.log(covs), axis=1)  # (K,)
            A = (X * X) @ inv.T
            B = X @ (means * inv).T
            quad = np.sum(means * means * inv, axis=1)
            maha = A - 2.0 * B + quad[None, :]
            lp = np.log(np.maximum(weights, 1e-300))[None, :] \
                - 0.5 * (logdet[None, :] + maha)
            assert np.isfinite(lp).all()
            return lp
        lp = np.empty((n, self.K), dtype=np.float64)
        for k in range(self.K):
            diff = X - means[k]
            L, logdet = _chol_logdet(covs[k])
            z = np.linalg.solve(L, diff.T)
            maha = np.einsum("ij,ij->j", z, z)
            lp[:, k] = np.log(max(float(weights[k]), 1e-300)) \
                - 0.5 * (logdet + maha)
        assert np.isfinite(lp).all()
        return lp

    def _m_step(self, X, resp):
        n, p = X.shape
        nk = resp.sum(axis=0)
        nk = np.maximum(nk, 1e-9)
        weights = nk / float(n)
        means = (resp.T @ X) / nk[:, None]
        if self.kind == "diag":
            sx2 = resp.T @ (X * X)
            var = sx2 / nk[:, None] - means * means
            floor = np.maximum(var.max(axis=1) * 1e-8, 1e-10)[:, None]
            return weights, means, np.maximum(var, floor)
        n2 = np.einsum("ij,ij->i", X, X)
        covs = []
        for k in range(self.K):
            diff = X - means[k]
            w = resp[:, k]
            sxx = (w[:, None] * diff).T @ diff
            cov = sxx / nk[k]
            sxx_abs = (w[:, None] * X).T @ X
            s4 = float(np.sum(w * n2 * n2))
            v3 = (w * n2) @ X
            shrink = xh._ledoit_wolf_from_moments(
                float(nk[k]), means[k], cov, s4, v3, sxx_abs)
            mu = float(np.trace(cov)) / p
            cov = (1.0 - shrink) * cov + shrink * mu * np.eye(p)
            cov = 0.5 * (cov + cov.T)
            tr = float(np.trace(cov)) / p
            cov = cov + max(1e-8 * tr, 1e-10) * np.eye(p)
            covs.append(cov)
        return weights, means, covs

    def fit_class(self, c: int, X: np.ndarray) -> None:
        if self.device is not None and str(self.device) != "cpu":
            self._fit_class_gpu(c, np.asarray(X, dtype=np.float64))
            return
        self._fit_class_np(c, np.asarray(X, dtype=np.float64))

    # -------------------------- GPU EM (torch) -------------------------- #
    @staticmethod
    def _chol_gpu(cov):
        import torch

        p = cov.shape[0]
        eye = torch.eye(p, device=cov.device, dtype=cov.dtype)
        scale = torch.diagonal(cov).mean().clamp(min=1e-12)
        jitter = torch.zeros((), device=cov.device)
        for _ in range(8):
            try:
                L = torch.linalg.cholesky(cov + jitter * eye)
                if bool(torch.isfinite(L).all()):
                    return L
            except Exception:                     # noqa: BLE001
                pass
            jitter = torch.clamp(jitter * 10.0, min=1e-8 * scale)
        raise np.linalg.LinAlgError("GPU Cholesky failed")

    @staticmethod
    def _lw_gpu(nk, mean, cov, sxx, s4, v3):
        import torch

        p = mean.numel()
        m2 = (mean * mean).sum()
        tr = torch.diagonal(sxx).sum()
        msm = mean @ sxx @ mean
        s4c = (s4 - 4.0 * (mean * v3).sum() + 2.0 * m2 * tr
               + 4.0 * msm - 3.0 * nk * m2 * m2).clamp(min=0.0)
        delta_ = (cov * cov).sum()
        mu = torch.diagonal(cov).mean()
        beta = (s4c / nk - delta_) / (p * nk)
        delta = (delta_ - p * mu * mu) / p
        if float(delta) <= 0.0:
            return torch.zeros((), device=cov.device, dtype=cov.dtype)
        return (beta / delta).clamp(0.0, 1.0)

    def _logpdf_gpu(self, X, weights, means, covs):
        import torch

        n, p = X.shape
        if self.kind == "diag":
            inv = 1.0 / covs
            logdet = torch.log(covs).sum(1)
            A = (X * X) @ inv.T
            B = X @ (means * inv).T
            quad = (means * means * inv).sum(1)
            return torch.log(weights.clamp(min=1e-30))[None, :] \
                - 0.5 * (logdet[None, :] + A - 2.0 * B + quad[None, :])
        lp = torch.empty((n, self.K), device=X.device, dtype=X.dtype)
        for k in range(self.K):
            L = self._chol_gpu(covs[k])
            diff = X - means[k]
            z = torch.linalg.solve_triangular(L, diff.T, upper=False)
            maha = (z * z).sum(0)
            logdet = 2.0 * torch.log(torch.diagonal(L)).sum()
            lp[:, k] = torch.log(weights[k].clamp(min=1e-30)) \
                - 0.5 * (logdet + maha)
        return lp

    def _fit_class_gpu(self, c: int, X: np.ndarray) -> None:
        import torch

        dev = self.device
        Xg = torch.from_numpy(np.ascontiguousarray(X)).to(dev, torch.float32)
        n, p = Xg.shape
        assert n > self.K
        centers, labels, _ = kmeans(X, self.K, self.seed + 1000 * c)
        means = torch.from_numpy(centers.astype(np.float32)).to(dev)
        resp = torch.zeros((n, self.K), device=dev)
        resp[torch.arange(n, device=dev),
             torch.from_numpy(labels).to(dev)] = 1.0
        stats = AdditiveStats(p).add(X)
        cov0 = 0.5 * (stats.cov + stats.cov.T)
        eye = torch.eye(p, device=dev)
        if self.kind == "diag":
            v0 = torch.from_numpy(
                np.maximum(np.diag(cov0).copy(), 1e-8).astype(np.float32)).to(dev)
            covs = v0.unsqueeze(0).repeat(self.K, 1)
        else:
            tr0 = float(np.trace(cov0)) / p
            c0 = torch.from_numpy(
                (cov0 + max(1e-6 * tr0, 1e-10) * np.eye(p)).astype(np.float32)
            ).to(dev)
            covs = [c0.clone() for _ in range(self.K)]
        weights = torch.full((self.K,), 1.0 / self.K, device=dev)
        n2 = (Xg * Xg).sum(1)
        ll = -np.inf
        for it in range(self.max_iter):
            lp = self._logpdf_gpu(Xg, weights, means, covs)
            cur_ll = float(torch.logsumexp(lp, dim=1).mean())
            m = lp.max(dim=1, keepdim=True).values
            resp = torch.exp(lp - m)
            resp /= resp.sum(dim=1, keepdim=True)
            nk = resp.sum(0).clamp(min=1e-9)
            weights = nk / float(n)
            means = (resp.T @ Xg) / nk[:, None]
            if self.kind == "diag":
                sx2 = resp.T @ (Xg * Xg)
                var = sx2 / nk[:, None] - means * means
                floor = torch.clamp(var.max(1).values * 1e-8, min=1e-10)[:, None]
                covs = torch.clamp(var, min=floor)
            else:
                new = []
                for k in range(self.K):
                    w = resp[:, k]
                    diff = Xg - means[k]
                    sxx = (w[:, None] * diff).T @ diff
                    sxx_abs = (w[:, None] * Xg).T @ Xg
                    s4 = (w * n2 * n2).sum()
                    v3 = (w * n2) @ Xg
                    cov = sxx / nk[k]
                    s = self._lw_gpu(nk[k], means[k], cov, sxx_abs, s4, v3)
                    mu = torch.diagonal(cov).mean()
                    cov = (1.0 - s) * cov + s * mu * eye
                    cov = 0.5 * (cov + cov.T)
                    tr = torch.diagonal(cov).mean()
                    new.append(cov + torch.clamp(1e-8 * tr, min=1e-10) * eye)
                covs = new
            if it > 2 and cur_ll - ll < self.tol:
                break
            ll = cur_ll
        self.weights[c] = weights.detach().cpu().numpy().astype(np.float64)
        self.means[c] = means.detach().cpu().numpy().astype(np.float64)
        gp = {"weights": weights.detach().clone(),
              "means": means.detach().clone()}
        if self.kind == "diag":
            self.vars[c] = covs.detach().cpu().numpy().astype(np.float64)
            self.chols[c] = None
            self.logdets[c] = np.log(np.maximum(self.vars[c], 1e-300)).sum(1)
            gp["covs"] = covs.detach().clone()
        else:
            Ls = [self._chol_gpu(cov) for cov in covs]
            self.vars[c] = None
            self.chols[c] = None
            self.logdets[c] = np.array(
                [float(2.0 * torch.log(torch.diagonal(L)).sum())
                 for L in Ls])
            gp["chols"] = torch.stack(Ls).detach()
        self._gpu[c] = gp
        self.ll[c] = ll
        if c not in self.fitted:
            self.fitted.append(c)
            self.fitted.sort()

    def _fit_class_np(self, c: int, X: np.ndarray) -> None:
        assert 0 <= c < self.n_classes
        n, p = X.shape
        assert n > self.K
        centers, labels, _ = kmeans(X, self.K, self.seed + 1000 * c)
        resp = np.zeros((n, self.K), dtype=np.float64)
        resp[np.arange(n), labels] = 1.0
        # deterministic init from the (global) class covariance
        stats = AdditiveStats(p).add(X)
        cov0 = 0.5 * (stats.cov + stats.cov.T)
        if self.kind == "diag":
            v0 = np.maximum(np.diag(cov0).copy(), 1e-8)
            covs = np.tile(v0, (self.K, 1))
        else:
            tr = float(np.trace(cov0)) / p
            covs = [cov0 + max(1e-6 * tr, 1e-10) * np.eye(p)
                    for _ in range(self.K)]
        weights = np.full(self.K, 1.0 / self.K)
        means = centers.copy()
        ll = -np.inf
        for it in range(self.max_iter):
            lp = self._component_logpdf(X, weights, means, covs)
            cur_ll = float(_logsumexp(lp).mean())
            m = lp.max(axis=1, keepdims=True)
            resp = np.exp(lp - m)
            resp /= resp.sum(axis=1, keepdims=True)
            weights, means, covs = self._m_step(X, resp)
            if it > 2 and cur_ll - ll < self.tol:
                break
            ll = cur_ll
        self.weights[c] = weights
        self.means[c] = means
        if self.kind == "diag":
            self.vars[c] = np.stack(covs)
            self.chols[c] = None
            self.logdets[c] = np.array(
                [float(np.sum(np.log(v))) for v in covs])
        else:
            self.vars[c] = None
            Ls, lds = [], []
            for cov in covs:
                L, ld = _chol_logdet(cov)
                Ls.append(L)
                lds.append(ld)
            self.chols[c] = np.stack(Ls)
            self.logdets[c] = np.array(lds)
        self.ll[c] = ll
        if c not in self.fitted:
            self.fitted.append(c)
            self.fitted.sort()

    def _class_loglik(self, X: np.ndarray, c: int, chunk: int = 2048):
        if self.kind == "diag":
            inv = 1.0 / self.vars[c]               # (K, p)
            means = self.means[c]
            A = (X * X) @ inv.T
            B = X @ (means * inv).T
            quad = np.sum(means * means * inv, axis=1)
            lp = np.log(np.maximum(self.weights[c], 1e-300))[None, :] \
                - 0.5 * (self.logdets[c][None, :] + A - 2.0 * B
                         + quad[None, :])
            return _logsumexp(lp)
        out = np.empty(X.shape[0], dtype=np.float64)
        for i in range(0, X.shape[0], chunk):
            j = min(i + chunk, X.shape[0])
            B = X[i:j]
            lp = np.empty((j - i, self.K), dtype=np.float64)
            for k in range(self.K):
                diff = B - self.means[c][k]
                z = np.linalg.solve(self.chols[c][k], diff.T)
                maha = np.einsum("ij,ij->j", z, z)
                lp[:, k] = np.log(max(float(self.weights[c][k]), 1e-300)) \
                    - 0.5 * (self.logdets[c][k] + maha)
            out[i:j] = _logsumexp(lp)
        return out

    def _scores_gpu(self, X: np.ndarray) -> np.ndarray:
        import torch

        dev = self.device
        Xg = torch.from_numpy(np.ascontiguousarray(X)).to(dev, torch.float32)
        out = np.empty((Xg.shape[0], len(self.fitted)), dtype=np.float64)
        for j, c in enumerate(self.fitted):
            gp = self._gpu[c]
            if self.kind == "diag":
                inv = 1.0 / gp["covs"]
                means = gp["means"]
                logdet = torch.log(gp["covs"]).sum(1)
                A = (Xg * Xg) @ inv.T
                B = Xg @ (means * inv).T
                quad = (means * means * inv).sum(1)
                lp = torch.log(gp["weights"].clamp(min=1e-30))[None, :] \
                    - 0.5 * (logdet[None, :] + A - 2.0 * B + quad[None, :])
            else:
                lp = torch.empty((Xg.shape[0], self.K), device=dev,
                                 dtype=torch.float32)
                for k in range(self.K):
                    L = gp["chols"][k]
                    diff = Xg - gp["means"][k]
                    z = torch.linalg.solve_triangular(L, diff.T, upper=False)
                    maha = (z * z).sum(0)
                    lp[:, k] = torch.log(gp["weights"][k].clamp(min=1e-30)) \
                        - 0.5 * (float(self.logdets[c][k]) + maha)
            out[:, j] = torch.logsumexp(lp, dim=1).cpu().numpy()
        return out

    def scores(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if self.device is not None and str(self.device) != "cpu" and self._gpu:
            out = self._scores_gpu(X)
        else:
            out = np.empty((X.shape[0], len(self.fitted)), dtype=np.float64)
            for j, c in enumerate(self.fitted):
                out[:, j] = self._class_loglik(X, c)
        assert np.isfinite(out).all()
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.fitted)[self.scores(X).argmax(axis=1)]

    def state_bytes(self) -> int:
        total = 0
        for c in self.fitted:
            total += self.weights[c].size + self.means[c].size
            if self.kind == "diag":
                total += self.vars[c].size
            elif self.chols[c] is not None:
                total += self.chols[c].size
            else:
                total += int(self._gpu[c]["chols"].numel())
        return int(total * 4)


# --------------------------------------------------------------------------- #
# H4: QDA / LDA with Ledoit-Wolf shrinkage (x13 N5 reference)
# --------------------------------------------------------------------------- #
class QDAHead:
    """Per-class LW covariance; QDA or LDA; log prior = log class frequency."""

    def __init__(self, n_classes: int, kind: str = "qda"):
        assert kind in ("qda", "lda")
        self.n_classes = int(n_classes)
        self.kind = kind
        self.mu: list = [None] * self.n_classes
        self.covs: list = [None] * self.n_classes
        self.counts: list = [0] * self.n_classes
        self.fitted: list = []
        self._cache_key = None
        self._chol = None

    def fit_class(self, c: int, X: np.ndarray) -> None:
        X = np.asarray(X, dtype=np.float64)
        st = xh.ClassStats(X.shape[1]).fit(X)
        cov, _ = st.shrunk()
        self.mu[c] = st.mean()
        self.covs[c] = 0.5 * (cov + cov.T)
        self.counts[c] = int(st.n)
        if c not in self.fitted:
            self.fitted.append(c)
            self.fitted.sort()
        self._cache_key = None

    def _prepare(self):
        key = tuple(self.fitted)
        if self._cache_key == key:
            return
        n_tot = float(sum(self.counts[c] for c in self.fitted))
        self._prior = np.array([np.log(self.counts[c] / n_tot)
                                for c in self.fitted])
        if self.kind == "lda":
            w = np.array([self.counts[c] for c in self.fitted], dtype=np.float64)
            w /= w.sum()
            pooled = np.tensordot(w, np.stack([self.covs[c] for c in self.fitted]),
                                  axes=(0, 0))
            pooled = 0.5 * (pooled + pooled.T)
            self._chol = [(_chol_logdet(pooled))]
        else:
            self._chol = [_chol_logdet(self.covs[c]) for c in self.fitted]
        self._cache_key = key

    def scores(self, X: np.ndarray) -> np.ndarray:
        self._prepare()
        X = np.asarray(X, dtype=np.float64)
        out = np.empty((X.shape[0], len(self.fitted)), dtype=np.float64)
        for j, c in enumerate(self.fitted):
            diff = X - self.mu[c]
            L, logdet = self._chol[0] if self.kind == "lda" \
                else self._chol[j]
            z = np.linalg.solve(L, diff.T)
            maha = np.einsum("ij,ij->j", z, z)
            out[:, j] = -0.5 * (logdet + maha) + self._prior[j]
        assert np.isfinite(out).all()
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.fitted)[self.scores(X).argmax(axis=1)]

    def state_bytes(self) -> int:
        total = sum(self.mu[c].size + self.covs[c].size for c in self.fitted)
        return int(total * 4)


# --------------------------------------------------------------------------- #
# projections
# --------------------------------------------------------------------------- #
class Projector:
    """PCA fitted on task-0 rows, or a data-free Gaussian random projection."""

    def __init__(self, kind: str, p: int, seed: int = 0, device="cpu"):
        assert kind in ("pca", "rnd")
        self.kind = kind
        self.p = int(p)
        self.seed = int(seed)
        self.device = device
        self.V = None
        self.mean = None

    def fit(self, X_task0: np.ndarray) -> "Projector":
        X = np.asarray(X_task0, dtype=np.float32)
        assert X.ndim == 2 and X.shape[0] > 1
        self.d = int(X.shape[1])
        if self.kind == "pca":
            proj = xh.PCAProjector(self.p, device=self.device, seed=self.seed)
            proj.fit(np.ascontiguousarray(X))
            self._pca = proj
            self.V = proj.V.detach().cpu().numpy().astype(np.float32)
            self.mean = proj.mean.detach().cpu().numpy().astype(np.float32)
        else:
            self._pca = None
            self.V = np.asarray(x2.random_projection(self.d, self.p, self.seed),
                                dtype=np.float32)
            self.mean = None
        assert self.V.shape == (self.d, self.p)
        return self

    def transform(self, X: np.ndarray, chunk: int = 8192) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        out = np.empty((X.shape[0], self.p), dtype=np.float32)
        for i in range(0, X.shape[0], chunk):
            j = min(i + chunk, X.shape[0])
            B = X[i:j]
            if self.mean is not None:
                B = B - self.mean
            out[i:j] = B @ self.V
        assert np.isfinite(out).all()
        return out

    def state_bytes(self) -> int:
        return int(self.V.size * 4)


# --------------------------------------------------------------------------- #
# H5: score fusion
# --------------------------------------------------------------------------- #
def _to_np(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _zscore(val: np.ndarray, test: np.ndarray):
    val = _to_np(val)
    test = _to_np(test)
    mu = float(val.mean())
    sd = float(val.std())
    if sd < 1e-12:
        sd = 1.0
    return (val - mu) / sd, (test - mu) / sd


def fuse_scores(h_val, h_test, lift_val, lift_test, y_val, y_tst,
                w_grid=None) -> dict:
    """z-scored head score + z-scored lift logits; weight picked on VAL."""
    if w_grid is None:
        w_grid = np.linspace(0.0, 1.0, 11)
    zhv, zht = _zscore(np.asarray(h_val), np.asarray(h_test))
    best = None
    for li, lv in enumerate(lift_val):
        zlv, zlt = _zscore(lv, lift_test[li])
        for w in w_grid:
            f = float(w) * zhv + (1.0 - float(w)) * zlv
            acc = accuracy(f.argmax(axis=1), y_val)
            if best is None or acc > best["val_acc"]:
                best = {"val_acc": float(acc), "w": float(w), "lambda_idx": li,
                        "test_scores": float(w) * zht
                        + (1.0 - float(w)) * zlt}
    pred = best["test_scores"].argmax(axis=1)
    return {"val_acc": best["val_acc"], "test_acc": accuracy(pred, y_tst),
            "macro_test": macro_accuracy(pred, y_tst),
            "w": best["w"], "lambda_idx": int(best["lambda_idx"])}


# --------------------------------------------------------------------------- #
# feature loading (x12 / x13 caches by import)
# --------------------------------------------------------------------------- #
def make_cfg(dry: bool = False, force: bool = False, threads: int = 8,
             cache_root: str | Path | None = None) -> dict:
    import aeon

    return {"dry_run": bool(dry), "force": bool(force),
            "threads": int(threads),
            "cache_root": str(Path(cache_root or REPO_ROOT / "cache").resolve()),
            "scale": dict(featcache.SCALE_DRY if dry else featcache.SCALE_FULL),
            "aeon_version": getattr(aeon, "__version__", "unknown")}


def load_features(feature: str, dataset: str, cfg: dict, device=None,
                  seed: int = 0):
    """(blocks, (Pf, Pv, Pt), meta) from the x12/x13 feature cache."""
    assert feature in FEATURES, feature
    dry = bool(cfg["dry_run"])
    blocks = featcache.dev_split(dataset, seed, dry)
    if feature == "x4q3":
        Pf, Pv, Pt, meta = featcache.load_or_build(
            "x4q3", dataset, seed, cfg, blocks=blocks)
        return blocks, (Pf, Pv, Pt), {**meta, "features": "x4q3"}
    from src import x13_probe

    n_kernels = 1000 if dry else 10_000
    hit = x13_probe.load_cached("base", dataset, seed, dry, cfg["cache_root"],
                                blocks, n_kernels)
    if hit is None:
        if device is None:
            raise RuntimeError("x13base cache missing and no GPU device given")
        cache, meta = x13_probe.build_cached(
            "base", dataset, seed, dry, cfg["cache_root"], blocks, n_kernels,
            device, batch=64)
    else:
        cache, meta = hit
    Phi = tuple(np.hstack([cache[b][s] for b in ("ppv", "max")])
                for s in SPLITS) + ({"features": "x13base_ppv+max",
                                     **meta},)
    return blocks, Phi[:3], Phi[3]


def task0_mask(y_fit: np.ndarray, dataset: str, order=None) -> np.ndarray:
    order = preset_order(dataset) if order is None else list(order)
    first = task_classes(dataset, order, "all")[0]
    return np.isin(y_fit, first)


# --------------------------------------------------------------------------- #
# head factory
# --------------------------------------------------------------------------- #
def make_head(spec: dict, n_classes: int, device=None):
    kind = spec["kind"]
    if kind == "h1":
        return SubspaceHead(n_classes, int(spec["r"]), device=device)
    if kind == "h1k":
        return LiftSubspaceHead(n_classes, int(spec["r"]),
                                m=int(spec.get("M", H1K_M)),
                                seed=int(spec.get("seed", 0)), device=device)
    if kind == "h2":
        return PrototypeHead(n_classes, spec["variant"], int(spec["k"]),
                             seed=int(spec.get("seed", 0)))
    if kind == "h3":
        return GMMHead(n_classes, spec["cov"], int(spec["K"]),
                       seed=int(spec.get("seed", 0)),
                       max_iter=int(spec.get("max_iter", 20)),
                       device=device)
    if kind == "h4":
        return QDAHead(n_classes, spec["variant"])
    raise ValueError(kind)


def head_tag(spec: dict) -> str:
    if spec.get("_tag") == "h1k" or spec["kind"] == "h1k":
        return f"H1k-r{spec['r']}"
    if spec["kind"] == "h1":
        return f"H1-r{spec['r']}"
    if spec["kind"] == "h2":
        return f"H2-{spec['variant']}-k{spec['k']}"
    if spec["kind"] == "h3":
        return f"H3-{spec['cov']}-K{spec['K']}"
    if spec["kind"] == "h4":
        return spec["variant"].upper()
    if spec["kind"] == "h5":
        return "H5-fuse"
    return spec["kind"]


def _fit_and_eval(head, Zf, Zv, Zt, y, n_classes, spec):
    """fit every class once, then score; returns metrics + scores."""
    t0 = time.perf_counter()
    if spec["kind"] in ("h1k", "h2") and hasattr(head, "fit_global"):
        rows = spec.get("_task0_rows")
        head.fit_global(Zf[rows])
    for c in range(n_classes):
        sel = y["fit"] == c
        assert sel.sum() > 2, (c, sel.sum())
        head.fit_class(c, Zf[sel])
    sv = head.scores(Zv)
    st = head.scores(Zt)
    fit_sec = time.perf_counter() - t0
    pred_v = np.asarray(head.fitted)[sv.argmax(axis=1)]
    pred_t = np.asarray(head.fitted)[st.argmax(axis=1)]
    return {"val_acc": accuracy(pred_v, y["val"]),
            "test_acc": accuracy(pred_t, y["test"]),
            "macro_test": macro_accuracy(pred_t, y["test"]),
            "scores_val": sv, "scores_test": st,
            "state_bytes": int(head.state_bytes()),
            "time_sec": float(fit_sec)}


# --------------------------------------------------------------------------- #
# offline sweep
# --------------------------------------------------------------------------- #
FAMILIES = ("h1", "h1k", "h2e", "h2c", "h2m", "h3d", "h3f", "h4q", "h4l")


def spec_grid(family: str, seed: int = 0):
    """Hyperparameter grid of one family (selected on VAL later)."""
    if family == "h1":
        return [{"kind": "h1", "r": r} for r in R_GRID]
    if family == "h1k":
        return [{"kind": "h1k", "r": r, "M": H1K_M, "seed": 100 + seed}
                for r in R_GRID]
    if family == "h2e":
        return [{"kind": "h2", "variant": "euclid", "k": k, "seed": seed}
                for k in K_GRID]
    if family == "h2c":
        return [{"kind": "h2", "variant": "cosine", "k": k, "seed": seed}
                for k in K_GRID]
    if family == "h2m":
        return [{"kind": "h2", "variant": "mahal", "k": k, "seed": seed}
                for k in K_GRID]
    if family == "h3d":
        return [{"kind": "h3", "cov": "diag", "K": K, "seed": seed,
                 "max_iter": 15} for K in GMM_K_GRID]
    if family == "h3f":
        return [{"kind": "h3", "cov": "full", "K": K, "seed": seed,
                 "max_iter": 10} for K in GMM_K_GRID]
    if family == "h4q":
        return [{"kind": "h4", "variant": "qda"}]
    if family == "h4l":
        return [{"kind": "h4", "variant": "lda"}]
    raise ValueError(family)


def _select(best, cand):
    if best is None or cand["val_acc"] > best["val_acc"] + 1e-12:
        return cand
    if abs(cand["val_acc"] - best["val_acc"]) <= 1e-12:
        # deterministic tie-break: smaller p, then smaller hyper
        ck = (cand["p"], json.dumps({k: v for k, v in cand["spec"].items()
                                     if not k.startswith("_")},
                                    sort_keys=True, default=str))
        bk = (best["p"], json.dumps({k: v for k, v in best["spec"].items()
                                     if not k.startswith("_")},
                                    sort_keys=True, default=str))
        if ck < bk:
            return cand
    return best


def run_sweep(args) -> list[dict]:
    from src import x13_probe

    device, ginfo = x13_probe.select_device(args.gpu)
    print(f"[x14] sweep {args.dataset}/{args.features}/{args.proj} "
          f"cuda={args.gpu} smi={ginfo['smi_index']} "
          f"{ginfo['gpu_name']} free={ginfo['vram_free_mib']}MiB", flush=True)
    cfg = make_cfg(args.dry_run, args.force_build, args.threads, args.cache_root)
    blocks, (Pf, Pv, Pt), fmeta = load_features(
        args.features, args.dataset, cfg, device=device)
    y = {"fit": blocks["y_fit"], "val": blocks["y_val"],
         "test": blocks["y_tst"]}
    n_classes = int(blocks["n_classes"])
    rows0 = np.flatnonzero(task0_mask(y["fit"], args.dataset))
    assert rows0.size > 2, rows0.size
    mean, std = fit_standardizer(Pf[rows0])
    Zf = apply_standardizer(Pf, mean, std)
    Zv = apply_standardizer(Pv, mean, std)
    Zt = apply_standardizer(Pt, mean, std)
    del Pf, Pv, Pt
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    for f in families:
        assert f in FAMILIES, f

    t_all = time.perf_counter()
    best = {f: None for f in families}
    grid_rows = []
    for p in [int(v) for v in str(args.p).split(",")]:
        proj = Projector(args.proj, p, seed=args.seed,
                         device=device).fit(Zf[rows0])
        Zpf, Zpv, Zpt = (proj.transform(Z) for Z in (Zf, Zv, Zt))

        def record(family, spec, out):
            cand = {"family": family, "p": int(p), "spec": spec,
                    **{k: out[k] for k in ("val_acc", "test_acc",
                                           "macro_test", "state_bytes",
                                           "time_sec")},
                    "scores_val": out["scores_val"],
                    "scores_test": out["scores_test"],
                    "proj": proj}
            grid_rows.append({**{k: v for k, v in cand.items()
                                  if k not in ("scores_val", "scores_test",
                                               "proj")},
                              "spec": {k: v for k, v in spec.items()
                                       if not k.startswith("_")}})
            print(f"[x14] {args.dataset}/{args.features}/"
                  f"{args.proj}{p}/{head_tag(spec)} "
                  f"val={out['val_acc']:.2f} test={out['test_acc']:.2f} "
                  f"({out['time_sec']:.1f}s)", flush=True)
            best[family] = _select(best[family], cand)

        for family in [f for f in families if f != "h1k"]:
            for spec in spec_grid(family, args.seed):
                spec = {**spec, "_task0_rows": rows0}
                head = make_head(spec, n_classes, device=device)
                out = _fit_and_eval(head, Zpf, Zpv, Zpt, y, n_classes, spec)
                record(family, spec, out)

        # H1k: one lift per projection width, then H1 on the lifted features
        # (avoids recomputing the same 4096-column lift for every r).
        if "h1k" in families:
            Rk = np.asarray(x2.random_projection(p, H1K_M, 100 + args.seed),
                            dtype=np.float32)
            Lf, Lv, Lt, _, _ = lift_blocks(Zpf, Zpv, Zpt, rows0, Rk,
                                           device=device)
            extra = (p * H1K_M + 2 * H1K_M) * 4
            for spec in spec_grid("h1k", args.seed):
                head = SubspaceHead(n_classes, int(spec["r"]), device=device)
                out = _fit_and_eval(head, Lf, Lv, Lt, y, n_classes,
                                    {"kind": "h1", "_task0_rows": rows0})
                out["state_bytes"] = int(out["state_bytes"] + extra)
                record("h1k", {**spec, "_tag": "h1k"}, out)
            del Lf, Lv, Lt, Rk
        del Zpf, Zpv, Zpt

    total = time.perf_counter() - t_all

    def _emit(family):
        cand = best.get(family)
        if cand is None:
            return None
        tag = head_tag(cand["spec"])
        spec = {k: v for k, v in cand["spec"].items()
                if not k.startswith("_")}
        proj_bytes = cand["proj"].state_bytes()
        mem = (cand["state_bytes"] + proj_bytes) / 2 ** 20
        run_id = (f"{args.dataset}_{args.features}_{args.proj}{cand['p']}_"
                  f"{family}_s{args.seed}" + ("_dry" if args.dry_run else ""))
        row = {
            "run_id": run_id, "exp_id": EXP_ID, "mode": "offline",
            "report_group": f"{args.dataset}|{args.features}|{args.proj}|"
                            f"{family}",
            "dataset": args.dataset, "features": args.features,
            "proj": args.proj, "p": int(cand["p"]),
            "family": family, "head_tag": tag,
            "spec": spec, "val_acc": float(cand["val_acc"]),
            "test_acc": float(cand["test_acc"]),
            "macro_test": float(cand["macro_test"]),
            "retained_mib": float(mem),
            "time_sec": float(cand["time_sec"]),
            "sweep_sec": float(total), "grid_n": int(len(grid_rows)),
            "n_classes": n_classes, "d": int(fmeta.get("d", 0)),
            "n_fit": int(Zf.shape[0]), "seed": int(args.seed),
            "gpu": ginfo, "dry_run": bool(args.dry_run),
            "feature_meta": {k: v for k, v in fmeta.items()
                             if k not in ("mean", "std")},
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        _write_metrics(row)
        _append_grid(run_id, grid_rows)
        print(f"[x14] SELECTED {run_id} val={row['val_acc']:.2f} "
              f"test={row['test_acc']:.2f} mem={mem:.0f}MiB", flush=True)
        return row

    out_rows = [r for r in (_emit(f) for f in families) if r is not None]
    if not args.no_report and not args.dry_run:
        write_report(args.results_dir)

    # H5 fusion: best head (VAL) + ridge-lift-20k logits, same projection p.
    if args.fusion and families:
        try:
            base = None
            for f in families:
                if best[f] is not None:
                    base = _select(base, best[f]) if base is not None else best[f]
            if base is not None:
                p = base["p"]
                proj = Projector(args.proj, p, seed=args.seed,
                                 device=device).fit(Zf[rows0])
                Zpf, Zpv, Zpt = (proj.transform(Z) for Z in (Zf, Zv, Zt))
                Y = gr.one_hot(y["fit"], n_classes)
                R = np.asarray(x2.random_projection(p, LIFT_M, args.seed),
                               dtype=np.float32)
                t0 = time.perf_counter()
                L, lmean, lstd = xh.lift_matrix(Zpf, R, device)
                lval, ltst, _ = xh._lift_scores_all_lambdas(
                    L, lmean, lstd, Y, R, Zpv, Zpt, LAMBDA_GRID, device)
                out = fuse_scores(base["scores_val"], base["scores_test"],
                                  lval, ltst, y["val"], y["test"])
                sec = time.perf_counter() - t0
                peak = int(__import__("torch").cuda.max_memory_allocated(device)
                           // 2 ** 20)
                spec = {"kind": "h5", "base": head_tag(base["spec"]),
                        "w": out["w"],
                        "lambda": float(LAMBDA_GRID[out["lambda_idx"]])}
                cand = {"family": "h5", "p": int(p), "spec": spec,
                        "val_acc": out["val_acc"], "test_acc": out["test_acc"],
                        "macro_test": out["macro_test"],
                        "state_bytes": int(base["state_bytes"]
                                           + (LIFT_M + 1) ** 2 * 4),
                        "time_sec": float(sec), "peak_mib": peak,
                        "scores_val": None, "scores_test": None,
                        "proj": proj}
                grid_rows.append({k: v for k, v in cand.items()
                                  if k not in ("scores_val", "scores_test",
                                               "proj")})
                best["h5"] = cand
                if "h5" not in families:
                    families.append("h5")
                del L, R, Zpf, Zpv, Zpt
                print(f"[x14] {args.dataset}/{args.features}/{args.proj}{p}"
                      f"/H5-fuse val={out['val_acc']:.2f} "
                      f"test={out['test_acc']:.2f} ({sec:.1f}s)", flush=True)
                row = _emit("h5")
                if row is not None:
                    out_rows.append(row)
        except Exception as exc:               # never lose the base rows
            print(f"[x14] H5 fusion failed: {type(exc).__name__}: {exc}",
                  flush=True)
    if not args.no_report and not args.dry_run:
        write_report(args.results_dir)
    return out_rows


# --------------------------------------------------------------------------- #
# incremental protocol
# --------------------------------------------------------------------------- #
def run_incremental(args) -> dict:
    from src import x13_probe

    device, ginfo = x13_probe.select_device(args.gpu)
    cfg = make_cfg(args.dry_run, args.force_build, args.threads, args.cache_root)
    blocks, (Pf, Pv, Pt), fmeta = load_features(
        args.features, args.dataset, cfg, device=device)
    y = {"fit": blocks["y_fit"], "val": blocks["y_val"],
         "test": blocks["y_tst"]}
    n_classes = int(blocks["n_classes"])
    spec = make_spec_from_args(args)
    orders = [int(v) for v in str(args.orders).split(",")]
    finals_v, finals_t, avgs, times = [], [], [], []
    head = proj = None
    n_fit = int(Pf.shape[0])
    for order_idx in orders:
        order = class_order(args.dataset, order_idx)
        tasks = task_classes(args.dataset, order, "all")
        rows0 = np.flatnonzero(np.isin(y["fit"], tasks[0]))
        mean, std = fit_standardizer(Pf[rows0])
        Zf = apply_standardizer(Pf, mean, std)
        Zv = apply_standardizer(Pv, mean, std)
        Zt = apply_standardizer(Pt, mean, std)
        proj = Projector(args.proj, int(args.p), seed=args.seed,
                         device=device).fit(Zf[rows0])
        Zpf, Zpv, Zpt = (proj.transform(Z) for Z in (Zf, Zv, Zt))
        head = make_head(spec, n_classes, device=device)
        if hasattr(head, "fit_global"):
            head.fit_global(Zpf[rows0])
        seen = []
        task_accs = []
        t0 = time.perf_counter()
        for tcs in tasks:
            for c in tcs:
                head.fit_class(int(c), Zpf[y["fit"] == c])
                seen.append(int(c))
            mv = np.isin(y["val"], seen)
            mt = np.isin(y["test"], seen)
            head._prepare() if hasattr(head, "_prepare") else None
            pv = np.asarray(head.fitted)[
                head.scores(Zpv[mv]).argmax(axis=1)]
            pt = np.asarray(head.fitted)[
                head.scores(Zpt[mt]).argmax(axis=1)]
            task_accs.append({"n_seen": len(seen),
                              "val": accuracy(pv, y["val"][mv]),
                              "test": accuracy(pt, y["test"][mt])})
        sec = time.perf_counter() - t0
        finals_v.append(task_accs[-1]["val"])
        finals_t.append(task_accs[-1]["test"])
        avgs.append(float(np.mean([a["test"] for a in task_accs])))
        times.append(sec)
        print(f"[x14] inc {args.dataset}/{args.features}/{args.proj}"
              f"{args.p}/{head_tag(spec)} order={order_idx} "
              f"final_val={finals_v[-1]:.2f} final_test={finals_t[-1]:.2f} "
              f"avg_inc={avgs[-1]:.2f} ({sec:.1f}s)", flush=True)
        del Zpf, Zpv, Zpt, Zf, Zv, Zt
    assert head is not None and proj is not None
    mem = (head.state_bytes() + proj.state_bytes()) / 2 ** 20
    row = {
        "run_id": (f"{args.dataset}_{args.features}_{args.proj}{args.p}_"
                   f"{spec['kind']}_inc_s{args.seed}"
                   + ("_dry" if args.dry_run else "")),
        "exp_id": EXP_ID, "mode": "incremental",
        "report_group": f"{args.dataset}|{args.features}|{args.proj}|inc",
        "dataset": args.dataset, "features": args.features,
        "proj": args.proj, "p": int(args.p), "family": "inc",
        "head_tag": head_tag(spec), "spec": spec,
        "val_acc": float(np.mean(finals_v)),
        "val_std": float(np.std(finals_v)),
        "test_acc": float(np.mean(finals_t)),
        "test_std": float(np.std(finals_t)),
        "macro_test": float(np.mean(finals_t)),
        "avg_inc_acc": float(np.mean(avgs)),
        "orders": orders, "per_order_final_test": finals_t,
        "retained_mib": float(mem), "time_sec": float(np.mean(times)),
        "n_classes": n_classes, "d": int(fmeta.get("d", 0)),
        "n_fit": int(n_fit),
        "seed": int(args.seed), "gpu": ginfo,
        "dry_run": bool(args.dry_run),
        "feature_meta": {k: v for k, v in fmeta.items()
                         if k not in ("mean", "std")},
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    _write_metrics(row)
    print(f"[x14] SELECTED {row['run_id']} test={row['test_acc']:.2f}"
          f"+-{row['test_std']:.2f}", flush=True)
    return row


def make_spec_from_args(args) -> dict:
    if args.head == "h1":
        return {"kind": "h1", "r": int(args.r)}
    if args.head == "h1k":
        return {"kind": "h1k", "r": int(args.r), "M": H1K_M,
                "seed": 100 + int(args.seed)}
    if args.head == "h2":
        return {"kind": "h2", "variant": args.variant, "k": int(args.k),
                "seed": int(args.seed)}
    if args.head == "h3":
        return {"kind": "h3", "cov": args.cov, "K": int(args.K),
                "seed": int(args.seed),
                "max_iter": 15 if args.cov == "diag" else 10}
    if args.head == "h4":
        return {"kind": "h4", "variant": args.variant}
    raise SystemExit(f"unknown head {args.head}")


# --------------------------------------------------------------------------- #
# H5 fusion-only run (recompute the selected base head + ridge lift)
# --------------------------------------------------------------------------- #
def run_fusion(args) -> dict:
    from src import x13_probe

    device, ginfo = x13_probe.select_device(args.gpu)
    cfg = make_cfg(args.dry_run, args.force_build, args.threads, args.cache_root)
    blocks, (Pf, Pv, Pt), fmeta = load_features(
        args.features, args.dataset, cfg, device=device)
    y = {"fit": blocks["y_fit"], "val": blocks["y_val"],
         "test": blocks["y_tst"]}
    n_classes = int(blocks["n_classes"])
    rows0 = np.flatnonzero(task0_mask(y["fit"], args.dataset))
    mean, std = fit_standardizer(Pf[rows0])
    Zf = apply_standardizer(Pf, mean, std)
    Zv = apply_standardizer(Pv, mean, std)
    Zt = apply_standardizer(Pt, mean, std)
    del Pf, Pv, Pt
    p = int(args.p)
    proj = Projector(args.proj, p, seed=args.seed,
                     device=device).fit(Zf[rows0])
    Zpf, Zpv, Zpt = (proj.transform(Z) for Z in (Zf, Zv, Zt))
    spec = {**json.loads(args.base_spec), "_task0_rows": rows0}
    head = make_head(spec, n_classes, device=device)
    out = _fit_and_eval(head, Zpf, Zpv, Zpt, y, n_classes, spec)
    Y = gr.one_hot(y["fit"], n_classes)
    R = np.asarray(x2.random_projection(p, LIFT_M, args.seed), dtype=np.float32)
    t0 = time.perf_counter()
    L, lmean, lstd = xh.lift_matrix(Zpf, R, device)
    lval, ltst, _ = xh._lift_scores_all_lambdas(
        L, lmean, lstd, Y, R, Zpv, Zpt, LAMBDA_GRID, device)
    fused = fuse_scores(out["scores_val"], out["scores_test"], lval, ltst,
                        y["val"], y["test"])
    sec = time.perf_counter() - t0
    peak = int(__import__("torch").cuda.max_memory_allocated(device) // 2 ** 20)
    hspec = {"kind": "h5", "base": head_tag(spec), "w": fused["w"],
             "lambda": float(LAMBDA_GRID[fused["lambda_idx"]])}
    run_id = (f"{args.dataset}_{args.features}_{args.proj}{p}_h5_s{args.seed}"
              + ("_dry" if args.dry_run else ""))
    mem = (out["state_bytes"] + proj.state_bytes()
           + (LIFT_M + 1) ** 2 * 4) / 2 ** 20
    row = {
        "run_id": run_id, "exp_id": EXP_ID, "mode": "offline",
        "report_group": f"{args.dataset}|{args.features}|{args.proj}|h5",
        "dataset": args.dataset, "features": args.features,
        "proj": args.proj, "p": p, "family": "h5",
        "head_tag": head_tag(hspec), "spec": hspec,
        "val_acc": float(fused["val_acc"]),
        "test_acc": float(fused["test_acc"]),
        "macro_test": float(fused["macro_test"]),
        "retained_mib": float(mem), "time_sec": float(sec),
        "peak_mib": peak, "sweep_sec": float(sec),
        "n_classes": n_classes, "d": int(fmeta.get("d", 0)),
        "n_fit": int(Zf.shape[0]), "seed": int(args.seed),
        "gpu": ginfo, "dry_run": bool(args.dry_run),
        "feature_meta": {k: v for k, v in fmeta.items()
                         if k not in ("mean", "std")},
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    _write_metrics(row)
    print(f"[x14] SELECTED {run_id} base={hspec['base']} val={row['val_acc']:.2f}"
          f" test={row['test_acc']:.2f} w={fused['w']:.2f} ({sec:.0f}s)",
          flush=True)
    if not args.no_report and not args.dry_run:
        write_report(args.results_dir)
    return row


# --------------------------------------------------------------------------- #
# bookkeeping + report
# --------------------------------------------------------------------------- #
def _write_metrics(row: dict) -> Path:
    run_dir = Path(row.get("results_dir", RESULTS_DIR)) / "raw_x14" / row["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(row, indent=2) + "\n")
    if not row.get("dry_run"):
        path = REPO_ROOT / "experiments" / "results.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                fh.write(json.dumps({
                    "run_id": row["run_id"], "exp_id": EXP_ID,
                    "timestamp": row["timestamp"],
                    "gpu": int(row.get("gpu", {}).get("cuda_ordinal", -1)),
                    "models": {"impl": "opencode-go/deepseek-v4.1-flash#high",
                               "review": None},
                    "params": {"dataset": row["dataset"],
                               "features": row["features"],
                               "proj": row["proj"], "p": row["p"],
                               "head": row["head_tag"],
                               "spec": row["spec"],
                               "seed": row["seed"]},
                    "metrics": {"val_acc": row["val_acc"],
                                "test_acc": row["test_acc"],
                                "macro_test": row["macro_test"],
                                "retained_mib": row["retained_mib"]},
                    "duration_sec": row["time_sec"], "status": "ok",
                    "notes": row["mode"],
                }) + "\n")
                fh.flush()
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
    return run_dir


def _append_grid(run_id: str, grid_rows: list[dict]) -> None:
    if not grid_rows:
        return
    run_dir = RESULTS_DIR / "raw_x14" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "grid.jsonl", "w") as fh:
        for r in grid_rows:
            fh.write(json.dumps(r) + "\n")


def load_report_rows(results_dir: str | Path = RESULTS_DIR) -> list[dict]:
    root = Path(results_dir) / "raw_x14"
    rows = []
    if not root.is_dir():
        return rows
    for f in sorted(root.glob("*/metrics.json")):
        try:
            m = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if m.get("dry_run"):
            continue
        rows.append(m)
    return rows


def _family_order(m: dict) -> int:
    order = {f: i for i, f in enumerate(
        ("h1", "h1k", "h2e", "h2c", "h2m", "h3d", "h3f", "h4q", "h4l",
         "h5", "inc"))}
    return order.get(m.get("family"), 99)


def _report_rows(rows: list[dict]) -> list[dict]:
    """Val-selected, compact report set (<= 32 rows: <= 40 lines total)."""
    groups: dict[tuple, dict] = {}
    for m in rows:
        key = (m.get("dataset"), m.get("features"), m.get("proj"),
               m.get("family"))
        if key in groups:                     # rerun: keep the latest
            if m.get("timestamp", "") >= groups[key].get("timestamp", ""):
                groups[key] = m
        else:
            groups[key] = m
    out: list[dict] = []
    skip = {("wisdm", "h3d"), ("wisdm", "h4l")}
    for dataset in ("grabmyo", "wisdm"):
        sub = [m for k, m in groups.items() if k[0] == dataset]
        if not sub:
            continue
        x4 = [m for m in sub if m["features"] == "x4q3"
              and (dataset, m["family"]) not in skip]
        for family in ("h1", "h1k", "h3f"):
            out += [m for m in x4 if m["family"] == family]
        for proj in ("pca", "rnd"):
            cands = [m for m in x4 if m["proj"] == proj
                     and m["family"] in ("h2e", "h2c", "h2m")]
            if cands:
                out.append(max(cands, key=lambda m: m["val_acc"]))
        for family in ("h3d", "h4q", "h4l", "h5"):
            cands = [m for m in x4 if m["family"] == family]
            if cands:
                out.append(max(cands, key=lambda m: m["val_acc"]))
        for proj in ("pca", "rnd"):
            base = [m for m in sub if m["features"] != "x4q3"
                    and m["proj"] == proj and m["family"] != "h5"]
            if base:
                out.append(max(base, key=lambda m: m["val_acc"]))
            h5 = [m for m in sub if m["features"] != "x4q3"
                  and m["proj"] == proj and m["family"] == "h5"]
            if h5:
                out.append(max(h5, key=lambda m: m["val_acc"]))
        out += [m for m in sub if m.get("mode") == "incremental"]
    seen = set()
    uniq = []
    for m in out:
        if m["run_id"] not in seen:
            seen.add(m["run_id"])
            uniq.append(m)
    uniq.sort(key=lambda m: (m["dataset"] != "grabmyo", m["dataset"],
                             m.get("features") != "x4q3", m["features"],
                             m.get("mode") != "offline", m["proj"],
                             _family_order(m)))
    return uniq


def render_report(rows: list[dict]) -> str:
    body = _report_rows(rows)[:34]
    lines = [
        "# x14_nonlinear_heads — exemplar-free nonlinear per-class heads "
        "(seed 0, 80/10/10; hyper on VAL; test reporting only).",
        "| head | dataset | features | P | hyper | val | test | mem MiB | time |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m in body:
        spec = {k: v for k, v in m["spec"].items()
                if k not in ("kind", "seed", "M")}
        hyper = ", ".join(f"{k}={v}" for k, v in spec.items()) or "-"
        if m.get("mode") == "incremental":
            test = f"{m['test_acc']:.2f}±{m.get('test_std', 0):.2f}"
            hyper += f", orders0-4, avgInc={m.get('avg_inc_acc', 0):.1f}"
        else:
            test = f"{m['test_acc']:.2f}"
        lines.append(
            f"| {m['head_tag']} | {m['dataset']} | {m['features']} | "
            f"{m['proj']}{m['p']} | {hyper} | {m['val_acc']:.2f} | {test} | "
            f"{m['retained_mib']:.0f} | {m['time_sec']:.0f}s |")
    lines += [
        "Bars: GrabMyo 73.11 lift20k (TRACE 82.46); WISDM 81.59 offline / "
        "80.76 incremental (TRACE 80.02).",
        "H1/H1k: per-class mean + top-r PCA residual; H2: k-means prototypes "
        "(euclid/cosine/Mahalanobis); H3: GMM diag/LW-full; H4: x13 N5 QDA/LDA; "
        "H5: fusion with ridge-lift-20k (w,lambda on VAL).",
        "mem = fp32 retained state (projection + per-class statistics); full "
        "val grid and timings in results/raw_x14/*/grid.jsonl.",
        "Features: x4q3 = x4 Q3 MiniRocket+extras; x13base = x13 N1 base "
        "ppv+max (best VAL pooling). P = PCA on task-0 fit rows or data-free "
        "Gaussian projection. Incremental: 2 classes/task, orders 0-4.",
    ]
    return "\n".join(lines) + "\n"


def write_report(results_dir: str | Path = RESULTS_DIR) -> Path:
    rows = load_report_rows(results_dir)
    text = render_report(rows)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_LOCK, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            tmp = REPORT.with_suffix(".md.tmp")
            tmp.write_text(text)
            tmp.replace(REPORT)
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)
    print(f"[x14] report {REPORT} ({len(_report_rows(rows))} configs)",
          flush=True)
    return REPORT


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", default="sweep",
                   choices=("sweep", "incremental", "fusion", "report"))
    p.add_argument("--dataset", default="grabmyo")
    p.add_argument("--features", default="x4q3", choices=FEATURES)
    p.add_argument("--proj", default="pca", choices=("pca", "rnd"))
    p.add_argument("--p", default="128,256,512")
    p.add_argument("--families", default="h1,h1k,h2e,h2c,h2m,h3d,h3f,h4q,h4l")
    p.add_argument("--fusion", action="store_true")
    p.add_argument("--head", default="h1",
                   choices=("h1", "h1k", "h2", "h3", "h4"))
    p.add_argument("--variant", default="euclid")
    p.add_argument("--r", type=int, default=8)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--cov", default="diag", choices=("diag", "full"))
    p.add_argument("--orders", default="0,1,2,3,4")
    p.add_argument("--base-spec", default="{}",
                   help="JSON spec of the selected head for --mode fusion")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--cache-root", default=str(REPO_ROOT / "cache"))
    p.add_argument("--results-dir", default=str(RESULTS_DIR))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force-build", action="store_true")
    p.add_argument("--no-report", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if args.mode == "report":
        write_report(args.results_dir)
        return 0
    if args.mode == "sweep":
        run_sweep(args)
    elif args.mode == "fusion":
        run_fusion(args)
    else:
        run_incremental(args)
    if not args.no_report and not args.dry_run:
        write_report(args.results_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
