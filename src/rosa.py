"""Spec x16_rosa: Rocket Subspace Atlas (EXPLORATORY).

A training-free, exemplar-free, closed-form class-incremental classifier on
cached rocket features.  Each class owns an *atlas* of ``k`` local patches
(k-means++ on the projected features ``z = R phi``); a patch carries its
centroid ``mu``, the top-``r`` right singular vectors ``U`` of its centred
members, and the mean squared residual scale ``s``.  The class score is the
best normalised subspace residual over its patches

    S_c(z) = min_j ||(I - U_cj U_cj^T)(z - mu_cj)||^2 / s_cj,

prediction = argmin_c S_c over the classes seen so far.  A class atlas is
fitted once when the class arrives, from that class's rows only, and is never
updated: the predictor is exemplar-free and forgetting-free by construction.

``fit_class`` is fully per-class (its own seeded k-means): fitting classes in
one batch or one at a time across tasks gives bit-identical atlases and
predictions, which is what ``tests/test_x16.py`` asserts.

Variant scores (higher = better decision value, all argmax-compatible):
    base  -S_c                                   (ROSA, spec step 4)
    fb1   -logsumexp_j(-S_cj / T)                (soft patch assignment)
    fb2   -logsumexp_j(-||z-mu_cj||^2 / (2 h^2)) (Parzen over centroids)
ROSA+R fusion and the VAL selection of a / T / h live in ``src/x16_rosa.py``
(the runner), because they need the split protocol and the ridge head.
"""

from __future__ import annotations

import numpy as np

K_CAP_DIV = 20            # cap k at n_c / 20 (spec step 3)
S_FLOOR = 1e-8            # residual-scale floor (spec step 3)
MAX_ITER = 100            # k-means iterations (spec step 3)
BASE_SEED = 10_007        # per-class seed = BASE_SEED * seed + 101 * class


# --------------------------------------------------------------------------- #
# numeric helpers
# --------------------------------------------------------------------------- #
def patch_residual(Z: np.ndarray, mu: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Squared residual ``||(I - U U^T)(z - mu)||^2`` for every row of ``Z``."""
    Z = np.asarray(Z, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    U = np.asarray(U, dtype=np.float64)
    assert Z.ndim == 2 and mu.shape == (Z.shape[1],)
    assert U.ndim == 2 and U.shape[0] == Z.shape[1]
    D = Z - mu[None, :]
    tot = np.einsum("ij,ij->i", D, D)
    if U.shape[1] == 0:
        out = tot
    else:
        DU = D @ U
        out = tot - np.einsum("ij,ij->i", DU, DU)
    # duplicate rows / rank-deficient patches can give -1e-14: clamp
    out = np.maximum(out, 0.0)
    assert np.isfinite(out).all()
    return out


def _logsumexp(a: np.ndarray, axis: int = 1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return np.squeeze(m, axis=axis) + np.log(
        np.sum(np.exp(a - m), axis=axis))


def kmeans_pp(X: np.ndarray, k: int, seed: int, max_iter: int = MAX_ITER,
              tol: float = 1e-8):
    """Seeded k-means++ init + Lloyd iterations (deterministic, float64).

    Empty clusters are re-seeded at the farthest point; identical to the
    x14_heads recipe, reimplemented here so this module needs no GPU import.
    """
    X = np.asarray(X, dtype=np.float64)
    n, p = X.shape
    k = int(min(k, n))
    assert k >= 1 and n >= k
    rng = np.random.default_rng(int(seed))
    centers = np.empty((k, p), dtype=np.float64)
    centers[0] = X[int(rng.integers(n))]
    d2 = ((X - centers[0]) ** 2).sum(axis=1)
    for j in range(1, k):
        s = float(d2.sum())
        idx = int(rng.integers(n)) if s <= 0.0 else int(rng.choice(n, p=d2 / s))
        centers[j] = X[idx]
        d2 = np.minimum(d2, ((X - centers[j]) ** 2).sum(axis=1))
    labels = None
    for _ in range(int(max_iter)):
        d = (X * X).sum(axis=1)[:, None] - 2.0 * (X @ centers.T) \
            + (centers * centers).sum(axis=1)[None, :]
        new = d.argmin(axis=1)
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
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
    assert centers.shape == (k, p) and labels.shape == (n,)
    assert np.isfinite(centers).all()
    return centers, labels


def _top_basis(Xc: np.ndarray, r: int):
    """Top-r right singular vectors of the centred patch members.

    SVD of the (patch size x p) matrix is used instead of the p x p covariance
    eigendecomposition: same subspace, much cheaper when patches are small.
    """
    n, p = Xc.shape
    r = int(min(r, n - 1, p)) if n > 1 else 0
    if r <= 0:
        return np.zeros((p, 0), dtype=np.float64)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    U = Vt[:r].T
    assert U.shape == (p, r) and np.isfinite(U).all()
    return U


# --------------------------------------------------------------------------- #
# memory accounting (spec step "Retained memory per class")
# --------------------------------------------------------------------------- #
def memory_bytes(p: int, k: int, r: int, n_classes: int) -> int:
    """Spec formula: k (p + p r + 1) fp32 floats per class, all classes."""
    p, k, r, n_classes = int(p), int(k), int(r), int(n_classes)
    assert p > 0 and k > 0 and r >= 0 and n_classes > 0
    return int(n_classes) * k * (p + p * r + 1) * 4


def projection_bytes(p: int, d: int) -> int:
    """The shared projection R (p x d) fp32; regenerable from its seed."""
    return int(p) * int(d) * 4


def aggregate_patches(pat: list[np.ndarray], variant: str,
                      T: float | None = None) -> np.ndarray:
    """Decision values from per-class patch scores (higher = better).

    The spec's scores are lower-better (S_c = min_j S_cj, FB1 soft-min); the
    returned decision values negate them so every variant scores with argmax.
    """
    if variant == "base":
        vals = [-ps.min(axis=1) for ps in pat]
    elif variant == "fb1":
        assert T is not None and T > 0.0
        # -S_c = logsumexp_j(-S_cj / T): soft-min, higher = better
        vals = [_logsumexp(-ps / float(T)) for ps in pat]
    else:
        raise ValueError(f"unknown patch variant {variant!r}")
    S = np.stack(vals, axis=1)
    assert np.isfinite(S).all()
    return S


def aggregate_parzen(d2: list[np.ndarray], h: float) -> np.ndarray:
    """FB2: -S_c = logsumexp_j(-d2 / (2 h^2)), higher = better."""
    assert h is not None and h > 0.0
    vals = [_logsumexp(-np.maximum(d, 0.0) / (2.0 * float(h) ** 2))
            for d in d2]
    S = np.stack(vals, axis=1)
    assert np.isfinite(S).all()
    return S


# --------------------------------------------------------------------------- #
# the atlas
# --------------------------------------------------------------------------- #
class RosaAtlas:
    """Per-class patch atlases fitted once, never updated."""

    def __init__(self, n_classes: int, k: int, r: int, seed: int = 0,
                 max_iter: int = MAX_ITER, cap_div: int = K_CAP_DIV):
        assert n_classes > 0 and k > 0 and r >= 0
        self.n_classes = int(n_classes)
        self.k = int(k)
        self.r = int(r)
        self.seed = int(seed)
        self.max_iter = int(max_iter)
        self.cap_div = int(cap_div)
        self.patches: list[list[dict]] = [[] for _ in range(self.n_classes)]
        self.fitted: list[int] = []
        self.p = None

    # -- fitting ---------------------------------------------------------- #
    def _class_seed(self, c: int) -> int:
        return BASE_SEED * self.seed + 101 * int(c)

    def fit_class(self, c: int, Z: np.ndarray) -> None:
        """Fit class ``c`` from its own rows only; replaces any old atlas."""
        assert 0 <= c < self.n_classes
        Z = np.asarray(Z, dtype=np.float64)
        assert Z.ndim == 2 and Z.shape[0] >= 2 and np.isfinite(Z).all()
        n, p = Z.shape
        if self.p is None:
            self.p = int(p)
        assert p == self.p, (p, self.p)
        k_eff = int(min(self.k, max(1, n // self.cap_div), n))
        centers, labels = kmeans_pp(Z, k_eff, self._class_seed(c),
                                    max_iter=self.max_iter)
        patches = []
        for j in range(k_eff):
            members = Z[labels == j]
            if members.shape[0] == 0:       # cannot happen after re-seeding
                mu = centers[j]
                U = np.zeros((p, 0), dtype=np.float64)
                s = S_FLOOR
            else:
                mu = members.mean(axis=0)
                U = _top_basis(members - mu, self.r)
                resid = patch_residual(members, mu, U)
                s = float(resid.mean())
            s = max(float(s), S_FLOOR)
            assert mu.shape == (p,) and U.shape[0] == p
            assert U.shape[1] <= self.r
            assert np.isfinite(mu).all() and np.isfinite(U).all()
            assert np.isfinite(s) and s > 0.0
            patches.append({"mu": mu, "U": U, "s": s})
        self.patches[c] = patches
        if c not in self.fitted:
            self.fitted.append(c)
            self.fitted.sort()

    def fit_all(self, Z: np.ndarray, y: np.ndarray) -> None:
        """Fit every class from ``Z[y == c]`` (batch path of the equivalence test)."""
        Z = np.asarray(Z, dtype=np.float64)
        y = np.asarray(y).reshape(-1)
        assert Z.ndim == 2 and Z.shape[0] == y.size
        for c in np.unique(y):
            self.fit_class(int(c), Z[y == int(c)])

    # -- scoring ---------------------------------------------------------- #
    def patch_scores(self, Z: np.ndarray) -> list[np.ndarray]:
        """Normalised residual ``S_cj`` per fitted class, shape (n, k_c)."""
        Z = np.asarray(Z, dtype=np.float64)
        assert Z.ndim == 2 and self.p is not None and Z.shape[1] == self.p
        out = []
        for c in self.fitted:
            cols = [patch_residual(Z, p["mu"], p["U"]) / p["s"]
                    for p in self.patches[c]]
            out.append(np.stack(cols, axis=1))
        return out

    def centroid_dist2(self, Z: np.ndarray) -> list[np.ndarray]:
        """Squared distances from every row to each fitted patch centroid."""
        Z = np.asarray(Z, dtype=np.float64)
        assert Z.ndim == 2 and self.p is not None and Z.shape[1] == self.p
        zz = (Z * Z).sum(axis=1)[:, None]
        out = []
        for c in self.fitted:
            mus = np.stack([p["mu"] for p in self.patches[c]])
            d2 = zz - 2.0 * (Z @ mus.T) + (mus * mus).sum(axis=1)[None, :]
            out.append(np.maximum(d2, 0.0))
        return out

    def scores(self, Z: np.ndarray, variant: str = "base",
               T: float | None = None, h: float | None = None) -> np.ndarray:
        """Decision values, higher = better; argmax gives the prediction."""
        Z = np.asarray(Z, dtype=np.float64)
        assert Z.ndim == 2 and self.p is not None and Z.shape[1] == self.p
        if variant in ("base", "fb1"):
            return aggregate_patches(self.patch_scores(Z), variant, T)
        if variant == "fb2":
            return aggregate_parzen(self.centroid_dist2(Z), h)
        raise ValueError(f"unknown variant {variant!r}")

    def predict(self, Z: np.ndarray, variant: str = "base",
                T: float | None = None, h: float | None = None) -> np.ndarray:
        S = self.scores(Z, variant=variant, T=T, h=h)
        return np.asarray(self.fitted, dtype=np.int64)[S.argmax(axis=1)]

    # -- bookkeeping ------------------------------------------------------ #
    def labels_from(self, S: np.ndarray) -> np.ndarray:
        """Class ids from a decision-value matrix (argmax over fitted classes)."""
        S = np.asarray(S)
        assert S.ndim == 2 and S.shape[1] == len(self.fitted)
        return np.asarray(self.fitted, dtype=np.int64)[S.argmax(axis=1)]

    def state_bytes(self) -> int:
        """Actual fp32 atlas state: sum over patches of (p + p r_j + 1)."""
        total = 0
        for c in self.fitted:
            for patch in self.patches[c]:
                total += patch["mu"].size + patch["U"].size + 1
        return int(total * 4)

    def memory_mib(self) -> float:
        """Spec formula for the fitted config (k, r, p), fp32 MiB."""
        assert self.p is not None
        return memory_bytes(self.p, self.k, self.r, len(self.fitted)) / 2 ** 20

    def patch_count(self) -> int:
        return int(sum(len(self.patches[c]) for c in self.fitted))
