"""Spec x21_trainfree_adapt -- training-free feature probes A-E (GrabMyo).

Every fitted statistic in this module is fitted on task-0 *fit* rows only and
frozen; every builder asserts that the rows it is handed carry task-0 labels.
No gradients, no optimizers: probe E is evaluated under ``torch.no_grad`` with
``requires_grad=False`` weights that are re-created from a seed.

Probes
    A  ZCA spatial whitening (channel covariance of the task-0 fit windows with
       Ledoit-Wolf shrinkage) -> ``W = Sigma^-1/2`` -> MiniRocket 10k / ROCKET
       10k on ``[x_w, |x_w|, env]``.  A2 whitens ``[x, |x|]`` (56 channels).
    B  per-sample channel covariance in 4 FFT bands + the full band, mapped by
       the matrix log at the task-0 log-Euclidean (Frechet) mean, upper
       triangle (406 per band).  ``B_identity`` uses the identity reference.
    C  PCANet-style closed-form filters: length-9 (and 15) multichannel patches
       from task-0 fit windows, top-F PCA filters (stage 1), stage-2 PCA
       filters on the stage-1 maps, PPV pooling at task-0 output quantiles plus
       the mean of the positive part.
    D  Morlet 1D wavelet scattering (fixed filters, J in {3,4,5}, Q in {1,4,8})
       per channel on raw input and on |x|; features are ``log(1 + S)`` with S
       the time-averaged modulus (order-1) and second-order paths.
    E  deep random features: ROCKET-style random conv layer on the raw input,
       keep the 256 most variable maps on the task-0 fit rows (label free),
       second random conv layer on those maps, PPV/MPV pooling.
"""

from __future__ import annotations

import time

import numpy as np

ENV_WINDOW = 8
SEED = 0
COV_EPS = 1e-6
LOGEUCLID_ITERS = 4


# --------------------------------------------------------------------------- #
# integrity guard
# --------------------------------------------------------------------------- #
def assert_task0_rows(y_fit: np.ndarray, rows0, tasks0) -> np.ndarray:
    """Assert ``rows0`` are unique fit rows whose labels are all task-0 labels."""
    y_fit = np.asarray(y_fit, dtype=np.int64).reshape(-1)
    rows0 = np.asarray(rows0, dtype=np.int64).reshape(-1)
    assert rows0.size > 1, "task-0 row set is empty"
    assert rows0.min() >= 0 and rows0.max() < y_fit.size
    assert np.unique(rows0).size == rows0.size, "duplicate task-0 rows"
    t0 = np.sort(np.unique(np.asarray(tasks0, dtype=np.int64)))
    seen = np.unique(y_fit[rows0])
    assert np.isin(seen, t0).all(), (seen, t0)
    assert seen.size == t0.size, (seen, t0)
    return rows0


def _splits(blocks: dict):
    return tuple(np.asarray(blocks[f"X_{s}"], dtype=np.float32)
                 for s in ("fit", "val", "tst"))


def _pack(name: str, mats) -> dict:
    Z = [np.asarray(z, dtype=np.float32) for z in mats]
    d = int(Z[0].shape[1])
    assert all(z.shape[1] == d for z in Z)
    assert all(np.isfinite(z).all() for z in Z)
    return {"fit": Z[0], "val": Z[1], "tst": Z[2], "d": d}


# --------------------------------------------------------------------------- #
# A: ZCA spatial whitening
# --------------------------------------------------------------------------- #
def fit_zca_task0(X_fit, y_fit, rows0, tasks0):
    """``(W, mu)`` with ``W = Sigma^-1/2`` from task-0 fit rows only."""
    rows0 = assert_task0_rows(y_fit, rows0, tasks0)
    X0 = np.asarray(X_fit, dtype=np.float32)[rows0]
    C = int(X0.shape[1])
    V = X0.astype(np.float64).transpose(0, 2, 1).reshape(-1, C)
    mu = V.mean(axis=0)
    Vc = V - mu
    n = Vc.shape[0]
    assert n > C + 1
    from sklearn.covariance import ledoit_wolf

    cov, _ = ledoit_wolf(Vc, assume_centered=True)
    cov = np.asarray(cov, dtype=np.float64)
    assert cov.shape == (C, C)
    evals, evecs = np.linalg.eigh(cov)
    evals = np.maximum(evals, max(float(evals.max()) * 1e-10, 1e-12))
    W = (evecs / np.sqrt(evals)) @ evecs.T
    W = 0.5 * (W + W.T)
    assert np.isfinite(W).all()
    return W.astype(np.float32), mu.astype(np.float32)


def apply_zca(X: np.ndarray, W: np.ndarray, mu: np.ndarray,
              chunk: int = 4096) -> np.ndarray:
    """``x_w = W (x - mu)`` per time step, chunked."""
    X = np.asarray(X, dtype=np.float32)
    assert X.ndim == 3 and W.shape == (X.shape[1], X.shape[1])
    assert mu.shape == (X.shape[1],)
    out = np.empty(X.shape, dtype=np.float32)
    for i in range(0, X.shape[0], chunk):
        j = min(i + chunk, X.shape[0])
        out[i:j] = np.einsum("ab,nbt->nat", W, X[i:j] - mu[None, :, None],
                             optimize=True)
    assert np.isfinite(out).all()
    return out


def stack_abs(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    assert X.ndim == 3
    return np.concatenate([X, np.abs(X)], axis=1)


def probe_A(blocks, y_fit, rows0, tasks0, cfg) -> dict:
    """ZCA-whitened MiniRocket / ROCKET feature blocks."""
    from src import x4_grabmyo as x4
    from src import x18_clean as x18

    mini = int(cfg["mini_kernels"])
    rock = int(cfg["rocket_kernels"])
    seed = int(cfg.get("seed", SEED))
    threads = int(cfg.get("threads", 1))
    Xs = _splits(blocks)
    out = {}

    # A: whitening of the raw 28-channel windows
    W, mu = fit_zca_task0(Xs[0], y_fit, rows0, tasks0)
    Xw = tuple(apply_zca(X, W, mu) for X in Xs)
    chans = tuple(x4.emg_channels(x, window=ENV_WINDOW) for x in Xw)
    assert chans[0].shape[1] == 3 * Xs[0].shape[1]
    Zm = x18.build_minirocket_v2(chans[0], y_fit, chans, rows0, tasks0,
                                 mini, seed, threads)
    out["A_minirocket"] = _pack("A_minirocket", Zm)
    Zk = x18.rocket_ppv(chans, rock, seed, threads)
    out["A_rocket"] = _pack("A_rocket", Zk)
    del Xw, chans, Zm, Zk

    # A2: whitening of the stacked [x, |x|] channels
    Ys = tuple(stack_abs(X) for X in Xs)
    W2, mu2 = fit_zca_task0(Ys[0], y_fit, rows0, tasks0)
    Yw = tuple(apply_zca(Y, W2, mu2) for Y in Ys)
    Zm2 = x18.build_minirocket_v2(Yw[0], y_fit, Yw, rows0, tasks0,
                                  mini, seed, threads)
    out["A2_minirocket"] = _pack("A2_minirocket", Zm2)
    del Ys, Yw, Zm2
    return out


# --------------------------------------------------------------------------- #
# B: Riemannian tangent space at the task-0 Frechet mean
# --------------------------------------------------------------------------- #
def fft_band_split(X: np.ndarray, n_bands: int = 4):
    """Split ``(n, C, L)`` into ``n_bands`` contiguous rFFT bands."""
    X = np.asarray(X, dtype=np.float64)
    assert X.ndim == 3 and n_bands >= 1
    F = np.fft.rfft(X, axis=2)
    edges = np.linspace(0, F.shape[2], int(n_bands) + 1).round().astype(int)
    bands = []
    for b in range(int(n_bands)):
        lo, hi = int(edges[b]), int(edges[b + 1])
        G = np.zeros_like(F)
        G[:, :, lo:hi] = F[:, :, lo:hi]
        bands.append(np.fft.irfft(G, n=X.shape[2], axis=2).astype(np.float32))
    assert all(z.shape == X.shape for z in bands)
    return bands


def covs_batch(X: np.ndarray, eps: float = COV_EPS) -> np.ndarray:
    """Per-window zero-mean channel covariance ``(n, C, C)`` plus eps I."""
    X = np.asarray(X, dtype=np.float64)
    assert X.ndim == 3
    n, C, L = X.shape
    Xc = X - X.mean(axis=2, keepdims=True)
    Cm = (Xc @ np.swapaxes(Xc, 1, 2)) / float(L)
    Cm += eps * np.eye(C, dtype=np.float64)[None]
    Cm = 0.5 * (Cm + np.swapaxes(Cm, 1, 2))
    assert np.isfinite(Cm).all()
    return Cm


def _mat_pow(C: np.ndarray, power: float, chunk: int = 4096):
    """Batched symmetric matrix power for SPD ``(... , d, d)`` input."""
    C = np.asarray(C, dtype=np.float64)
    d = C.shape[-1]
    flat = C.reshape(-1, d, d)
    outs = []
    for i in range(0, flat.shape[0], chunk):
        evals, evecs = np.linalg.eigh(flat[i:i + chunk])
        assert evals.min() > 0.0, "matrix is not SPD"
        out = (evecs * evals[..., None, :] ** power) @ np.swapaxes(
            evecs, -1, -2)
        out = 0.5 * (out + np.swapaxes(out, -1, -2))
        outs.append(out)
    out = np.concatenate(outs, axis=0).reshape(C.shape)
    assert np.isfinite(out).all()
    return out


def logeuclid_mean(Cs: np.ndarray, iters: int = LOGEUCLID_ITERS) -> np.ndarray:
    """Karcher (Frechet) mean of SPD matrices, initialised by the arithmetic mean."""
    Cs = np.asarray(Cs, dtype=np.float64)
    assert Cs.ndim == 3 and Cs.shape[1] == Cs.shape[2]
    d = Cs.shape[1]
    G = Cs.mean(axis=0)
    for _ in range(int(iters)):
        L = _mat_pow(G, -0.5)
        # log at G: log(G^-1/2 C G^-1/2)
        S = L[None] @ Cs @ L[None]
        evals, evecs = np.linalg.eigh(S)
        assert evals.min() > 0.0
        logs = (evecs * np.log(evals)[..., None, :]) @ np.swapaxes(
            evecs, -1, -2)
        mean_log = logs.mean(axis=0)
        ev, evec = np.linalg.eigh(mean_log)
        expm = (evec * np.exp(ev)[None, :]) @ evec.T
        S12 = _mat_pow(G, 0.5)
        G = S12 @ expm @ S12
        G = 0.5 * (G + G.T)
    assert G.shape == (d, d) and np.isfinite(G).all()
    return G


def tangent_upper(Cs: np.ndarray, ref: np.ndarray | None = None) -> np.ndarray:
    """Upper triangle of ``log(ref^-1/2 C ref^-1/2)`` (identity if ref is None)."""
    Cs = np.asarray(Cs, dtype=np.float64)
    d = Cs.shape[1]
    if ref is None:
        S = Cs
    else:
        L = _mat_pow(np.asarray(ref, dtype=np.float64), -0.5)
        S = L[None] @ Cs @ L[None]
    evals, evecs = np.linalg.eigh(S)
    assert evals.min() > 0.0, "covariance not SPD"
    logs = (evecs * np.log(evals)[..., None, :]) @ np.swapaxes(evecs, -1, -2)
    iu = np.triu_indices(d)
    out = logs[:, iu[0], iu[1]]
    assert out.shape == (Cs.shape[0], d * (d + 1) // 2)
    assert np.isfinite(out).all()
    return out.astype(np.float32)


def probe_B(blocks, y_fit, rows0, tasks0, cfg) -> dict:
    """Covariance tangent-space blocks at the task-0 mean (and at identity)."""
    rows0 = assert_task0_rows(y_fit, rows0, tasks0)
    nb = int(cfg.get("n_bands", 4))
    iters = int(cfg.get("mean_iters", LOGEUCLID_ITERS))
    Xs = _splits(blocks)
    bands = [fft_band_split(X, nb) for X in Xs]
    n_splits = len(Xs)
    F_fr = [[] for _ in range(n_splits)]
    F_id = [[] for _ in range(n_splits)]
    for b in range(nb + 1):
        Xb = [Xs[s] if b == 0 else bands[s][b - 1] for s in range(n_splits)]
        C0 = covs_batch(Xb[0][rows0])
        ref = logeuclid_mean(C0, iters=iters)
        for s in range(n_splits):
            Cs = covs_batch(Xb[s])
            F_fr[s].append(tangent_upper(Cs, ref))
            F_id[s].append(tangent_upper(Cs, None))
            del Cs
    out = {
        "B_frechet": _pack("B_frechet", [np.hstack(f) for f in F_fr]),
        "B_identity": _pack("B_identity", [np.hstack(f) for f in F_id]),
    }
    return out


# --------------------------------------------------------------------------- #
# C: PCANet-style closed-form filters
# --------------------------------------------------------------------------- #
def im2col_time(X: np.ndarray, Lp: int) -> np.ndarray:
    """Sliding patches ``(n, Tp, C*Lp)`` with channel-major patch order."""
    X = np.asarray(X, dtype=np.float32)
    n, C, L = X.shape
    Tp = L - int(Lp) + 1
    assert Tp > 0
    windows = np.lib.stride_tricks.sliding_window_view(X, int(Lp), axis=2)
    assert windows.shape == (n, C, Tp, Lp)
    P = windows.transpose(0, 2, 1, 3).reshape(n, Tp, C * int(Lp))
    return np.ascontiguousarray(P, dtype=np.float32)


def _pca_filters(patches: np.ndarray, n_filters: int) -> np.ndarray:
    """Top-``n_filters`` PCA directions of ``(m, D)`` patches (mean removed)."""
    P = np.asarray(patches, dtype=np.float64)
    assert P.ndim == 2 and P.shape[0] > n_filters
    mu = P.mean(axis=0)
    cov = (P - mu).T @ (P - mu) / float(P.shape[0] - 1)
    evals, evecs = np.linalg.eigh(cov)
    V = evecs[:, ::-1][:, :int(n_filters)]
    assert V.shape == (P.shape[1], int(n_filters))
    return np.ascontiguousarray(V, dtype=np.float32)


def _pcanet_maps(X: np.ndarray, W1: np.ndarray, W2: np.ndarray, Lp: int,
                 chunk: int = 2048):
    """Stage-1 and stage-2 linear maps, chunked over samples."""
    X = np.asarray(X, dtype=np.float32)
    n = X.shape[0]
    F = W1.shape[1]
    T1 = X.shape[2] - Lp + 1
    T2 = T1 - Lp + 1
    assert T2 > 0
    R1 = np.empty((n, F, T1), dtype=np.float32)
    R2 = np.empty((n, W2.shape[1], T2), dtype=np.float32)
    for i in range(0, n, chunk):
        j = min(i + chunk, n)
        P1 = im2col_time(X[i:j], Lp)
        S1 = (P1 @ W1).transpose(0, 2, 1)
        R1[i:j] = S1
        P2 = im2col_time(S1, Lp)
        R2[i:j] = (P2 @ W2).transpose(0, 2, 1)
    assert np.isfinite(R1).all() and np.isfinite(R2).all()
    return R1, R2


def _ppv_pool(R: np.ndarray, thr: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """Fraction of time steps above each quantile plus the mean positive part."""
    n, F, T = R.shape
    nthr = thr.shape[1]
    out = np.empty((n, F * (nthr + 1)), dtype=np.float32)
    for i in range(0, n, chunk):
        j = min(i + chunk, n)
        B = R[i:j]
        cols = []
        for f in range(F):
            bf = B[:, f, :]
            cols.append((bf[:, None, :] > thr[f][None, :, None]).mean(axis=2))
            cols.append(np.maximum(bf, 0.0).mean(axis=1, keepdims=True))
        out[i:j] = np.concatenate(cols, axis=1)
    assert np.isfinite(out).all()
    return out


def _quantile_thresholds(R0: np.ndarray, n_thr: int) -> np.ndarray:
    """Per-filter thresholds from the task-0 outputs only."""
    n, F, T = R0.shape
    levels = np.linspace(0.5, 0.99, int(n_thr))
    thr = np.empty((F, int(n_thr)), dtype=np.float32)
    for f in range(F):
        thr[f] = np.quantile(R0[:, f, :].reshape(-1), levels)
    assert thr.shape == (F, int(n_thr)) and np.isfinite(thr).all()
    return thr


def pcanet_blocks(Xs, y_fit, rows0, tasks0, patch: int, n_filters: int,
                  n_thr: int):
    """All three splits' pooled PCANet features for one patch length."""
    rows0 = assert_task0_rows(y_fit, rows0, tasks0)
    Lp = int(patch)
    X0 = Xs[0][rows0]
    P1 = im2col_time(X0, Lp).reshape(-1, X0.shape[1] * Lp)
    W1 = _pca_filters(P1, n_filters)
    del P1
    # stage-1 maps on task-0 rows -> stage-2 filters
    R1_0 = np.empty((X0.shape[0], n_filters, X0.shape[2] - Lp + 1),
                    dtype=np.float32)
    for i in range(0, X0.shape[0], 2048):
        j = min(i + 2048, X0.shape[0])
        R1_0[i:j] = (im2col_time(X0[i:j], Lp) @ W1).transpose(0, 2, 1)
    P2 = im2col_time(R1_0, Lp).reshape(-1, n_filters * Lp)
    W2 = _pca_filters(P2, n_filters)
    del P2, R1_0

    # thresholds from the task-0 stage outputs
    R1_0, R2_0 = _pcanet_maps(X0, W1, W2, Lp)
    thr1 = _quantile_thresholds(R1_0, n_thr)
    thr2 = _quantile_thresholds(R2_0, n_thr)
    del R1_0, R2_0

    feats = []
    for X in Xs:
        R1, R2 = _pcanet_maps(X, W1, W2, Lp)
        feats.append(np.hstack([_ppv_pool(R1, thr1), _ppv_pool(R2, thr2)]))
        del R1, R2
    d_expected = 2 * n_filters * (int(n_thr) + 1)
    assert feats[0].shape[1] == d_expected
    return feats


def probe_C(blocks, y_fit, rows0, tasks0, cfg) -> dict:
    rows0 = assert_task0_rows(y_fit, rows0, tasks0)
    patches = tuple(int(v) for v in cfg.get("patch_lengths", (9, 15)))
    n_filters = int(cfg.get("n_filters", 48))
    n_thr = int(cfg.get("n_thresholds", 96))
    Xs = _splits(blocks)
    per_patch = {}
    for Lp in patches:
        per_patch[Lp] = pcanet_blocks(Xs, y_fit, rows0, tasks0, Lp,
                                      n_filters, n_thr)
    out = {}
    for Lp, feats in per_patch.items():
        out[f"C{Lp}"] = _pack(f"C{Lp}", feats)
    if len(per_patch) > 1:
        comb = [np.hstack([per_patch[Lp][s] for Lp in patches])
                for s in range(len(Xs))]
        out["C_both"] = _pack("C_both", comb)
    return out


# --------------------------------------------------------------------------- #
# D: Morlet wavelet scattering (fixed filters)
# --------------------------------------------------------------------------- #
def morlet_bank(J: int, Q: int, n: int):
    """Fixed Morlet filter bank in the rFFT domain plus its path list."""
    assert J >= 1 and Q >= 1 and n >= 16
    omega = 2.0 * np.pi * np.arange(n // 2 + 1) / float(n)
    xi_max = np.pi * 0.45
    filters = []
    for j in range(1, int(J) + 1):
        for q in range(int(Q)):
            xi = xi_max * 2.0 ** (-(j - 1)) * 2.0 ** (-q / float(Q))
            sigma = max(xi / (2.0 * Q), 2.0 * np.pi / n)
            psi = np.exp(-((omega - xi) ** 2) / (2.0 * sigma ** 2)) \
                - np.exp(-(xi ** 2) / (2.0 * sigma ** 2)) \
                * np.exp(-(omega ** 2) / (2.0 * sigma ** 2))
            psi[0] = 0.0
            nrm = float(np.sqrt(np.sum(psi ** 2)))
            assert nrm > 0.0
            filters.append(((j, q), psi / nrm))
    paths1 = list(range(len(filters)))
    paths2 = [(i1, i2) for i1, ((j1, _), _) in enumerate(filters)
              for i2, ((j2, _), _) in enumerate(filters)
              if j1 > j2 and j1 - j2 <= 2]
    return filters, paths1, paths2


def _scatter_part(X, filters, paths1, paths2, npath: int,
                  batch: int) -> np.ndarray:
    n, C, L = X.shape
    out = np.empty((n, C * npath), dtype=np.float32)
    for i in range(0, n, batch):
        j = min(i + batch, n)
        B = np.asarray(X[i:j], dtype=np.float64).reshape(-1, L)
        Bf = np.fft.rfft(B, axis=1)
        means = np.empty((B.shape[0], npath), dtype=np.float64)
        col = 0
        for i1 in paths1:
            (j1, _q1), f1 = filters[i1]
            m1 = np.abs(np.fft.irfft(Bf * f1[None, :], n=L, axis=1))
            means[:, col] = m1.mean(axis=1)
            col += 1
            pairs = [i2 for (a, i2) in paths2 if a == i1]
            if pairs:
                mf = np.fft.rfft(m1, axis=1)
                for i2 in pairs:
                    _k2, f2 = filters[i2]
                    m2 = np.abs(np.fft.irfft(mf * f2[None, :], n=L, axis=1))
                    means[:, col] = m2.mean(axis=1)
                    col += 1
                del mf
            del m1
        assert col == npath
        out[i:j] = np.log1p(means).reshape(j - i, C, npath).reshape(j - i, -1)
    return out


def scatter_features(X: np.ndarray, J: int, Q: int, batch: int = 1024,
                     max_gap: int = 2, threads: int = 1) -> np.ndarray:
    """Time-averaged Morlet scattering, ``log(1 + S)``, per channel."""
    X = np.asarray(X, dtype=np.float32)
    assert X.ndim == 3 and np.isfinite(X).all()
    n, C, L = X.shape
    filters, paths1, paths2 = morlet_bank(J, Q, L)
    if max_gap < 2:
        paths2 = [(i1, i2) for i1, i2 in paths2
                  if filters[i1][0][0] - filters[i2][0][0] <= max_gap]
    npath = len(paths1) + len(paths2)
    threads = max(1, int(threads))
    if threads == 1 or n < 4 * threads:
        out = _scatter_part(X, filters, paths1, paths2, npath, batch)
    else:
        from concurrent.futures import ThreadPoolExecutor

        bounds = np.linspace(0, n, threads + 1).astype(int)

        def _run(ab):
            return _scatter_part(X[ab[0]:ab[1]], filters, paths1, paths2,
                                 npath, batch)

        with ThreadPoolExecutor(max_workers=threads) as ex:
            parts = list(ex.map(_run, list(zip(bounds[:-1], bounds[1:]))))
        out = np.vstack(parts)
    assert out.shape == (n, C * npath) and np.isfinite(out).all()
    return out


def task0_score(P_fit: np.ndarray, y_fit0: np.ndarray, P_val: np.ndarray,
                y_val0: np.ndarray, seed: int = 0) -> float:
    """Selection score on task-0 val: frozen standardiser+PCA+GMM (task-0 only)."""
    from src import x14_heads as x14

    assert P_fit.shape[0] == y_fit0.size and P_val.shape[0] == y_val0.size
    assert np.unique(y_fit0).size == np.unique(y_val0).size >= 2
    classes = np.sort(np.unique(y_fit0))
    mapping = {int(c): i for i, c in enumerate(classes)}
    yf = np.array([mapping[int(c)] for c in y_fit0], dtype=np.int64)
    yv = np.array([mapping[int(c)] for c in y_val0], dtype=np.int64)
    mean, std = x14.fit_standardizer(P_fit)
    Zf = x14.apply_standardizer(P_fit, mean, std)
    Zv = x14.apply_standardizer(P_val, mean, std)
    p = int(min(64, Zf.shape[1], max(Zf.shape[0] // 4, 2)))
    proj = x14.Projector("pca", p, seed=int(seed), device="cpu").fit(Zf)
    head = x14.GMMHead(int(classes.size), "full", min(8, Zf.shape[0] // 8),
                       seed=int(seed), max_iter=5, device="cpu")
    Zp, Zq = proj.transform(Zf), proj.transform(Zv)
    for c in range(int(classes.size)):
        head.fit_class(c, Zp[yf == c])
    pred = np.asarray(head.fitted)[head.scores(Zq).argmax(axis=1)]
    return float(100.0 * np.mean(pred == yv))


def probe_D(blocks, y_fit, rows0, tasks0, cfg) -> dict:
    """Scattering on raw and |x|; (J,Q) selected on task-0 val only."""
    rows0 = assert_task0_rows(y_fit, rows0, tasks0)
    grid = cfg.get("grid") or [(j, q) for j in (3, 4, 5) for q in (1, 4, 8)]
    tasks0 = np.asarray(tasks0, dtype=np.int64)
    Xs = _splits(blocks)
    val_rows0 = np.flatnonzero(np.isin(np.asarray(blocks["y_val"]),
                                       tasks0))
    thr = int(cfg.get("threads", 1))

    def _score(kind: str, J: int, Q: int) -> float:
        src = Xs[0] if kind == "raw" else np.abs(Xs[0])
        val = Xs[1] if kind == "raw" else np.abs(Xs[1])
        F0 = scatter_features(src[rows0], J, Q, threads=thr)
        Fv = scatter_features(val[val_rows0], J, Q, threads=thr)
        return task0_score(F0, np.asarray(y_fit)[rows0], Fv,
                           np.asarray(blocks["y_val"])[val_rows0])

    scores = {}
    for kind in ("raw", "abs"):
        for (J, Q) in grid:
            scores[(kind, J, Q)] = _score(kind, J, Q)
    best = {}
    for kind in ("raw", "abs"):
        cand = {(J, Q): s for (k, J, Q), s in scores.items() if k == kind}
        best[kind] = max(cand, key=cand.get)
    out = {}
    chosen = {}
    for kind in ("raw", "abs"):
        J, Q = best[kind]
        src = Xs if kind == "raw" else tuple(np.abs(X) for X in Xs)
        feats = [scatter_features(X, J, Q, threads=thr) for X in src]
        name = "D_raw" if kind == "raw" else "D_abs"
        out[name] = _pack(name, feats)
        chosen[name] = {"J": J, "Q": Q, "task0_val_acc": scores[(kind, J, Q)]}
    both = [np.hstack([out["D_raw"][s], out["D_abs"][s]])
            for s in ("fit", "val", "tst")]
    out["D_both"] = _pack("D_both", both)
    out["_selection"] = {"scores": {f"{k[0]}_J{k[1]}Q{k[2]}": v
                                    for k, v in scores.items()},
                         "chosen": chosen}
    return out


# --------------------------------------------------------------------------- #
# E: deep random features (no gradients)
# --------------------------------------------------------------------------- #
def _torch_ctx(min_free_gib: float = 2.5):
    import torch

    if torch.cuda.is_available():
        best = None
        for i in range(torch.cuda.device_count()):
            try:
                free, _total = torch.cuda.mem_get_info(i)
            except Exception:  # noqa: BLE001
                continue
            if free >= float(min_free_gib) * 2 ** 30:
                if best is None or free > best[0]:
                    best = (free, i)
        if best is not None:
            return torch, torch.device("cuda:%d" % best[1])
    return torch, torch.device("cpu")


def _rocket_kernels(C: int, K: int, seed: int):
    """ROCKET-style random conv kernels: lengths {7,9,11}, dilations {1,2,4}."""
    rng = np.random.default_rng(int(seed))
    lens = np.array([7, 9, 11])
    dils = np.array([1, 2, 4])
    lens_d = rng.choice(lens, size=int(K))
    dils_d = rng.choice(dils, size=int(K))
    groups = {}
    for k in range(int(K)):
        groups.setdefault((int(lens_d[k]), int(dils_d[k])), []).append(k)
    per_kernel = []
    for (l, d), idx in groups.items():
        w = rng.standard_normal((len(idx), C, l))
        b = rng.uniform(-1.0, 1.0, size=(len(idx),))
        per_kernel.append((l, d, np.asarray(idx), w, b))
    per_kernel.sort(key=lambda t: int(t[2][0]))
    return per_kernel


def _conv_maps(X: np.ndarray, per_kernel, K: int, device, torch):
    """Concatenated conv outputs (n, K, L) for a raw input batch."""
    n = X.shape[0]
    L = X.shape[2]
    maps = torch.empty((n, K, L), dtype=torch.float32, device=device)
    x = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(device)
    for l, d, idx, w, b in per_kernel:
        pad = ((l - 1) * d) // 2
        wt = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)) \
            .to(device).requires_grad_(False)
        bt = torch.from_numpy(np.ascontiguousarray(b, dtype=np.float32)) \
            .to(device).requires_grad_(False)
        y = torch.nn.functional.conv1d(x, wt, bias=bt, dilation=d,
                                       padding=pad)
        assert y.shape == (n, idx.size, L)
        maps[:, idx, :] = y
        del wt, bt, y
    del x
    return maps


def _layer2_map(maps, kernels, device, torch):
    """Second random conv layer on the selected maps: (n, K2, L)."""
    l, d, w, b = kernels
    pad = ((l - 1) * d) // 2
    wt = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)) \
        .to(device).requires_grad_(False)
    bt = torch.from_numpy(np.ascontiguousarray(b, dtype=np.float32)) \
        .to(device).requires_grad_(False)
    y = torch.nn.functional.conv1d(maps, wt, bias=bt, dilation=d, padding=pad)
    del wt, bt
    return y


def _layer2_kernels(Cin: int, K2: int, seed: int):
    rng = np.random.default_rng(int(seed) + 991)
    l, d = 9, 1
    w = rng.standard_normal((int(K2), int(Cin), l))
    b = rng.uniform(-1.0, 1.0, size=(int(K2),))
    return l, d, w, b


def probe_E(blocks, y_fit, rows0, tasks0, cfg) -> dict:
    """Two-layer random conv net; map ranking and pooling are label free."""
    rows0 = assert_task0_rows(y_fit, rows0, tasks0)
    K1 = int(cfg.get("layer1_kernels", 1024))
    keep = int(cfg.get("keep_maps", 256))
    K2 = int(cfg.get("layer2_kernels", 512))
    seed = int(cfg.get("seed", SEED))
    Xs = _splits(blocks)
    torch, device = _torch_ctx()
    per_kernel = _rocket_kernels(Xs[0].shape[1], K1, seed)
    assert sum(len(t[2]) for t in per_kernel) == K1

    # label-free map ranking on the task-0 fit rows only
    sum1 = np.zeros(K1, dtype=np.float64)
    sumsq = np.zeros(K1, dtype=np.float64)
    count = 0
    with torch.no_grad():
        for i in range(0, rows0.size, 512):
            idx = rows0[i:i + 512]
            m = _conv_maps(Xs[0][idx], per_kernel, K1, device, torch)
            arr = m.reshape(m.shape[0], K1, -1)
            sum1 += arr.sum(dim=(0, 2)).double().cpu().numpy()
            sumsq += (arr ** 2).sum(dim=(0, 2)).double().cpu().numpy()
            count += arr.shape[0] * arr.shape[2]
            del m, arr
    mean = sum1 / max(count, 1)
    var = np.maximum(sumsq / max(count, 1) - mean ** 2, 0.0)
    order = np.argsort(-var, kind="stable")[:keep]
    assert order.size == keep
    keep_idx = torch.from_numpy(np.sort(order.astype(np.int64))).to(device)

    kernels2 = _layer2_kernels(keep, K2, seed)
    feats = []
    with torch.no_grad():
        for X in Xs:
            out = np.empty((X.shape[0], 2 * K2), dtype=np.float32)
            for i in range(0, X.shape[0], 512):
                j = min(i + 512, X.shape[0])
                m = _conv_maps(X[i:j], per_kernel, K1, device, torch)
                sel = m.index_select(1, keep_idx).contiguous()
                del m
                y = _layer2_map(sel, kernels2, device, torch)
                del sel
                ppv = (y > 0).to(torch.float32).mean(dim=2)
                mpv = torch.clamp(y, min=0.0).mean(dim=2)
                out[i:j] = torch.cat([ppv, mpv], dim=1).cpu().numpy()
                del y, ppv, mpv
            feats.append(out)
    out = _pack("E", feats)
    return {"E": out,
            "_selection": {"kept_map_var": float(var[np.sort(order)].mean())}}


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #
PROBES = ("A", "B", "C", "D", "E")


def build_probe(name: str, blocks, y_fit, rows0, tasks0, cfg) -> dict:
    name = str(name).upper()
    assert name in PROBES, name
    t0 = time.perf_counter()
    fn = {"A": probe_A, "B": probe_B, "C": probe_C, "D": probe_D,
          "E": probe_E}[name]
    out = fn(blocks, y_fit, rows0, tasks0, cfg)
    for key, val in out.items():
        if key.startswith("_"):
            continue
        assert val["fit"].shape[0] == blocks["X_fit"].shape[0]
        assert val["tst"].shape[0] == blocks["X_tst"].shape[0]
    sec = time.perf_counter() - t0
    return {"blocks": out, "seconds": float(sec)}
