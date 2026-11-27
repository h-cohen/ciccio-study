"""Spec PREREG_N2: whitened bias-free MiniRocket MPV0 + per-class GMM.

Training-free feature front end, fixed by the pre-registration
(``PREREG_N2.md``, commit f9e07b7):

    input      official TSCIL preprocessing (``x22_features.input_norm``:
               identity for GrabMyo, the TSCIL per-sample norm elsewhere);
               channels ``[x_w, |x|, MA(|x|, 8)]`` with
               ``x_w = W x``, ``W = (Sigma_0 + s I)^(-1/2)``, ``Sigma_0`` the
               channel covariance of the **task-0 fit rows only** and ``s``
               the Ledoit-Wolf shrinkage fitted there (``x21_feats``,
               the x24 ``wx`` setting).
    transform  MiniRocket fixed 84 kernels / length 9 / weights {-1, 2},
               aeon dilations, threshold 0, MPV0 = mean(C * 1[C > 0])
               (``x22_rocket`` K1 bias-free + ``x24_combo.pool_blocks``).
    projection per-feature standardiser + PCA to p = 64, both fitted on the
               task-0 fit rows only and frozen (x22's standardiser; the PCA
               basis from the N2-owned float64 CPU twin of
               ``x22_features.fit_pca``, ``src/n2_pca``, because torch's
               CPU float32 eigh aborts on GrabMyo-sized Grams).
    head       per class a full-covariance Gaussian mixture, K = 32 (variant
               A) capped at ``floor(n_c / 10)``, or K per class by BIC over
               {4, 8, 16, 32, 64} (variant B, same cap); EM with Ledoit-Wolf
               shrinkage, seeded, max_iter 10 (``x14_heads.GMMHead``), fitted
               once when the class arrives on that class's fit rows only,
               never updated.  Prediction = argmax over seen classes of the
               mixture log-likelihood (equal class priors).

No gradient, no optimiser, no stored exemplars.  Every fitted statistic reads
task-0 fit rows only and says so with an assertion
(``x21_feats.assert_task0_rows``).
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_ID = "n2"

DATASETS = ("har", "uwave", "dailysports", "wisdm", "grabmyo")
VARIANTS = ("A", "B")

N_KERNELS = 10_000          # MiniRocket: 84 kernels x aeon dilations
P_PCA = 64
K_FIXED = 32
K_GRID_BIC = (4, 8, 16, 32, 64)
MAX_ITER = 10
CAP_DIV = 10
ENV_WINDOW = 8
K1_BATCH = 128
SPLITS = ("fit", "val", "tst")

# Decision-rule references (PREREG_N2.md, "Decision rules").
TRACE = {"grabmyo": 82.46, "har": 90.06, "uwave": 93.22,
         "dailysports": 98.52, "wisdm": 80.02}
TRACE_MEAN = 88.85
TSACL_MEAN = 84.61

# The one run disclosed before the pre-registration: reported, never pooled.
EXPLORATION_SEEN = ("grabmyo", 0, 0)


# --------------------------------------------------------------------------- #
# splits, task-0 rows, integrity guards
# --------------------------------------------------------------------------- #
def dataset_tasks(dataset: str, order_idx: int):
    """Class order and per-task class lists of one TSCIL run."""
    from src.tscil_data import class_order, task_classes

    assert dataset in DATASETS, dataset
    order = class_order(dataset, int(order_idx))
    tasks = task_classes(dataset, order, "all")
    return order, tasks


def task0_rows(y_fit: np.ndarray, tasks0) -> np.ndarray:
    """Fit rows of the first task, checked to carry only task-0 labels."""
    from src import x21_feats as f21

    y_fit = np.asarray(y_fit, dtype=np.int64)
    rows0 = np.flatnonzero(np.isin(y_fit, np.asarray(tasks0, dtype=np.int64)))
    return f21.assert_task0_rows(y_fit, rows0, tasks0)


def is_exploration_seen(dataset: str, order: int, seed: int) -> bool:
    return (str(dataset), int(order), int(seed)) == EXPLORATION_SEEN


# --------------------------------------------------------------------------- #
# input: TSCIL preprocessing + whitened channels
# --------------------------------------------------------------------------- #
def normalized_blocks(blocks: dict, dataset: str) -> dict:
    """Apply the fixed TSCIL input normalisation to every split (non-fitted)."""
    from src import x22_features as xf

    out = {"n_classes": int(blocks["n_classes"])}
    for split in SPLITS:
        out[f"X_{split}"] = xf.input_norm(blocks[f"X_{split}"], dataset)
        out[f"y_{split}"] = np.asarray(blocks[f"y_{split}"], dtype=np.int64)
    return out


def fit_whitening(X_fit: np.ndarray, y_fit: np.ndarray, rows0,
                  tasks0) -> tuple[np.ndarray, np.ndarray]:
    """``(W, mu)`` from the task-0 fit rows only (x21 guard inside)."""
    from src import x21_feats as f21

    return f21.fit_zca_task0(np.asarray(X_fit, dtype=np.float32),
                             np.asarray(y_fit, dtype=np.int64),
                             rows0, tasks0)


def whitened_channels(blocks_norm: dict, W: np.ndarray, mu: np.ndarray) -> dict:
    """``[x_w, |x|, MA(|x|, 8)]`` for every split (the x24 ``wx`` mode)."""
    from src import x24_combo as x24

    chans = x24.whitened_channels(blocks_norm, W, mu, "wx")
    n_ch = int(blocks_norm["X_fit"].shape[1])
    for split in SPLITS:
        assert chans[split].shape[1] == 3 * n_ch
        assert np.isfinite(chans[split]).all()
    return chans


# --------------------------------------------------------------------------- #
# transform: MiniRocket K1 bias-free + MPV0 (no fitted state in the pooling)
# --------------------------------------------------------------------------- #
def pool_mpv0(chans: dict, n_kernels: int, seed: int, device,
              fit_rows: np.ndarray, batch: int = K1_BATCH) -> dict:
    """MPV0 blocks of every split from one bias-free MiniRocket bank.

    MPV0 = mean_t(C * 1[C > 0]) is the x22 ``p1`` pooling and a pure per-row
    function of one convolution output (no fitted state); computing only that
    column set avoids the other poolings.  ``tests/test_n2.py`` checks it
    against ``x24_combo.pool_blocks`` on the same bank.
    """
    import torch

    from src import x22_rocket as rk

    n_ch = int(chans["fit"].shape[1])
    n_time = int(chans["fit"].shape[2])
    bank = rk.KernelBank("K1", n_ch, n_time, int(n_kernels), int(seed),
                         device, fit_rows=np.asarray(fit_rows,
                                                     dtype=np.float32))
    assert bank.kernel == "K1"
    dev = torch.device(device)
    raw = {}
    for split in SPLITS:
        X = np.asarray(chans[split], dtype=np.float32)
        assert X.ndim == 3 and X.shape[1] == n_ch and X.shape[2] == n_time
        if X.shape[0] == 0:
            raw[split] = np.empty((0, bank.n_features), dtype=np.float32)
            continue
        parts = []
        for i0 in range(0, X.shape[0], int(batch)):
            xb = torch.from_numpy(
                np.ascontiguousarray(X[i0:i0 + int(batch)])).to(dev)
            C = torch.cat(rk.k1_conv_biasfree(xb, bank.params, dev), dim=1)
            assert C.shape[1] == bank.n_features, (C.shape, bank.n_features)
            p1 = torch.clamp_min(C, 0.0).sum(dim=-1) / float(C.shape[2])
            parts.append(p1.to(torch.float32).cpu().numpy())
            del xb, C, p1
        block = np.concatenate(parts, axis=0).astype(np.float32)
        assert block.shape == (X.shape[0], bank.n_features)
        assert np.isfinite(block).all()
        raw[split] = block
    del bank
    return raw


# --------------------------------------------------------------------------- #
# projection: standardiser + PCA on the task-0 fit rows only
# --------------------------------------------------------------------------- #
def fit_projection(P0: np.ndarray, rows0, y_fit, tasks0,
                   p: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frozen standardiser + PCA from task-0 fit rows; labels asserted.

    Same contract as ``x24_combo.fit_frozen`` (only ``P0[rows0]`` is read,
    x22's standardiser, ``p_eff = min(p, n - 1, d)`` PCA columns), except
    the PCA basis comes from the N2-owned float64 CPU twin
    ``src.n2_pca.fit_pca_cpu64``: torch 2.5.1's CPU float32 eigh aborts on
    GrabMyo-sized Grams (oneMKL ``SSYEVD`` rejects the LWORK torch passes
    for n >= 2895; GrabMyo's task-0 Grams have n ~ 3210-3611), which killed
    all 50 GrabMyo runs of the first confirmatory sweep.  Same math, same
    task-0 rows, same p; no hyperparameter of ``PREREG_N2.md`` changes.
    """
    from src import n2_pca
    from src import x21_feats as f21
    from src import x22_features as xf

    y_fit = np.asarray(y_fit, dtype=np.int64)
    rows0 = np.asarray(rows0, dtype=np.int64)
    rows0 = f21.assert_task0_rows(y_fit, rows0, tasks0)
    P0 = np.asarray(P0, dtype=np.float32)
    assert rows0.ndim == 1 and rows0.size > int(p) > 0
    assert np.unique(rows0).size == rows0.size
    assert rows0.min() >= 0 and rows0.max() < P0.shape[0]
    block0 = P0[rows0]
    mean, std = xf.fit_standardizer(block0)
    Z0 = xf.apply_standardizer(block0, mean, std)
    V = n2_pca.fit_pca_cpu64(Z0, int(p))
    assert V.shape[1] == int(p), (V.shape, p)
    return mean, std, V


def apply_projection(P: np.ndarray, mean, std, V) -> np.ndarray:
    from src import x24_combo as x24

    Z = x24.apply_frozen(np.asarray(P, dtype=np.float32), mean, std, V,
                         device="cpu")
    assert Z.shape == (P.shape[0], V.shape[1])
    return Z


def project_blocks(raw: dict, rows0, y_fit, tasks0,
                   p: int) -> tuple[dict, tuple]:
    mean, std, V = fit_projection(raw["fit"], rows0, y_fit, tasks0, p)
    Z = {s: apply_projection(raw[s], mean, std, V) for s in SPLITS}
    return Z, (mean, std, V)


# --------------------------------------------------------------------------- #
# features: one (dataset, order, seed) -> projected blocks
# --------------------------------------------------------------------------- #
def build_features(blocks: dict, dataset: str, order_idx: int, seed: int,
                   n_kernels: int = N_KERNELS, p: int = P_PCA,
                   device="cpu") -> dict:
    """Whitened channels -> MPV0 -> frozen standardiser + PCA."""
    y_fit = np.asarray(blocks["y_fit"], dtype=np.int64)
    order, tasks = dataset_tasks(dataset, order_idx)
    tasks0 = tasks[0]
    rows0 = task0_rows(y_fit, tasks0)

    t0 = time.perf_counter()
    norm = normalized_blocks(blocks, dataset)
    W, mu = fit_whitening(norm["X_fit"], y_fit, rows0, tasks0)
    chans = whitened_channels(norm, W, mu)
    del norm
    raw = pool_mpv0(chans, n_kernels, seed, device, chans["fit"][rows0])
    del chans
    d_raw = int(raw["fit"].shape[1])
    Z, frozen = project_blocks(raw, rows0, y_fit, tasks0, p)
    del raw
    sec = time.perf_counter() - t0
    assert Z["fit"].shape[1] == int(p)
    return {
        "Z": Z, "frozen": frozen, "rows0": rows0, "tasks": tasks,
        "class_order": order, "d_raw": d_raw, "p": int(p),
        "n_task0_fit": int(rows0.size), "sec_feat": float(sec),
    }


# --------------------------------------------------------------------------- #
# head: per-class full-covariance GMM (x14), K capped per class
# --------------------------------------------------------------------------- #
def class_cap(n_c: int) -> int:
    """``floor(n_c / 10)``, the pre-registered per-class component cap."""
    return max(int(n_c) // CAP_DIV, 1)


def variant_a_k(n_c: int) -> int:
    """Variant A: K = 32, capped at ``floor(n_c / 10)``."""
    return int(min(K_FIXED, class_cap(n_c)))


def bic_candidates(n_c: int, grid=K_GRID_BIC) -> tuple[int, ...]:
    """Variant B: grid values that respect the per-class cap."""
    cap = class_cap(n_c)
    cands = tuple(int(k) for k in grid if int(k) <= cap)
    if cands:
        return cands
    return (max(1, min(cap, int(min(grid)))),)


def bic_select(Zc: np.ndarray, seed: int, max_iter: int = MAX_ITER,
               grid=K_GRID_BIC) -> dict:
    """BIC over the candidate K for one class, using that class's rows only."""
    from src import x14_heads as x14

    Zc = np.asarray(Zc, dtype=np.float64)
    n, p = Zc.shape
    table = []
    for k in bic_candidates(n, grid=grid):
        head = x14.GMMHead(1, "full", int(k), seed=int(seed),
                           max_iter=int(max_iter), device="cpu")
        head.fit_class(0, Zc)
        loglik = float(head.scores(Zc)[:, 0].sum())
        n_par = int((k - 1) + k * p + k * p * (p + 1) // 2)
        bic = float(-2.0 * loglik + n_par * np.log(float(n)))
        table.append({"k": int(k), "loglik": loglik, "n_par": n_par,
                      "bic": bic})
        del head
    best = min(table, key=lambda r: r["bic"])
    assert best["k"] in bic_candidates(n, grid=grid)
    return {"best": best, "table": table}


class PerClassMix:
    """One full-covariance GMM per class, each with its own K.

    ``fit_class`` is a pure function of that class's rows and (seed, class
    index): fitting the classes in any order gives identical scores.
    """

    def __init__(self, n_classes: int, variant: str, seed: int,
                 max_iter: int = MAX_ITER, grid=K_GRID_BIC, device="cpu"):
        assert variant in VARIANTS, variant
        self.n_classes = int(n_classes)
        self.variant = variant
        self.seed = int(seed)
        self.max_iter = int(max_iter)
        self.grid = tuple(int(k) for k in grid)
        self.device = device
        self.heads: dict[int, object] = {}
        self.ks: dict[int, int] = {}
        self.bic: dict[int, list] = {}
        self.fitted: list[int] = []

    def fit_class(self, c: int, X: np.ndarray) -> int:
        from src import x14_heads as x14

        c = int(c)
        assert 0 <= c < self.n_classes
        assert c not in self.heads, "a class is fitted once and never updated"
        X = np.asarray(X, dtype=np.float32)
        assert X.ndim == 2 and X.shape[0] > 1
        if self.variant == "A":
            k = variant_a_k(X.shape[0])
            self.bic[c] = []
        else:
            sel = bic_select(X, seed=self.seed + 1000 * c,
                             max_iter=self.max_iter, grid=self.grid)
            k = int(sel["best"]["k"])
            self.bic[c] = sel["table"]
        assert X.shape[0] > k, (c, X.shape[0], k)
        head = x14.GMMHead(self.n_classes, "full", int(k), seed=self.seed,
                           max_iter=self.max_iter, device=self.device)
        head.fit_class(c, X)
        assert head.fitted == [c]
        self.heads[c] = head
        self.ks[c] = int(k)
        self.fitted.append(c)
        self.fitted.sort()
        return int(k)

    def scores(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        assert X.ndim == 2 and len(self.fitted) > 0
        out = np.empty((X.shape[0], len(self.fitted)), dtype=np.float64)
        for j, c in enumerate(self.fitted):
            out[:, j] = self.heads[c].scores(X)[:, 0]
        assert np.isfinite(out).all()
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.fitted)[self.scores(X).argmax(axis=1)]

    def state_bytes(self) -> int:
        return int(sum(self.heads[c].state_bytes() for c in self.fitted))


# --------------------------------------------------------------------------- #
# one incremental run
# --------------------------------------------------------------------------- #
def run_incremental(Z: dict, y_fit, y_tst, dataset: str, order_idx: int,
                    variant: str, seed: int, n_classes: int,
                    device="cpu", max_iter: int = MAX_ITER) -> dict:
    """One TSCIL run: classes arrive task by task, 2 per task."""
    from src import x14_heads as x14
    from src import x17_gmm_incr as x17

    assert variant in VARIANTS, variant
    y_fit = np.asarray(y_fit, dtype=np.int64)
    y_tst = np.asarray(y_tst, dtype=np.int64)
    _order, tasks = dataset_tasks(dataset, order_idx)
    T = len(tasks)
    assert T * len(tasks[0]) == int(n_classes), (T, tasks, n_classes)
    assert np.isin(y_tst, np.arange(int(n_classes))).all()

    head = PerClassMix(int(n_classes), variant, int(seed), max_iter=max_iter,
                       device=device)
    task_idx = [np.flatnonzero(np.isin(y_tst, tcs)) for tcs in tasks]
    a = np.full((T, T), np.nan, dtype=np.float64)
    pooled_steps: list[float] = []
    seen: list[int] = []
    t0 = time.perf_counter()
    for t, tcs in enumerate(tasks):
        for c in tcs:
            sel = y_fit == int(c)
            assert sel.sum() > 0
            head.fit_class(int(c), Z["fit"][sel])
            seen.append(int(c))
        assert head.fitted == sorted(seen)
        pred = head.predict(Z["tst"])
        for s in range(t + 1):
            idx = task_idx[s]
            a[t, s] = x14.accuracy(pred[idx], y_tst[idx])
        mask = np.isin(y_tst, seen)
        pooled_steps.append(x14.accuracy(pred[mask], y_tst[mask]))
        del pred
    sec = time.perf_counter() - t0
    out = x17.summarize(a, pooled_steps)
    out.update({
        "n_classes": int(n_classes), "n_tasks": int(T),
        "n_fit": int(y_fit.size), "n_tst": int(y_tst.size),
        "head_sec": float(sec),
        "K_per_class": {str(c): int(head.ks[c]) for c in head.fitted},
        "K_selection": ("fixed_cap" if variant == "A" else "bic"),
        "bic": {str(c): head.bic[c] for c in head.fitted
                if head.bic[c]} if variant == "B" else {},
        "state_bytes": int(head.state_bytes()),
    })
    return out


def retained_mib(run: dict, frozen) -> float:
    """fp32 retained state: per-class mixtures + PCA basis + standardiser."""
    mean, std, V = frozen
    nbytes = int(run["state_bytes"]) + int(V.size + mean.size + std.size) * 4
    return float(nbytes) / 2 ** 20


# --------------------------------------------------------------------------- #
# provenance
# --------------------------------------------------------------------------- #
def git_hash() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT),
                             check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    h = out.stdout.strip()
    assert len(h) >= 7
    return h
