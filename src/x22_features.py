"""Spec x22_freerocket N1: frozen task-0 blocks (standardiser + PCA).

Stage A of the N1 pipeline.  For one (dataset, order, kernel) it computes the
raw pooling blocks, fits the per-feature standardiser and a PCA-128 on the
**task-0 fit rows only**, and freezes them.  Every split is then projected with
those frozen statistics.  No val/test row and no non-task-0 fit row ever
informs a fitted statistic (asserted by tests/test_x22.py).

Cached artefacts (float32, ``n x 128`` per split, per pooling set):

    results/raw_x22/blocks/<dataset>_<kernel>_o<order>/<pool>_<split>.npy
    results/raw_x22/blocks/<dataset>_<kernel>_o<order>/meta.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BLOCK_ROOT = REPO_ROOT / "results" / "raw_x22" / "blocks"
P_DEFAULT = 128
ENV_WINDOW = 8


# --------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------- #
def input_norm(X: np.ndarray, dataset: str) -> np.ndarray:
    """Spec x22 input normalisation: identity for GrabMyo, TSCIL for WISDM.

    TSCIL applies no normalisation to WISDM (``src.features.NORM_BY_DATASET``
    maps it to the identity), so both datasets enter the kernels as raw
    ``[x, |x|, env]`` channels here.  The function is kept explicit so the
    spec's choice is visible and checked.
    """
    from src import features

    X = np.asarray(X, dtype=np.float32)
    assert X.ndim == 3 and np.isfinite(X).all()
    if dataset == "grabmyo":
        out = X
    else:
        out = features.normalize_input(X, dataset)
    assert out.shape == X.shape and np.isfinite(out).all()
    return np.ascontiguousarray(out, dtype=np.float32)


def channels(X: np.ndarray, dataset: str) -> np.ndarray:
    """``[x, |x|, env(window 8)]`` on the normalised signal."""
    from src import x4_grabmyo as x4

    return x4.emg_channels(input_norm(X, dataset), window=ENV_WINDOW)


def splits(dataset: str, seed: int):
    """Fit / test blocks of the x1 dev split (val unused by this spec)."""
    from src import featcache

    b = featcache.dev_split(dataset, int(seed), dry=False)
    return b


def task0_rows(y_fit: np.ndarray, dataset: str, order_idx: int) -> np.ndarray:
    from src.tscil_data import class_order, task_classes

    tasks = task_classes(dataset, class_order(dataset, order_idx), "all")
    rows = np.flatnonzero(np.isin(y_fit, tasks[0]))
    assert rows.size > 1
    assert np.isin(y_fit[rows], tasks[0]).all()
    return rows


# --------------------------------------------------------------------------- #
# frozen standardiser + PCA (task-0 rows only)
# --------------------------------------------------------------------------- #
def fit_standardizer(P0: np.ndarray):
    P0 = np.asarray(P0, dtype=np.float64)
    assert P0.ndim == 2 and P0.shape[0] > 1
    mean = P0.mean(axis=0)
    std = P0.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    assert np.isfinite(mean).all() and (std > 0).all()
    return mean.astype(np.float32), std.astype(np.float32)


def apply_standardizer(P: np.ndarray, mean, std) -> np.ndarray:
    P = np.asarray(P, dtype=np.float32)
    assert P.ndim == 2 and P.shape[1] == mean.size
    out = (P - mean) / std
    assert np.isfinite(out).all()
    return out


def fit_pca(Z0: np.ndarray, p: int, device="cpu") -> np.ndarray:
    """PCA basis (d, p) of already-standardised task-0 rows, via the Gram."""
    import torch

    Z0 = np.asarray(Z0, dtype=np.float32)
    n, d = Z0.shape
    p_eff = int(min(int(p), n - 1, d))
    dev = torch.device(device)
    Z = torch.from_numpy(np.ascontiguousarray(Z0)).to(dev)
    gram = Z @ Z.T
    S, U = torch.linalg.eigh(gram)
    S = S.flip(0)[:p_eff].clamp(min=0.0)
    U = U.flip(1)[:, :p_eff]
    V = (Z.T @ U) / torch.sqrt(S.clamp(min=1e-12)).unsqueeze(0)
    V = V.to(torch.float32).cpu().numpy()
    assert V.shape == (d, p_eff) and np.isfinite(V).all()
    return V


def project(P: np.ndarray, mean, std, V: np.ndarray, device="cpu",
            chunk: int = 4096) -> np.ndarray:
    import torch

    Z = apply_standardizer(P, mean, std)
    dev = torch.device(device)
    Vt = torch.from_numpy(np.ascontiguousarray(V)).to(dev)
    out = np.empty((Z.shape[0], V.shape[1]), dtype=np.float32)
    for i in range(0, Z.shape[0], int(chunk)):
        j = min(i + int(chunk), Z.shape[0])
        out[i:j] = (torch.from_numpy(np.ascontiguousarray(Z[i:j])).to(dev)
                    @ Vt).cpu().numpy()
    assert np.isfinite(out).all()
    return out


# --------------------------------------------------------------------------- #
# stage A: one (dataset, order, kernel)
# --------------------------------------------------------------------------- #
def freeze(get_block, rows0: np.ndarray, pools, p: int, device="cpu") -> dict:
    """Freeze standardiser + PCA per pooling from the task-0 rows only.

    ``get_block(row_indices)`` returns {pool: (len(row_indices), d)}.  It is
    called **only** with ``rows0``: this is the leak-free contract, checked by
    a spy in tests/test_x22.py.
    """
    rows0 = np.asarray(rows0, dtype=np.int64)
    assert rows0.ndim == 1 and rows0.size > 1
    assert rows0.min() >= 0
    frozen = {}
    raw0 = get_block(rows0)
    assert set(raw0) == set(pools), (sorted(raw0), sorted(pools))
    for pool in pools:
        block = np.asarray(raw0[pool])
        assert block.shape[0] == rows0.size
        mean, std = fit_standardizer(block)
        Z0 = apply_standardizer(block, mean, std)
        frozen[pool] = (mean, std, fit_pca(Z0, p, device=device))
        del Z0
    return frozen


def block_dir(dataset: str, kernel: str, order_idx: int,
              dry: bool = False) -> Path:
    tag = f"{dataset}_{kernel}_o{int(order_idx)}" + ("_dry" if dry else "")
    return BLOCK_ROOT / tag


def build(dataset: str, order_idx: int, kernel: str, n_kernels: int,
          seed: int, device, p: int = P_DEFAULT, batch: int | None = None,
          force: bool = False, verbose: bool = True,
          max_rows: int | None = None) -> dict:
    """Compute and cache the frozen PCA blocks for one kernel."""
    from src import x22_rocket as rk

    dry = bool(n_kernels != 10_000 or (max_rows is not None))
    out_dir = block_dir(dataset, kernel, int(order_idx), dry=dry)
    meta_path = out_dir / "meta.json"
    if meta_path.is_file() and not force:
        meta = json.loads(meta_path.read_text())
        if (meta.get("max_rows") == max_rows
                and all((out_dir / f"{pool}_{sp}.npy").is_file()
                        for pool in meta["pools"] for sp in ("fit", "test"))):
            return meta

    t_all = time.perf_counter()
    b = splits(dataset, seed)
    y_fit, y_tst = b["y_fit"], b["y_tst"]
    A_fit = channels(b["X_fit"], dataset)
    A_tst = channels(b["X_tst"], dataset)
    if max_rows is not None:
        rng = np.random.default_rng(int(seed))
        keep_f = np.sort(rng.choice(A_fit.shape[0],
                                    size=min(int(max_rows), A_fit.shape[0]),
                                    replace=False))
        keep_t = np.sort(rng.choice(A_tst.shape[0],
                                    size=min(int(max_rows), A_tst.shape[0]),
                                    replace=False))
        A_fit, y_fit = A_fit[keep_f], y_fit[keep_f]
        A_tst, y_tst = A_tst[keep_t], y_tst[keep_t]
    rows0 = task0_rows(y_fit, dataset, int(order_idx))
    assert rows0.size > p, (rows0.size, p)
    n_ch, L = int(A_fit.shape[1]), int(A_fit.shape[2])

    if kernel in ("K1", "K1b"):
        bank = rk.KernelBank(kernel, n_ch, L, n_kernels, seed, device,
                             fit_rows=A_fit[rows0])
    else:
        bank = rk.KernelBank(kernel, n_ch, L, n_kernels, seed, device)
    bs = int(batch) if batch else (256 if kernel != "K2" else 64)

    # pass 1: pool the task-0 fit rows only and freeze the statistics
    t0 = time.perf_counter()
    frozen = freeze(lambda idx: bank.blocks(A_fit[idx], batch=bs),
                    rows0, bank.pools, p, device=device)
    t_freeze = time.perf_counter() - t0

    # pass 2: project every fit and test row with the frozen statistics
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    for split, A in (("fit", A_fit), ("test", A_tst)):
        raw = bank.blocks(A, batch=bs)
        for pool in bank.pools:
            mean, std, V = frozen[pool]
            Z = project(raw[pool], mean, std, V, device=device)
            assert Z.shape == (A.shape[0], V.shape[1])
            np.save(out_dir / f"{pool}_{split}.npy", Z)
        del raw
    t_proj = time.perf_counter() - t0

    meta = {
        "dataset": dataset, "kernel": kernel, "order": int(order_idx),
        "seed": int(seed), "n_kernels": int(n_kernels), "p": int(p),
        "pools": list(bank.pools),
        "pool_cols": {p_: int(rk.POOL_COLS[p_]) for p_ in bank.pools},
        "raw_features": int(bank.n_features),
        "n_channels": n_ch, "n_timepoints": L,
        "n_fit": int(A_fit.shape[0]), "n_test": int(A_tst.shape[0]),
        "n_task0_fit": int(rows0.size), "max_rows": max_rows,
        "sec_freeze": float(t_freeze), "sec_project": float(t_proj),
        "sec_total": float(time.perf_counter() - t_all),
        "dry": dry,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    np.save(out_dir / "y_fit.npy", np.asarray(y_fit, dtype=np.int64))
    np.save(out_dir / "y_test.npy", np.asarray(y_tst, dtype=np.int64))
    if verbose:
        print(f"[x22] blocks {dataset} {kernel} o{order_idx}: "
              f"raw={bank.n_features} pools={len(bank.pools)} "
              f"freeze={t_freeze:.1f}s project={t_proj:.1f}s", flush=True)
    return meta


def load(dataset: str, kernel: str, order_idx: int, pool: str,
         split: str, dry: bool = False) -> np.ndarray:
    path = block_dir(dataset, kernel, order_idx, dry=dry) / f"{pool}_{split}.npy"
    Z = np.load(path)
    assert Z.ndim == 2 and np.isfinite(Z).all()
    return Z


def load_labels(dataset: str, kernel: str, order_idx: int,
                split: str, dry: bool = False) -> np.ndarray:
    assert split in ("fit", "test")
    name = "y_fit.npy" if split == "fit" else "y_test.npy"
    y = np.load(block_dir(dataset, kernel, order_idx, dry=dry) / name)
    assert y.ndim == 1 and y.size > 0
    return y
