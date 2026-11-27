"""Spec x26_dualhead, branch B-R: PREREG_N3_WISDM (F2 + H3) with scores.

Exactly the pre-registered N3 recipe (``PREREG_N3_WISDM.md``), reusing
``src/x25_feats`` / ``src/x25_heads`` / ``src/x25_run`` by import and changing
nothing about them:

    input      TSCIL preprocessing (identity for WISDM/GrabMyo), channels
               ``[x, |x|, MA(|x|, 8)]``;
    features   F2 = MiniRocket 10k PPV + MPV with the parameters (channel
               combinations, dilations, quantile biases) fitted on the task-0
               fit rows only, plus the x4 classic EMG and channel-covariance
               tangent blocks; per-feature standardiser from the task-0 fit
               rows, frozen;
    head       H3: one fixed Gaussian ReLU lift, M = 40 000 (seeded), exact
               recursive ridge on the lift (G, C sufficient statistics, label
               expansion), lambda re-chosen after every task by exact GCV from
               the fit statistics only (logspace(-3, 7, 41)); score
               ``s_R(c) = ridge output``.

The implementation repeats ``x25_heads.EnsembleLiftRidge.run`` step by step
(same member, same seeds, same order of lift / add_task / solve / score) so
the A_T of WISDM order 0 seed 0 is the N3 value 82.57 (checked in
``tests/test_x26.py``), but it returns the per-sample score matrix of every
task step instead of only accuracies, plus the shared task-0 VAL scores and
``tau`` (the SD of s_R over the task-0 fit rows) for rule R5.

Feature blocks are read from the x25 cache when present and otherwise built in
memory without writing to disk (the machine's disks are nearly full); the
recipe is unchanged.
"""

from __future__ import annotations

import time

import numpy as np

from src import x4_grabmyo as x4
from src import x13_minirocket as mr
from src import x22_features as xf22
from src import x25_feats as xf
from src import x25_heads as xh
from src import x25_run as xr
from src.head import standardize_fit
from src.tscil_data import load_dataset

DATASETS = ("har", "uwave", "dailysports", "wisdm", "grabmyo")
BRANCH_M = xh.LIFT_M_WIDE          # H3: 40 000
BRANCH_K = 1
FEATURE = "F2"


def _arrival_labels(split_idx, pos, y_tr, tasks) -> list[np.ndarray]:
    """Arrival-position labels of every task block (as x25_run.run_cell)."""
    out = []
    for t, idx in enumerate(split_idx):
        idx = np.asarray(idx, dtype=np.int64)
        lab = np.asarray(pos, dtype=np.int64)[np.asarray(y_tr)[idx]]
        assert np.isin(lab, np.arange(int(np.sum(
            [len(x) for x in tasks[:t + 1]])))).all()
        out.append(lab)
    return out


def _standardize_pair(raw_fit, raw_tst, rows0):
    mean, std = standardize_fit(np.asarray(raw_fit[rows0], dtype=np.float64))
    assert mean.shape == std.shape == (raw_fit.shape[1],)
    Z_fit = xr._apply_chunked(raw_fit, mean, std)
    Z_tst = xr._apply_chunked(raw_tst, mean, std)
    return Z_fit, Z_tst, mean, std


def _f2_block(Xn: np.ndarray, A: np.ndarray, params, device,
              batch: int) -> np.ndarray:
    """F2 = [PPV, classic EMG, covariance tangent, MPV] (x25 column order)."""
    from src import x26_rocket as xrocket

    assert A.shape == (Xn.shape[0], 3 * Xn.shape[1], Xn.shape[2])
    pools = xrocket.ppv_mpv(A, params, device=device, batch=batch)
    classic = x4.classic_emg_features(Xn)
    cov = x4.cov_tangent_features(Xn)
    blk = np.hstack([pools["ppv"], classic, cov, pools["mpv"]])
    blk = np.ascontiguousarray(blk, dtype=np.float32)
    assert blk.shape == (Xn.shape[0], int(params.n_features) * 2
                         + classic.shape[1] + cov.shape[1])
    assert np.isfinite(blk).all()
    return blk


def features(dataset: str, order: int, seed: int, n_kernels: int,
             cache_root, device: str, batch: int, val_rows,
             verbose: bool = True) -> dict:
    """F2 fit/test blocks (cache or in-memory) + optional shared VAL block."""
    dataset = str(dataset)
    t0 = time.perf_counter()
    X_tr, y_tr, X_te, y_te = load_dataset(dataset)
    sp = xf.splits(dataset, int(order), int(seed), y_tr=y_tr, y_te=y_te)
    cdir = xf.cache_dir(dataset, int(order), int(seed), int(n_kernels),
                        cache_root)
    have = (xf.load_meta(dataset, int(order), int(seed), int(n_kernels),
                         cache_root) is not None
            and (cdir / "split.json").is_file()
            and all((cdir / f"{FEATURE}_{s}.npy").is_file()
                    for s in ("fit", "test"))
            and (cdir / "params.npz").is_file())
    rows0 = np.asarray(sp["fit_idx"][0], dtype=np.int64)
    if have:
        raw_fit = xf.load_block(FEATURE, "fit", dataset, int(order), int(seed),
                                int(n_kernels), cache_root)
        raw_tst = xf.load_block(FEATURE, "test", dataset, int(order), int(seed),
                                int(n_kernels), cache_root)
        params = mr.Params.load(cdir / "params.npz")
        cached = xf.load_split(dataset, int(order), int(seed), int(n_kernels),
                              cache_root)
        for key in ("fit_idx", "test_idx"):
            assert len(cached[key]) == len(sp[key])
            for a, b in zip(cached[key], sp[key]):
                assert np.array_equal(np.asarray(a), np.asarray(b)), key
        assert cached["tasks"] == sp["tasks"]
        Z_fit, Z_tst, mean, std = _standardize_pair(raw_fit, raw_tst, rows0)
        del raw_fit, raw_tst
        if verbose:
            print(f"[x26-br] cache hit {cdir}", flush=True)
    else:
        Xn_fit = xf22.input_norm(X_tr, dataset)
        Xn_tst = xf22.input_norm(X_te, dataset)
        A_fit = x4.emg_channels(Xn_fit)
        A_tst = x4.emg_channels(Xn_tst)
        params = mr.fit_params(A_fit[rows0], n_kernels=int(n_kernels),
                               seed=int(seed))
        blk_fit = _f2_block(Xn_fit, A_fit, params, device, batch)
        blk_tst = _f2_block(Xn_tst, A_tst, params, device, batch)
        Z_fit, Z_tst, mean, std = _standardize_pair(blk_fit, blk_tst, rows0)
        del blk_fit, blk_tst, A_fit, A_tst, Xn_fit, Xn_tst
        if verbose:
            print(f"[x26-br] built {FEATURE} in memory "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)

    Z_val = None
    if val_rows is not None and len(val_rows):
        vr = np.asarray(val_rows, dtype=np.int64)
        Xn = xf22.input_norm(np.asarray(X_tr[vr]), dataset)
        A = x4.emg_channels(Xn)
        blk = _f2_block(Xn, A, params, device, batch)
        Z_val = xr._apply_chunked(blk, mean, std)
        del Xn, A, blk
    del X_tr, X_te
    assert Z_fit.shape[0] == int(y_tr.size), (Z_fit.shape, y_tr.size)
    assert Z_tst.shape[0] == int(y_te.size), (Z_tst.shape, y_te.size)
    return {"Z_fit": Z_fit, "Z_tst": Z_tst, "Z_val": Z_val, "sp": sp,
            "params": params, "mean": mean, "std": std, "y_tr": y_tr,
            "y_te": y_te, "n_train_rows": int(y_tr.size),
            "sec_feat": float(time.perf_counter() - t0),
            "cache_hit": bool(have), "cache_dir": str(cdir)}


def _add_task(mem: xh.MemberLiftRidge, a: int, b: int, labels,
              n_seen_after: int, accumulate_g: bool = True,
              chunk: int = 4096) -> None:
    """One task's rows into the member: labels + (optionally) the fp32 Gram.

    The Gram update is the x25 ``add_task`` formula ``G += Phi_t^T Phi_t`` in
    fp32, split into column chunks so that an 11 GiB GPU holds only
    ``d x chunk`` instead of the whole ``d x d`` product (G lives in host RAM).
    Scores are unaffected: ``solve`` reads ``Phi`` and the labels only.
    """
    a, b = int(a), int(b)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    assert 0 <= a < b <= mem.phi.shape[0]
    assert labels.shape == (b - a,)
    assert labels.min() >= 0 and labels.max() < int(n_seen_after)
    mem.labels[a:b] = labels
    mem.n_samples = b
    mem.n_seen = int(n_seen_after)
    if not accumulate_g:
        return
    block = mem.phi[a:b]
    d = int(mem.d)
    for j0 in range(0, d, int(chunk)):
        j1 = min(j0 + int(chunk), d)
        mem.G[:, j0:j1] += (block.T @ block[:, j0:j1]).cpu().numpy()
    assert np.isfinite(mem.G[:, min(d - 1, 0)]).all()


def run_br(dataset: str, order: int, seed: int, device: str = "cpu",
           m: int = BRANCH_M, k: int = BRANCH_K,
           n_kernels: int = xf.MINI_KERNELS, cache_root=None,
           val_rows=None, batch: int = 64, accumulate_g: bool = True,
           verbose: bool = True) -> dict:
    """One B-R run: per-step test scores, task-0 VAL scores and tau."""
    import torch

    if cache_root is None:
        cache_root = str(xf.CACHE_ROOT)
    t_all = time.perf_counter()
    dataset = str(dataset)
    order, seed, m = int(order), int(seed), int(m)
    assert dataset in DATASETS, dataset
    assert k == 1, "x26 uses H3 (one member)"
    feats = features(dataset, order, seed, n_kernels, cache_root, device,
                     batch, None if val_rows is None else val_rows,
                     verbose=verbose)
    sp = feats["sp"]
    Z_fit, Z_tst, Z_val = feats["Z_fit"], feats["Z_tst"], feats["Z_val"]
    y_tr, y_te = feats["y_tr"], feats["y_te"]
    tasks = sp["tasks"]
    n_classes = int(sp["n_classes"])
    T = len(tasks)
    d_raw = int(Z_fit.shape[1])
    assert len(tasks[0]) * T == n_classes

    pos = np.asarray(sp["pos_of_class"], dtype=np.int64)
    fit_idx = [np.asarray(f, dtype=np.int64) for f in sp["fit_idx"]]
    test_idx = [np.asarray(g, dtype=np.int64) for g in sp["test_idx"]]
    labels_fit = _arrival_labels(fit_idx, pos, y_tr, tasks)
    flat_ids = [int(c) for c in sp["order"]]
    n_test = int(y_te.size)
    assert int(sum(g.size for g in test_idx)) == n_test
    assert np.unique(np.concatenate(test_idx)).size == n_test

    ens = xh.EnsembleLiftRidge(
        d_raw, n_classes, m, k, seed,
        n_fit_max=int(sum(f.size for f in fit_idx)), grid=xh.GCV_GRID,
        device=device, eigh_dtype=torch.float32)
    mem = ens.make_member(0)
    ranges, start = [], 0
    for t in range(T):
        ranges.append((start, start + int(fit_idx[t].size)))
        start += int(fit_idx[t].size)
    for t in range(T):
        a, b = ranges[t]
        assert mem.lift_into(Z_fit[fit_idx[t]], a) == b
    del Z_fit
    test_phi = [mem.lift(Z_tst[test_idx[t]]) for t in range(T)]
    del Z_tst
    val_phi = mem.lift(Z_val) if Z_val is not None else None
    del Z_val
    mem.free_projection()

    scores: list[np.ndarray | None] = [None] * T
    seen_steps: list[np.ndarray] = []
    val_out = None
    tau = None
    lambdas: list[float] = []
    t0 = time.perf_counter()
    for t in range(T):
        a, b = ranges[t]
        _add_task(mem, a, b, labels_fit[t], int(sp["n_seen"][t]),
                  accumulate_g=bool(accumulate_g))
        lam, W, _diag = mem.solve()
        lambdas.append(float(lam))
        Wf = torch.from_numpy(W.astype(np.float32)).to(device)
        n_seen_t = int(sp["n_seen"][t])
        S_arr = np.zeros((n_test, n_seen_t), dtype=np.float64)
        for s in range(t + 1):
            sc = (test_phi[s] @ Wf).double().cpu().numpy()
            assert sc.shape == (test_idx[s].size, n_seen_t)
            S_arr[test_idx[s], :] = sc
        order_ids = np.asarray(flat_ids[:n_seen_t], dtype=np.int64)
        perm = np.argsort(order_ids, kind="stable")
        seen_cols = order_ids[perm]
        assert np.array_equal(seen_cols,
                              np.sort(np.asarray(flat_ids[:n_seen_t])))
        scores[t] = np.ascontiguousarray(S_arr[:, perm])
        seen_steps.append(seen_cols)
        if t == 0:
            fit0 = (mem.phi[:b] @ Wf).double().cpu().numpy()
            tau = float(np.std(fit0))
            assert tau > 0.0 and np.isfinite(tau)
            if val_phi is not None:
                Sv = (val_phi @ Wf).double().cpu().numpy()
                val_out = np.ascontiguousarray(Sv[:, perm])
        del Wf, S_arr
        if verbose:
            print(f"[x26-br] {dataset} o{order} s{seed} t{t + 1}/{T}: "
                  f"lambda={lam:.4g} n={b} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    assert all(s is not None for s in scores)
    sec_head = time.perf_counter() - t0
    del test_phi, val_phi
    out = {
        "branch": "B-R", "dataset": dataset, "order": order, "seed": seed,
        "device": str(device), "feature": FEATURE, "m": m, "k": k,
        "n_kernels": int(n_kernels), "d_raw": d_raw,
        "n_classes": n_classes, "n_fit": int(sum(f.size for f in fit_idx)),
        "n_tst": n_test, "n_task0_fit": int(fit_idx[0].size),
        "retained_mib": float(ens.state_mib()),
        "state_bytes": int(k * (m + 1) ** 2 * 4),
        "lambdas": lambdas, "tau": tau,
        "scores": scores,
        "seen_steps": [list(map(int, s)) for s in seen_steps],
        "val_scores": val_out,
        "val_seen": sorted(int(c) for c in tasks[0]),
        "val_labels": ([] if val_rows is None else
                       [int(v) for v in np.asarray(feats["y_tr"],
                                                   dtype=np.int64)[
                           np.asarray(val_rows, dtype=np.int64)]]),
        "tasks": [[int(c) for c in t] for t in tasks],
        "y_test": y_te,
        "g_accumulated": bool(accumulate_g),
        "cache_hit": bool(feats["cache_hit"]),
        "time_feat_sec": float(feats["sec_feat"]),
        "time_head_sec": float(sec_head),
        "time_sec": float(time.perf_counter() - t_all),
        "status": "ok",
    }
    return out
