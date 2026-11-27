"""Spec x26_dualhead, branch B-G: PREREG_N2 variant A with per-sample scores.

Exactly the pre-registered N2 variant-A recipe (``PREREG_N2.md``), reusing
``src/n2_method`` by import and changing nothing about it:

    input      TSCIL preprocessing; GrabMyo identity norm; channels
               ``[x_w, |x|, MA(|x|, 8)]`` with ``x_w = W x`` from the task-0
               fit rows only (x21 Ledoit-Wolf ZCA, the x24 ``wx`` setting);
    transform  aeon MiniRocket parameters (84 kernels, 10 000 columns) fitted
               on the task-0 fit rows only, bias-free threshold 0, MPV0;
    projection per-feature standardiser + PCA to p = 64 on the task-0 fit
               rows only, frozen;
    head       per class one full-covariance GMM, K = 32 capped at
               ``floor(n_c/10)``, Ledoit-Wolf-shrunk EM (seeded, max_iter 10),
               fitted once when the class arrives, never updated; equal
               priors, score ``s_G(c) = mixture log-likelihood``.

The only difference from ``src.n2_run`` is the output: instead of only the
accuracy matrix it returns the per-sample score matrix of every task step
(columns ordered by ascending class id, rows in canonical TSCIL test order),
plus the task-0 VAL scores used by the x26 selection rules.  Accuracy is
identical (the same ``PerClassMix`` calls, same rows, same order), which is
what ``tests/test_x26.py`` checks against the N2 report value 88.31.
"""

from __future__ import annotations

import time

import numpy as np

from src import featcache
from src import n2_method as n2
from src import x26_rocket as xr
from src import x13_minirocket as mr

SPLITS = ("fit", "val", "tst")


def build_features(blocks: dict, dataset: str, order_idx: int, seed: int,
                   n_kernels: int = n2.N_KERNELS, p: int = n2.P_PCA,
                   device: str = "cpu", batch: int = 64,
                   verbose: bool = True) -> dict:
    """The n2 feature front end with the fast (identical) conv of x26_rocket."""
    y_fit = np.asarray(blocks["y_fit"], dtype=np.int64)
    order, tasks = n2.dataset_tasks(dataset, order_idx)
    tasks0 = tasks[0]
    rows0 = n2.task0_rows(y_fit, tasks0)

    t0 = time.perf_counter()
    norm = n2.normalized_blocks(blocks, dataset)
    W, mu = n2.fit_whitening(norm["X_fit"], y_fit, rows0, tasks0)
    chans = n2.whitened_channels(norm, W, mu)
    del norm
    params = mr.fit_params(chans["fit"][rows0], n_kernels=int(n_kernels),
                           seed=int(seed))
    raw = {s: xr.mpv0(chans[s], params, device=device, batch=batch)
           for s in SPLITS}
    del chans
    d_raw = int(raw["fit"].shape[1])
    Z, frozen = n2.project_blocks(raw, rows0, y_fit, tasks0, p)
    del raw
    sec = time.perf_counter() - t0
    assert Z["fit"].shape[1] == int(p)
    if verbose:
        print(f"[x26-bg] features {dataset}: d_raw={d_raw} "
              f"n_dilations={params.n_dilations} {sec:.0f}s", flush=True)
    return {
        "Z": Z, "frozen": frozen, "rows0": rows0, "tasks": tasks,
        "class_order": order, "d_raw": d_raw, "p": int(p),
        "n_task0_fit": int(rows0.size), "sec_feat": float(sec),
        "n_dilations": int(params.n_dilations),
        "mini_features": int(params.n_features),
    }


def run_bg(dataset: str, order: int, seed: int, device: str = "cpu",
           n_kernels: int = n2.N_KERNELS, p: int = n2.P_PCA,
           max_iter: int = n2.MAX_ITER, batch: int = 64,
           verbose: bool = True) -> dict:
    """One B-G run: per-step test scores (and task-0 VAL scores)."""
    t_all = time.perf_counter()
    dataset = str(dataset)
    order, seed = int(order), int(seed)
    assert dataset in n2.DATASETS
    blocks = featcache.dev_split(dataset, seed, dry=False)
    y_fit = np.asarray(blocks["y_fit"], dtype=np.int64)
    y_val = np.asarray(blocks["y_val"], dtype=np.int64)
    y_tst = np.asarray(blocks["y_tst"], dtype=np.int64)
    n_classes = int(blocks["n_classes"])
    _order, tasks = n2.dataset_tasks(dataset, order)
    assert len(tasks) * len(tasks[0]) == n_classes, (tasks, n_classes)
    assert np.unique(y_fit).size == n_classes

    feats = build_features(blocks, dataset, order, seed, n_kernels=n_kernels,
                           p=p, device=device, batch=batch, verbose=verbose)
    del blocks
    Z = feats["Z"]
    assert Z["tst"].shape[0] == y_tst.size

    mix = n2.PerClassMix(n_classes, "A", seed, max_iter=max_iter, device="cpu")
    seen: list[int] = []
    scores: list[np.ndarray] = []
    t0 = time.perf_counter()
    for tcs in tasks:
        for c in tcs:
            sel = y_fit == int(c)
            assert sel.sum() > 0
            mix.fit_class(int(c), Z["fit"][sel])
            seen.append(int(c))
        assert mix.fitted == sorted(seen), (mix.fitted, sorted(seen))
        S = mix.scores(Z["tst"])
        assert S.shape == (y_tst.size, len(seen))
        scores.append(np.ascontiguousarray(S, dtype=np.float64))
        if verbose:
            print(f"[x26-bg] {dataset} o{order} s{seed} t{len(scores)}/"
                  f"{len(tasks)} scores {S.shape}", flush=True)
    sec_head = time.perf_counter() - t0
    del Z

    # Task-0 VAL scores (the same rows for both branches; classes of task 0).
    val_sel = np.flatnonzero(np.isin(y_val, np.asarray(tasks[0])))
    assert val_sel.size > 1
    cols = []
    for c in sorted(int(c) for c in tasks[0]):
        cols.append(mix.heads[c].scores(feats["Z"]["val"][val_sel])[:, 0])
    val_scores = np.stack(cols, axis=1)
    assert np.isfinite(val_scores).all()

    state_bytes = int(mix.state_bytes())
    mib = n2.retained_mib({"state_bytes": state_bytes}, feats["frozen"])
    sec = time.perf_counter() - t_all
    if verbose:
        print(f"[x26-bg] {dataset} o{order} s{seed}: "
              f"feat={feats['sec_feat']:.0f}s head={sec_head:.0f}s "
              f"mib={mib:.2f}", flush=True)
    return {
        "branch": "B-G", "dataset": dataset, "order": order, "seed": seed,
        "device": str(device), "n_kernels": int(n_kernels), "p": int(p),
        "d_raw": int(feats["d_raw"]), "n_classes": n_classes,
        "n_task0_fit": int(feats["n_task0_fit"]),
        "n_dilations": int(feats["n_dilations"]),
        "n_fit": int(y_fit.size), "n_val": int(y_val.size),
        "n_tst": int(y_tst.size), "state_bytes": state_bytes,
        "retained_mib": float(mib),
        "scores": scores,
        "seen_steps": [sorted(int(c) for c in sum(tasks[:t + 1], []))
                       for t in range(len(tasks))],
        "val_scores": val_scores,
        "val_rows": val_sel, "val_labels": y_val[val_sel],
        "val_seen": sorted(int(c) for c in tasks[0]),
        "tasks": [[int(c) for c in t] for t in tasks],
        "y_test": y_tst,
        "time_feat_sec": float(feats["sec_feat"]),
        "time_head_sec": float(sec_head),
        "time_sec": float(sec), "status": "ok",
        "max_iter": int(max_iter),
        "K_mean": float(np.mean([mix.ks[c] for c in mix.fitted])),
    }
