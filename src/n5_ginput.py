"""N5-AB: branch-G input arm ``AB`` -- the C input-normalised channels ``[x]``.

``PREREG_N7.md`` / ``experiments/reports/n7_report.md`` adopted arm **AB**: the
N4 branch G (``src/x26_bg`` -> ``src/n2_method``) with MiniRocket fed only the
``C`` TSCIL input-normalised channels ``[x]`` -- no task-0 ZCA whitening, no
``|x|``, no ``MA(|x|, 8)``.  Nothing else changes: bias-free MiniRocket 10k
MPV0, task-0 standardiser + PCA-64, per-class full-covariance GMM (K = 32
capped at ``floor(n_c/10)``) fitted once per class, equal priors.

The logic below is the N7 worker's (``scripts/n7_run.py``, arm ``AB``) moved
into ``src/`` so that ``src/n5_run.py`` can use it **by call** instead of
monkeypatching ``src.x26_bg``:

* ``g_input="AB"`` -- :func:`build_features_ab` builds the ``[x]`` channel
  block (a data-free choice: no statistic is fitted there) and the identical
  branch-G head loop runs; every fitted quantity still reads the task-0 fit
  rows only (MiniRocket parameters, standardiser, PCA).
* ``g_input="n4"`` -- one delegation to ``src.x26_bg.run_bg`` (the untouched
  N4 behaviour, kept for the equivalence check).

``tests/test_n5.py`` checks the AB channel count (exactly ``C``), that no
whitening is fitted, and (``src/n5_abcheck.py``) that the AB scores reproduce
``results/raw_n7/AB/<run>/scores_G.npz``.
"""

from __future__ import annotations

import time

import numpy as np

from src import featcache
from src import n2_method as n2
from src import x13_minirocket as mr
from src import x26_rocket as xr

SPLITS = ("fit", "val", "tst")
G_INPUTS = ("n4", "AB")


def ab_channels(norm: dict) -> dict:
    """Arm AB's channel block: the C normalised channels ``[x]`` per split.

    ``norm`` is ``n2.normalized_blocks`` output (TSCIL input normalisation,
    never fitted).  No whitening matrix is read or fitted -- unlike N4's
    ``[x_w, |x|, MA(|x|, 8)]`` this is a pure channel selection.
    """
    out = {}
    for split in SPLITS:
        X = np.asarray(norm[f"X_{split}"], dtype=np.float32)
        out[split] = np.ascontiguousarray(X, dtype=np.float32)
        assert np.isfinite(out[split]).all()
    return out


def build_features_ab(blocks: dict, dataset: str, order_idx: int, seed: int,
                      n_kernels: int = n2.N_KERNELS, p: int = n2.P_PCA,
                      device: str = "cpu", batch: int = 64,
                      verbose: bool = True) -> dict:
    """``x26_bg.build_features`` with the AB channels (everything else N4)."""
    y_fit = np.asarray(blocks["y_fit"], dtype=np.int64)
    order, tasks = n2.dataset_tasks(dataset, order_idx)
    tasks0 = tasks[0]
    rows0 = n2.task0_rows(y_fit, tasks0)

    t0 = time.perf_counter()
    norm = n2.normalized_blocks(blocks, dataset)
    chans = ab_channels(norm)                       # AB: no whitening fit
    C = int(norm["X_fit"].shape[1])
    for s in SPLITS:
        X = norm[f"X_{s}"]
        assert chans[s].shape == (X.shape[0], C, X.shape[2]), (s, chans[s].shape)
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
        print(f"[n5-ab] features {dataset}: n_ch={C} d_raw={d_raw} "
              f"n_dilations={params.n_dilations} {sec:.0f}s", flush=True)
    return {
        "Z": Z, "frozen": frozen, "rows0": rows0, "tasks": tasks,
        "class_order": order, "d_raw": d_raw, "p": int(p), "n_ch": int(C),
        "n_task0_fit": int(rows0.size), "sec_feat": float(sec),
        "n_dilations": int(params.n_dilations),
        "mini_features": int(params.n_features),
    }


def _head_scores(feats: dict, y_fit, y_val, y_tst, max_iter: int, seed: int,
                 verbose: bool = True) -> dict:
    """The branch-G head loop of ``x26_bg.run_bg`` (per-class GMM, once)."""
    n_classes = int(np.unique(y_fit).size)
    tasks = feats["tasks"]
    Z = feats["Z"]
    assert Z["tst"].shape[0] == y_tst.size

    mix = n2.PerClassMix(n_classes, "A", int(seed), max_iter=max_iter,
                         device="cpu")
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
            print(f"[n5-ab] t{len(scores)}/{len(tasks)} scores {S.shape}",
                  flush=True)
    sec_head = time.perf_counter() - t0

    # Task-0 VAL scores (the same rows as N4; classes of task 0).
    val_sel = np.flatnonzero(np.isin(y_val, np.asarray(tasks[0])))
    assert val_sel.size > 1
    cols = []
    for c in sorted(int(c) for c in tasks[0]):
        cols.append(mix.heads[c].scores(Z["val"][val_sel])[:, 0])
    val_scores = np.stack(cols, axis=1)
    assert np.isfinite(val_scores).all()

    state_bytes = int(mix.state_bytes())
    mib = n2.retained_mib({"state_bytes": state_bytes}, feats["frozen"])
    return {
        "scores": scores, "val_scores": val_scores, "val_rows": val_sel,
        "val_labels": y_val[val_sel],
        "val_seen": sorted(int(c) for c in tasks[0]),
        "seen_steps": [sorted(int(c) for c in sum(tasks[:t + 1], []))
                       for t in range(len(tasks))],
        "state_bytes": state_bytes, "retained_mib": float(mib),
        "time_head_sec": float(sec_head), "max_iter": int(max_iter),
        "K_mean": float(np.mean([mix.ks[c] for c in mix.fitted])),
    }


def run_bg(dataset: str, order: int, seed: int, g_input: str = "AB",
           device: str = "cpu", n_kernels: int = n2.N_KERNELS,
           p: int = n2.P_PCA, max_iter: int = n2.MAX_ITER, batch: int = 64,
           verbose: bool = True) -> dict:
    """One branch-G run with the requested input arm (``n4`` or ``AB``)."""
    g_input = str(g_input)
    assert g_input in G_INPUTS, g_input
    dataset, order, seed = str(dataset), int(order), int(seed)
    if g_input == "n4":                      # untouched N4 branch (x26_bg)
        from src import x26_bg

        rec = dict(x26_bg.run_bg(dataset, order, seed, device=device,
                                 n_kernels=n_kernels, p=p, max_iter=max_iter,
                                 batch=batch, verbose=verbose))
        rec["g_input"] = "n4"
        return rec

    assert dataset in n2.DATASETS, dataset
    t_all = time.perf_counter()
    blocks = featcache.dev_split(dataset, seed, dry=False)
    y_fit = np.asarray(blocks["y_fit"], dtype=np.int64)
    y_val = np.asarray(blocks["y_val"], dtype=np.int64)
    y_tst = np.asarray(blocks["y_tst"], dtype=np.int64)
    n_classes = int(blocks["n_classes"])
    _order, tasks = n2.dataset_tasks(dataset, order)
    assert len(tasks) * len(tasks[0]) == n_classes, (tasks, n_classes)
    assert np.unique(y_fit).size == n_classes

    feats = build_features_ab(blocks, dataset, order, seed,
                              n_kernels=n_kernels, p=p, device=device,
                              batch=batch, verbose=verbose)
    del blocks
    head = _head_scores(feats, y_fit, y_val, y_tst, max_iter=max_iter,
                        seed=seed, verbose=verbose)
    del feats["Z"]
    sec = time.perf_counter() - t_all
    if verbose:
        print(f"[n5-ab] {dataset} o{order} s{seed}: "
              f"feat={feats['sec_feat']:.0f}s head={head['time_head_sec']:.0f}s "
              f"mib={head['retained_mib']:.2f}", flush=True)
    return {
        "branch": "B-G", "dataset": dataset, "order": order, "seed": seed,
        "g_input": g_input, "device": str(device),
        "n_kernels": int(n_kernels), "p": int(p),
        "d_raw": int(feats["d_raw"]), "n_ch": int(feats["n_ch"]),
        "n_classes": n_classes, "n_task0_fit": int(feats["n_task0_fit"]),
        "n_dilations": int(feats["n_dilations"]),
        "n_fit": int(y_fit.size), "n_val": int(y_val.size),
        "n_tst": int(y_tst.size), "state_bytes": int(head["state_bytes"]),
        "retained_mib": float(head["retained_mib"]),
        "scores": head["scores"], "seen_steps": head["seen_steps"],
        "val_scores": head["val_scores"], "val_rows": head["val_rows"],
        "val_labels": head["val_labels"], "val_seen": head["val_seen"],
        "tasks": [[int(c) for c in t] for t in tasks], "y_test": y_tst,
        "time_feat_sec": float(feats["sec_feat"]),
        "time_head_sec": float(head["time_head_sec"]),
        "time_sec": float(sec), "status": "ok",
        "max_iter": int(head["max_iter"]), "K_mean": float(head["K_mean"]),
    }
