"""Spec x25_wisdm Stage 1 driver: F x H combos on WISDM, order 0 first.

One cell = (feature F, head H, class order, seed): task-0-standardised feature
block -> fixed seeded ReLU lift(s) -> exact recursive ridge with per-task exact
GCV lambda (x9 formulas) -> accuracy matrix, A_T, avg incremental accuracy,
forgetting, retained MiB, wall time.

Protocol identical to n1_main / x6 / x9: TSCIL WISDM train split, class order
``RandomState(1234 + order)``, 2 classes per task, 9 tasks, per-task stratified
80/10/10 split (fit / early-stop / val, early-stop unused), test used for
reporting only, A_T = mean over tasks of the last accuracy-matrix row.

Stage 1 (this script) is exploratory: all F x H cells at order 0 seed 0, then
orders 1-4 for the two cells with the highest order-0 A_T, then the mean over
orders 0-4 of those two cells.  Stage 2 is a separate pre-registration and is
not implemented here.

CLI
    uv run --project gpu python -m src.x25_run --features F1,F2,F3 \\
        --heads H1,H2K4,H2K8,H3 --orders 0 --seed 0 --gpu 0
    uv run python -m src.x25_run --report-only
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from src import x25_feats as xf
from src import x25_heads as xh
from src.head import standardize_apply, standardize_fit
from src.tscil_data import DATASETS, load_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_ID = "x25_wisdm"
DATASET = xf.DATASET
SEED = xf.SEED
RESULTS_DIR = REPO_ROOT / "results"
JSONL = REPO_ROOT / "experiments" / "results.jsonl"
REPORT = REPO_ROOT / "experiments" / "reports" / "x25_report.md"
TRACE_REF = {"wisdm": 80.02}
DRY_FIT, DRY_TEST = 200, 200
DRY_M = 400
DRY_KERNELS = xf.N_KERNELS_DRY


# --------------------------------------------------------------------------- #
# feature blocks
# --------------------------------------------------------------------------- #
def ensure_features(feature: str, order_idx: int, seed: int, n_kernels: int,
                    cache_root, device, batch: int = 64) -> dict:
    """Build (under a file lock) or reuse the cache for one F block."""
    need = [feature] + (["F1"] if feature in ("F2", "F3") else [])
    meta = xf.load_meta(DATASET, order_idx, seed, n_kernels, cache_root)
    d = xf.cache_dir(DATASET, order_idx, seed, n_kernels, cache_root)
    have = (meta is not None and (d / "split.json").is_file()
            and all((d / f"{f}_{s}.npy").is_file()
                    for f in need for s in ("fit", "test")))
    if have:
        return meta
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "build.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            meta = xf.load_meta(DATASET, order_idx, seed, n_kernels, cache_root)
            have = (meta is not None and (d / "split.json").is_file()
                    and all((d / f"{f}_{s}.npy").is_file()
                            for f in need for s in ("fit", "test")))
            if not have:
                meta = xf.build(DATASET, order_idx, seed, tuple(need),
                                n_kernels=n_kernels, device=str(device),
                                batch=batch, root=cache_root, force=True)
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)
    return meta


def standardized_blocks(feature: str, order_idx: int, seed: int,
                        n_kernels: int, cache_root, sp: dict,
                        verbose: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Task-0-fit standardisation of the cached F block (frozen statistics)."""
    raw_fit = xf.load_block(feature, "fit", DATASET, order_idx, seed, n_kernels,
                            cache_root)
    raw_tst = xf.load_block(feature, "test", DATASET, order_idx, seed, n_kernels,
                            cache_root)
    rows0 = sp["fit_idx"][0]
    mean, std = standardize_fit(np.asarray(raw_fit[rows0], dtype=np.float64))
    assert mean.shape == std.shape == (raw_fit.shape[1],)
    if verbose:
        print(f"[x25] standardise {feature}: {raw_fit.shape} from "
              f"{rows0.size} task-0 fit rows", flush=True)
    return (_apply_chunked(raw_fit, mean, std), _apply_chunked(raw_tst, mean, std))


def _apply_chunked(raw, mean, std, chunk: int = 4096) -> np.ndarray:
    out = np.empty(tuple(raw.shape), dtype=np.float32)
    for i0 in range(0, raw.shape[0], chunk):
        i1 = min(i0 + chunk, raw.shape[0])
        out[i0:i1] = standardize_apply(np.asarray(raw[i0:i1], dtype=np.float64),
                                       mean, std).astype(np.float32)
    assert np.isfinite(out).all()
    return out


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #
def _subsample(idx: np.ndarray, n: int, rng) -> np.ndarray:
    return np.sort(rng.choice(idx, size=min(int(n), idx.size), replace=False))


def run_cell(feature: str, head: str, order_idx: int, seed: int, cfg: dict,
             verbose: bool = True) -> dict:
    """One (feature, head, order, seed) cell; returns the metrics dict."""
    t_start = time.perf_counter()
    dry = bool(cfg["dry_run"])
    assert feature in xf.FEATURES and head in xh.HEADS, (feature, head)
    spec = xh.HEAD_SPECS[head]
    m_eff = DRY_M if dry else int(spec["m"])
    n_kernels = int(cfg["n_kernels"])
    device = cfg["device"]
    X_tr, y_tr, X_te, y_te = load_dataset(DATASET)
    sp = xf.splits(DATASET, order_idx, seed, y_tr=y_tr, y_te=y_te)
    info = DATASETS[DATASET]
    n_classes = int(info["n_classes"])
    n_seen = sp["n_seen"]
    assert len(n_seen) == int(info["n_tasks"])

    fit_idx = [np.asarray(f, dtype=np.int64) for f in sp["fit_idx"]]
    test_idx = [np.asarray(g, dtype=np.int64) for g in sp["test_idx"]]
    if dry:
        rng_sub = np.random.default_rng(seed)
        fit_idx = [_subsample(f, DRY_FIT, rng_sub) for f in fit_idx]
        test_idx = [_subsample(g, DRY_TEST, rng_sub) for g in test_idx]

    meta = ensure_features(feature, order_idx, seed, n_kernels,
                           cfg["cache_root"], device, cfg["batch"])
    assert meta is not None
    t_feat = time.perf_counter() - t_start
    Z_fit, Z_test = standardized_blocks(feature, order_idx, seed, n_kernels,
                                        cfg["cache_root"], sp, verbose=verbose)
    d_raw = int(Z_fit.shape[1])
    assert int(meta["dims"][feature]) == d_raw

    labels_fit = [sp["pos_of_class"][y_tr[f]] for f in fit_idx]
    labels_test = [sp["pos_of_class"][y_te[g]] for g in test_idx]
    for t, lab in enumerate(labels_fit):
        assert lab.min() >= n_seen[t] - len(sp["tasks"][t])
        assert lab.max() < n_seen[t]

    ens = xh.EnsembleLiftRidge(
        d_raw, n_classes, m_eff, int(spec["k"]), seed,
        n_fit_max=int(sum(f.size for f in fit_idx)),
        grid=xh.GCV_GRID, device=device, eigh_dtype=cfg["eigh_dtype"])
    out = ens.run(Z_fit, fit_idx, labels_fit, Z_test, test_idx, labels_test,
                  n_seen, verbose=verbose)
    del Z_fit, Z_test
    summ = xh.summarize(out["acc_matrix"], out["acc_per_task"])
    total = time.perf_counter() - t_start
    run_id = f"{DATASET}_{feature}_{head}_o{order_idx}_s{seed}" + \
        ("_dry" if dry else "")
    peak_mib = 0
    if str(device).startswith("cuda"):
        import torch

        peak_mib = int(torch.cuda.max_memory_allocated(device) // 2 ** 20)
    metrics = {
        "run_id": run_id,
        "exp_id": EXP_ID,
        "stage": "stage1_exploration",
        "dataset": DATASET,
        "feature": feature,
        "head": head,
        "K": int(spec["k"]),
        "m": int(m_eff),
        "d": int(m_eff) + 1,
        "d_raw": d_raw,
        "n_kernels": n_kernels,
        "order_idx": int(order_idx),
        "class_order": sp["order"],
        "tasks": sp["tasks"],
        "seed": int(seed),
        "dry_run": dry,
        "input_norm": "identity",
        "lambda_grid": [float(x) for x in xh.GCV_GRID],
        "lambdas": out["lambdas"],
        "lambda_final": [float(v[-1]) for v in out["lambdas"]],
        "gcv_diags": out["gcv_diags"],
        "acc_matrix": out["acc_matrix"],
        "acc_per_task": out["acc_per_task"],
        "final_acc": summ["final_acc"],
        "avg_inc_acc": summ["avg_inc_acc"],
        "avg_forgetting": summ["avg_forgetting"],
        "per_task_final": summ["per_task_final"],
        "n_classes": n_classes,
        "n_tasks": len(n_seen),
        "n_seen": n_seen,
        "n_fit": [int(f.size) for f in fit_idx],
        "n_val": [int(v.size) for v in sp["val_idx"]],
        "n_test": [int(g.size) for g in test_idx],
        "memory_mib": {
            "state": float(ens.state_mib()),
            "projections": float(ens.project_mib()),
            "per_member_state": float((int(m_eff) + 1) ** 2 * 4 / 2 ** 20),
        },
        "peak_vram_mib": peak_mib,
        "time_sec": {
            "features": float(t_feat),
            "head": float(out["sec"]["total"]),
            "lift": float(out["sec"]["lift"]),
            "gram": float(out["sec"]["gram"]),
            "solve": float(out["sec"]["solve"]),
            "total": float(total),
        },
        "threads": int(cfg["threads"]),
        "eigh_dtype": str(cfg["eigh_dtype"]).split(".")[-1],
        "device": str(device),
        "gpu_ordinal": int(cfg["gpu_ordinal"]),
        "gpu_uuid": cfg.get("gpu_uuid"),
        "git_hash": cfg.get("git_hash"),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "test_used_for_reporting_only": True,
        "gcv_from": "fit statistics only (Phi Phi^T spectrum); no val/test",
        "notes": "exact recursive ridge on a fixed ReLU lift; per-task exact "
                 "GCV lambda; fp32 Gram accumulation, float64 weights",
    }
    assert np.isfinite([metrics["final_acc"], metrics["avg_inc_acc"],
                        metrics["avg_forgetting"]]).all()
    assert len(metrics["lambdas"]) == int(spec["k"])
    for lams in metrics["lambdas"]:
        assert len(lams) == len(n_seen)
    return metrics


def write_metrics(metrics: dict, cfg: dict) -> Path:
    run_dir = Path(cfg["results_dir"]) / "raw_x25" / metrics["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (run_dir / "config.json").write_text(json.dumps({
        "run_id": metrics["run_id"], "dataset": DATASET,
        "feature": metrics["feature"], "head": metrics["head"],
        "K": metrics["K"], "m": metrics["m"], "d_raw": metrics["d_raw"],
        "n_kernels": metrics["n_kernels"], "order_idx": metrics["order_idx"],
        "seed": metrics["seed"], "dry_run": metrics["dry_run"],
        "input_norm": metrics["input_norm"],
        "standardisation": "task-0 fit rows only (frozen)",
        "lambda_grid": metrics["lambda_grid"],
        "tasks": metrics["tasks"], "n_fit": metrics["n_fit"],
        "n_val": metrics["n_val"], "n_test": metrics["n_test"],
        "threads": metrics["threads"], "eigh_dtype": metrics["eigh_dtype"],
        "gpu_ordinal": metrics["gpu_ordinal"], "gpu_uuid": metrics["gpu_uuid"],
        "git_hash": metrics["git_hash"],
        "notes": metrics["notes"], "timestamp": metrics["timestamp"],
    }, indent=2) + "\n")
    if not metrics["dry_run"]:
        with open(JSONL, "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                fh.write(json.dumps({
                    "run_id": metrics["run_id"], "exp_id": EXP_ID,
                    "timestamp": metrics["timestamp"],
                    "gpu": metrics["gpu_ordinal"],
                    "models": {"impl": "opencode-go/deepseek-v4.1-flash#high",
                               "review": None},
                    "params": {"dataset": DATASET,
                               "feature": metrics["feature"],
                               "head": metrics["head"], "K": metrics["K"],
                               "m": metrics["m"], "d_raw": metrics["d_raw"],
                               "n_kernels": metrics["n_kernels"],
                               "order_idx": metrics["order_idx"],
                               "seed": metrics["seed"],
                               "threads": metrics["threads"]},
                    "metrics": {"final_acc": metrics["final_acc"],
                                "avg_inc_acc": metrics["avg_inc_acc"],
                                "avg_forgetting": metrics["avg_forgetting"],
                                "lambda_final": metrics["lambda_final"],
                                "state_mib": metrics["memory_mib"]["state"]},
                    "duration_sec": metrics["time_sec"]["total"],
                    "status": "ok",
                    "notes": "stage1_exploration",
                }) + "\n")
                fh.flush()
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
    return run_dir / "metrics.json"


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def load_rows(results_dir: str | Path = RESULTS_DIR) -> list[dict]:
    raw = Path(results_dir) / "raw_x25"
    rows = []
    if raw.is_dir():
        for mp in sorted(raw.glob("*/metrics.json")):
            try:
                m = json.loads(mp.read_text())
            except ValueError:
                continue
            if m.get("dry_run"):
                continue
            rows.append(m)
    return rows


def _mean(vals) -> float:
    return float(np.mean(vals)) if len(vals) else float("nan")


def write_report(results_dir: str | Path = RESULTS_DIR,
                 path: str | Path = REPORT) -> Path:
    all_rows = load_rows(results_dir)
    # Stage 1 is seed 0 only; rows of other seeds belong to the separate
    # pre-registered Stage 2 and are listed apart so no mean mixes seeds.
    rows = [m for m in all_rows if int(m.get("seed", 0)) == 0]
    other = [m for m in all_rows if int(m.get("seed", 0)) != 0]
    feat_order = {f: i for i, f in enumerate(xf.FEATURES)}
    head_order = {h: i for i, h in enumerate(xh.HEADS)}
    rows.sort(key=lambda m: (feat_order.get(m["feature"], 9),
                             head_order.get(m["head"], 9),
                             int(m["order_idx"])))
    configs: list[tuple[str, str]] = []
    for m in rows:
        key = (m["feature"], m["head"])
        if key not in configs:
            configs.append(key)
    configs.sort(key=lambda k: (feat_order.get(k[0], 9), head_order.get(k[1], 9)))

    dims: dict[str, int] = {}
    for m in rows:
        dims.setdefault(m["feature"], int(m["d_raw"]))
    d_txt = {f: (f"d = {dims[f]:,}".replace(",", " ") if f in dims else "d = ?")
             for f in xf.FEATURES}
    lines = [
        "# x25_wisdm — Stage 1 (exploration): high-capacity exact ridge on "
        "WISDM",
        "",
        "Spec: `experiments/specs/x25_wisdm.md`. "
        + ("Stage 1 (seed 0, exploratory) tables below; Stage 2 rows (other "
           "seeds, separate pre-registration) are listed separately at the "
           "end and never enter a Stage-1 mean." if other else
           "Stage 1 only (Stage 2 is a separate pre-registration and has "
           "**not** been started).")
        + " WISDM, "
        "TSCIL protocol (class order `RandomState(1234+o)`, 2 classes/task, "
        "9 tasks, per-task stratified 80/10/10 split, test reporting only). "
        "Bars: TRACE 80.02; x9 lift (x6 features, M=20k, exact GCV) 79.56 at "
        "order 0; x13's leaky 86.29 (MiniRocket fitted on all classes) is not "
        "comparable.",
        "",
        "Features (MiniRocket parameters and the standardiser fitted on the "
        "**task-0 fit rows only**; input norm = TSCIL = identity for WISDM):",
        f"- F1 = x9 recipe: MiniRocket 10k PPV (task-0 biases) + classic EMG "
        f"+ covariance-tangent features, {d_txt.get('F1', 'd = ?')}.",
        f"- F2 = F1 + MPV pooled at the same task-0 biases, "
        f"{d_txt.get('F2', 'd = ?')}.",
        f"- F3 = F1 + bias-free MPV0 (x22 K1: threshold 0, one column per "
        f"(kernel, dilation) at the same dilations/channel combinations), "
        f"{d_txt.get('F3', 'd = ?')}.",
        "",
        "Heads: exact recursive ridge on a fixed seeded ReLU lift, per-task "
        "exact GCV lambda (x9 formulas, logspace(-3,7,41)); "
        "H1 = one 20k lift, H2K4 / H2K8 = 4 / 8 independent 20k lifts with "
        "their own lambda and averaged logits, H3 = one 40k lift. Exemplar "
        "free; no SGD, no backprop, no optimizer.",
        "",
        "## All runs",
        "",
        "| feature | head | order | A_T | avg inc | forget | MiB | time s |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in rows:
        lines.append(
            f"| {m['feature']} | {m['head']} | {m['order_idx']} | "
            f"{m['final_acc']:.2f} | {m['avg_inc_acc']:.2f} | "
            f"{m['avg_forgetting']:.2f} | {m['memory_mib']['state']:.0f} | "
            f"{m['time_sec']['total']:.0f} |")

    lines += ["", "## Order-0 ranking (Stage 1 selection, seed 0)", "",
              "| rank | feature | head | A_T (order 0) | avg inc | forget |",
              "|---|---|---|---|---|---|"]
    o0 = sorted([m for m in rows if int(m["order_idx"]) == 0],
                key=lambda m: -m["final_acc"])
    for i, m in enumerate(o0, 1):
        lines.append(f"| {i} | {m['feature']} | {m['head']} | "
                     f"{m['final_acc']:.2f} | {m['avg_inc_acc']:.2f} | "
                     f"{m['avg_forgetting']:.2f} |")
    if len(o0) >= 2:
        lines += ["", "Top two by order-0 A_T: "
                  f"**{o0[0]['feature']} + {o0[0]['head']}** "
                  f"({o0[0]['final_acc']:.2f}) and "
                  f"**{o0[1]['feature']} + {o0[1]['head']}** "
                  f"({o0[1]['final_acc']:.2f}); these go to orders 1-4."]

    lines += ["", "## Per-config mean over orders (Stage 1)", "",
              "| feature | head | orders run | mean A_T | SD | mean inc | "
              "mean forget | MiB |", "|---|---|---|---|---|---|---|---|"]
    for feature, head in configs:
        sel = [m for m in rows if m["feature"] == feature and m["head"] == head]
        orders = sorted(int(m["order_idx"]) for m in sel)
        a = [m["final_acc"] for m in sel]
        sd = float(np.std(a, ddof=1)) if len(a) > 1 else float("nan")
        lines.append(
            f"| {feature} | {head} | {','.join(str(o) for o in orders)} | "
            f"{_mean(a):.2f} | {sd:.2f} | "
            f"{_mean([m['avg_inc_acc'] for m in sel]):.2f} | "
            f"{_mean([m['avg_forgetting'] for m in sel]):.2f} | "
            f"{sel[0]['memory_mib']['state']:.0f} |")
    full = [(f, h) for (f, h) in configs
            if len({int(m["order_idx"]) for m in rows
                    if m["feature"] == f and m["head"] == h}) == 5]
    lines += [""]
    if full:
        lines += ["Mean over orders 0-4 (all five orders present):", "",
                  "| feature | head | mean A_T (orders 0-4) | SD | vs TRACE "
                  "80.02 |", "|---|---|---|---|---|"]
        for feature, head in full:
            sel = [m for m in rows
                   if m["feature"] == feature and m["head"] == head]
            a = [m["final_acc"] for m in sel]
            lines.append(f"| {feature} | {head} | {_mean(a):.2f} | "
                         f"{np.std(a, ddof=1):.2f} | {_mean(a) - 80.02:+.2f} |")
    else:
        lines += ["No config has all five orders yet (orders 1-4 pending)."]
    def _cfg_stats(feature, head):
        sel = [m for m in rows if m["feature"] == feature and m["head"] == head]
        a = [m["final_acc"] for m in sel]
        return {"mean": _mean(a), "sd": float(np.std(a, ddof=1)),
                "mib": float(sel[0]["memory_mib"]["state"]), "n": len(a)}

    if full:
        full.sort(key=lambda fh: -_cfg_stats(*fh)["mean"])
        best = full[0]
        bs = _cfg_stats(*best)
        txt = (f"over orders 0-4 the best mean A_T is **{best[0]} + {best[1]}** "
               f"at {bs['mean']:.2f} (SD {bs['sd']:.2f}, "
               f"{bs['mib']:.0f} MiB)")
        if len(full) > 1:
            second = full[1]
            ss = _cfg_stats(*second)
            txt += (f", ahead of {second[0]} + {second[1]} at {ss['mean']:.2f} "
                    f"(SD {ss['sd']:.2f}, {ss['mib']:.0f} MiB)")
        if len(o0) >= 2:
            txt += (f". Order 0 alone ranks {o0[0]['feature']} + "
                    f"{o0[0]['head']} first ({o0[0]['final_acc']:.2f}) and "
                    f"{o0[1]['feature']} + {o0[1]['head']} second "
                    f"({o0[1]['final_acc']:.2f}), which is why those two got "
                    "orders 1-4")
        txt += (". A configuration must be frozen in PREREG_N3_WISDM.md before "
                "Stage 2; this report freezes nothing.")
        lines += ["", "Stage 1 outcome (exploration only): " + txt]
        lines += ["", "Per-task GCV lambda of the final task, per member "
                  "(logspace(-3,7,41) grid):", "",
                  "| feature | head | order | lambda (task 9) |", "|---|---|---|---|"]
        for feature, head in full:
            for m in [r for r in rows if r["feature"] == feature
                      and r["head"] == head]:
                lams = m["lambda_final"]
                uniq = sorted({round(float(v), 4) for v in lams})
                txt2 = ", ".join(f"{v:g}" for v in uniq)
                if len(uniq) < len(lams):
                    txt2 += f" (identical for all {len(lams)} members)"
                lines.append(f"| {feature} | {head} | {m['order_idx']} | "
                             f"{txt2} |")
    if other:
        lines += ["", "## Stage 2 rows (other seeds; separate pre-registration)",
                  "",
                  "Produced by the pre-registered confirmatory runs (not part "
                  "of the Stage-1 selection, no Stage-1 mean includes them).",
                  "",
                  "| feature | head | seed | orders run | mean A_T | SD | "
                  "A_T per order |", "|---|---|---|---|---|---|---|"]
        keys: list[tuple[str, str, int]] = []
        for m in other:
            key = (m["feature"], m["head"], int(m["seed"]))
            if key not in keys:
                keys.append(key)
        keys.sort(key=lambda k: (feat_order.get(k[0], 9),
                                 head_order.get(k[1], 9), k[2]))
        for feature, head, seed in keys:
            sel = sorted([m for m in other if m["feature"] == feature
                          and m["head"] == head and int(m["seed"]) == seed],
                         key=lambda m: int(m["order_idx"]))
            a = [m["final_acc"] for m in sel]
            sd = float(np.std(a, ddof=1)) if len(a) > 1 else float("nan")
            per = ", ".join(f"o{int(m['order_idx'])} {m['final_acc']:.2f}"
                            for m in sel)
            lines.append(f"| {feature} | {head} | {seed} | "
                         f"{','.join(str(int(m['order_idx'])) for m in sel)} | "
                         f"{_mean(a):.2f} | {sd:.2f} | {per} |")
    peak_max = max([float(m.get("peak_vram_mib", 0.0)) for m in rows] or [0.0])
    lines += [
        "",
        "MiB = retained head state `K (M+1)^2 * 4` bytes (fp32 Gram per "
        "member, the incremental-deployment state); the lift projection "
        "matrices are reported separately in metrics.json "
        "(`memory_mib.projections`) and are not counted here. Peak VRAM per "
        "run is in metrics.json (`peak_vram_mib`; "
        f"max over these runs {peak_max:.0f} MiB). "
        "Time = total wall clock of the run (feature cache hit + head).",
        "",
        "## Numerics and validity",
        "",
        "- Every fitted statistic uses task-0 fit rows only: the aeon "
        "MiniRocket parameters (channel combinations, dilations, quantile "
        "biases) and the per-feature standardiser; F1's classic/covariance "
        "blocks and F3's MPV0 have no fitted state. "
        "`tests/test_x25.py` spies on `fit_params` and rebuilds the blocks "
        "with all non-task-0-fit rows corrupted; parameters, task-0 "
        "standardiser and task-0 feature rows stay bit-identical.",
        "- GCV is exact and uses fit statistics only (spectrum of the lifted "
        "Gram, no val/test). The per-task solution is the joint ridge on all "
        "rows seen so far at the selected lambda, so no lambda schedule can "
        "introduce forgetting: `tests/test_x25.py` checks the per-task "
        "recursion against the joint float64 solve (1e-12 relative) and the "
        "production fp32 Gram against it (<= 1e-5; measured 1.2e-6 on the "
        "toy problem, 5e-6 against a direct float64 solve on a 3k x 4k "
        "synthetic lift).",
        "- Implementation route: the cumulative fit-row count (14 542) stays "
        "below d' = M+1, so GCV and the weights are computed from the dual "
        "Gram `Phi Phi^T` (float32 on GPU, float32 eigensolve, float64 "
        "weights) instead of a d' x d' eigensolve; the d' x d' state G is "
        "still accumulated per task in float32, which is the reported MiB. "
        "The GCV curves use the algebraically identical eigenvalue-free form "
        "of the x9 formula (no relative eigenvalue cut, so numerical null "
        "directions contribute their exact rank terms); it matches x9's "
        "`_curves_from_spectrum` to 1e-10 and reproduces x9's per-task lambda "
        "sequence and A_T on F1 + H1 (79.62 here vs 79.56 in x9).",
        "- Members are processed one at a time (spec allows sequential "
        "members), so one Gram plus one lift buffer is resident per run; the "
        "reported MiB is the K-member deployment state, not the peak.",
        "- Deviations: F3 uses the x22 K1 bank (the 84 fixed MiniRocket "
        "kernels at the fitted dilations, 1 512 bias-free columns), not the "
        "K2 random bank (10k), because it must share F1's task-0 parameters "
        "and keeps the feature block near F1's size. Test rows are used for "
        "reporting only; no early stopping (the ridge head is closed form).",
        "- Run records: the tables above are built from the 20 "
        f"`results/raw_x25/*/metrics.json` files ({len(rows)} seed-0 runs"
        + (f" + {len(other)} other-seed Stage-2 runs" if other else "")
        + "). `experiments/results.jsonl` "
        "additionally keeps two superseded `wisdm_F1_H1_o0_s0` lines from "
        "development (one 75.02 from the first GCV implementation, whose "
        "rank cut biased lambda upwards, and its metrics file was deleted; "
        "one orphaned duplicate of the final 79.62 run). The final code "
        "reproduces x9's 79.56 on the same features and the report's 79.62 "
        "is the value in `results/raw_x25/wisdm_F1_H1_o0_s0/metrics.json`.",
        "",
        f"_Report regenerated {time.strftime('%Y-%m-%dT%H:%M:%S')} from "
        f"{len(rows)} runs._",
        "",
    ]
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".md.lock"), "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            tmp = out.with_suffix(".md.tmp")
            tmp.write_text("\n".join(lines) + "\n")
            tmp.replace(out)
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_list(spec: str) -> list[str]:
    return [s.strip() for s in str(spec).split(",") if s.strip()]


def parse_int_list(spec: str) -> list[int]:
    out: list[int] = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    if not out:
        raise ValueError(f"empty integer list {spec!r}")
    return sorted(set(out))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--features", default="F1,F2,F3")
    p.add_argument("--heads", default="H1,H2K4,H2K8,H3")
    p.add_argument("--orders", default="0")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--gpu", type=int, default=None,
                   help="CUDA ordinal (see x13_probe.CUDA_TO_SMI); omitted -> "
                        "run on CPU")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--cache-root", default=str(xf.CACHE_ROOT))
    p.add_argument("--results-dir", default=str(RESULTS_DIR))
    p.add_argument("--report", default=str(REPORT))
    p.add_argument("--dry-run", action="store_true",
                   help="600 kernels, M=400, 200 fit / 200 test rows per task")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--no-report", action="store_true")
    p.add_argument("--resume", action="store_true", default=True,
                   help="skip cells whose metrics.json already exists")
    return p


def main(argv=None) -> list[dict]:
    args = build_parser().parse_args(argv)
    if args.report_only:
        print(write_report(args.results_dir, args.report))
        return []
    if not 1 <= args.threads <= 8:
        raise SystemExit("--threads must be in 1..8 (spec x25: max 8)")
    features = parse_list(args.features)
    heads = parse_list(args.heads)
    for f in features:
        if f not in xf.FEATURES:
            raise SystemExit(f"unknown feature {f!r}")
    for h in heads:
        if h not in xh.HEADS:
            raise SystemExit(f"unknown head {h!r}")
    import torch

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(int(args.threads))
    device = torch.device("cpu")
    gpu_uuid = None
    if args.gpu is not None:
        from src.x13_probe import select_device

        device, ginfo = select_device(int(args.gpu))
        gpu_uuid = ginfo["uuid"]
        print(f"[x25] cuda={args.gpu} smi={ginfo['smi_index']} "
              f"{ginfo['gpu_name']} free={ginfo['vram_free_mib']}MiB "
              f"uuid={gpu_uuid}", flush=True)

    n_kernels = DRY_KERNELS if args.dry_run else xf.MINI_KERNELS
    cfg = {
        "dry_run": bool(args.dry_run),
        "threads": int(args.threads),
        "batch": int(args.batch),
        "cache_root": args.cache_root,
        "results_dir": str(Path(args.results_dir).resolve()),
        "n_kernels": int(n_kernels),
        "device": device,
        "gpu_ordinal": -1 if args.gpu is None else int(args.gpu),
        "gpu_uuid": gpu_uuid,
        "eigh_dtype": torch.float32,
        "git_hash": _git_hash(),
    }
    orders = parse_int_list(args.orders)
    results = []
    for feature in features:
        for head in heads:
            for order_idx in orders:
                run_id = f"{DATASET}_{feature}_{head}_o{order_idx}_s{args.seed}" \
                    + ("_dry" if args.dry_run else "")
                mp = Path(cfg["results_dir"]) / "raw_x25" / run_id / \
                    "metrics.json"
                if mp.is_file():
                    prev = json.loads(mp.read_text())
                    if (prev.get("feature") == feature
                            and prev.get("head") == head
                            and int(prev.get("order_idx", -1)) == order_idx
                            and int(prev.get("seed", -1)) == args.seed
                            and bool(prev.get("dry_run")) == cfg["dry_run"]
                            and int(prev.get("n_kernels", -1)) == n_kernels
                            and int(prev.get("m", -1)) == (
                                DRY_M if cfg["dry_run"]
                                else int(xh.HEAD_SPECS[head]["m"]))):
                        print(f"[x25] resume {run_id}", flush=True)
                        results.append(prev)
                        continue
                m = run_cell(feature, head, order_idx, args.seed, cfg)
                assert m["run_id"] == run_id
                write_metrics(m, cfg)
                results.append(m)
                print(f"[x25] {run_id}: A_T={m['final_acc']:.2f} "
                      f"inc={m['avg_inc_acc']:.2f} "
                      f"forget={m['avg_forgetting']:.2f} "
                      f"lambdas={[round(v[-1], 3) for v in m['lambdas']]} "
                      f"mem={m['memory_mib']['state']:.0f}MiB "
                      f"total={m['time_sec']['total']:.0f}s", flush=True)
                if not args.dry_run and not args.no_report:
                    write_report(cfg["results_dir"], args.report)
    return results


def _git_hash() -> str:
    import subprocess

    try:
        return subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


if __name__ == "__main__":
    main()
