"""N8 driver: sketched branch-R Gram (Frequent Directions) on the N4 method.

Spec ``experiments/specs/n8_sketch.md`` (task N8-IMPL, pilot authorized by
D24).  One run = one feature pass feeding every Gram representation of branch R:

  * ``exact``  -- the N5 primal arm (``src/n5_primal.PrimalLiftRidge``), unchanged;
  * ``fd<l>``  -- Frequent Directions sketch, ``G_hat = B^T B``;
  * ``rfd<l>`` -- robust FD, ``G_hat = B^T B + (Delta/2) I`` (shares B with fd);

with ``l`` from ``--ls`` (default 256,512,1024,2048), M = 40000, branch G,
fusion (rule R3) and ``w = 0.75`` exactly as ``src/n5_run.py``
(``--g-input n4``: the N4 channel block ``[x_w, |x|, MA(|x|,8)]``).

Everything branch-R-specific lives in ``src/n8_sketch.py``; this module is the
CLI/plumbing layer (branch G, fusion, records, files) and mirrors
``src/n5_run.py`` so the numbers stay comparable:

    uv run python scripts/n8_run.py --dry-run
    uv run python scripts/n8_run.py --dataset wisdm --order 0 --seed 0 \\
        --out-dir results/raw_n8_smoke
    uv run python scripts/n8_run.py --dataset grabmyo --order 0 --seed 0 \\
        --ls 256,512,1024,2048 --no-exact --out-dir results/raw_n8

Runs land in ``<out-dir>/<dataset>_o<order>_s<seed>/`` as ``metrics.json``
(all arms: A_T fused and R-only, per-task lambda/Delta/||w||/certified rate/
agreement with the exact arm, retained MiB, wall time) and ``scores.npz``
(``G_t*`` from branch G and ``R_t*_<arm>`` per arm, float32, for offline fusion).
``experiments/results.jsonl`` is not touched (the orchestrator appends paper
runs after review); ``scripts/n8_launch.sh`` wraps this in nohup.

``--lambda-sweep`` (task N8-DIAG, diagnostic only): after each task the
retained state is re-solved at every lambda of the GCV grid and the seen test
rows are scored, so ``metrics.json`` carries per-task/per-lambda R-only and
fused accuracies plus the oracle summary (best single fixed lambda, per-task
oracle) under the key ``lambda_sweep``, labelled ORACLE / DIAGNOSTIC.  It
changes no state and no selection rule; the GCV lambda stays the method's rule.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:                 # ``python scripts/n8_run.py``
    sys.path.insert(0, str(REPO_ROOT))

EXP_ID = "n8"
RESULTS_DIR = REPO_ROOT / "results" / "raw_n8"
DRY_RESULTS_DIR = REPO_ROOT / "results" / "raw_n8_dry"
LOG_DIR = REPO_ROOT / "experiments" / "logs"

DATASETS = ("har", "uwave", "dailysports", "wisdm", "grabmyo")
RULE = "R3"
W_R3 = 0.75                       # fixed, as N5 (PREREG_N5)
DEFAULT_M = 40_000
DEFAULT_LS = "256,512,1024,2048"
DRY_M = 400                       # as n5 DRY_M
DRY_L_DIV = 8                     # --dry-run: l -> max(2, l // 8)
DRY_L_MAX = 256                   # --dry-run: cap on l (d = 401 at DRY_M)
DRY_KERNELS = 600                 # as x26_run.DRY_KERNELS
DRY_P = 32                        # as x26_run.DRY_P
THREADS = 8


# --------------------------------------------------------------------------- #
# paths / records
# --------------------------------------------------------------------------- #
def run_id(dataset: str, order: int, seed: int, dry: bool = False) -> str:
    return f"{dataset}_o{int(order)}_s{int(seed)}" + ("_dry" if dry else "")


def run_dir(out_dir: str | Path, dataset: str, order: int, seed: int,
            dry: bool = False) -> Path:
    return Path(out_dir) / run_id(dataset, order, seed, dry)


def parse_ls(spec: str) -> list[int]:
    ls = [int(v) for v in str(spec).replace(" ", "").split(",") if v]
    assert ls and all(v >= 2 for v in ls), spec
    assert len(set(ls)) == len(ls), f"duplicate l in {spec!r}"
    return sorted(ls)


def _git_hash() -> tuple[str, bool]:
    try:
        sha = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse",
                              "HEAD"], check=True, capture_output=True,
                             text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status",
                                "--porcelain"], check=True,
                               capture_output=True,
                               text=True).stdout.strip() != ""
        return sha, dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True


def peak_rss_mib() -> float:
    import resource

    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _summ(preds, seen_steps, test_idx, y_test) -> dict:
    """TSCIL A_T / acc matrix / pooled steps (``x26_rules.summarize`` math).

    ``src/x26_rules.accuracy_matrix`` additionally asserts that *every* seen
    class is predicted at every step (a sanity check for a live classifier).
    A heavily regularised sketch arm can legitimately collapse onto a subset of
    the classes, and the metric itself is well defined then, so the same
    algebra is applied here without that assert; the final summary is
    ``src.x17_gmm_incr.summarize`` on the identical accuracy matrix.
    """
    from src import x17_gmm_incr as x17

    y_test = np.asarray(y_test, dtype=np.int64)
    T = len(preds)
    assert len(seen_steps) == len(test_idx) == T
    a = np.full((T, T), np.nan, dtype=np.float64)
    pooled: list[float] = []
    for t in range(T):
        pred = np.asarray(preds[t], dtype=np.int64)
        assert pred.shape == (y_test.size,), (pred.shape, y_test.size)
        for s in range(t + 1):
            idx = np.asarray(test_idx[s], dtype=np.int64)
            a[t, s] = float(np.mean(pred[idx] == y_test[idx]) * 100.0)
        mask = np.isin(y_test, np.asarray(seen_steps[t], dtype=np.int64))
        assert mask.any()
        pooled.append(float(np.mean(pred[mask] == y_test[mask]) * 100.0))
    assert np.isfinite(a[np.tril_indices(T)]).all()
    out = x17.summarize(a, pooled)
    return {
        "final_acc": float(out["final_acc"]),
        "avg_inc_acc": float(out["avg_inc_acc"]),
        "forgetting": float(out["forgetting"]),
        "per_task_final": [float(v) for v in out["per_task_final"]],
        "acc_matrix": [[float(v) for v in row] for row in a],
        "pooled_steps": [float(v) for v in pooled],
    }


def _jsonable(obj):
    """Recursively make a record strict-JSON (numpy scalars, NaN -> None)."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return None if not np.isfinite(f) else f
    return obj


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #
def run_job(job: dict, verbose: bool = True) -> dict:
    """One (dataset, order, seed, M, ls) run; writes metrics + scores."""
    import torch

    prev_grad = torch.is_grad_enabled()
    torch.set_grad_enabled(False)
    try:
        return _run_job_impl(job, verbose=verbose)
    finally:
        torch.set_grad_enabled(prev_grad)


def _run_job_impl(job: dict, verbose: bool = True) -> dict:
    import torch

    from src import n2_method as n2
    from src import n5_primal as n5p
    from src import n5_run as n5r
    from src import n8_sketch as n8s
    from src import x25_feats as xf
    from src import x26_br as brmod
    from src import x26_rules as rules

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(int(os.environ.get("X26_THREADS", THREADS)))

    dataset = str(job["dataset"])
    order, seed = int(job["order"]), int(job["seed"])
    m = int(job["m"])
    ls = [int(v) for v in job["ls"]]
    g_input = str(job.get("g_input") or "n4")
    with_exact = bool(job.get("with_exact", True))
    lambda_sweep = bool(job.get("lambda_sweep", False))
    dry = bool(job.get("dry"))
    assert dataset in DATASETS, dataset
    assert g_input in n5r.G_INPUTS, g_input
    assert m > 0 and ls and all(2 <= v <= m + 1 for v in ls), (m, ls)
    device = os.environ.get("X26_DEVICE", "cpu")
    requested_device = str(device)
    cpu_fallback = bool(job.get("cpu_fallback", False))
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        cpu_fallback = True
        device = "cpu"
    if cpu_fallback:
        assert not str(device).startswith("cuda"), (device, cpu_fallback)
    out_dir = Path(job.get("out_dir") or RESULTS_DIR)
    rdir = run_dir(out_dir, dataset, order, seed, dry)
    n_kernels = DRY_KERNELS if dry else xf.MINI_KERNELS
    p_bg = DRY_P if dry else n2.P_PCA
    git_hash, git_dirty = _git_hash()
    t_all = time.perf_counter()
    if verbose:
        print(f"[n8] start {run_id(dataset, order, seed, dry)} m={m} "
              f"ls={ls} exact={with_exact} g_input={g_input} device={device}"
              f"{' (cpu_fallback)' if cpu_fallback else ''} -> {rdir}",
              flush=True)

    # ---- branch G (untouched N4 arm, as src/n5_run.run_job) -------------- #
    t0 = time.perf_counter()
    bg = n5r.run_branch_g(dataset, order, seed, g_input=g_input, device=device,
                          n_kernels=n_kernels, p=p_bg, verbose=verbose)
    t_bg = time.perf_counter() - t0

    # ---- branch R: every Gram representation on one feature pass -------- #
    t0 = time.perf_counter()
    feats = brmod.features(dataset, order, seed, n_kernels,
                           str(xf.CACHE_ROOT), device, batch=64,
                           val_rows=None, verbose=verbose)
    # GPU footprint guard (N8-PILOT): one shared lift matrix + every sketch
    # state + the exact arm's packed (M+1)^2 fp32 Gram + ~1.5 GiB transients.
    # At M = 40k that is ~7.5 GiB on top of whatever the cached branch-G arm
    # left live, so an 11 GiB card is not enough (measured: CUDA OOM at
    # M = 40000, WISDM, 8 arms + exact).  Fall back to the host CPU (the
    # 40001^2 float64 eigh dominates either way) and say so in the record.
    device_note = None
    if str(device).startswith("cuda"):
        d_ = int(m) + 1
        d_raw_ = int(np.asarray(feats["Z_fit"]).shape[1])
        est = (d_raw_ * int(m) * 4                 # shared lift matrix
               + 2 * int(sum(ls)) * d_ * 4         # every sketch B
               + 2 * int(sum(ls)) * d_ * 4         # 2l streaming buffers
               + (n5p.gram_packed_size(d_) * 4 if with_exact else 0)
               + int(1.5 * 2 ** 30))
        total = int(torch.cuda.get_device_properties(device).total_memory)
        if est > 0.7 * total:
            device_note = (f"cpu: projected footprint {est / 2 ** 30:.1f} GiB"
                           f" > 0.7 x {total / 2 ** 30:.1f} GiB of {device}")
            if verbose:
                print(f"[n8] {device_note}; branch R on the host CPU",
                      flush=True)
            device = "cpu"
    arms_out = n8s.run_arms(feats, dataset, order, seed, m=m, ls=ls,
                            device=device, with_exact=with_exact,
                            lambda_sweep=lambda_sweep,
                            sweep_g_scores=(bg["scores"] if lambda_sweep
                                            else None),
                            sweep_rule=RULE, sweep_w=W_R3,
                            verbose=verbose)
    t_br = time.perf_counter() - t0

    # ---- memory: exact arm as N5, sketch arms from their retained state -- #
    memory_exact = n5p.memory_accounting(
        m=m, n_classes=int(bg["n_classes"]), d_raw=int(arms_out["d_raw"]),
        params=feats["params"], mean=feats["mean"], std=feats["std"],
        rows_retained=0, solver="primal") if with_exact else None
    if memory_exact is not None:
        memory_exact["mib_G_branch"] = float(bg["retained_mib"])
        memory_exact["mib_total_state"] = float(
            memory_exact["mib_state_R"] + memory_exact["mib_G_branch"])
        memory_exact["mib_total_deployment"] = float(
            memory_exact["mib_total_state"] + memory_exact["mib_lift_weights"])
    for key, rec in arms_out["arms"].items():
        if key == "exact":
            rec["memory"] = memory_exact
            rec["retained_mib"] = float(memory_exact["mib_state_R"])
            d_ = int(memory_exact["d"])
            rec["state_bytes"] = int(
                n5p.gram_packed_size(d_) * 4
                + d_ * int(memory_exact["n_classes"]) * 8
                + int(memory_exact["n_classes"]) * 8)
            rec["state_mib_dense"] = float(memory_exact["state_mib_dense"])
            continue
        mem = rec["memory"]
        mem["mib_G_branch"] = float(bg["retained_mib"])
        mem["mib_total_state"] = float(mem["mib_state_R"] + mem["mib_G_branch"])
        mem["mib_total_deployment"] = float(mem["mib_total_state"]
                                            + mem["mib_lift_weights"])
        rec["retained_mib"] = float(mem["mib_state_R"])

    # ---- fusion (R3, w = 0.75) and R-only metrics of every arm ---------- #
    t0 = time.perf_counter()
    tasks = arms_out["tasks"]
    T = len(tasks)
    y_test = np.asarray(arms_out["y_test"], dtype=np.int64)
    assert np.array_equal(y_test, np.asarray(bg["y_test"], dtype=np.int64))
    seen_steps = [np.asarray(s, dtype=np.int64)
                  for s in arms_out["seen_steps"]]
    for a, b in zip(seen_steps, bg["seen_steps"]):
        assert np.array_equal(a, np.asarray(b, dtype=np.int64)), "seen order"
    test_idx = [np.flatnonzero(np.isin(y_test, np.asarray(t, dtype=np.int64)))
                for t in tasks]
    assert len(test_idx) == T
    assert np.unique(np.concatenate(test_idx)).size == y_test.size

    for key, rec in arms_out["arms"].items():
        preds_f = rules.rule_predictions(RULE, bg["scores"], rec["scores"],
                                         seen_steps, w=W_R3)
        summ_f = _summ(preds_f, seen_steps, test_idx, y_test)
        preds_r = rules.rule_predictions("R0b", [None] * T, rec["scores"],
                                         seen_steps)
        summ_r = _summ(preds_r, seen_steps, test_idx, y_test)
        rec["A_T_fused"] = summ_f
        rec["A_T_r_only"] = summ_r
        for t, row in enumerate(rec["per_task"]):
            row["fused_acc"] = float(summ_f["pooled_steps"][t])
            row["r_only_acc"] = float(summ_r["pooled_steps"][t])
        rec.pop("gcv_diags", None)
    t_fuse = time.perf_counter() - t0

    # ---- DIAGNOSTIC lambda sweep (oracle; never a selection rule) -------- #
    sweep_block = None
    if lambda_sweep:
        test_sizes = [int(i.size) for i in test_idx]
        sweep_block = {
            "label": "ORACLE / DIAGNOSTIC (never a selection rule)",
            "flag": "--lambda-sweep", "rule": RULE, "w": float(W_R3),
            "grid": [float(v) for v in np.asarray(n8s.GCV_GRID)],
            "grid_source": "src.n5_primal.GCV_GRID (same as the solve)",
            "reference_exact": {
                "dataset": "wisdm", "order": 0, "seed": 0, "m": 40000,
                "A_T_r_only": 82.6, "A_T_fused": 83.13,
                "source": "N4 (results/raw_n4), unchanged code path"},
            "arms": {}, "per_task": {},
        }
        for key, rec in arms_out["arms"].items():
            rows = rec.pop("lambda_sweep", None)
            if key == "exact" or not rows:
                sweep_block["per_task"][key] = None
                continue
            summ = n8s.sweep_summary(rows, test_sizes, rule=RULE)
            rec["lambda_sweep_summary"] = summ
            h = summ["heads"]
            compact = {
                "l": rec["l"],
                "retained_mib": float(rec["retained_mib"]),
                "gcv_lambda_per_task": summ["gcv_lambda_per_task"],
                "gcv_A_T": {"r_only": float(rec["A_T_r_only"]["final_acc"]),
                            "fused": float(rec["A_T_fused"]["final_acc"])},
                "best_fixed": {
                    v: {"lambda": float(h[v]["best_fixed"]["lambda"]),
                        "A_T": float(h[v]["best_fixed"]["A_T"]),
                        "avg_inc": float(h[v]["best_fixed"]["avg_inc"]),
                        "forgetting": float(h[v]["best_fixed"]["forgetting"])}
                    for v in ("r_only", "fused")},
                "per_task_pooled_oracle": {
                    v: {"lambda_per_task": h[v]["per_task_pooled_oracle"][
                        "lambda_per_task"],
                        "A_T": float(h[v]["per_task_pooled_oracle"]["A_T"]),
                        "avg_inc": float(
                            h[v]["per_task_pooled_oracle"]["avg_inc"])}
                    for v in ("r_only", "fused")},
                "per_task_newclass_oracle": {
                    v: {"lambda_per_task": h[v]["per_task_newclass_oracle"][
                        "lambda_per_task"],
                        "A_T": float(h[v]["per_task_newclass_oracle"]["A_T"]),
                        "avg_inc": float(
                            h[v]["per_task_newclass_oracle"]["avg_inc"])}
                    for v in ("r_only", "fused")},
                "final_curve": {v: h[v]["final_curve"]
                                for v in ("r_only", "fused")},
                "bound": summ["bound"],
            }
            sweep_block["arms"][key] = compact
            sweep_block["per_task"][key] = rows
            if verbose:
                print(f"[n8-sweep] {key}: GCV A_T R={compact['gcv_A_T']['r_only']:.2f}"
                      f"/F={compact['gcv_A_T']['fused']:.2f} | "
                      f"best-fixed lam={compact['best_fixed']['r_only']['lambda']:.3g}"
                      f" R={compact['best_fixed']['r_only']['A_T']:.2f}"
                      f"/F={compact['best_fixed']['fused']['A_T']:.2f}"
                      f" | oracle-pooled R="
                      f"{compact['per_task_pooled_oracle']['r_only']['A_T']:.2f}"
                      f"/F={compact['per_task_pooled_oracle']['fused']['A_T']:.2f}",
                      flush=True)

    # ---- record --------------------------------------------------------- #
    def _fin(v):
        v = float(v)
        return None if not np.isfinite(v) else v

    summary = {
        key: {
            "variant": rec["variant"], "l": rec["l"],
            "A_T_fused": float(rec["A_T_fused"]["final_acc"]),
            "A_T_r_only": float(rec["A_T_r_only"]["final_acc"]),
            "retained_mib": float(rec["retained_mib"]),
            "mib_state_R": float(rec["memory"]["mib_state_R"]),
            "lambda_final": float(rec["lambdas"][-1]),
            "delta_final": float(rec["delta"][-1]),
            "delta_eff_final": float(rec["delta_eff"][-1]),
            "certified_rate_final": _fin(rec["certified_rate"][-1]),
            "agreement_with_exact_final": _fin(
                rec["agreement_with_exact"][-1]),
            "n_shrinks_final": int(rec["n_shrinks"][-1]),
        } for key, rec in arms_out["arms"].items()
    }
    arms_detail = {}
    for key, rec in arms_out["arms"].items():
        detail = {k: v for k, v in rec.items() if k != "scores"}
        if "per_task" in detail:
            for row in detail["per_task"]:
                for kk, vv in list(row.items()):
                    if isinstance(vv, float) and not np.isfinite(vv):
                        row[kk] = None
        arms_detail[key] = detail
    record = {
        "run_id": run_id(dataset, order, seed, dry), "exp_id": EXP_ID,
        "dataset": dataset, "order": order, "seed": seed, "dry": dry,
        "status": "ok", "device": str(device),
        "device_requested": requested_device,
        "device_r": str(arms_out["device"]),
        "device_note": device_note,
        "cpu_fallback": bool(cpu_fallback),
        "m": int(m), "ls": ls, "exact_arm": with_exact,
        "rule": RULE, "w": float(W_R3), "g_input": g_input,
        "git_hash": git_hash, "git_dirty": bool(git_dirty),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_kernels": int(n_kernels), "p_bg": int(p_bg),
        "feature": "F2", "d_raw": int(arms_out["d_raw"]),
        "n_classes": int(arms_out["n_classes"]), "n_tasks": T,
        "class_order": [int(c) for c in arms_out["class_order"]],
        "tasks": tasks, "n_test": int(y_test.size),
        "n_fit": int(arms_out["n_fit"]),
        "n_task0_fit": int(arms_out["n_task0_fit"]),
        "tau": arms_out["tau"],
        "branches": {
            "B-G": {
                "branch": "B-G", "g_input": g_input,
                "retained_mib": float(bg["retained_mib"]),
                "d_raw": int(bg["d_raw"]), "n_kernels": int(bg["n_kernels"]),
                "n_ch": (None if bg.get("n_ch") is None
                         else int(bg["n_ch"])),
                "K_mean": bg["K_mean"], "n_fit": int(bg["n_fit"]),
                "n_tst": int(bg["n_tst"]),
                "time_feat_sec": float(bg["time_feat_sec"]),
                "time_head_sec": float(bg["time_head_sec"]),
                "time_sec": float(bg["time_sec"]),
            },
            "B-R": {
                "branch": "B-R", "solver": "sketch+primal", "m": int(m),
                "ls": ls, "arms": list(arms_out["arms"]),
                "d_raw": int(arms_out["d_raw"]),
                "tau": arms_out["tau"],
                "n_fit": int(arms_out["n_fit"]),
                "n_tst": int(arms_out["n_tst"]),
                "cache_hit": bool(arms_out["cache_hit"]),
                "time_feat_sec": float(arms_out["time_feat_sec"]),
                "time_head_sec": float(arms_out["time_head_sec"]),
                "time_sec": float(arms_out["time_sec"]),
                "arms_detail": arms_detail,
            },
        },
        "summary": summary,
        "lambda_sweep": sweep_block,
        "peak_rss_mib": peak_rss_mib(),
        "time_sec": {
            "branch_G": float(t_bg), "branch_R": float(t_br),
            "fuse": float(t_fuse),
            "total": float(time.perf_counter() - t_all),
        },
    }
    rdir.mkdir(parents=True, exist_ok=True)
    arrs = {}
    for t, S in enumerate(bg["scores"]):
        arrs[f"G_t{t}"] = np.asarray(S, dtype=np.float32)
    for key, rec in arms_out["arms"].items():
        for t, S in enumerate(rec["scores"]):
            arrs[f"R_t{t}_{key}"] = np.asarray(S, dtype=np.float32)
    tmp_scores = rdir / "scores.tmp.npz"
    np.savez_compressed(tmp_scores, **arrs)
    tmp_scores.replace(rdir / "scores.npz")
    tmp = rdir / "metrics.json.tmp"
    tmp.write_text(json.dumps(_jsonable(record), indent=2) + "\n")
    tmp.replace(rdir / "metrics.json")
    if verbose:
        parts = ", ".join(
            f"{k}: fused={v['A_T_fused']:.2f} R={v['A_T_r_only']:.2f} "
            f"{v['retained_mib']:.0f}MiB"
            for k, v in summary.items())
        print(f"[n8] done {record['run_id']} m={m}: {parts} "
              f"({record['time_sec']['total']:.0f}s)", flush=True)
    return record


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="N8: FD/RFD sketches of the branch-R lifted Gram (R3, "
                    "w = 0.75)")
    p.add_argument("--dataset", default="har", choices=list(DATASETS))
    p.add_argument("--order", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--m", type=int, default=DEFAULT_M,
                   help=f"lift width M (default {DEFAULT_M}; --dry-run caps it "
                        f"at {DRY_M})")
    p.add_argument("--ls", default=DEFAULT_LS,
                   help=f"sketch sizes l, comma separated (default "
                        f"{DEFAULT_LS}; --dry-run uses l // {DRY_L_DIV} "
                        f"capped at {DRY_L_MAX})")
    p.add_argument("--out-dir", default=None,
                   help="output tree; the run goes to "
                        "<out-dir>/<dataset>_o<order>_s<seed> "
                        f"(default {RESULTS_DIR.relative_to(REPO_ROOT)})")
    p.add_argument("--g-input", default="n4", choices=["n4", "AB"],
                   help="branch-G input channels (N8 fixes n4: the N4 block)")
    p.add_argument("--no-exact", action="store_true",
                   help="skip the exact primal arm (it keeps the (M+1)^2 Gram)")
    p.add_argument("--lambda-sweep", action="store_true",
                   help="DIAGNOSTIC/ORACLE only: after each task's solve, "
                        "score the seen test rows at every lambda of the GCV "
                        "grid and record the R-only/fused accuracies (best "
                        "fixed and per-task oracle A_T); never a selection rule")
    p.add_argument("--dry-run", action="store_true",
                   help=f"tiny-data plumbing check (har o0 s0, {DRY_KERNELS} "
                        f"kernels, M <= {DRY_M}, l // {DRY_L_DIV})")
    p.add_argument("--verbose", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    ls = parse_ls(args.ls)
    if args.dry_run:
        m = DRY_M if args.m is None else min(int(args.m), DRY_M)
        if args.m is not None and int(args.m) > DRY_M:
            print(f"[n8] --dry-run caps the lift width at {DRY_M} "
                  f"(requested {args.m})", flush=True)
        ls_dry = sorted({max(2, min(v // DRY_L_DIV, DRY_L_MAX)) for v in ls})
        if ls_dry != ls:
            print(f"[n8] --dry-run shrinks l to {ls_dry}", flush=True)
        ls = ls_dry
        out_dir = Path(args.out_dir) if args.out_dir else DRY_RESULTS_DIR
        job = {"dataset": "har", "order": 0, "seed": 0, "m": int(m),
               "ls": ls, "g_input": args.g_input,
               "with_exact": not args.no_exact, "dry": True,
               "lambda_sweep": bool(args.lambda_sweep),
               "out_dir": str(out_dir)}
        out = run_job(job, verbose=True)
        print(f"[n8] dry-run ok -> "
              f"{run_dir(out_dir, 'har', 0, 0, True) / 'metrics.json'}",
              flush=True)
        assert out["status"] == "ok" and out["m"] == int(m)
        return 0

    m = int(args.m if args.m is not None else DEFAULT_M)
    out_dir = Path(args.out_dir) if args.out_dir else RESULTS_DIR
    job = {"dataset": args.dataset, "order": int(args.order),
           "seed": int(args.seed), "m": m, "ls": ls,
           "g_input": args.g_input, "with_exact": not args.no_exact,
           "lambda_sweep": bool(args.lambda_sweep),
           "dry": False, "out_dir": str(out_dir)}
    run_job(job, verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
