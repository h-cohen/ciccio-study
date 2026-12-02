"""Spec x12_gpu: GPU probe CLI (cached features + GPU head).

    uv run --project gpu python -m src.gpu_probe --dataset grabmyo \\
        --features x4q3 --head lift --M 20000 --gpu 0 --seed 0

Heads: ``ridge`` (standardised features -> joint ridge), ``lift`` (standardised
features -> fixed Gaussian ReLU lift M -> ridge), ``arccos`` (exact
arc-cosine-order-1 kernel ridge).  Lambda is chosen on val over
``logspace(-3, 7, 21)``; the test split is used for reporting only.

Feature sets are computed once per (dataset, seed, split) by ``src.featcache``
and cached as float32 .npy under ``cache/`` (gitignored).

Outputs
    results/raw_x12/<run_id>/metrics.json    full record (timings, checks)
    experiments/results.jsonl                one JSON line per run (flock)
    stdout                                   one-line summary

Thread caps must be set before numpy/LAPACK/numba are imported, so only stdlib
is imported at module level and ``--threads`` is pre-parsed from sys.argv.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def _preparse_threads(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--threads", type=int, default=None)
    known, _ = parser.parse_known_args(argv)
    return known.threads


_THREADS_ARG = _preparse_threads(sys.argv[1:])
if _THREADS_ARG is not None:
    for _var in THREAD_ENV_VARS:
        os.environ[_var] = str(_THREADS_ARG)
# large single-block factorisations: avoid allocator fragmentation
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402

from src import featcache  # noqa: E402
from src import gpu_ridge as gr  # noqa: E402
from src import x2_probe as x2  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_ID = "x12_gpu"
HEADS = ("ridge", "lift", "arccos")
LIFT_M = 20_000
SEED = 0

# acceptance (spec x12_gpu): GPU must reproduce the CPU runs, same seed/split
ACCEPTANCE = {
    ("x4q3", "lift", 20_000): {"test_acc": 73.11, "tol": 0.3,
                               "cpu_total_sec": 1223.52},
    ("x4q3", "arccos", None): {"test_acc": 82.86, "tol": 0.3,
                               "cpu_total_sec": 1626.50},
}
CPU_TIME_STEPS = {
    ("x4q3", "lift", 20_000): {"transform": 156.8, "standardize": 12.8,
                               "gram_eigh": 1017.5, "solve_eval": 33.8,
                               "total": 1223.5},
    ("x4q3", "arccos", None): {"features_inner": 89.6, "kernel_build": 51.2,
                               "eigh": 1472.1, "grid_eval": 13.6,
                               "total": 1626.5},
}


def _acceptance_key(features: str, head: str, m):
    """Key of the acceptance table, or None."""
    if head == "lift" and m is not None:
        return (features, head, int(m)) if (features, head, int(m)) in \
            ACCEPTANCE else None
    return (features, head, None) if (features, head, None) in ACCEPTANCE \
        else None


def _append_results_jsonl(row: dict) -> None:
    import fcntl

    path = REPO_ROOT / "experiments" / "results.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(json.dumps(row) + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", default="grabmyo")
    p.add_argument("--features", default="x4q3", choices=featcache.FEATURE_SETS)
    p.add_argument("--head", default="lift", choices=HEADS)
    p.add_argument("--M", type=int, default=LIFT_M,
                   help="lift width (head=lift only)")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--lambdas", default="ext",
                   choices=("ext",),
                   help="lambda grid: ext = logspace(-3, 7, 21)")
    p.add_argument("--cache-root", default=str(REPO_ROOT / "cache"))
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    p.add_argument("--dry-run", action="store_true",
                   help="tiny features/lift, 400 fit / 400 val / 1000 test")
    p.add_argument("--force-build", action="store_true",
                   help="rebuild the feature cache")
    return p


def main(argv=None) -> dict:
    args = build_parser().parse_args(argv)
    for var in THREAD_ENV_VARS:
        os.environ[var] = str(args.threads)
    if args.seed != SEED:
        raise SystemExit(f"spec x12_gpu fixes seed {SEED}")
    if args.head == "lift" and args.M < 1:
        raise SystemExit("--M must be positive")

    import aeon
    import torch

    dry = bool(args.dry_run)
    cfg = {
        "dry_run": dry,
        "force": bool(args.force_build),
        "threads": int(args.threads),
        "cache_root": str(Path(args.cache_root).resolve()),
        "scale": dict(featcache.SCALE_DRY if dry else featcache.SCALE_FULL),
        "aeon_version": getattr(aeon, "__version__", "unknown"),
    }
    if dry:
        cfg["scale"]["lift_m"] = 300

    t_start = time.perf_counter()
    blocks = featcache.dev_split(args.dataset, args.seed, dry)
    t_split = time.perf_counter() - t_start

    t0 = time.perf_counter()
    Pf, Pv, Pt, fmeta = featcache.load_or_build(
        args.features, args.dataset, args.seed, cfg, blocks=blocks)
    t_feat = time.perf_counter() - t0
    print(f"[x12] features={args.features} d={Pf.shape[1]} "
          f"n={Pf.shape[0]}/{Pv.shape[0]}/{Pt.shape[0]} "
          f"cache={fmeta.get('cache')} feat_time={t_feat:.1f}s", flush=True)

    t0 = time.perf_counter()
    Zf, Zv, Zt, sinfo = gr.standardize_np((Pf, Pv, Pt))
    del Pf, Pv, Pt
    t_std = time.perf_counter() - t0
    d = int(Zf.shape[1])
    n_classes = int(blocks["n_classes"])
    Y = gr.one_hot(blocks["y_fit"], n_classes)
    lambdas = np.asarray(gr.LAMBDA_GRID_EXT if args.lambdas == "ext" else [],
                         dtype=np.float64)
    assert lambdas.ndim == 1 and (lambdas > 0).all()

    device, ginfo = gr.select_device(args.gpu)
    print(f"[x12] gpu={args.gpu} {ginfo['gpu_name']} "
          f"free={ginfo['vram_free_mib']}MiB torch={ginfo['torch_version']}"
          f"/cu{ginfo['torch_cuda']}", flush=True)

    m_used = None
    t0 = time.perf_counter()
    if args.head == "ridge":
        res = gr.solve_ridge(Zf, Y, Zv, blocks["y_val"], Zt, blocks["y_tst"],
                             lambdas, device)
    elif args.head == "lift":
        m = int(cfg["scale"]["lift_m"]) if dry else int(args.M)
        m_used = m
        assert m <= Zf.shape[0] - 1, "lift width M must be <= n_fit - 1"
        R = x2.random_projection(d, m, args.seed)
        R = np.asarray(R, dtype=np.float32)
        assert R.shape == (d, m)
        res = gr.solve_lift_ridge(Zf, Y, Zv, blocks["y_val"], Zt,
                                  blocks["y_tst"], R, lambdas, device)
        del R
    else:
        t_kb = time.perf_counter()
        kb = gr.arccos_kernel_blocks(Zf, Zv, Zt, device)
        t_kb = time.perf_counter() - t_kb
        res = gr.solve_kernel_ridge(kb["K_fit"], kb["K_val"], kb["K_tst"], Y,
                                    blocks["y_val"], blocks["y_tst"],
                                    lambdas, device, tag="arccos")
        res["time_sec"]["kernel_build"] = float(t_kb)
        res["kernel_d"] = kb["d"]
        del kb
    t_head = time.perf_counter() - t0
    torch_peak = int(torch.cuda.max_memory_allocated(device))

    key = None if dry else _acceptance_key(args.features, args.head, m_used)
    acc = None
    if key is not None:
        ref = ACCEPTANCE[key]
        diff = float(res["test_acc"] - ref["test_acc"])
        acc = {"expected_test_acc": ref["test_acc"], "tol": ref["tol"],
               "diff": diff, "pass": bool(abs(diff) <= ref["tol"]),
               "cpu_total_sec": ref["cpu_total_sec"],
               "cpu_time_steps": CPU_TIME_STEPS.get(key)}
    speed = None
    if acc is not None:
        speed = {"cpu_total_sec": acc["cpu_total_sec"],
                 "gpu_head_sec": float(t_head),
                 "speedup_head_only": float(acc["cpu_total_sec"] / t_head)}

    run_id = (f"{args.dataset}_{args.features}_{args.head}"
              + (f"_M{m_used}" if m_used else "") + f"_s{args.seed}"
              + ("_dry" if dry else ""))
    run_dir = Path(args.results_dir) / "raw_x12" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "run_id": run_id, "exp_id": EXP_ID, "dataset": args.dataset,
        "features": args.features, "head": args.head, "M": m_used,
        "seed": int(args.seed), "dry_run": dry, "d": d,
        "n_classes": n_classes,
        "n_fit": int(Zf.shape[0]), "n_val": int(Zv.shape[0]),
        "n_test": int(Zt.shape[0]),
        "lambda": float(res["lambda"]), "lambda_idx": int(res["lambda_idx"]),
        "edge": bool(res["edge"]), "val_acc": float(res["val_acc"]),
        "test_acc": float(res["test_acc"]),
        "macro_test": float(res["macro_test"]),
        "val_accs": [float(a) for a in res["val_accs"]],
        "grid": [float(g) for g in lambdas],
        "solver": res["solver"], "eigh_dtype": res["eigh_dtype"],
        "eigh_plan": res["eigh_plan"], "checks": res["checks"],
        "feature_meta": {k: v for k, v in fmeta.items()
                         if k not in ("mean", "std")},
        "split": featcache.SPLIT_DESC,
        "test_used_for_reporting_only": True,
        "time_sec": {"split": float(t_split), "features": float(t_feat),
                     "standardize": float(t_std),
                     **{f"head_{k}": float(v) for k, v in
                        res["time_sec"].items()},
                     "head_total": float(t_head),
                     "total": float(time.perf_counter() - t_start)},
        "gpu": ginfo, "gpu_peak_alloc_mib": int(torch_peak // 2**20),
        "threads": int(args.threads), "aeon_version": cfg["aeon_version"],
        "numpy_version": np.__version__,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "acceptance": acc, "speed": speed,
    }
    assert np.isfinite([metrics["val_acc"], metrics["test_acc"],
                        metrics["macro_test"]]).all()
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    if not dry:
        _append_results_jsonl({
            "run_id": run_id, "exp_id": EXP_ID,
            "timestamp": metrics["timestamp"], "gpu": int(args.gpu),
            "models": {"impl": "opencode-go/deepseek-v4.1-flash#high",
                       "review": None},
            "params": {"dataset": args.dataset, "features": args.features,
                       "head": args.head, "M": m_used, "seed": int(args.seed),
                       "d": d, "n_fit": metrics["n_fit"],
                       "threads": int(args.threads)},
            "metrics": {"val_acc": metrics["val_acc"],
                        "test_acc": metrics["test_acc"],
                        "macro_test": metrics["macro_test"],
                        "lambda": metrics["lambda"],
                        "edge": metrics["edge"]},
            "duration_sec": metrics["time_sec"]["head_total"],
            "status": "ok",
            "notes": f"solver={metrics['solver']} "
                     f"eigh={metrics['eigh_dtype']}",
        })
    acc_txt = ""
    if acc is not None:
        acc_txt = (f" ACCEPT={'PASS' if acc['pass'] else 'FAIL'} "
                   f"(ref {acc['expected_test_acc']:.2f} "
                   f"+-{acc['tol']:.1f}, diff {acc['diff']:+.2f})")
    print(f"[x12] {run_id}: d={d} solver={res['solver']} "
          f"eigh={res['eigh_dtype']} val={res['val_acc']:.2f} "
          f"test={res['test_acc']:.2f} macro={res['macro_test']:.2f} "
          f"lam={res['lambda']:.4g}{'*' if res['edge'] else ''} "
          f"head={t_head:.1f}s total={metrics['time_sec']['total']:.1f}s"
          f" peak={torch_peak // 2**20}MiB{acc_txt}", flush=True)
    return metrics


if __name__ == "__main__":
    raise SystemExit(0 if main() is not None else 1)
