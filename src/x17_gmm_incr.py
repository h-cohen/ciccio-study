"""Spec x17_gmm_incr: task-incremental per-class full-covariance GMM heads.

Protocol
    * datasets GrabMyo (16 classes, 8 tasks) and WISDM (18 classes, 9 tasks);
    * class orders ``class_order(dataset, o)`` = RandomState(1234 + o), o=0..4;
      two classes per task (TSCIL grouping);
    * feature standardisation and PCA are fitted once, on the *task-0 fit rows*
      of that order, and frozen for the whole stream;
    * one full-covariance GMM per class (K=16, Ledoit-Wolf shrinkage exactly as
      x14 H3-full) is fitted from that class's fit rows when its task arrives
      and is never updated;
    * predictions are the argmax of the per-class log-likelihood over the
      classes seen so far (equal class priors, no task identity at test time).

Everything numerical is imported from ``src.x14_heads`` (standardiser, PCA
projector, GMM head, accuracy) so this run is directly comparable with x14.

Metrics (per run)
    A_T      mean over tasks of that task's test accuracy at the end of the
             stream (TSCIL final accuracy);
    pooled   accuracy over all test samples at the end;
    avg_inc  mean over task steps t of the pooled test accuracy on the classes
             seen after task t (x14 incremental convention);
    forget   mean over tasks of (best accuracy on that task after it arrived
             minus its accuracy at the end);
    mem      fp32 retained state: standardiser mean/std, PCA mean+basis, GMM
             weights/means/Cholesky factors.

CLI
    uv run --project gpu python -m src.x17_gmm_incr \\
        --datasets grabmyo,wisdm --p 128,256 --orders 0,1,2,3,4
    uv run --project gpu python -m src.x17_gmm_incr --report-only
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
)


def _preparse_threads(argv):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--threads", type=int, default=None)
    known, _ = p.parse_known_args(argv)
    return known.threads


_THREADS = _preparse_threads(sys.argv[1:])
if _THREADS is not None:
    for _v in THREAD_ENV_VARS:
        os.environ[_v] = str(int(_THREADS))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_ID = "x17_gmm_incr"
REPORT = REPO_ROOT / "experiments" / "reports" / "x17_report.md"
RESULTS_DIR = REPO_ROOT / "results"
FEATURE = "x4q3"
TRACE = {"grabmyo": 82.46, "wisdm": 80.02}
DATASETS = ("grabmyo", "wisdm")
DEFAULT_K = 16
DEFAULT_MAX_ITER = 10


# --------------------------------------------------------------------------- #
# device: one free physical GPU chosen and bound by UUID
# --------------------------------------------------------------------------- #
def _smi_gpus() -> list[tuple[int, str]]:
    """(smi_index, uuid) of the GPUs that report a handle, in -L order."""
    out = subprocess.run(["nvidia-smi", "-L"], check=False,
                         capture_output=True, text=True).stdout
    gpus = []
    for line in out.splitlines():
        m = re.match(r"GPU (\d+): .*\(UUID: (GPU-[0-9a-fA-F-]+)\)", line)
        if m:
            gpus.append((int(m.group(1)), m.group(2)))
    return gpus


def _smi_state(smi: int):
    out = subprocess.run(
        ["nvidia-smi", "-i", str(int(smi)),
         "--query-gpu=uuid,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True).stdout.strip()
    uuid, used, util = [v.strip() for v in out.splitlines()[0].split(",")]
    return uuid, int(used), int(util)


def pick_free_gpu(max_used_mib: int = 500) -> str | None:
    """First idle GPU (<= max_used_mib, 0% util) as a CUDA UUID string."""
    best = None
    for smi, _uuid in _smi_gpus():
        try:
            uuid, used, util = _smi_state(smi)
        except (OSError, subprocess.CalledProcessError, ValueError):
            continue
        if used <= max_used_mib and util == 0:
            if best is None or used < best[0]:
                best = (used, uuid, smi)
    return None if best is None else best[1]


def select_device(cpu: bool, gpu_uuid: str | None, max_used_mib: int = 500):
    """Bind CUDA_VISIBLE_DEVICES to one UUID and verify torch sees it."""
    if cpu:
        return "cpu", {"device": "cpu"}
    uuid = gpu_uuid or pick_free_gpu(max_used_mib)
    if uuid is None:
        return "cpu", {"device": "cpu", "note": "no free GPU; fell back to CPU"}
    uuid = uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    import torch

    if not torch.cuda.is_available():
        return "cpu", {"device": "cpu", "note": "torch sees no CUDA; CPU"}
    got = str(torch.cuda.get_device_properties(0).uuid)
    assert got.replace("GPU-", "") == uuid.replace("GPU-", ""), (got, uuid)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    info = {"device": "cuda:0", "uuid": uuid,
            "gpu_name": torch.cuda.get_device_name(0),
            "vram_free_mib": int(torch.cuda.mem_get_info(0)[0] // 2 ** 20),
            "torch_version": torch.__version__,
            "torch_cuda": torch.version.cuda}
    return "cuda:0", info


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def summarize(a: np.ndarray, pooled_steps: list[float]) -> dict:
    """A_T / avg-inc / forgetting from the (T, T) after-task accuracy matrix."""
    a = np.asarray(a, dtype=np.float64)
    T = a.shape[0]
    assert a.shape == (T, T) and T > 0
    assert np.isfinite(a[np.tril_indices(T)]).all()
    final_per_task = a[T - 1].copy()
    best_per_task = np.array([np.nanmax(a[t:, t]) for t in range(T)])
    assert np.isfinite(best_per_task).all()
    return {
        "final_acc": float(final_per_task.mean()),
        "pooled_acc": float(pooled_steps[-1]),
        "avg_inc_acc": float(np.mean(pooled_steps)),
        "forgetting": float(np.mean(best_per_task - final_per_task)),
        "per_task_final": [float(v) for v in final_per_task],
        "per_task_best": [float(v) for v in best_per_task],
    }


# --------------------------------------------------------------------------- #
# one incremental run (one dataset, order, projection width)
# --------------------------------------------------------------------------- #
def run_one(dataset: str, blocks: dict, Pf, Pv, Pt, p: int, order_idx: int,
            seed: int, device, K: int, max_iter: int) -> dict:
    from src import x14_heads as x14
    from src.tscil_data import class_order, task_classes

    y_fit, y_tst = blocks["y_fit"], blocks["y_tst"]
    n_classes = int(blocks["n_classes"])
    order = class_order(dataset, order_idx)
    tasks = task_classes(dataset, order, "all")
    assert len(tasks) * len(tasks[0]) == n_classes

    rows0 = np.flatnonzero(np.isin(y_fit, tasks[0]))
    assert rows0.size > 2
    mean, std = x14.fit_standardizer(Pf[rows0])
    Zf = x14.apply_standardizer(Pf, mean, std)
    Zv = x14.apply_standardizer(Pv, mean, std)
    Zt = x14.apply_standardizer(Pt, mean, std)
    proj = x14.Projector("pca", int(p), seed=seed, device=device).fit(Zf[rows0])
    Zpf, _Zpv, Zpt = (proj.transform(Z) for Z in (Zf, Zv, Zt))

    t0 = time.perf_counter()
    head = x14.GMMHead(n_classes, "full", int(K), seed=int(seed),
                       max_iter=int(max_iter), device=device)
    task_idx = [np.flatnonzero(np.isin(y_tst, tcs)) for tcs in tasks]
    T = len(tasks)
    a = np.full((T, T), np.nan, dtype=np.float64)
    pooled_steps: list[float] = []
    seen: list[int] = []
    for t, tcs in enumerate(tasks):
        for c in tcs:
            head.fit_class(int(c), Zpf[y_fit == int(c)])
            seen.append(int(c))
        assert head.fitted == sorted(seen)
        scores = head.scores(Zpt)
        pred = np.asarray(head.fitted)[scores.argmax(axis=1)]
        for s in range(t + 1):
            idx = task_idx[s]
            a[t, s] = x14.accuracy(pred[idx], y_tst[idx])
        mask = np.isin(y_tst, seen)
        pooled_steps.append(x14.accuracy(pred[mask], y_tst[mask]))
    sec = time.perf_counter() - t0

    out = summarize(a, pooled_steps)
    d = int(Pf.shape[1])
    mem = (head.state_bytes() + proj.state_bytes() + 3 * d * 4) / 2 ** 20
    out.update({
        "run_id": (f"{dataset}_{FEATURE}_pca{p}_h3full_K{K}_"
                   f"inc_o{order_idx}_s{seed}"),
        "exp_id": EXP_ID, "mode": "incremental", "dataset": dataset,
        "features": FEATURE, "proj": "pca", "p": int(p),
        "family": "inc", "head_tag": f"H3-full-K{K}",
        "spec": {"kind": "h3", "cov": "full", "K": int(K),
                 "seed": int(seed), "max_iter": int(max_iter)},
        "order": int(order_idx), "seed": int(seed),
        "class_order": [int(c) for c in order],
        "task_classes": [[int(c) for c in tcs] for tcs in tasks],
        "n_classes": n_classes, "n_tasks": T, "d": d,
        "n_fit": int(y_fit.size), "retained_mib": float(mem),
        "time_sec": float(sec),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    return out


# --------------------------------------------------------------------------- #
# bookkeeping
# --------------------------------------------------------------------------- #
def write_metrics(row: dict) -> Path:
    run_dir = RESULTS_DIR / "raw_x17" / row["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(row, indent=2) + "\n")
    path = REPO_ROOT / "experiments" / "results.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(json.dumps({
                "run_id": row["run_id"], "exp_id": EXP_ID,
                "timestamp": row["timestamp"],
                "gpu": row.get("gpu", {}).get("uuid") if row.get("gpu") else -1,
                "models": {"impl": "opencode-go/deepseek-v4.1-flash#high",
                           "review": None},
                "params": {"dataset": row["dataset"],
                           "features": row["features"],
                           "proj": row["proj"], "p": row["p"],
                           "head": row["head_tag"], "order": row["order"],
                           "spec": row["spec"], "seed": row["seed"]},
                "metrics": {"final_acc": row["final_acc"],
                            "pooled_acc": row["pooled_acc"],
                            "avg_inc_acc": row["avg_inc_acc"],
                            "forgetting": row["forgetting"],
                            "retained_mib": row["retained_mib"]},
                "duration_sec": row["time_sec"], "status": "ok",
                "notes": "incremental",
            }) + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    return run_dir


def load_rows() -> list[dict]:
    root = RESULTS_DIR / "raw_x17"
    rows = []
    if not root.is_dir():
        return rows
    for f in sorted(root.glob("*/metrics.json")):
        try:
            rows.append(json.loads(f.read_text()))
        except (OSError, ValueError):
            continue
    return rows


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def _agg(vals):
    v = np.asarray(vals, dtype=np.float64)
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0


def render_report(rows: list[dict]) -> str:
    rows = sorted(rows, key=lambda r: (r["dataset"], r["p"], r["order"]))
    lines = [
        "# x17_gmm_incr — task-incremental per-class full-covariance GMM "
        "(x4q3, seed 0)",
        "",
        "Protocol: 2 classes/task, class order `RandomState(1234+o)` (o=0..4); "
        "task-0 fit rows only for feature standardisation + PCA, frozen; one "
        "full-cov GMM (K=16, LW shrinkage as x14 H3-full) per class, fitted "
        "when the class arrives, never updated; argmax class log-likelihood "
        "over seen classes (equal priors).",
        "",
        "| dataset | p | order | A_T | pooled | avg inc | forgetting | "
        "mem MiB |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['dataset']} | {r['p']} | {r['order']} | "
            f"{r['final_acc']:.2f} | {r['pooled_acc']:.2f} | "
            f"{r['avg_inc_acc']:.2f} | {r['forgetting']:.2f} | "
            f"{r['retained_mib']:.1f} |")
    lines += [
        "",
        "## Per-dataset summary (mean ± SD over the 5 orders)",
        "",
        "| dataset | p | A_T | pooled | avg inc | forgetting | mem MiB | "
        "TRACE | A_T − TRACE |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for dataset in DATASETS:
        for p in sorted({r["p"] for r in rows if r["dataset"] == dataset}):
            sub = [r for r in rows
                   if r["dataset"] == dataset and r["p"] == p]
            if not sub:
                continue
            cells = []
            for key in ("final_acc", "pooled_acc", "avg_inc_acc",
                        "forgetting", "retained_mib"):
                m, s = _agg([r[key] for r in sub])
                cells.append(f"{m:.2f} ± {s:.2f}" if key != "retained_mib"
                             else f"{m:.1f} ± {s:.1f}")
            m, _ = _agg([r["final_acc"] for r in sub])
            bar = TRACE[dataset]
            lines.append(
                f"| {dataset} | {p} | " + " | ".join(cells)
                + f" | {bar:.2f} | {m - bar:+.2f} |")
    lines += [
        "",
        "A_T = mean over tasks of task-test accuracy after the final task; "
        "pooled = accuracy over all test samples; avg inc = mean over steps of "
        "seen-class pooled accuracy; forgetting = mean over tasks of (best "
        "post-arrival accuracy − final accuracy).",
        "mem = fp32 standardiser mean/std + PCA mean/basis + GMM "
        "weights/means/Cholesky factors. Features are the cached x4q3 blocks; "
        "their upstream per-block z-score was fitted on all fit classes before "
        "x14/x17 (documented in the x14 audit).",
        "Reference: x14 offline H3-full on the same features (all classes "
        "fitted before evaluation) scored GrabMyo 82.74 (pca128) and WISDM "
        "65.98 (pca512), so the WISDM gap to TRACE is a head/feature limit, "
        "not the incremental schedule; forgetting is only added-class "
        "argmax competition because no head is updated.",
    ]
    return "\n".join(lines) + "\n"


def write_report() -> Path:
    rows = load_rows()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    text = render_report(rows)
    tmp = REPORT.with_suffix(".md.tmp")
    tmp.write_text(text)
    tmp.replace(REPORT)
    print(f"[x17] report {REPORT} ({len(rows)} runs)", flush=True)
    return REPORT


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--datasets", default="grabmyo,wisdm")
    p.add_argument("--p", default="128,256")
    p.add_argument("--orders", default="0,1,2,3,4")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--K", type=int, default=DEFAULT_K)
    p.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--cache-root", default=str(REPO_ROOT / "cache"))
    p.add_argument("--gpu-uuid", default=None,
                   help="CUDA UUID of the GPU to use (default: first idle)")
    p.add_argument("--max-gpu-used-mib", type=int, default=500)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--no-report", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.report_only:
        write_report()
        return 0

    device, ginfo = select_device(bool(args.cpu), args.gpu_uuid,
                                  int(args.max_gpu_used_mib))
    print(f"[x17] device={device} {ginfo}", flush=True)
    from src import x14_heads as x14

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    ps = [int(v) for v in str(args.p).split(",")]
    orders = [int(v) for v in str(args.orders).split(",")]
    for d in datasets:
        assert d in DATASETS, d
    cfg = x14.make_cfg(False, False, int(args.threads), args.cache_root)
    for dataset in datasets:
        blocks, (Pf, Pv, Pt), fmeta = x14.load_features(
            FEATURE, dataset, cfg, device=None)
        print(f"[x17] {dataset} x4q3 d={Pf.shape[1]} "
              f"n={Pf.shape[0]}/{Pv.shape[0]}/{Pt.shape[0]}", flush=True)
        for order_idx in orders:
            for p in ps:
                row = run_one(dataset, blocks, Pf, Pv, Pt, p, order_idx,
                              int(args.seed), device, int(args.K),
                              int(args.max_iter))
                row["gpu"] = ginfo
                row["feature_meta"] = {k: v for k, v in fmeta.items()
                                       if k not in ("mean", "std")}
                write_metrics(row)
                print(f"[x17] {row['run_id']} A_T={row['final_acc']:.2f} "
                      f"pooled={row['pooled_acc']:.2f} "
                      f"avg_inc={row['avg_inc_acc']:.2f} "
                      f"forget={row['forgetting']:.2f} "
                      f"mem={row['retained_mib']:.1f}MiB "
                      f"({row['time_sec']:.0f}s)", flush=True)
                if device != "cpu":
                    import torch

                    torch.cuda.empty_cache()
        del blocks, Pf, Pv, Pt
    if not args.no_report:
        write_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
