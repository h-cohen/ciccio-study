"""TSCIL driver for TRACE: fit the stream, evaluate the official test split, record the run.

    python -m trace_cil.run --dataset har --order 0 --seed 0 --out-dir runs/har_o0_s0 \\
        [--device cuda|cpu] [--dev-pool official|train_only] \\
        [--record-results --exp-id trace_val]

The learner itself is the authors' vendored reference implementation
(``third_party/TRACE``); this module only supplies TSCIL tasks, deterministic
seeding, the official test-set evaluation, both metric blocks (main-repo schema
plus the release's own), memory accounting and the ledger row.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import datetime as _dt
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from . import memory
from .benchmark_metrics import benchmark_metrics, pooled_steps_from_stages
from .official import OFFICIAL_COMMIT, TRACE, TraceConfig, continual_metrics, dataset_config
from .tscil import DATASETS, build_tasks, evaluation_split

DEFAULT_RESULTS = "experiments/results.jsonl"


# --------------------------------------------------------------------------- config
def make_config(profile: dict | None = None, overrides: dict | None = None,
                dry_run: bool = False) -> TraceConfig:
    """Start from the release's per-dataset profile, then apply overrides."""
    values = dict(profile or {})
    values.update(overrides or {})
    if dry_run:
        values.update(cnn_epochs=1, cnn_patience=1, ae_epochs=2, ae_patience=1)
    return TraceConfig(**values)


def seed_everything(order: int, seed: int) -> int:
    """Deterministic seeding for partition (numpy) and torch init/shuffling."""
    import torch

    torch_seed = 1000 * (1234 + int(order)) + int(seed)
    torch.manual_seed(torch_seed)
    torch.cuda.manual_seed_all(torch_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return torch_seed


# ----------------------------------------------------------------------- evaluation
def _task_accuracy(pred: np.ndarray, y: np.ndarray, classes: list[int]) -> float:
    mask = np.isin(y, classes)
    if not mask.any():
        raise ValueError(f"no test samples for classes {classes}")
    return float((pred[mask] == y[mask]).mean() * 100.0)


def evaluate(model, X_test, y_test, task_classes: list[list[int]]) -> dict:
    """Accuracy at the current stage for every task seen so far.

    One forward pass over the official test split; the prediction is
    ``argmin`` over the currently seen classes, so restricting rows afterwards
    is identical to the release's masked ``predict`` calls (``cli.py``).
    """
    scores, classes = model.score(X_test)
    pred = np.asarray(classes, dtype=np.int64)[scores.argmin(1).numpy()]
    y = np.asarray(y_test, dtype=np.int64)
    row = [_task_accuracy(pred, y, seen) for seen in task_classes]
    seen_mask = np.isin(y, [c for seen in task_classes for c in seen])
    return {
        "row": row,
        "task_equal_accuracy": float(np.mean(row)),
        "pooled_accuracy": float((pred[seen_mask] == y[seen_mask]).mean() * 100.0),
    }


# ---------------------------------------------------------------------- main stream
def run_stream(tasks, X_test, y_test, input_channels: int, config: TraceConfig,
               device: str = "cpu") -> dict:
    """Fit the task stream, evaluating all seen tasks after each stage."""
    model = TRACE(input_channels, config, device)
    matrix, stages, task_classes = [], [], []
    for stage, (classes, task) in enumerate(tasks):
        started = time.time()
        report = model.fit_task(task)
        task_classes.append(list(classes))
        evaluation = evaluate(model, X_test, y_test, task_classes)
        matrix.append(evaluation["row"])
        stages.append({
            "task": stage + 1,
            "classes": list(classes),
            "task_equal_accuracy": evaluation["task_equal_accuracy"],
            "pooled_accuracy": evaluation["pooled_accuracy"],
            "memory": memory.retained_state(model),
            "training": report,
            "seconds": round(time.time() - started, 2),
        })
        print(f"Task {stage + 1}/{len(tasks)} {classes}: "
              f"task-equal A = {evaluation['task_equal_accuracy']:.2f}% "
              f"(pooled {evaluation['pooled_accuracy']:.2f}%, "
              f"{stages[-1]['seconds']:.1f}s)", flush=True)
    final = continual_metrics(matrix)
    return {
        "accuracy_matrix": matrix,
        "metrics": final,
        "benchmark_metrics": benchmark_metrics(matrix, pooled_steps_from_stages(stages)),
        "stages": stages,
        "model": model,
        "retained": memory.retained_state(model),
    }


def _gpu_uuid(device: str) -> str | None:
    if not str(device).startswith("cuda"):
        return None
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        uuid = str(torch.cuda.get_device_properties(0).uuid)
        return uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"
    except Exception:  # pragma: no cover - diagnostics only
        return None


def record(results_path: Path, row: dict) -> None:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("a") as handle:
        handle.write(json.dumps(row, allow_nan=False) + "\n")


def build_record(*, dataset: str, order: int, seed: int, info: dict, config: TraceConfig,
                 device: str, outcome: dict, duration: float, exp_id: str,
                 notes: str, status: str = "ok", run_id: str | None = None) -> dict:
    """One ledger row.

    ``metrics`` follows the main repository's schema (``final_acc`` /
    ``avg_inc_acc`` / ``forgetting``, ``src/x25_heads.py:424-438``) so TRACE and
    the MiniRocket/ridge baselines can sit in one table.  The release's own
    task-equal metrics are kept verbatim under ``upstream_metrics``.
    """
    final = outcome["metrics"]
    bench = outcome["benchmark_metrics"]
    retained = outcome["retained"]
    return {
        "run_id": run_id or f"{dataset}_o{order}_s{seed}",
        "exp_id": exp_id,
        "method": "trace",
        "timestamp": _dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "gpu": _gpu_uuid(device),
        "models": {"impl": "opencode-go/deepseek-v4.1-flash#high", "review": None},
        "params": {
            "dataset": dataset,
            "order": int(order),
            "seed": int(seed),
            "classes_per_task": info["classes_per_task"],
            "task_sizes": info["task_sizes"],
            "n_tasks": info["n_tasks"],
            "n_classes": info["n_classes"],
            "class_order": info["class_order"],
            "development_samples": info["development_samples"],
            "dev_pool": info["dev_pool"],
            "device": device,
            "impl": f"official TRACE vendored {OFFICIAL_COMMIT[:7]}",
            "config": {k: v for k, v in asdict(config).items()},
        },
        "metrics": {
            "final_acc": round(float(bench["final_acc"]), 4),
            "avg_inc_acc": round(float(bench["avg_inc_acc"]), 4),
            "forgetting": round(float(bench["forgetting"]), 4),
            "pooled_final_accuracy": round(float(outcome["stages"][-1]["pooled_accuracy"]), 4),
            "memory_mib": retained["total_mib"],
            "backbone_mib": retained["backbone_mib"],
            "per_class_ae_mib": retained["per_class_ae_mib"],
            "upstream_metrics": {
                "A_T": round(float(final["final_average_accuracy"]), 4),
                "avg_incremental": round(float(final["average_incremental_accuracy"]), 4),
                "forgetting": round(float(final["final_forgetting"]), 4),
                "backward_transfer": round(float(final["backward_transfer"]), 4),
                "final_old_task_accuracy": (None if final["final_old_task_accuracy"] is None
                                            else round(float(final["final_old_task_accuracy"]), 4)),
                "final_current_task_accuracy": round(float(final["final_current_task_accuracy"]), 4),
            },
        },
        "duration_sec": round(duration, 3),
        "status": status,
        "notes": notes,
    }


# ---------------------------------------------------------------------------- CLI
def _parse(argv=None):
    parser = argparse.ArgumentParser(description="TRACE on a TSCIL dataset")
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--order", type=int, default=0, help="benchmark class order (0-4)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--dev-pool", choices=("official", "train_only"), default="official",
                        help="development pool: shipped x_val folded into x_train "
                             "(default, as the release) or x_train only "
                             "(same data as the MiniRocket baselines)")
    parser.add_argument("--config", type=Path, help="JSON with TraceConfig overrides")
    parser.add_argument("--max-tasks", type=int, help="stop after N tasks (debug)")
    parser.add_argument("--dry-run", action="store_true",
                        help="one task, minimal epochs, no ledger row")
    parser.add_argument("--record-results", action="store_true")
    parser.add_argument("--exp-id", default="trace_val")
    parser.add_argument("--run-id", help="ledger run_id (default <dataset>_o<O>_s<S>)")
    parser.add_argument("--results-file", type=Path, default=Path(DEFAULT_RESULTS))
    parser.add_argument("--notes", default="official TRACE (vendored aac8815)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse(argv)
    import torch

    torch.set_num_threads(max(1, args.threads))
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA unavailable; falling back to CPU", file=sys.stderr)
        device = "cpu"

    started = time.time()
    tasks, info = build_tasks(args.dataset, args.order, args.seed, dev_pool=args.dev_pool)
    X_test, y_test = evaluation_split(args.dataset)
    torch_seed = seed_everything(args.order, args.seed)

    overrides = json.loads(args.config.read_text()) if args.config else {}
    config = make_config(dataset_config(args.dataset), overrides, dry_run=args.dry_run)
    if args.max_tasks or args.dry_run:
        tasks = tasks[:args.max_tasks or 1]
    n_channels = int(X_test.shape[2])

    outcome = run_stream(tasks, X_test, y_test, n_channels, config, device)
    duration = time.time() - started

    args.out_dir.mkdir(parents=True, exist_ok=True)
    outcome["model"].save(args.out_dir / "model.pt")
    report = {
        "method": "TRACE",
        "source": f"official release {OFFICIAL_COMMIT}",
        "device": device,
        "torch_seed": torch_seed,
        "config": asdict(config),
        "protocol": info,
        "evaluation": {
            "split": "official TSCIL test split, evaluation only",
            "test_samples": int(len(y_test)),
            "accuracy_matrix": outcome["accuracy_matrix"],
            "metrics": outcome["metrics"],
            "benchmark_metrics": outcome["benchmark_metrics"],
            "pooled_final_accuracy": outcome["stages"][-1]["pooled_accuracy"],
        },
        "retained_state": outcome["retained"],
        "stages": outcome["stages"],
        "duration_sec": round(duration, 3),
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    final = outcome["metrics"]
    bench = outcome["benchmark_metrics"]
    print(f"{args.dataset} o{args.order} s{args.seed}: final_acc={bench['final_acc']:.2f}% "
          f"avg_inc_acc={bench['avg_inc_acc']:.2f}% forgetting={bench['forgetting']:.2f} "
          f"[upstream A_T={final['final_average_accuracy']:.2f}%] "
          f"memory={outcome['retained']['total_mib']:.2f} MiB "
          f"({duration:.1f}s, {device})", flush=True)

    if args.record_results and not args.dry_run:
        row = build_record(dataset=args.dataset, order=args.order, seed=args.seed, info=info,
                           config=config, device=device, outcome=outcome, duration=duration,
                           exp_id=args.exp_id, notes=args.notes, run_id=args.run_id)
        record(args.results_file, row)
        (args.out_dir / "run.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
