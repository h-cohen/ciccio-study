"""Training and inference entry points for standalone TRACE."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from .data import build_tasks, load_development, load_evaluation
from .learner import TRACE, TraceConfig
from .metrics import continual_metrics


def _demo_data():
    rng = np.random.default_rng()
    time = np.linspace(0, 2 * np.pi, 32, dtype=np.float32)
    def samples(count):
        labels = np.repeat(np.arange(4), count)
        phase = np.arange(3, dtype=np.float32)[None, None, :]
        values = np.sin(time[None, :, None] * (labels[:, None, None] + 1) + phase)
        values += rng.normal(0, .1, size=values.shape)
        return values.astype(np.float32), labels
    return samples(20), samples(5)


def train_main(argv=None):
    parser = argparse.ArgumentParser(description="Train the TRACE class-incremental learner")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="Prepared NPZ with training and test arrays")
    source.add_argument("--demo", action="store_true", help="Small synthetic CPU engineering example")
    parser.add_argument("--config", type=Path, help="JSON TraceConfig fields")
    parser.add_argument("--class-order", type=Path, help="Optional user-provided JSON class label list")
    parser.add_argument("--classes-per-task", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    config = TraceConfig(**json.loads(args.config.read_text())) if args.config else TraceConfig()
    if args.demo:
        config = replace(config, cnn_epochs=1, cnn_patience=1, ae_epochs=2, ae_patience=1)
        (x, y), (eval_x, eval_y) = _demo_data()
        # This is a generic four-class example, not a benchmark arrival schedule.
        order = list(range(4))
    else:
        x, y = load_development(args.data)
        order = json.loads(args.class_order.read_text()) if args.class_order else None
    tasks = build_tasks(x, y, args.classes_per_task, order)
    model = TRACE(int(x.shape[2]), config, args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    matrix, training, task_classes = [], [], []
    for stage, task in enumerate(tasks):
        details = model.fit_task(task)
        training.append(details)
        task_classes.append(details["classes"])
        # Official test arrays are opened only by this observer after fitting.
        if stage == 0:
            if not args.demo:
                eval_x, eval_y = load_evaluation(args.data)
            else:
                eval_x, eval_y = torch.as_tensor(eval_x), torch.as_tensor(eval_y)
            if eval_x.shape[1:] != task.x_fit.shape[1:]:
                raise ValueError("Training and evaluation input shapes differ")
            if set(eval_y.tolist()) != set(torch.as_tensor(y).tolist()):
                raise ValueError("Evaluation must cover exactly the development classes")
        row = []
        for labels in task_classes:
            mask = torch.zeros(len(eval_y), dtype=torch.bool)
            for label in labels:
                mask |= eval_y == label
            predicted = model.predict(eval_x[mask])
            row.append(float((predicted == eval_y[mask]).double().mean() * 100))
        matrix.append(row)
        print(f"Task {stage + 1}/{len(tasks)}: task-equal accuracy {sum(row) / len(row):.2f}%", flush=True)
    model.save(args.output / "model.pt")
    report = {"method": "TRACE", "demo": args.demo, "accuracy_matrix": matrix,
              "metrics": continual_metrics(matrix), "training": training}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def predict_main(argv=None):
    parser = argparse.ArgumentParser(description="Classify queries with a frozen TRACE checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="NPZ with an x array")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    torch.set_num_threads(args.threads)
    model = TRACE.load(args.checkpoint, args.device)
    with np.load(args.data, allow_pickle=False) as archive:
        scores, labels = model.score(archive["x"])
    classes = np.asarray(labels, dtype=np.int64)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        np.savez_compressed(handle, scores=scores.numpy(), classes=classes,
                            prediction=classes[scores.argmin(1).numpy()])
