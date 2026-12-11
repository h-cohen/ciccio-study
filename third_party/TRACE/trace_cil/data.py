"""Array-based task streams; official evaluation data stay outside learners."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


def validate_arrays(x, y):
    x, y = torch.as_tensor(x), torch.as_tensor(y)
    if (x.ndim != 3 or x.shape[0] == 0 or x.shape[2] == 0
            or not torch.isfinite(x).all() or x.is_complex()):
        raise ValueError("Samples must be finite real [samples, time, channels] arrays")
    if x.shape[1] + x.shape[1] // 2 + 1 < 16:
        raise ValueError("Time series are too short for four pooling blocks")
    if (y.ndim != 1 or len(y) != len(x) or y.dtype == torch.bool
            or y.is_floating_point() or y.is_complex()):
        raise ValueError("Labels must be a one-dimensional integer array")
    x = x.to(dtype=torch.float32, device="cpu")
    if not torch.isfinite(x).all():
        raise ValueError("Samples must be representable as finite float32 values")
    return x, y.to(dtype=torch.long, device="cpu")


@dataclass
class Task:
    """Current-task fitting and early-stop samples, with no evaluation slot."""

    x_fit: torch.Tensor
    y_fit: torch.Tensor
    x_early: torch.Tensor
    y_early: torch.Tensor

    def validate(self):
        self.x_fit, self.y_fit = validate_arrays(self.x_fit, self.y_fit)
        self.x_early, self.y_early = validate_arrays(self.x_early, self.y_early)
        if self.x_fit.shape[1:] != self.x_early.shape[1:]:
            raise ValueError("Fit and early-stop shapes differ")
        if set(self.y_fit.tolist()) != set(self.y_early.tolist()):
            raise ValueError("Every current class needs fit and early-stop samples")


def load_development(path):
    """Load training archives only; optional development validation is pooled."""
    with np.load(Path(path), allow_pickle=False) as archive:
        x, y = validate_arrays(archive["x_train"], archive["y_train"])
        if ("x_val" in archive) != ("y_val" in archive):
            raise ValueError("Both x_val and y_val are required")
        if "x_val" in archive:
            extra_x, extra_y = validate_arrays(archive["x_val"], archive["y_val"])
            if extra_x.shape[1:] != x.shape[1:]:
                raise ValueError("Development array shapes differ")
            x, y = torch.cat((x, extra_x)), torch.cat((y, extra_y))
    return x, y


def load_evaluation(path):
    with np.load(Path(path), allow_pickle=False) as archive:
        return validate_arrays(archive["x_test"], archive["y_test"])


def build_tasks(x, y, classes_per_task=2, class_order=None):
    """Build a fresh class-stratified 80/10/10 development partition.

    Fit and validation (80% + the remaining 10%) are merged for fixed-parameter
    training. The middle 10% is held out for early stopping. No historical
    partition or arrival schedule is included in the package.
    """
    x, y = validate_arrays(x, y)
    if not isinstance(classes_per_task, int) or classes_per_task < 1:
        raise ValueError("classes_per_task must be a positive integer")
    labels = sorted(set(y.tolist()))
    rng = np.random.default_rng()
    if class_order is None:
        class_order = rng.permutation(labels).tolist()
    if (any(not isinstance(k, int) or isinstance(k, bool) for k in class_order)
            or sorted(class_order) != labels):
        raise ValueError("class_order must contain every development class once")
    partitions = {}
    for label in labels:
        indices = np.flatnonzero(y.numpy() == label)
        if len(indices) < 10:
            raise ValueError("Every class needs at least 10 development samples")
        indices = rng.permutation(indices)
        fit_end, early_count = int(.8 * len(indices)), int(.1 * len(indices))
        early = indices[fit_end:fit_end + early_count]
        fit = np.concatenate((indices[:fit_end], indices[fit_end + early_count:]))
        partitions[label] = fit, early
    tasks = []
    for start in range(0, len(labels), classes_per_task):
        incoming = class_order[start:start + classes_per_task]
        fit = np.concatenate([partitions[k][0] for k in incoming])
        early = np.concatenate([partitions[k][1] for k in incoming])
        tasks.append(Task(x[fit], y[fit], x[early], y[early]))
    return tasks
