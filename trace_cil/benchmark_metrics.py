"""TSCIL metrics with the main repository's names and formulas.

Three numbers are reported so that a TRACE row can be read by the same tables
as the MiniRocket/ridge rows (``src/x9_gcv.py:534,561-592`` and
``src/x25_heads.py:424-438``):

``final_acc``
    mean over the tasks of the *final* stage's per-task accuracy (identical to
    the release's ``final_average_accuracy`` / our ``A_T``).
``avg_inc_acc``
    mean over stages of the accuracy *pooled over all samples of the tasks seen
    so far* (sample-weighted, not task-weighted).  The release instead averages
    the per-task accuracies inside each stage; the two differ by up to ~0.3 pt.
``forgetting``
    mean over tasks ``j`` of ``max_{t in j..T-2} A[t][j] - A[T-1][j]``.  The
    maximum deliberately stops at the *penultimate* row, so a task that is
    still improving is allowed to show negative forgetting.  The release's
    ``final_forgetting`` maximises over ``j..T-1``, which forces ``>= 0``.

The release's own block is *not* replaced: it is reported separately as
``upstream_metrics`` (see ``trace_cil.run.build_record``).
"""

from __future__ import annotations

import numpy as np

__all__ = ["benchmark_metrics", "pooled_steps_from_stages"]


def pooled_steps_from_stages(stages: list[dict]) -> list[float]:
    """Per-stage pooled accuracy recorded by :func:`trace_cil.run.run_stream`."""
    return [float(stage["pooled_accuracy"]) for stage in stages]


def benchmark_metrics(acc_matrix, pooled_steps) -> dict:
    """Main-repo metrics for a lower-triangular accuracy matrix.

    ``pooled_steps[t]`` is the accuracy over every test sample of the tasks
    ``0..t`` evaluated with the ``t``-th head, i.e. ``acc_per_task`` in
    ``src/x9_gcv.py``.
    """
    rows = [np.asarray(row, dtype=np.float64) for row in acc_matrix]
    n_stages = len(rows)
    matrix = np.zeros((n_stages, n_stages), dtype=np.float64)
    for stage, row in enumerate(rows):
        # ragged (row t holds t+1 values) or already padded to T x T
        if row.size == n_stages:
            row = row[:stage + 1]
        if row.size != stage + 1:
            raise ValueError("expected a nonempty lower-triangular accuracy matrix")
        matrix[stage, :stage + 1] = row
    if n_stages == 0:
        raise ValueError("expected a nonempty accuracy matrix")
    pooled = np.asarray(pooled_steps, dtype=np.float64)
    if pooled.shape != (n_stages,):
        raise ValueError(f"expected {n_stages} pooled accuracies, got {pooled.shape}")

    last = matrix[-1]
    forgetting = [float(max(matrix[t][j] for t in range(j, n_stages - 1)) - last[j])
                  for j in range(n_stages - 1)]
    return {
        "final_acc": float(np.mean(last)),
        # ``float`` is a no-op for T>=2; empty mean undefined for T=1 -> 0.0
        "avg_inc_acc": float(np.mean(pooled)),
        "forgetting": float(np.mean(forgetting)) if forgetting else 0.0,
        "per_task_final": [float(v) for v in last],
        "per_task_forgetting": forgetting,
        "acc_per_task": [float(v) for v in pooled],
    }
