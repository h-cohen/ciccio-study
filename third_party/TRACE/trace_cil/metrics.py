"""Task-equal class-incremental metrics, expressed in percent or points."""

import math


def continual_metrics(matrix):
    if not matrix or any(len(row) != stage + 1 for stage, row in enumerate(matrix)):
        raise ValueError("Expected a nonempty lower-triangular accuracy matrix")
    if any(not math.isfinite(value) or not 0 <= value <= 100 for row in matrix for value in row):
        raise ValueError("Accuracy values must lie in [0, 100]")
    mean = lambda values: sum(values) / len(values)
    final, n = matrix[-1], len(matrix)
    return {
        "final_average_accuracy": mean(final),
        "average_incremental_accuracy": mean([mean(row) for row in matrix]),
        "final_current_task_accuracy": final[-1],
        "final_old_task_accuracy": mean(final[:-1]) if n > 1 else None,
        "final_forgetting": mean([max(matrix[t][k] for t in range(k, n)) - final[k]
                                  for k in range(n - 1)]) if n > 1 else 0.,
        "backward_transfer": mean([final[k] - matrix[k][k] for k in range(n - 1)]) if n > 1 else 0.,
    }
