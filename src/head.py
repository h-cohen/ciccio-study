"""Exact recursive ridge head with an expanding label space.

State (float64):
    G = sum_i phi_i phi_i^T          (d' x d', d' = d + 1 for the bias column)
    C = sum_i phi_i y_i^T            (d' x K_seen, columns appended per task)

After each task ``W = (G + lambda I)^-1 C``.  Because the solve is column-wise,
weights of a class depend only on that class's column of C: expanding the label
space never changes earlier columns (tested in tests/test_head.py).

For a lambda grid, one eigendecomposition ``G = U S U^T`` gives every solution
``W(lambda) = U diag(1 / (S + lambda)) U^T C``; otherwise a Cholesky solve is used.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

LAMBDA_GRID = np.logspace(-3, 4, 15)


def standardize_fit(Phi: np.ndarray):
    """Per-feature mean/std on task-0 fit features; std < 1e-8 is replaced by 1."""
    Phi = np.asarray(Phi, dtype=np.float64)
    assert Phi.ndim == 2 and Phi.shape[0] > 1, f"bad feature matrix {Phi.shape}"
    mean = Phi.mean(axis=0)
    std = Phi.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    assert mean.shape == std.shape == (Phi.shape[1],)
    return mean, std


def standardize_apply(Phi: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Apply frozen statistics and check the feature dimension."""
    Phi = np.asarray(Phi, dtype=np.float64)
    assert Phi.ndim == 2 and Phi.shape[1] == mean.shape[0], (
        f"feature dim mismatch: {Phi.shape} vs {mean.shape}"
    )
    return (Phi - mean) / std


def add_bias(Phi: np.ndarray) -> np.ndarray:
    """Append a constant 1 column, giving d' = d + 1."""
    Phi = np.asarray(Phi, dtype=np.float64)
    assert Phi.ndim == 2
    return np.hstack([Phi, np.ones((Phi.shape[0], 1), dtype=np.float64)])


class RecursiveRidge:
    """Analytic class-incremental ridge regression over one-hot targets."""

    def __init__(self, d: int, n_classes: int):
        assert d > 0 and n_classes > 0
        self.d = int(d)
        self.n_classes = int(n_classes)
        self.G = np.zeros((self.d, self.d), dtype=np.float64)
        self.C = np.zeros((self.d, 0), dtype=np.float64)
        self.n_seen = 0
        self.n_samples = 0

    def update(self, Phi: np.ndarray, labels: np.ndarray, n_seen_after: int) -> None:
        """Add one task: ``labels`` are global class indices after expansion."""
        Phi = np.asarray(Phi, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.int64).reshape(-1)
        assert Phi.ndim == 2 and Phi.shape[1] == self.d, f"bad Phi {Phi.shape}"
        assert labels.shape[0] == Phi.shape[0], "label/sample mismatch"
        assert n_seen_after >= self.n_seen and n_seen_after <= self.n_classes
        assert labels.size == 0 or (labels.min() >= 0 and labels.max() < n_seen_after)

        # label expansion: old columns untouched, new columns start at zero
        if n_seen_after > self.n_seen:
            self.C = np.hstack(
                [self.C, np.zeros((self.d, n_seen_after - self.n_seen), dtype=np.float64)]
            )
        Y = np.zeros((Phi.shape[0], n_seen_after), dtype=np.float64)
        Y[np.arange(Phi.shape[0]), labels] = 1.0
        self.G += Phi.T @ Phi
        self.C += Phi.T @ Y
        self.n_seen = int(n_seen_after)
        self.n_samples += int(Phi.shape[0])

    def solve(self, lam: float) -> np.ndarray:
        """Cholesky solve for one lambda."""
        assert lam > 0 and self.n_seen > 0
        A = self.G + float(lam) * np.eye(self.d, dtype=np.float64)
        factor = cho_factor(A, lower=True, check_finite=False)
        W = cho_solve(factor, self.C, check_finite=False)
        assert W.shape == (self.d, self.n_seen)
        return W

    def solve_all(self, lams) -> list[np.ndarray]:
        """All lambda solutions from one eigendecomposition of G."""
        lams = [float(x) for x in lams]
        assert lams and all(x > 0 for x in lams) and self.n_seen > 0
        S, U = np.linalg.eigh(self.G)
        assert S.shape == (self.d,) and U.shape == (self.d, self.d)
        B = U.T @ self.C
        out = []
        for lam in lams:
            W = U @ (B / (S + lam)[:, None])
            assert W.shape == (self.d, self.n_seen)
            out.append(W)
        return out

    def predict(self, Phi: np.ndarray, W: np.ndarray) -> np.ndarray:
        """Argmax global class index over seen classes."""
        Phi = np.asarray(Phi, dtype=np.float64)
        assert Phi.ndim == 2 and Phi.shape[1] == self.d
        assert W.shape[0] == self.d and W.shape[1] == self.n_seen
        return np.argmax(Phi @ W, axis=1)


def accuracy(pred: np.ndarray, target: np.ndarray) -> float:
    """Accuracy in percent."""
    pred = np.asarray(pred).reshape(-1)
    target = np.asarray(target).reshape(-1)
    assert pred.shape == target.shape and pred.size > 0
    return float(np.mean(pred == target) * 100.0)


def select_lambda(accs, grid) -> int:
    """Index of the max accuracy; ties go to the larger lambda (grid ascending)."""
    accs = np.asarray(accs, dtype=np.float64)
    grid = np.asarray(grid, dtype=np.float64)
    assert accs.shape == grid.shape and accs.size > 0
    best = accs.max()
    return int(np.flatnonzero(accs == best)[-1])
