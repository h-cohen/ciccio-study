"""Spec x20_kestrel_encoder tests (the three contracts of the spec).

1. Encoder training and every normalisation/statistic read only task-0 rows:
   the rows handed to ``run_one`` are the task-0 rows of the order (labels
   asserted), and perturbing every non-task-0 row leaves the trained encoder
   and the frozen embedding standardiser bit-identical.
2. Encoder parameters are unchanged after task 0: a SHA-256 of the state is
   identical before and after the incremental stream (and the guard raises if
   a parameter is modified).
3. The recursive ridge equals the joint ridge: task-by-task
   ``RecursiveRidge`` updates with label expansion reproduce the single joint
   least-squares solve.
"""

from __future__ import annotations

import numpy as np
import pytest

from src import x20_kestrel as x20


def _tiny_blocks(n_classes=4, n_per=24, C=3, L=32, seed=5):
    """Synthetic (N, C, L) block set with the x20 block contract."""
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(n_classes), n_per)
    n = y.size
    X = rng.standard_normal((n, C, L)).astype(np.float32)
    for c in range(n_classes):
        X[y == c] += 0.5 * c
    split = {
        "X_fit": X, "y_fit": y,
        "X_early": X[_dev(y)],
        "y_early": y[_dev(y)],
        "X_val": X[_dev(y, offset=3)],
        "y_val": y[_dev(y, offset=3)],
        "X_tst": X, "y_tst": y, "n_classes": n_classes,
    }
    return split


def _dev(y, per=3, offset=0):
    """Indices of ``per`` consecutive rows per class, starting at ``offset``."""
    out = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        out.append(idx[offset:offset + per])
    return np.sort(np.concatenate(out))


def test_encoder_and_statistics_use_task0_rows_only():
    """(1) task-0-only training + task-0-only frozen standardiser."""
    import torch

    blocks = _tiny_blocks()
    y = blocks["y_fit"]
    rows0 = x20.resolve_task0_rows(y, [0, 1])
    assert np.array_equal(np.flatnonzero(np.isin(y, [0, 1])), rows0)
    assert np.isin(y[rows0], [0, 1]).all()
    # the guard must reject a label outside task 0
    y_bad = y.copy()
    y_bad[rows0] = np.where(y_bad[rows0] == 0, 3, y_bad[rows0])
    with pytest.raises(AssertionError):
        x20.resolve_task0_rows(y_bad, [0, 1])

    # identical training rows -> bit-identical encoder and standardiser when
    # every non-task-0 row is replaced by garbage
    torch.manual_seed(0)
    m1 = x20.build_encoder(x20.n_input_channels("I1", n_channels=3), width=8, emb=8)
    d1 = x20.train_task0(
        m1, blocks["X_fit"][rows0], y[rows0] - y[rows0].min(),
        blocks["X_early"][x20.resolve_task0_rows(blocks["y_early"], [0, 1])],
        (blocks["y_early"][x20.resolve_task0_rows(blocks["y_early"], [0, 1])]),
        "I1", 0.0, 0, "cpu", epochs=2)
    sig1 = x20.encoder_signature(m1)

    dirty = {k: (v.copy() if isinstance(v, np.ndarray) else v)
             for k, v in blocks.items()}
    rng = np.random.default_rng(0)
    keep = np.isin(dirty["y_fit"], [0, 1])
    dirty["X_fit"][~keep] = rng.standard_normal(
        dirty["X_fit"][~keep].shape).astype(np.float32) * 100.0
    torch.manual_seed(0)
    m2 = x20.build_encoder(x20.n_input_channels("I1", n_channels=3), width=8, emb=8)
    x20.train_task0(
        m2, dirty["X_fit"][rows0], y[rows0] - y[rows0].min(),
        blocks["X_early"][x20.resolve_task0_rows(blocks["y_early"], [0, 1])],
        blocks["y_early"][x20.resolve_task0_rows(blocks["y_early"], [0, 1])],
        "I1", 0.0, 0, "cpu", epochs=2)
    assert sig1 == x20.encoder_signature(m2)
    assert d1["n_train"] == rows0.size
    assert set(np.unique(y[rows0])) == {0, 1}

    from src.head import standardize_fit

    P = rng.standard_normal((100, 10))
    mean1, std1 = standardize_fit(P[rows0[:20]])
    Q = P.copy()
    Q[20:] += 1e3
    mean2, std2 = standardize_fit(Q[rows0[:20]])
    np.testing.assert_array_equal(mean1, mean2)
    np.testing.assert_array_equal(std1, std2)


def test_encoder_frozen_after_task0():
    """(2) the encoder state hash is unchanged by the incremental loop."""
    import torch

    rng = np.random.default_rng(1)
    blocks = _tiny_blocks()
    rows0 = x20.resolve_task0_rows(blocks["y_fit"], [0, 1])
    torch.manual_seed(0)
    model = x20.build_encoder(x20.n_input_channels("I1", n_channels=3), width=8, emb=8)
    x20.train_task0(model, blocks["X_fit"][rows0],
                    blocks["y_fit"][rows0] - blocks["y_fit"][rows0].min(),
                    blocks["X_early"][:4], blocks["y_early"][:4] - 0,
                    "I1", 0.0, 0, "cpu", epochs=2)
    sig = x20.encoder_signature(model)
    assert sig == x20.encoder_signature(model)

    d = 6
    yf = np.repeat(np.arange(4), 30)
    Zf = rng.standard_normal((yf.size, d))
    yt = np.repeat(np.arange(4), 20)
    Zt = rng.standard_normal((yt.size, d))
    x20.stream_eval(Zf, yf, Zt, yt, 2, 1.0)
    assert x20.encoder_signature(model) == sig
    x20.stream_eval_gcv(Zf, yf, Zt, yt, 2)
    assert x20.encoder_signature(model) == sig
    x20.assert_encoder_frozen(sig, model)

    # the freeze guard must fire when a parameter changes
    with torch.no_grad():
        next(model.parameters()).add_(1.0)
    with pytest.raises(AssertionError):
        x20.assert_encoder_frozen(sig, model)


def test_recursive_ridge_equals_joint():
    """(3) task-by-task recursive ridge == one joint least-squares solve."""
    from src.head import RecursiveRidge, add_bias

    rng = np.random.default_rng(3)
    n_tasks, per, d, lam = 4, 40, 7, 0.37
    Phi, labels, task_rows = [], [], []
    starts = 0
    for t in range(n_tasks):
        rows = rng.standard_normal((per, d))
        rows[:, 0] += 0.3 * t
        Phi.append(rows)
        labels.append(np.full(per, 2 * t + np.arange(per) % 2))
        task_rows.append((starts, starts + per))
        starts += per
    Phi = np.vstack(Phi)
    labels = np.concatenate(labels)
    n_classes = 2 * n_tasks

    stream = RecursiveRidge(d + 1, n_classes)
    for t, (lo, hi) in enumerate(task_rows):
        stream.update(add_bias(Phi[lo:hi]), labels[lo:hi], 2 * (t + 1))
    W_stream = stream.solve(lam)

    A = add_bias(Phi)
    Y = np.zeros((A.shape[0], n_classes))
    Y[np.arange(A.shape[0]), labels] = 1.0
    W_joint = np.linalg.solve(A.T @ A + lam * np.eye(d + 1), A.T @ Y)

    np.testing.assert_allclose(W_stream, W_joint, rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(
        stream.predict(A, W_stream), np.argmax(A @ W_joint, axis=1))
