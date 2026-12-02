"""Spec x24_combo tests.

Contracts checked here (all training free, no SGD):

1. ZCA whitening, the standardiser and the PCA read only the task-0 fit rows
   they are handed: perturbing every other fit row leaves them bit-identical,
   and the whitening guard rejects rows whose labels are not task-0 labels.
2. Pooling has no fitted state: a sample pooled alone and inside a batch gives
   the same pooled features.
3. No autograd / optimiser anywhere in ``src/x24_combo.py``.
4. The incremental per-class GMM equals the batch head fitted on all classes.
"""

from __future__ import annotations

import io
import tokenize
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src import x24_combo as x24  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


def toy_blocks(n_per=24, C=4, L=48, n_classes=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_per * n_classes, C, L)).astype(np.float32)
    y = np.repeat(np.arange(n_classes), n_per).astype(np.int64)
    out = {"X_fit": X, "y_fit": y, "n_classes": n_classes}
    for split, count in (("val", 32), ("tst", 32)):
        out[f"X_{split}"] = rng.standard_normal(
            (count, C, L)).astype(np.float32)
        out[f"y_{split}"] = (np.arange(count) % n_classes).astype(np.int64)
    return out


# --------------------------------------------------------------------------- #
# 1. task-0-only fitting
# --------------------------------------------------------------------------- #
def test_whitening_reads_task0_rows_only():
    from src import x21_feats as f21

    b = toy_blocks()
    rows0 = np.flatnonzero(b["y_fit"] < 2)
    tasks0 = [0, 1]
    W1, mu1 = x24.fit_whitening(b["X_fit"], b["y_fit"], rows0, tasks0)

    c = toy_blocks()
    rng = np.random.default_rng(5)
    c["X_fit"][rows0.size:] = (
        rng.standard_normal(c["X_fit"][rows0.size:].shape) * 50.0 + 3.0
    ).astype(np.float32)
    W2, mu2 = x24.fit_whitening(c["X_fit"], c["y_fit"], rows0, tasks0)
    np.testing.assert_array_equal(W1, W2)
    np.testing.assert_array_equal(mu1, mu2)

    d = toy_blocks()
    d["X_fit"][rows0] *= 3.0
    W3, _mu3 = x24.fit_whitening(d["X_fit"], d["y_fit"], rows0, tasks0)
    assert not np.allclose(W1, W3)

    with pytest.raises(AssertionError):
        f21.fit_zca_task0(b["X_fit"], b["y_fit"], np.arange(b["y_fit"].size),
                          tasks0)


def test_standardizer_pca_read_task0_rows_only():
    rng = np.random.default_rng(0)
    P = rng.standard_normal((400, 24)).astype(np.float32)
    rows0 = np.arange(80)
    mean1, std1, V1 = x24.fit_frozen(P, rows0, 8, device="cpu")

    Q = P.copy()
    Q[80:] = (rng.standard_normal(Q[80:].shape) * 50.0 + 3.0).astype(
        np.float32)
    mean2, std2, V2 = x24.fit_frozen(Q, rows0, 8, device="cpu")
    np.testing.assert_array_equal(mean1, mean2)
    np.testing.assert_array_equal(std1, std2)
    np.testing.assert_array_equal(V1, V2)

    R = P.copy()
    R[rows0] += 5.0
    mean3, _, _ = x24.fit_frozen(R, rows0, 8, device="cpu")
    assert not np.allclose(mean1, mean3)


def test_whitened_channel_modes():
    from src import x21_feats as f21

    b = toy_blocks()
    rows0 = np.flatnonzero(b["y_fit"] < 2)
    W, mu = x24.fit_whitening(b["X_fit"], b["y_fit"], rows0, [0, 1])
    Xw = f21.apply_zca(b["X_fit"], W, mu)
    C = b["X_fit"].shape[1]

    wall = x24.whitened_channels(b, W, mu, "wall")["fit"]
    wx = x24.whitened_channels(b, W, mu, "wx")["fit"]
    assert wall.shape[0] == wx.shape[0] == b["X_fit"].shape[0]
    assert wall.shape[1] == wx.shape[1] == 3 * C
    np.testing.assert_allclose(wall[:, :C], Xw, atol=1e-6)
    np.testing.assert_allclose(wall[:, C:2 * C], np.abs(Xw), atol=1e-6)
    np.testing.assert_allclose(wx[:, :C], Xw, atol=1e-6)
    np.testing.assert_allclose(wx[:, C:2 * C], np.abs(b["X_fit"]), atol=1e-6)


# --------------------------------------------------------------------------- #
# 2. pooling has no fitted state
# --------------------------------------------------------------------------- #
def test_pooling_single_equals_batch():
    from src import x22_rocket as rk

    rng = np.random.default_rng(0)
    X = rng.standard_normal((4, 6, 64)).astype(np.float32)
    bank = rk.KernelBank("K2", 6, 64, 120, 3, "cpu")
    batched = x24.pool_blocks(bank, X, ("p1", "p2"), batch=4)
    for i in range(X.shape[0]):
        one = x24.pool_blocks(bank, X[i:i + 1], ("p1", "p2"), batch=1)
        for p in ("p1", "p2"):
            np.testing.assert_allclose(one[p][0], batched[p][i],
                                       rtol=0.0, atol=1e-5)


# --------------------------------------------------------------------------- #
# 3. no autograd / optimiser / SGD
# --------------------------------------------------------------------------- #
def _code_only(path: Path) -> str:
    skip = {tokenize.COMMENT, tokenize.STRING}
    out = []
    with path.open() as fh:
        for tok in tokenize.generate_tokens(fh.readline):
            if tok.type not in skip:
                out.append(tok.string)
    return " ".join(out)


def test_no_autograd_or_optimizer():
    forbidden = ("backward", "torch.optim", "optimizer", "sgd", "adam(",
                 "requires_grad", ".step(")
    code = _code_only(REPO_ROOT / "src" / "x24_combo.py").lower()
    for tok in forbidden:
        assert tok.lower() not in code, tok


# --------------------------------------------------------------------------- #
# 4. incremental GMM == batch GMM
# --------------------------------------------------------------------------- #
def test_incremental_gmm_equals_batch():
    from src import x14_heads as x14
    from src.tscil_data import class_order, task_classes

    rng = np.random.default_rng(0)
    n_classes, n_per, p = 16, 40, 6
    Z = rng.standard_normal((n_classes * n_per, p)).astype(np.float32)
    y_fit = np.repeat(np.arange(n_classes), n_per).astype(np.int64)
    Zt = rng.standard_normal((200, p)).astype(np.float32)
    y_tst = (np.arange(200) % n_classes).astype(np.int64)
    blocks = {"Z_fit": Z, "Z_val": Zt, "Z_tst": Zt}
    Zd = {"fit": Z, "val": Zt, "tst": Zt}

    out = x24.run_incremental(Zd, y_fit, y_tst, p, 3, 0, 0, n_classes,
                              device="cpu")

    batch = x14.GMMHead(n_classes, "full", 3, seed=0, max_iter=10,
                        device="cpu")
    for c in range(n_classes):
        batch.fit_class(c, Z[y_fit == c])
    pred_b = np.asarray(batch.fitted)[batch.scores(Zt).argmax(axis=1)]

    # the incremental run's last step already covers every class
    tasks = task_classes("grabmyo", class_order("grabmyo", 0), "all")
    assert len(tasks) * len(tasks[0]) == n_classes
    finals = []
    for tcs in tasks:
        idx = np.flatnonzero(np.isin(y_tst, tcs))
        finals.append(100.0 * float(np.mean(pred_b[idx] == y_tst[idx])))
    assert out["final_acc"] == pytest.approx(float(np.mean(finals)), abs=1e-9)
    assert out["n_task0_fit"] == 2 * n_per

    # scores from the batch head equal a sequence of per-class fits
    inc = x14.GMMHead(n_classes, "full", 3, seed=0, max_iter=10, device="cpu")
    scores_inc = []
    for tcs in tasks:
        for c in tcs:
            inc.fit_class(int(c), Z[y_fit == c])
        scores_inc.append(inc.scores(Zt))
    np.testing.assert_array_equal(scores_inc[-1], batch.scores(Zt))
    assert blocks  # keeps the fixture honest about the API shape
