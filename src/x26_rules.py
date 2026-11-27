"""Spec x26_dualhead: the combination rules, evaluated from per-sample scores.

Every rule here is a pure function of the two branches' per-sample score
vectors for the classes seen so far.  None of them fits anything on the test
set: the only fitted-on-data choice in the spec is R3's weight ``w`` (and R1's
branch choice), and both are selected on task-0 VAL rows by the caller
(``src/x26_run``) and then frozen.

Inputs are, per task step ``t``, two arrays of shape ``(n_rows, n_seen_t)``
whose columns are ordered by ascending class id (both branches are aligned by
``src/x26_run``):

    R0a  B-G only:            f = s_G
    R0b  B-R only:            f = s_R
    R1   head selection:      f = s_G or s_R, chosen on task-0 VAL accuracy
    R2   fixed fusion:        f = 0.5 z(s_G) + 0.5 z(s_R)
    R3   R2 with weight w:    f = w z(s_G) + (1 - w) z(s_R)
    R4   rank fusion:         f = -(rank_G + rank_R), ties broken by s_R
    R5   log-posterior:       f = log softmax(s_G) + log softmax(s_R / tau)

``z`` is the per-row (per-sample) standardisation across the currently seen
classes: mean and SD over those columns only, no fitted state.  ``tau`` is the
SD of ``s_R`` over the task-0 fit rows (frozen), as specified.
"""

from __future__ import annotations

import numpy as np

RULES = ("R0a", "R0b", "R1", "R2", "R3", "R4", "R5")
W_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
RANK_SCALE = 1000.0      # exact: integer rank sums differ by >= 1
SD_FLOOR = 1e-12
TAU_FLOOR = 1e-12


# --------------------------------------------------------------------------- #
# per-sample transforms (no fitted state)
# --------------------------------------------------------------------------- #
def zscore_rows(S: np.ndarray) -> np.ndarray:
    """Per-sample standardisation across the columns (seen classes).

    Mean and SD are taken over the row itself (ddof = 0); a row with SD below
    ``SD_FLOOR`` (identical scores) is centred but not scaled.  No statistic
    is stored, so the transform of one sample never depends on the batch.
    """
    S = np.asarray(S, dtype=np.float64)
    assert S.ndim == 2 and S.shape[1] >= 2, S.shape
    assert np.isfinite(S).all()
    mu = S.mean(axis=1, keepdims=True)
    sd = S.std(axis=1, keepdims=True)
    sd = np.where(sd < SD_FLOOR, 1.0, sd)
    out = (S - mu) / sd
    assert out.shape == S.shape and np.isfinite(out).all()
    return out


def ranks_rows(S: np.ndarray) -> np.ndarray:
    """Competition rank per row (1 = highest score), no fitted state.

    The spec's ``rank(c)`` has 1 for the *best* class, so
    ``-(rank_G + rank_R)`` is maximised by the class that ranks best in both
    branches (a Borda count).  Ties in a score vector get the same order as
    ``np.argsort`` (stable), which cannot happen for the continuous scores of
    either branch in practice.
    """
    S = np.asarray(S, dtype=np.float64)
    assert S.ndim == 2 and S.shape[1] >= 2 and np.isfinite(S).all()
    asc = np.argsort(np.argsort(S, axis=1, kind="stable"), axis=1,
                     kind="stable").astype(np.int64)
    return (S.shape[1] - asc).astype(np.int64)


def rank_fusion(s_g: np.ndarray, s_r: np.ndarray) -> np.ndarray:
    """``-(rank_G + rank_R)``, ties broken by the B-R score ``s_R``.

    The integer rank sum is multiplied by ``RANK_SCALE`` and the row-normalised
    ``s_R`` in ``[0, 1)`` is added, so the tie-break can never reorder two
    different rank sums and is no fitted state either.
    """
    s_g = np.asarray(s_g, dtype=np.float64)
    s_r = np.asarray(s_r, dtype=np.float64)
    assert s_g.shape == s_r.shape and s_g.ndim == 2
    assert s_g.shape[1] >= 2 and np.isfinite(s_g).all() and np.isfinite(s_r).all()
    total = (ranks_rows(s_g) + ranks_rows(s_r)).astype(np.float64)
    lo = s_r.min(axis=1, keepdims=True)
    ptp = s_r.max(axis=1, keepdims=True) - lo
    frac = (s_r - lo) / np.where(ptp > 0.0, ptp, 1.0)
    assert (frac >= 0.0).all() and (frac < 1.0 + 1e-12).all()
    return -total * RANK_SCALE + frac

def log_softmax_rows(S: np.ndarray) -> np.ndarray:
    S = np.asarray(S, dtype=np.float64)
    assert S.ndim == 2 and np.isfinite(S).all()
    x = S - S.max(axis=1, keepdims=True)
    lse = np.log(np.exp(x).sum(axis=1, keepdims=True))
    out = x - lse
    assert out.shape == S.shape and np.isfinite(out).all()
    return out


def log_posterior_fusion(s_g: np.ndarray, s_r: np.ndarray,
                         tau: float) -> np.ndarray:
    """``log softmax(s_G) + log softmax(s_R / tau)``."""
    tau = float(tau)
    assert np.isfinite(tau) and tau > TAU_FLOOR, tau
    s_g = np.asarray(s_g, dtype=np.float64)
    s_r = np.asarray(s_r, dtype=np.float64)
    assert s_g.shape == s_r.shape and s_g.ndim == 2 and s_g.shape[1] >= 2
    return log_softmax_rows(s_g) + log_softmax_rows(s_r / tau)


def fuse(rule: str, s_g: np.ndarray | None, s_r: np.ndarray | None,
         w: float = 0.5, tau: float | None = None,
         branch: str | None = None) -> np.ndarray:
    """Fused per-sample class scores of one rule (higher = better)."""
    assert rule in RULES, rule
    if rule == "R0a":
        assert s_g is not None
        return np.asarray(s_g, dtype=np.float64)
    if rule == "R0b":
        assert s_r is not None
        return np.asarray(s_r, dtype=np.float64)
    if rule == "R1":
        assert branch in ("G", "R"), branch
        assert s_g is not None and s_r is not None
        return np.asarray(s_g if branch == "G" else s_r, dtype=np.float64)
    if rule == "R2":
        out = 0.5 * zscore_rows(s_g) + 0.5 * zscore_rows(s_r)
    elif rule == "R3":
        w = float(w)
        assert 0.0 <= w <= 1.0, w
        out = w * zscore_rows(s_g) + (1.0 - w) * zscore_rows(s_r)
    elif rule == "R4":
        out = rank_fusion(s_g, s_r)
    else:  # R5
        assert tau is not None
        out = log_posterior_fusion(s_g, s_r, tau)
    assert np.isfinite(out).all()
    return out


# --------------------------------------------------------------------------- #
# selection on task-0 VAL (R1 branch, R3 weight)
# --------------------------------------------------------------------------- #
def accuracy(S: np.ndarray, seen: np.ndarray, y: np.ndarray) -> float:
    """Accuracy of argmax over the ``seen`` columns against labels ``y``."""
    S = np.asarray(S, dtype=np.float64)
    seen = np.asarray(seen, dtype=np.int64)
    y = np.asarray(y, dtype=np.int64)
    assert S.shape == (y.size, seen.size), (S.shape, y.size, seen.size)
    pred = seen[np.argmax(S, axis=1)]
    return float(np.mean(pred == y) * 100.0)


def select_branch(val_g: np.ndarray, val_r: np.ndarray,
                  seen: np.ndarray, y_val: np.ndarray) -> dict:
    """R1: higher task-0 VAL accuracy wins; ties go to B-R."""
    acc_g = accuracy(val_g, seen, y_val)
    acc_r = accuracy(val_r, seen, y_val)
    branch = "R" if acc_r >= acc_g else "G"
    return {"branch": branch, "val_acc_G": acc_g, "val_acc_R": acc_r}


def select_weight(val_g: np.ndarray, val_r: np.ndarray, seen: np.ndarray,
                  y_val: np.ndarray, grid=W_GRID) -> dict:
    """R3: ``w`` maximising fused task-0 VAL accuracy (ties -> smaller w)."""
    table = []
    for w in grid:
        S = w * zscore_rows(val_g) + (1.0 - float(w)) * zscore_rows(val_r)
        table.append({"w": float(w), "val_acc": accuracy(S, seen, y_val)})
    best = max(table, key=lambda r: (r["val_acc"], -r["w"]))
    return {"w": float(best["w"]), "val_acc": float(best["val_acc"]),
            "table": table}


# --------------------------------------------------------------------------- #
# accuracy matrix / metrics
# --------------------------------------------------------------------------- #
def accuracy_matrix(preds: list[np.ndarray], seen_steps: list[np.ndarray],
                    test_idx: list[np.ndarray], y_test: np.ndarray) -> dict:
    """TSCIL after-task matrix + pooled seen-class accuracy per step.

    ``preds[t]`` are the class ids predicted at step ``t`` for every test row
    (canonical order); ``seen_steps[t]`` the class ids in the column order of
    that step's fused scores; ``test_idx[t]`` the canonical rows of task t.
    """
    y_test = np.asarray(y_test, dtype=np.int64)
    T = len(preds)
    assert len(seen_steps) == len(test_idx) == T
    a = np.full((T, T), np.nan, dtype=np.float64)
    pooled: list[float] = []
    for t in range(T):
        pred = np.asarray(preds[t], dtype=np.int64)
        assert pred.shape == (y_test.size,), (pred.shape, y_test.size)
        assert np.isin(seen_steps[t], pred).all()
        for s in range(t + 1):
            idx = np.asarray(test_idx[s], dtype=np.int64)
            a[t, s] = float(np.mean(pred[idx] == y_test[idx]) * 100.0)
        mask = np.isin(y_test, np.asarray(seen_steps[t], dtype=np.int64))
        assert mask.any()
        pooled.append(float(np.mean(pred[mask] == y_test[mask]) * 100.0))
    assert np.isfinite(a[np.tril_indices(T)]).all()
    return {"acc_matrix": a, "pooled_steps": pooled}


def summarize(preds: list[np.ndarray], seen_steps: list[np.ndarray],
              test_idx: list[np.ndarray], y_test: np.ndarray) -> dict:
    """A_T, avg incremental accuracy, forgetting (x17 definition)."""
    from src import x17_gmm_incr as x17

    am = accuracy_matrix(preds, seen_steps, test_idx, y_test)
    out = x17.summarize(am["acc_matrix"], am["pooled_steps"])
    return {
        "final_acc": float(out["final_acc"]),
        "avg_inc_acc": float(out["avg_inc_acc"]),
        "forgetting": float(out["forgetting"]),
        "per_task_final": [float(v) for v in out["per_task_final"]],
        "per_task_best": [float(v) for v in out["per_task_best"]],
        "acc_matrix": [[float(v) for v in row] for row in am["acc_matrix"]],
        "pooled_steps": [float(v) for v in am["pooled_steps"]],
    }


def rule_predictions(rule: str, scores_g: list, scores_r: list,
                     seen_steps: list, w: float = 0.5,
                     tau: float | None = None,
                     branch: str | None = None) -> list[np.ndarray]:
    """Class-id predictions of one rule at every task step."""
    T = len(seen_steps)
    assert len(scores_g) == len(scores_r) == T
    out = []
    for t in range(T):
        s_g = None if scores_g[t] is None else scores_g[t]
        s_r = None if scores_r[t] is None else scores_r[t]
        assert s_g is not None or rule in ("R0b",)
        assert s_r is not None or rule in ("R0a",)
        fused = fuse(rule, s_g, s_r, w=w, tau=tau, branch=branch)
        assert fused.shape == (fused.shape[0], seen_steps[t].size)
        out.append(np.asarray(seen_steps[t], dtype=np.int64)
                   [np.argmax(fused, axis=1)])
    return out
