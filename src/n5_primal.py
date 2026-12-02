"""N5: state-only (primal) branch-R solver for the N4 method.

Branch R of N4 (``src/x26_br.py``, ``src/x25_heads.py``) computes the exact
ridge on the ReLU lift of the F2 features through the *dual* route: it keeps the
lifted rows of every past task alive in ``mem.phi`` and forms
``K = Phi Phi^T`` (n x n) at every task (``src/x25_heads.py:140,211-227``).  The
reported state is only the Gram, but the running code reads exemplar rows at
every solve (G0 audit, ``experiments/reports/g0_audit.md`` Q2).

This module is the same head with the primal route, on the retained sufficient
statistics alone.  At task t it

    1. lifts the task-t fit rows (only those),
    2. folds them into the retained state
           G = sum_i phi_i phi_i^T     ((M+1)^2, fp32, host)
           C = sum_i phi_i y_i^T       ((M+1) x n_classes_seen, fp64)
       plus the per-class counts (so that Y^T Y = diag(counts)), then frees
       the rows,
    3. solves from ``G = U diag(s) U^T`` and ``B = U^T C``

           W(lambda) = U diag(1/(s + lambda)) B

       with lambda chosen by the same exact GCV, on the same grid
       (``logspace(-3, 7, 41)``), as the dual route
       (``src/x9_gcv.py:5-18``, ``src/x25_heads.py:68-112``):

           RSS(lam)   = RSS_0 + sum_ik B_ik^2 lam^2 / (s_i (s_i + lam)^2)
           RSS_0      = exact least-squares residual (two regimes, below)
           n - df(lam)= (n - rank) + sum_i lam / (s_i + lam)
           GCV(lam)   = n RSS(lam) / (n - df(lam))^2

       which is the dual formula with ``B_ik^2 / s_i = Gv_ik^2`` replaced by its
       primal value; the two curves agree to float64 rounding (checked in
       ``tests/test_n5.py`` against the dual route of ``src/x25_heads.py``).
       The eigendecomposition of the (M+1)^2 state uses float64 scipy
       ``evr`` on the host (the route of ``src/n4_gpu.py:86-117``), so the
       selected lambda does not depend on the GPU eigensolver.

       RSS_0, final rule (N5-RANK).  The interpolating identity
       ``RSS_0 := 0`` is imposed iff

           n <= d  AND  no rank-deficiency evidence from the data guard,

       and the x9 stable form (:func:`src.x9_gcv._curves_from_spectrum`) is
       used otherwise (``n > d`` unchanged).  ``d = M + 1`` is the dimension of
       the lift, ``n`` the number of fit rows folded in so far.

       Why the numerical rank is not the key (both directions of failure): at
       ``n ~ d`` the fp32 Gram loses a few directions to round-off (wisdm o0 s0
       task 6: rank 9711 of n = 9740 with ``n <= d``), so a ``rank == n`` key
       falls back on a *full-row-rank* state and takes the grid-edge lambda
       (1000 -> 1e-3); for ``d >> n`` the fp32 noise floor shows ~n positive
       eigenvalues even when the lift is genuinely deficient, so the same key
       silently declares "interpolating".  The rank test is therefore
       unreliable in both regimes, and it is also the wrong question:
       **random Gaussian ReLU features of pairwise distinct, non-proportional
       inputs have full row rank almost surely when n <= d; duplicates or
       positive-proportional rows are the only data-driven way the lift of a
       task can be rank deficient.**  Hence the data guard: at fold-in of task
       t, on that task's pre-lift standardised rows, count exact duplicate
       rows, positive multiples of an earlier row (rows normalised to unit
       norm, rounded to 1e-6, hashed) and all-zero rows; any hit sets a sticky
       boolean ``rank_deficient_evidence`` for the rest of the run.  Only the
       boolean and a per-task count are retained -- never rows or hashes.
       The difference form is ill-conditioned on the fp32 state at ``n ~ d``
       (cond ~1e14): on the reproduced wisdm o0 s0 task-6 state it produced a
       spurious 95x GCV dip at the grid edge (lambda 1e-3 picked instead of the
       dual route's 562.3), which is why the full-rank case uses the identity.
       Directions the fp32 state lost below zero still count through the
       ``n - rank`` term of ``n - df``.  ``rss0_mode`` and ``dup_rows_in_task``
       in every per-task GCV diagnostic record the path that actually ran.

Label expansion.  The targets are plain 0/1 one-hot in arrival order
(``src/x6_incremental.one_hot``, asserted here), so a class that arrives at
task t has no older rows: its column of ``C`` is filled by task t's rows and
the older rows contribute exactly 0.  This is checked after every task by the
invariant ``C[-1, k] == n_k`` (the bias row of ``G`` is the count of every
class) and by the explicit "old columns of the new block are all zero"
assertion; ``tests/test_n5.py`` additionally compares ``(G, C)`` with a
from-scratch joint ``(G, C)`` of all rows.  If a task ever reused an old class
the new-column block would not be zero and the old-row part would have to be
derived from the bias row of ``G`` (``sum_i y_ik``), which the assertion
refuses rather than silently getting wrong.

Nothing else changes: the lift (``src/x2_probe.random_projection``, same seed),
the standardisation, the features, the scoring (``test_phi @ W``) and ``tau``
(SD of ``s_R`` over the task-0 fit rows) are exactly ``src/x26_br.py``'s.

Cost.  One task costs one float64 eigendecomposition of the ``(M+1)^2`` state
(peak ~``16 (M+1)^2`` bytes: the float64 copy plus the eigenvector matrix,
i.e. ~1.6 GiB at M = 10 000 and ~25 GiB at M = 40 000, host RAM) instead of the
n x n dual decomposition; the Gram/task work is ``2 (M+1)^2 n_t`` flops, as in
the dual route.

Storage (N5-PACK, user decision D22).  The retained Gram is the **packed upper
triangle** only: a 1-D fp32 array of length ``(M+1)(M+2)/2`` (row-major, row
``i`` holds columns ``i .. M``), i.e. ``2 (M+1)^2`` bytes instead of
``4 (M+1)^2``.  ``G`` is symmetric bit for bit -- the same GEMM produces each
column block, so ``G[i, j]`` and ``G[j, i]`` are the same float32 -- so the
upper triangle loses nothing.  Fold-in computes the task's block
``Phi_t^T Phi_t`` column-block wise (``GRAM_CHUNK`` output columns, the
allocation the dense route made as well) and adds its upper triangle into the
packed array in the same order and with the same float32 adds as the dense
path did.  :meth:`gram_packed_dense` reconstructs the dense matrix
**bit-identically** (upper triangle mirrored, no arithmetic), transiently, for
the float64 ``eigh`` of :meth:`PrimalLiftRidge.solve`; it is freed right after
the decomposition, so the peak RAM of a solve is the one above and what
survives between two tasks is the packed array plus ``C`` and the counts.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from src import x2_probe as x2
from src import x6_incremental as x6
from src import x25_heads as xh
from src.x9_gcv import _curves_from_spectrum   # identical primal GCV algebra

GCV_GRID = xh.GCV_GRID
LIFT_CHUNK = xh.LIFT_CHUNK
W_CHUNK = xh.W_CHUNK
STATE_DTYPE = np.float32        # reported state: G in fp32, as N4 (x25_heads:143)
GRAM_CHUNK = 4096               # output columns per Gram slice (as n4_gpu.py:159)
EIGH_DRIVER = "evr"


GRAM_STORAGE = "packed_upper_fp32"     # N5-PACK retained-Gram layout


def mib(nbytes: float) -> float:
    return float(nbytes) / 2 ** 20


# --------------------------------------------------------------------------- #
# packed upper triangle of the symmetric Gram (N5-PACK, D22)
# --------------------------------------------------------------------------- #
def gram_packed_size(d: int) -> int:
    """Length of the packed upper triangle of a ``d x d`` symmetric matrix."""
    d = int(d)
    assert d > 0, d
    return d * (d + 1) // 2


def gram_packed_add(packed: np.ndarray, blk: np.ndarray, d: int,
                    j0: int) -> None:
    """Add the upper triangle of a dense column block to the packed Gram.

    ``blk`` is ``G_t[:, j0:j1]``, i.e. the columns ``j0 .. j1-1`` of the task
    block ``Phi_t^T Phi_t`` (dense, transient); only the entries ``i <= j`` are
    kept.  The packed layout is row-major: position
    ``i*d - i*(i-1)/2 + (j - i)`` holds ``G[i, j]``.

    ``packed[key] += blk[i, j]`` is exactly the float32 add the pre-N5-PACK
    dense state did (``self.G[:, j0:j1] += blk``), element by element and in
    the same order, so the packed state is bit-identical to the dense one.
    """
    packed = np.asarray(packed)
    blk = np.asarray(blk)
    d, j0 = int(d), int(j0)
    assert packed.ndim == 1 and packed.size == gram_packed_size(d), (
        packed.shape, d)
    assert blk.ndim == 2 and blk.shape[0] == d and blk.shape[1] > 0, blk.shape
    assert j0 >= 0 and j0 + blk.shape[1] <= d, (j0, blk.shape, d)
    assert np.result_type(packed) == np.result_type(blk), (
        packed.dtype, blk.dtype)
    j1 = j0 + int(blk.shape[1])
    for i in range(j1):                  # rows above j1 add nothing (i > j)
        c0 = j0 if j0 > i else i         # first kept column of row i
        base = i * d - i * (i - 1) // 2 + (c0 - i)
        n = j1 - c0
        packed[base:base + n] += blk[i, c0 - j0:j1 - j0]


def gram_packed_dense(packed: np.ndarray, d: int,
                      dtype=None) -> np.ndarray:
    """Transient dense reconstruction of the packed upper triangle.

    No arithmetic: the upper triangle is copied out of the packed array and
    mirrored into the lower one, so the result equals the pre-N5-PACK dense
    state **bit for bit** (the state is exactly symmetric).  The caller owns
    the returned ``(d, d)`` array and must free it (the solve does).
    """
    packed = np.asarray(packed)
    d = int(d)
    dtype = np.dtype(packed.dtype if dtype is None else dtype)
    assert packed.ndim == 1 and packed.size == gram_packed_size(d), (
        packed.shape, d)
    G = np.empty((d, d), dtype=dtype)
    off = 0
    for i in range(d):
        n = d - i
        row = packed[off:off + n]
        off += n
        G[i, i:] = row
        G[i:, i] = row
    assert off == packed.size, (off, packed.size)
    assert np.array_equal(G[0, :], G[:, 0])      # mirrored (views, no copy)
    return G


def eigh_primal(G: np.ndarray, device: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
    """Float64 eigendecomposition of the symmetric state ``G``.

    Default route: scipy's LAPACK ``evr`` driver on the host, the same choice as
    ``src/n4_gpu._eigh_cpu`` (O(n) workspace, no n^2 workspace block).  ``device
    = "cuda"`` is allowed for small problems (torch float64 ``eigh``) with a
    fallback to the host route on OOM; the host route is the reproducible one.
    """
    a = np.ascontiguousarray(G, dtype=np.float64)
    assert a.ndim == 2 and a.shape[0] == a.shape[1], a.shape
    n = int(a.shape[0])
    if str(device).startswith("cuda") and torch.cuda.is_available():
        try:
            t = torch.from_numpy(a).to(device)
            S, U = torch.linalg.eigh(t)
            return (S.cpu().numpy(), U.cpu().numpy())
        except torch.OutOfMemoryError:                  # pragma: no cover
            torch.cuda.empty_cache()
    import scipy.linalg as sla

    w, v = sla.eigh(a, driver=EIGH_DRIVER, check_finite=False,
                    overwrite_a=True)
    assert w.shape == (n,) and v.shape == (n, n)
    assert np.isfinite(w).all() and np.isfinite(v).all()
    return np.ascontiguousarray(w), np.ascontiguousarray(v)


def signal_directions(S: np.ndarray, n: int) -> np.ndarray:
    """Boolean mask of the eigenvalues that the state can carry.

    A Gram built from ``n`` rows has at most ``n`` positive directions, so the
    GCV identity ``n - df = (n - rank) + sum_i lam/(s_i + lam)`` requires
    ``rank <= n``.  The fp32 state can show a few more positive eigenvalues
    than that (round-off in the accumulated outer products), so the smallest
    ``rank - n`` of them are dropped -- the minimal intervention, and the ones
    that are pure noise.  No relative eigenvalue threshold is applied: the
    fp32 state's own small eigenvalues are used as they are (they are the
    state; a threshold would silently change the estimator, and on the N5
    regimes it also destroyed the identity with the dual route -- see the E1
    diagnostic in ``experiments/logs/``).
    """
    S = np.asarray(S, dtype=np.float64)
    n = int(n)
    assert S.ndim == 1 and S.size > 0 and n > 1
    assert S.max() > 0.0
    pos = S > 0.0
    assert pos.any()
    if int(pos.sum()) > n:                 # never more directions than samples
        keep = np.argsort(S)[::-1][:n]
        pos = np.zeros(S.size, dtype=bool)
        pos[keep] = True
    assert int(pos.sum()) <= n
    return pos


def duplicate_row_count(Z: np.ndarray, chunk: int = 4096) -> int:
    """Rows of ``Z`` that add no new direction: duplicates, multiples, zeros.

    Stateless data guard of the N5-RANK rule (no state survives the call):
    every row is normalised to unit norm, rounded to ``1e-6`` and hashed
    (blake2b, 16 bytes); a row whose hash was already seen inside this block
    is an exact duplicate or a positive multiple of an earlier row.  Rows that
    are exactly zero contribute no direction either and are counted.  Rows
    with negative multiples are *not* flagged (``-2z`` lifts to ``relu(-2zR)``
    which is not proportional to ``relu(zR)``).

    Returns the count of such rows (0 for distinct, non-proportional rows).
    Only this integer is kept by the caller -- never rows or hashes.
    """
    import hashlib

    Z = np.asarray(Z)
    assert Z.ndim == 2 and Z.shape[0] > 0, Z.shape
    assert np.isfinite(Z).all()
    n_rows = int(Z.shape[0])
    chunk = max(1, int(chunk))
    nrm = np.empty(n_rows, dtype=np.float64)
    for i0 in range(0, n_rows, chunk):
        i1 = min(i0 + chunk, n_rows)
        blk = Z[i0:i1].astype(np.float64)
        nrm[i0:i1] = np.sqrt(np.einsum("ij,ij->i", blk, blk))
    zero = ~(nrm > 0.0)
    n_dup = int(zero.sum())                  # a zero row adds no direction
    seen: set[bytes] = set()
    for i0 in range(0, n_rows, chunk):
        i1 = min(i0 + chunk, n_rows)
        sel = np.flatnonzero(~zero[i0:i1]) + i0
        if sel.size == 0:
            continue
        U = Z[sel].astype(np.float64) / nrm[sel][:, None]
        U = np.round(U, 6) + 0.0             # +0.0 folds -0.0 into 0.0
        for row in U:
            key = hashlib.blake2b(np.ascontiguousarray(row).tobytes(),
                                  digest_size=16).digest()
            if key in seen:
                n_dup += 1
            else:
                seen.add(key)
    assert 0 <= n_dup <= n_rows, (n_dup, n_rows)
    return n_dup


def gcv_curves_primal(S: np.ndarray, B: np.ndarray, n: int, grid,
                      rank_deficient_evidence: bool = False) -> dict:
    """Exact GCV from the primal eigensystem (same algebra as the dual one).

    ``S`` are the eigenvalues of ``G`` and ``B = U^T C``; see the module
    docstring.  Only the impossible excess of directions (more positive
    eigenvalues than samples) is dropped, by :func:`signal_directions`.
    ``RSS_0`` follows the final N5-RANK rule:

    * ``n <= d`` (``d = S.size``) and ``not rank_deficient_evidence``: the
      lift is full row rank almost surely (random Gaussian ReLU features of
      pairwise distinct, non-proportional inputs), so ``RSS_0 := 0`` is
      imposed as the exact identity (:func:`_curves_interpolating`) instead of
      the ill-conditioned difference ``n - sum B^2/s`` of the fp32 state.
      This holds whatever the *numerical* rank of the fp32 state: a few lost
      directions below zero are round-off, not a real residual.
    * ``n > d``, or the data guard found duplicates / positive-proportional /
      zero rows in some task (sticky ``rank_deficient_evidence``): the
      residual outside the span is real and the x9 stable form
      (:func:`src.x9_gcv._curves_from_spectrum`) is kept unchanged.

    The returned dict carries ``rss0_mode`` = ``"zero-identity"`` or
    ``"x9-stable"`` plus its reason (``rss0_reason``) so the per-task
    diagnostics report the path that ran.
    """
    S = np.asarray(S, dtype=np.float64).reshape(-1)
    B = np.asarray(B, dtype=np.float64)
    assert S.size == B.shape[0] and n > 1
    assert (S >= 0.0).all()
    n = int(n)
    d = int(S.size)
    pos = signal_directions(S, n)
    Sp, Bp = S[pos], B[pos]
    if n <= d and not bool(rank_deficient_evidence):
        curves = _curves_interpolating(Sp, Bp, n, grid)
        curves["rss0_mode"] = "zero-identity"
        curves["rss0_reason"] = "n<=d, no-dup-evidence"
        return curves
    curves = _curves_from_spectrum(Sp, Bp, n, grid)
    curves["rss0_mode"] = "x9-stable"
    curves["rss0_reason"] = ("n>d" if n > d else "dup-evidence")
    return curves


def _curves_interpolating(S: np.ndarray, B: np.ndarray, n: int,
                          grid) -> dict:
    r"""x9 curve algebra with the exact identity ``RSS_0 := 0``.

    Per-direction terms, ``n - df`` accounting and asserts mirror
    :func:`src.x9_gcv._curves_from_spectrum` (kept set = the positive
    directions, capped at ``n``); only ``RSS_0`` differs -- it is the
    interpolating identity instead of the difference ``n - sum B^2/s``.
    Callers must pass the kept spectrum and ``n <= d`` with no data-guard hit
    (:func:`gcv_curves_primal` does); ``Sp.size`` may be *below* ``n`` there,
    because the fp32 state can lose directions to round-off while the lift is
    still full row rank -- that lost mass is carried by the ``n - rank`` term.
    The algebra is duplicated here (rather than parameterised in x9)
    because x9_gcv is frozen, referenced N4 code and this task may only
    edit ``src/n5_primal.py`` / ``src/n5_run.py`` / ``tests/test_n5.py``.
    """
    grid = np.asarray(grid, dtype=np.float64).reshape(-1)
    assert S.ndim == 1 and B.ndim == 2 and B.shape[0] == S.size
    assert (S > 0.0).all() and n > 1
    assert grid.size > 0 and (grid > 0).all()
    rank = int(S.size)
    assert 0 < rank <= n
    B2 = B * B
    rss = np.empty(grid.size, dtype=np.float64)
    gap = np.empty(grid.size, dtype=np.float64)     # n - df
    for i, lam in enumerate(grid):
        inv = 1.0 / (S + lam)
        scale = (lam * lam * inv * inv / S)[:, None]
        rss[i] = float(np.sum(B2 * scale))
        gap[i] = float(n - rank) + float(np.sum(lam * inv))
    assert np.isfinite(rss).all() and (rss >= 0.0).all()
    assert np.isfinite(gap).all() and (gap > 0.0).all()
    df = float(n) - gap
    gcv = float(n) * rss / gap ** 2
    assert np.isfinite(gcv).all()
    return {"rss": rss, "df": df, "gcv": gcv, "rss0": 0.0}


def params_nbytes(params) -> int:
    """Bytes of a fitted ``x13_minirocket.Params`` (arrays and derived tables)."""
    total = 0
    for val in vars(params).values():
        if isinstance(val, np.ndarray):
            total += int(val.nbytes)
        elif isinstance(val, (list, tuple)):
            total += sum(int(np.asarray(v).nbytes) for v in val)
    assert total > 0
    return total


def memory_accounting(*, m: int, n_classes: int, d_raw: int,
                      params=None, mean: np.ndarray | None = None,
                      std: np.ndarray | None = None,
                      mib_g_branch: float | None = None,
                      rows_retained: int = 0,
                      minirocket_mib: float | None = None,
                      solver: str = "primal") -> dict:
    """Retained-state accounting of one N5 run (requirement 3 of the task).

    ``mib_state_R`` = G + C + standardiser + MiniRocket params + labels/counts,
    i.e. everything branch R needs between two tasks (no feature rows).
    ``mib_lift_weights`` is the data-free projection matrix, regenerable from
    the seed, and is reported separately (it is state at deployment but not
    learned from data).  ``mib_total_state`` = state_R + branch G.
    ``mib_rows_retained`` is the lifted-row buffer the *dual* route keeps alive
    and the primal route does not (0).

    N5-PACK (D22): the primal route retains the Gram as a packed upper triangle
    of ``(M+1)(M+2)/2`` fp32 entries, so ``mib_G`` / ``state_mib`` are the
    packed size and ``gram_storage`` says so; ``state_mib_dense`` (and
    ``mib_G_dense``) give the dense ``(M+1)^2`` fp32 size for reference.  The
    dual route (``solver="dual"``, untouched N4 code) really keeps the dense
    K, so it reports ``gram_storage = "dense_fp32"`` and the dense sizes.
    """
    m, n_classes, d_raw = int(m), int(n_classes), int(d_raw)
    d = m + 1
    primal = str(solver) == "primal"
    g_bytes = (gram_packed_size(d) if primal else d * d) * 4   # fp32 Gram
    g_dense_bytes = d * d * 4                                 # reference
    c_bytes = d * n_classes * 8                          # fp64 Phi^T Y
    if mean is not None and std is not None:
        std_bytes = int(np.asarray(mean).nbytes) + int(np.asarray(std).nbytes)
        std_source = "measured"
    else:
        std_bytes = 2 * d_raw * 8
        std_source = "formula (2 x d_raw float64)"
    mini = (minirocket_mib if minirocket_mib is not None
            else (mib(params_nbytes(params)) if params is not None else None))
    counts_bytes = n_classes * 8 + n_classes * n_classes * 8   # counts + Y^T Y
    known = [mib(g_bytes), mib(c_bytes), mib(std_bytes), mib(counts_bytes)]
    assert rows_retained >= 0
    state = float(sum(known) + (mini or 0.0))
    out = {
        "solver": str(solver),
        "gram_storage": GRAM_STORAGE if primal else "dense_fp32",
        "mib_G": mib(g_bytes),
        "mib_C": mib(c_bytes),
        "mib_standardizer": mib(std_bytes),
        "mib_minirocket": mini,
        "mib_labels_counts": mib(counts_bytes),
        "mib_state_R": float(state),
        "mib_state_R_complete": bool(mini is not None),
        "standardizer_source": std_source,
        "minirocket_source": ("measured (fitted Params)" if params is not None
                              else ("measured (cache)" if mini is not None
                                    else "not measured on the dual route")),
        "mib_lift_weights": mib(d_raw * m * 4),
        "mib_G_branch": (None if mib_g_branch is None
                         else float(mib_g_branch)),
        "mib_total_state": (None if mib_g_branch is None
                            else float(state + mib_g_branch)),
        "mib_total_deployment": (None if mib_g_branch is None else
                                 float(state + mib_g_branch
                                       + mib(d_raw * m * 4))),
        "mib_rows_retained": mib(int(rows_retained) * d * 4),
        # N4's field, kept: the Gram as retained (packed on the primal route,
        # dense on the dual one) and the dense (M+1)^2 fp32 size for reference
        "state_mib": mib(g_bytes),
        "state_mib_dense": mib(g_dense_bytes),
        "mib_G_dense": mib(g_dense_bytes),
        "d": d, "n_classes": n_classes, "d_raw": d_raw,
    }
    assert out["mib_state_R"] > 0.0
    assert out["state_mib"] <= out["state_mib_dense"]
    return out


class PrimalLiftRidge:
    """Exact-recursive ridge over a fixed ReLU lift, retained as (G, C, n).

    Holds no lifted rows: the only data-dependent arrays it owns are the
    ``(M+1)^2`` Gram ``G``, the ``(M+1) x n_classes`` cross-product ``C`` and
    the per-class counts.  The projection matrix ``R`` is data-free.

    N5-PACK (D22): ``G`` is the **packed upper triangle** -- a 1-D array of
    ``(M+1)(M+2)/2`` ``gram_dtype`` entries (row-major, row ``i`` holds columns
    ``i .. M``), :data:`GRAM_STORAGE`.  The dense matrix exists only as a
    transient in :meth:`solve` (:func:`gram_packed_dense`, freed right after
    the ``eigh``), never between tasks.
    """

    def __init__(self, in_dim: int, n_classes: int, m: int, seed: int,
                 grid=GCV_GRID, device="cpu", gram_dtype=STATE_DTYPE,
                 eigh_device: str = "cpu"):
        assert in_dim > 0 and n_classes > 0 and m > 0
        self.in_dim = int(in_dim)
        self.n_classes = int(n_classes)
        self.m = int(m)
        self.seed = int(seed)
        self.d = self.m + 1
        self.grid = np.asarray(grid, dtype=np.float64)
        self.device = torch.device(device)
        self.gram_dtype = np.dtype(gram_dtype)
        self.eigh_device = str(eigh_device)
        R = x2.random_projection(self.in_dim, self.m, self.seed)
        self.R = torch.from_numpy(np.ascontiguousarray(R, dtype=np.float32)).to(
            self.device)
        del R
        # packed upper triangle, not a dense (M+1)^2 block (N5-PACK)
        self.gram_storage = GRAM_STORAGE
        self.G = np.zeros(gram_packed_size(self.d), dtype=self.gram_dtype)
        self.C = np.zeros((self.d, self.n_classes), dtype=np.float64)
        self.class_counts = np.zeros(self.n_classes, dtype=np.int64)
        self.n_samples = 0
        self.n_seen = 0
        # N5-RANK data guard: sticky boolean + one count per task, nothing else
        self.rank_deficient_evidence = False
        self.dup_rows: list[int] = []
        self.lambdas: list[float] = []
        self.gcv_diags: list[dict] = []
        self.sec = {"lift": 0.0, "gram": 0.0, "solve": 0.0}

    # ---- lift ----------------------------------------------------------- #
    def lift(self, Z: np.ndarray) -> torch.Tensor:
        """``[relu(z R), 1]`` float32 on the device (identical to x25)."""
        Z = np.asarray(Z, dtype=np.float32)
        assert Z.ndim == 2 and Z.shape[1] == self.in_dim, Z.shape
        out = torch.empty((Z.shape[0], self.d), dtype=torch.float32,
                          device=self.device)
        for i0 in range(0, Z.shape[0], LIFT_CHUNK):
            i1 = min(i0 + LIFT_CHUNK, Z.shape[0])
            Zb = torch.from_numpy(np.ascontiguousarray(Z[i0:i1])).to(self.device)
            out[i0:i1, :self.m] = torch.relu(Zb @ self.R)
            out[i0:i1, self.m] = 1.0
        assert out.shape == (Z.shape[0], self.d)
        assert bool(torch.isfinite(out).all())
        return out

    # ---- state update --------------------------------------------------- #
    def add_task(self, Z: np.ndarray, labels: np.ndarray, n_seen_after: int,
                 return_rows: bool = False,
                 chunk: int = GRAM_CHUNK) -> torch.Tensor | None:
        """Fold one task's rows into ``(G, C)`` and free them.

        ``labels`` are arrival positions (global class indices).  The task must
        introduce its classes (no old class in ``labels``), which the TSCIL
        protocol guarantees; the assertion below states the assumption that
        makes the zero old-row block of ``C`` exact.  ``return_rows=True`` is
        only for the task-0 ``tau`` computation; the caller must free the
        returned tensor.

        Before the rows are lifted, the N5-RANK data guard
        (:func:`duplicate_row_count`) counts the task's pre-lift standardised
        rows that are exact duplicates, positive multiples of an earlier row
        or all-zero; a non-zero count sets the sticky
        ``rank_deficient_evidence`` flag that makes :meth:`solve` fall back to
        the x9 stable GCV form.  Only the count is kept for this task.
        """
        labels = np.asarray(labels, dtype=np.int64).reshape(-1)
        n_seen_after = int(n_seen_after)
        n_prev = self.n_seen
        assert labels.size > 0
        assert n_seen_after >= n_prev
        assert labels.min() >= n_prev, (
            "a task re-used an already seen class: the new columns of C for the "
            "older rows would have to be derived from the bias row of G")
        assert labels.max() < n_seen_after, (labels.max(), n_seen_after)
        assert Z.shape[0] == labels.size, (Z.shape, labels.size)
        dup = duplicate_row_count(Z)
        self.dup_rows.append(int(dup))
        if dup > 0:
            self.rank_deficient_evidence = True
        t0 = time.perf_counter()
        Phi = self.lift(Z)
        self.sec["lift"] += time.perf_counter() - t0
        n_t = int(Phi.shape[0])
        assert Phi.shape == (labels.size, self.d), Phi.shape

        Y = x6.one_hot(labels, n_seen_after)
        assert Y.shape == (n_t, n_seen_after)
        assert np.array_equal(Y.sum(axis=1), np.ones(n_t))       # plain 0/1
        assert np.array_equal(Y, (Y > 0).astype(np.float64))

        t0 = time.perf_counter()
        d = self.d
        Yt = torch.from_numpy(Y).to(self.device)
        C_blk = np.empty((d, n_seen_after), dtype=np.float64)
        for i0 in range(0, d, int(chunk)):
            i1 = min(i0 + int(chunk), d)
            C_blk[i0:i1] = (Phi[:, i0:i1].double().T @ Yt).cpu().numpy()
        if n_prev > 0:
            # No older row contributes to a class that arrives at this task.
            assert not C_blk[:, :n_prev].any(), \
                "non-zero old-row block in C: targets are not 0/1 one-hot"
        self.C[:, :n_seen_after] += C_blk
        del C_blk, Yt
        for j0 in range(0, d, int(chunk)):
            j1 = min(j0 + int(chunk), d)
            if self.gram_dtype == np.float64:
                g = (Phi.T.double() @ Phi[:, j0:j1].double()).cpu().numpy()
            else:
                g = (Phi.T @ Phi[:, j0:j1]).cpu().numpy()
            # N5-PACK: keep the upper triangle of the task block only, with
            # the same float32 adds the dense state did (bit-identical state)
            gram_packed_add(self.G, g, d, j0)
            del g
        self.sec["gram"] += time.perf_counter() - t0

        self.n_samples += n_t
        self.n_seen = n_seen_after
        self.class_counts[:n_seen_after] += np.bincount(
            labels, minlength=n_seen_after)
        assert np.array_equal(self.C[-1, :n_seen_after],
                              self.class_counts[:n_seen_after].astype(
                                  np.float64)), "bias row of C != class counts"
        assert not self.C[-1, n_seen_after:].any()
        assert np.isfinite(self.C).all()
        assert np.isfinite(self.G).all()
        if return_rows:
            return Phi
        del Phi
        return None

    # ---- GCV + solve (primal route) ------------------------------------- #
    def dense_gram(self, dtype=None) -> np.ndarray:
        """Transient dense copy of the packed state (caller frees it).

        ``dtype=None`` keeps ``gram_dtype``; the solve asks for float64, which
        converts each fp32 entry exactly (no arithmetic in the conversion).
        """
        return gram_packed_dense(self.G, self.d, dtype=dtype)

    def solve(self, grid=None, keep_eigh: bool = False):
        """Choose lambda by exact GCV, return float64 weights (d' x n_seen)."""
        grid = self.grid if grid is None else np.asarray(grid, dtype=np.float64)
        n = int(self.n_samples)
        assert n > 1 and self.n_seen > 0
        t0 = time.perf_counter()
        # N5-PACK: unpack to a dense symmetric float64 matrix for eigh only
        # (bit-identical to the pre-pack fp32 state, see gram_packed_dense)
        G_dense = self.dense_gram(dtype=np.float64)
        try:
            S, U = eigh_primal(G_dense, device=self.eigh_device)
        finally:
            del G_dense                     # freed before GCV / weights
        S = np.clip(S, 0.0, None)
        assert float(S.max()) > 0.0, "Gram state has no positive eigenvalue"
        C = np.ascontiguousarray(self.C[:, :self.n_seen])
        B = U.T @ C
        curves = gcv_curves_primal(
            S, B, n, grid,
            rank_deficient_evidence=bool(self.rank_deficient_evidence))
        idx = int(np.argmin(curves["gcv"]))
        lam = float(grid[idx])
        pos = signal_directions(S, n)
        rss0_mode = str(curves["rss0_mode"])
        rss0 = curves.get("rss0")
        assert (rss0_mode == "zero-identity") == (rss0 is not None), (
            rss0_mode, rss0)
        assert len(self.dup_rows) > 0
        inv = np.zeros_like(S)
        inv[pos] = 1.0 / (S[pos] + lam)
        W = U @ (B * inv[:, None])
        W = np.ascontiguousarray(W, dtype=np.float64)
        diag = {
            "lambda": lam, "lambda_idx": idx,
            "gcv_min": float(curves["gcv"][idx]),
            "rss": float(curves["rss"][idx]), "df": float(curves["df"][idx]),
            "rss0": (None if rss0 is None else float(rss0)),
            "rss0_mode": rss0_mode,
            "rss0_reason": str(curves.get("rss0_reason", "")),
            "dup_rows_in_task": int(self.dup_rows[-1]),
            "rank_deficient_evidence": bool(self.rank_deficient_evidence),
            "n": n, "n_seen": int(self.n_seen),
            "rank": int(pos.sum()),
            "eigenvalues": int(S.size),
            "estimator": "primal", "eigh_dtype": "float64",
            "eigh_driver": EIGH_DRIVER, "eigh_device": self.eigh_device,
            "gram_dtype": str(self.gram_dtype),
            # G_solve_mib stays the dense (M+1)^2 fp32 reference size (N4's
            # field); G_packed_mib is what is retained between two tasks.
            "G_solve_mib": mib(self.d * self.d * 4),
            "G_packed_mib": mib(self.G.nbytes),
            "gram_storage": GRAM_STORAGE,
        }
        self.sec["solve"] += time.perf_counter() - t0
        self.lambdas.append(lam)
        self.gcv_diags.append(diag)
        assert np.isfinite(W).all()
        if keep_eigh:
            return lam, W, diag, (S, U, B)
        return lam, W, diag

    # ---- accounting ----------------------------------------------------- #
    def state_bytes(self) -> int:
        """Bytes of the retained state arrays (packed G + C + counts)."""
        return int(self.G.nbytes + self.C.nbytes + self.class_counts.nbytes)

    def state_mib(self) -> float:
        return mib(self.state_bytes())

    def state_mib_dense(self) -> float:
        """The pre-N5-PACK dense-Gram state size, for reference."""
        return mib(self.d * self.d * self.gram_dtype.itemsize
                   + self.C.nbytes + self.class_counts.nbytes)


def run_br_primal(feats: dict, dataset: str, order: int, seed: int, m: int,
                  device: str = "cpu", verbose: bool = True,
                  erase_past_rows: bool = True) -> dict:
    """One branch-R run with the state-only solver (mirrors x26_br.run_br).

    ``feats`` is the dict of ``src.x26_br.features`` (the F2 blocks and the
    task-0-fitted standardiser / MiniRocket parameters).  The pre-lift block
    ``Z_fit`` is the cache; only task-t rows are read, and they are zeroed in
    place after being lifted, so no past-task feature values stay in memory.
    """
    from src import x26_br as brmod

    t_all = time.perf_counter()
    sp = feats["sp"]
    Z_fit, Z_tst = feats["Z_fit"], feats["Z_tst"]
    y_tr, y_te = feats["y_tr"], feats["y_te"]
    tasks = sp["tasks"]
    n_classes = int(sp["n_classes"])
    T = len(tasks)
    d_raw = int(Z_fit.shape[1])
    assert len(tasks[0]) * T == n_classes
    assert Z_fit.shape[0] == int(y_tr.size) and Z_tst.shape[0] == int(y_te.size)

    pos = np.asarray(sp["pos_of_class"], dtype=np.int64)
    fit_idx = [np.asarray(f, dtype=np.int64) for f in sp["fit_idx"]]
    test_idx = [np.asarray(g, dtype=np.int64) for g in sp["test_idx"]]
    labels_fit = brmod._arrival_labels(fit_idx, pos, y_tr, tasks)
    flat_ids = [int(c) for c in sp["order"]]
    n_test = int(y_te.size)
    assert int(sum(g.size for g in test_idx)) == n_test
    assert np.unique(np.concatenate(test_idx)).size == n_test

    mem = PrimalLiftRidge(d_raw, n_classes, int(m), int(seed),
                          grid=xh.GCV_GRID, device=device)
    test_phi = [mem.lift(Z_tst[test_idx[t]]) for t in range(T)]
    del Z_tst

    scores: list[np.ndarray | None] = [None] * T
    seen_steps: list[np.ndarray] = []
    lambdas: list[float] = []
    tau = None
    t0 = time.perf_counter()
    for t in range(T):
        rows = mem.add_task(Z_fit[fit_idx[t]], labels_fit[t],
                            int(sp["n_seen"][t]), return_rows=(t == 0))
        if erase_past_rows:
            Z_fit[fit_idx[t]] = 0.0        # the task's pre-lift rows are gone
        lam, W, _diag = mem.solve()
        lambdas.append(float(lam))
        Wf = torch.from_numpy(np.ascontiguousarray(
            W.astype(np.float32))).to(device)
        n_seen_t = int(sp["n_seen"][t])
        S_arr = np.zeros((n_test, n_seen_t), dtype=np.float64)
        for s in range(t + 1):
            sc = (test_phi[s] @ Wf).double().cpu().numpy()
            assert sc.shape == (test_idx[s].size, n_seen_t)
            S_arr[test_idx[s], :] = sc
        order_ids = np.asarray(flat_ids[:n_seen_t], dtype=np.int64)
        perm = np.argsort(order_ids, kind="stable")
        assert np.array_equal(order_ids[perm], np.sort(order_ids))
        scores[t] = np.ascontiguousarray(S_arr[:, perm])
        seen_steps.append(order_ids[perm])
        if t == 0:
            assert rows is not None
            fit0 = (rows @ Wf).double().cpu().numpy()
            tau = float(np.std(fit0))
            assert tau > 0.0 and np.isfinite(tau)
            del rows, fit0
        del Wf, S_arr
        if verbose:
            print(f"[n5-br] {dataset} o{order} s{seed} t{t + 1}/{T}: "
                  f"lambda={lam:.4g} n={mem.n_samples} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    assert all(s is not None for s in scores)
    sec_head = time.perf_counter() - t0
    if erase_past_rows:
        assert not np.any(Z_fit[np.concatenate(fit_idx)]), \
            "pre-lift rows of a past task were not erased"
    del test_phi

    memory = memory_accounting(
        m=m, n_classes=n_classes, d_raw=d_raw,
        params=feats["params"], mean=feats["mean"], std=feats["std"],
        rows_retained=0, solver="primal")
    return {
        "branch": "B-R", "dataset": str(dataset), "order": int(order),
        "seed": int(seed), "device": str(device), "solver": "primal",
        "feature": "F2", "m": int(m), "k": 1, "d_raw": d_raw,
        "n_classes": n_classes, "n_fit": int(sum(f.size for f in fit_idx)),
        "n_tst": n_test, "n_task0_fit": int(fit_idx[0].size),
        "retained_mib": mem.state_mib(), "state_bytes": mem.state_bytes(),
        "gram_storage": GRAM_STORAGE, "state_mib_dense": mem.state_mib_dense(),
        "lambdas": lambdas, "gcv_diags": mem.gcv_diags, "tau": tau,
        "rank_deficient_evidence": bool(mem.rank_deficient_evidence),
        "dup_rows": [int(v) for v in mem.dup_rows],
        "rss0_modes": [str(d["rss0_mode"]) for d in mem.gcv_diags],
        "scores": scores,
        "seen_steps": [list(map(int, s)) for s in seen_steps],
        "val_scores": None, "val_seen": sorted(int(c) for c in tasks[0]),
        "val_labels": [],
        "tasks": [[int(c) for c in t] for t in tasks],
        "y_test": y_te, "g_accumulated": True,
        "cache_hit": bool(feats["cache_hit"]),
        "time_feat_sec": float(feats["sec_feat"]),
        "time_head_sec": float(sec_head),
        "time_sec": float(time.perf_counter() - t_all),
        "memory": memory,
        "status": "ok",
    }
