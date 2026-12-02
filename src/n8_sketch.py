"""N8: Frequent Directions / robust-FD sketches of the branch-R lifted Gram.

Spec: ``experiments/specs/n8_sketch.md`` (task N8-IMPL).  Branch R keeps the
exact counts, the exact cross product ``C = Phi^T Y`` and the exact ridge
solution path of ``src/n5_primal.py``; only the ``(M+1)^2`` Gram is replaced by
a Frequent Directions sketch ``B`` (l x (M+1), fp32):

    stream  : the lifted rows of task t (chunks) into a buffer of up to 2l rows;
    shrink  : when the buffer holds 2l rows, eigen-decompose its Gram in fp64,
              delta = sigma_l^2, sigma_i^2 <- max(sigma_i^2 - delta, 0),
              keep l rows, Delta += delta              (Ghashami et al. 2016);
    end of task : shrink once more if more than l rows are held, so the
              retained state between two tasks is ``B`` only (+ C, counts,
              Delta).  A buffer of l+r rows (r < l) is the 2l scheme on the
              zero-padded buffer: zero rows do not change the singular values.
              With ``rows seen <= l`` nothing is shrunk and B holds them all.

Guarantee (Ghashami et al. 2016; Shi & Phillips 2021 Lemma 1):

    0 <= G - B^T B <= Delta I,   Delta <= ||A - A_k||_F^2 / (l - k),  k < l,

with ``G = Phi^T Phi`` and ``A`` the streamed rows.  RFD (Luo et al. 2019)
halves the two-sided error with ``G_hat = B^T B + (Delta/2) I``; FD uses
``G_hat = B^T B``.  FD and RFD share one ``B`` (and one SVD per task).

Solve (no ``(M+1)^2`` array ever exists on this route).  With
``B = U diag(sigma) V^T`` from the l x l Gram ``B B^T`` (fp64 eigh on the
host) and ``Q = V^T C = diag(1/sigma) U^T (B C)``:

    W = V diag(1/(sigma_i^2 + alpha + lambda)) Q + (C - V Q)/(alpha + lambda)

i.e. exactly ``(G_hat + lambda I)^{-1} C`` on the retained span plus the
complement eigenvalue ``alpha`` (0 for FD, Delta/2 for RFD); the complement
term is the ``C`` component outside the span, ``C - V V^T C``.  ``C`` and the
counts are exact, so scores and metrics stay comparable with N5.

lambda.  Same lambda grid and tie rule as ``src/n5_primal.py`` (first grid
minimum, ``np.argmin``), but the GCV problem models the *full* space with
``n = n_samples`` (BLOCKER-1, review r2):

* the retained span contributes ``r`` directions with eigenvalues
  ``s_i = sigma_i^2 + alpha`` and min-norm targets ``Q = V^T C``;
* the dropped complement is modelled in GCV ONLY as
  ``k_perp = max(1, min(d - r, n - r))`` equal directions with eigenvalue
  ``a_perp = T_perp / k_perp``, ``T_perp = T - ||B||_F^2 >= 0`` where
  ``T = sum_i ||phi_i||^2 = trace(G)`` is tracked exactly as a scalar; RFD adds
  its ``alpha = Delta/2`` to the complement too (``a = a_perp + alpha``);
* ``RSS(lambda) = ||Y||^2 - sum_span q^2 (s + 2 lambda)/(s + lambda)^2
  - ||C_perp||^2 (a + 2 lambda)/(a + lambda)^2`` (evaluated in the
  algebraically identical, cancellation-free form
  ``RSS_0 + sum q^2 lambda^2/(s (s + lambda)^2)
  + ||C_perp||^2 lambda^2/(a (a + lambda)^2)``),
  ``df(lambda) = sum_span s/(s + lambda) + k_perp a/(a + lambda)``,
  ``GCV = n RSS/(n - df)^2``.

``RSS_0 = ||Y||^2 - sum_span q^2/s - ||C_perp||^2/a`` is the real lambda = 0
residual of the sketched model (0 for FD, > 0 by the RFD inflation), not the
old ``n <= d`` identity.  For a lossless sketch (``rows seen <= l``) the
complement is empty (``k_perp = 0``, ``Delta = 0``), so this *is* the exact
arm's GCV curve.  The solve is unchanged: FD uses ``G_hat = B^T B``, RFD
``B^T B + (Delta/2) I``, at the GCV lambda.

Certified agreement (the paper bound).  With fixed lambda, exact C and
``0 <= G - G_hat <= Delta_eff I``: ``w_hat - w = (G_hat + lambda I)^{-1}
(G - G_hat) w``, so ``||w_hat - w|| <= (Delta_eff/lambda) ||w||`` and each
class score moves by at most ``(Delta_eff/lambda) ||w_c|| ||phi(x)||``.  A test
prediction is certified unchanged when its top-2 margin exceeds twice that
(``Delta_eff = Delta`` for FD, ``Delta/2`` for RFD).

Retained state of one sketch arm: ``l (M+1) fp32`` + ``C`` + counts.  The
transients are the 2l x (M+1) streaming buffer and an fp64 copy of ``B`` during
a solve; neither survives a task.

Diagnostic lambda sweep (ORACLE / DIAGNOSTIC ONLY, never a selection rule;
task N8-DIAG).  ``run_arms(lambda_sweep=True)`` additionally recomputes the
weights of the *retained* state at every lambda of the GCV grid
(:meth:`SketchLiftRidge.weights_at`), scores the test rows of every class seen
so far and records the full row ``a[t, s]`` of the TSCIL accuracy matrix for
the R-only head and for the fused rule (:func:`sweep_task`).
:func:`sweep_summary` then reports what an omniscient choice of lambda would
have bought -- best single fixed lambda and per-task oracle -- next to the
GCV rule.  Nothing here feeds back into the method: the state (``B``, ``C``,
``Delta``, counts) does not depend on lambda, so the sweep only re-solves.

Lift matrix.  Every arm of one run shares a single ``R`` (``d_raw x M`` fp32,
the exact arm's tensor: same seed, same generator, identical values).  One copy
per arm is 0.68 GiB at M = 40k for WISDM's 4536 pre-lift columns, i.e. 6 GiB
for the nine arms of a run -- enough to make an M = 40k run impossible on an
11 GiB card, and pure duplication on the host.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from src import n5_primal as n5p
from src import x2_probe as x2
from src import x6_incremental as x6
from src import x25_heads as xh
from src import x26_rules as rules

GCV_GRID = n5p.GCV_GRID
LIFT_CHUNK = n5p.LIFT_CHUNK
STATE_DTYPE = np.float32          # B, as the N5 packed Gram (fp32)
VARIANTS = ("fd", "rfd")
RANK_RTOL = 1e-12                 # numerical-rank threshold, relative to sigma_1^2

mib = n5p.mib


# --------------------------------------------------------------------------- #
# GCV of the sketched problem, full space modelled (review r2 BLOCKER-1)
# --------------------------------------------------------------------------- #
def gcv_curves_sketch(S: np.ndarray, Q: np.ndarray, c_perp_sq: float,
                      y_sq: float, n: int, k_perp: int, a: float,
                      grid, rss0_identity: bool = False) -> dict:
    r"""GCV of the sketched problem with the dropped complement modelled.

    ``S`` are the retained-span eigenvalues ``sigma_i^2 + alpha``, ``Q = V^T C``
    (``r x n_classes``), ``c_perp_sq = ||C - V V^T C||_F^2``, ``y_sq =
    ||Y||_F^2`` and ``n`` the number of samples seen.  The complement is
    ``k_perp`` equal directions of eigenvalue ``a = a_perp + alpha`` (``k_perp
    = 0`` when the model has no room under ``n``, i.e. a lossless sketch).

    ``RSS(lambda) = ||Y||^2 - sum_span q^2 (s + 2 lambda)/(s + lambda)^2
    - ||C_perp||^2 (a + 2 lambda)/(a + lambda)^2`` and
    ``df(lambda) = sum_span s/(s + lambda) + k_perp a/(a + lambda)``.
    The residual is evaluated as ``RSS_0 + sum q^2 lambda^2/(s (s+lambda)^2)
    + ||C_perp||^2 lambda^2/(a (a+lambda)^2)`` with ``RSS_0 = ||Y||^2
    - sum q^2/s - ||C_perp||^2/a``, which is the same algebra without the
    fragile subtraction of nearly equal large terms.
    """
    grid = np.asarray(grid, dtype=np.float64).reshape(-1)
    S = np.asarray(S, dtype=np.float64).reshape(-1)
    Q = np.asarray(Q, dtype=np.float64)
    assert S.ndim == 1 and Q.ndim == 2 and Q.shape[0] == S.size
    assert S.size > 0 and (S > 0.0).all() and n > 1
    assert grid.size > 0 and (grid > 0.0).all()
    assert k_perp >= 0 and (k_perp == 0 or a > 0.0), (k_perp, a)
    assert c_perp_sq >= 0.0 and y_sq >= 0.0
    k_perp = int(k_perp)
    a = float(a)
    q2 = np.sum(Q * Q, axis=1)                  # per direction, all classes
    rss0_raw = float(y_sq) - float(np.sum(q2 / S))
    if k_perp:
        rss0_raw -= float(c_perp_sq) / a
    # A ridge residual cannot be negative.  For FD the closed form can be
    # slightly negative at lambda = 0 (the sketch under-estimates the Gram's
    # eigenvalues, so the modelled fit carries more target energy than ||Y||^2;
    # measured 0.9 % on a synthetic lossy case, 4e-6 on a lossless toy), which
    # is a spectral-shrinkage artifact, not data residual.  Floor it at 0 and
    # keep the lambda-dependent terms, exactly as N5's rss0 := 0 convention.
    # ``rss0_identity`` forces the exact arm's zero-identity convention, for a
    # lossless sketch whose B^T B is the Gram (see the equivalence test).
    if rss0_identity:
        assert k_perp == 0
        rss0 = 0.0
    else:
        rss0 = max(rss0_raw, 0.0)
    rss = np.empty(grid.size, dtype=np.float64)
    df = np.empty(grid.size, dtype=np.float64)
    for i, lam in enumerate(grid):
        inv = 1.0 / (S + lam)
        rss[i] = rss0 + float(np.sum(q2 * (lam * lam * inv * inv / S)))
        df[i] = float(np.sum(S * inv))
        if k_perp:
            inv_a = 1.0 / (a + lam)
            rss[i] += (float(c_perp_sq) * lam * lam * inv_a * inv_a / a)
            df[i] += float(k_perp) * a * inv_a
    gap = float(n) - df
    assert np.isfinite(rss).all() and (rss >= 0.0).all()
    assert np.isfinite(gap).all() and (gap > 0.0).all(), gap.min()
    gcv = float(n) * rss / gap ** 2
    assert np.isfinite(gcv).all()
    return {"rss": rss, "df": df, "gcv": gcv, "rss0": float(rss0),
            "rss0_raw": float(rss0_raw),
            "k_perp": k_perp, "a_perp": a, "c_perp_sq": float(c_perp_sq),
            "y_sq": float(y_sq),
            "rss0_mode": "sketch-complement",
            "rss0_reason": "full space, n=n_samples"}



# --------------------------------------------------------------------------- #
# sketch arm
# --------------------------------------------------------------------------- #
class SketchLiftRidge:
    """FD / RFD sketch of the ReLU-lift Gram, exact ``C`` and counts.

    ``B`` is the only data-dependent array retained between two tasks (plus
    ``C`` and the per-class counts).  ``lift`` is bit-identical to
    :meth:`src.n5_primal.PrimalLiftRidge.lift` (same seed, operator and
    chunking), so one lifted block can feed the exact arm and every sketch arm
    in the same pass.
    """

    def __init__(self, in_dim: int, n_classes: int, m: int, seed: int, l: int,
                 grid=GCV_GRID, device="cpu", rank_rtol=RANK_RTOL, R=None):
        assert in_dim > 0 and n_classes > 0 and m > 0
        self.in_dim = int(in_dim)
        self.n_classes = int(n_classes)
        self.m = int(m)
        self.seed = int(seed)
        self.d = self.m + 1
        self.l = int(l)
        assert 2 <= self.l <= self.d, (l, self.d)
        self.grid = np.asarray(grid, dtype=np.float64)
        self.device = torch.device(device)
        self.rank_rtol = float(rank_rtol)
        # the lift matrix: ``R`` (a device tensor, or the fp64/fp32 ``in_dim x m``
        # array) can be injected so every arm of one run shares a single copy
        # (9 arms x 0.68 GiB at M = 40k does not fit on an 11 GiB card, and it is
        # the same matrix by construction: same seed, same generator).
        self.shared_R = R is not None
        if R is None:
            R = x2.random_projection(self.in_dim, self.m, self.seed)
            self.R = torch.from_numpy(np.ascontiguousarray(
                R, dtype=np.float32)).to(self.device)
            del R
        elif torch.is_tensor(R):
            assert tuple(R.shape) == (self.in_dim, self.m), tuple(R.shape)
            assert R.dtype == torch.float32, R.dtype
            assert R.device == self.device, (R.device, self.device)
            self.R = R
        else:
            R = np.asarray(R)
            assert R.shape == (self.in_dim, self.m), R.shape
            self.R = torch.from_numpy(np.ascontiguousarray(
                R, dtype=np.float32)).to(self.device)
        # retained state
        self.B = torch.zeros((self.l, self.d), dtype=torch.float32,
                             device=self.device)
        self.n_rows = 0
        self.Delta = 0.0
        self.n_shrinks = 0
        self.C = np.zeros((self.d, self.n_classes), dtype=np.float64)
        self.class_counts = np.zeros(self.n_classes, dtype=np.int64)
        self.n_samples = 0
        self.n_seen = 0
        # exact trace(G) = sum_i ||phi_i||^2, a scalar of the retained state
        # (the complement of the sketch carries T - ||B||_F^2)
        self.trace_T = 0.0
        # N5-RANK data guard (same rule as the exact arm; boolean + counts only)
        self.rank_deficient_evidence = False
        self.dup_rows: list[int] = []
        self.lambdas: list[float] = []
        self.gcv_diags: list[dict] = []
        self.sec = {"lift": 0.0, "stream": 0.0, "shrink": 0.0, "solve": 0.0}
        # transient streaming buffer (never survives a task)
        self._extra: torch.Tensor | None = None
        self._n_extra = 0

    # ---- lift (identical to the exact arm) ------------------------------ #
    def lift(self, Z: np.ndarray) -> torch.Tensor:
        """``[relu(z R), 1]`` float32 on the device (identical to x25/n5)."""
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

    # ---- shrink --------------------------------------------------------- #
    def _shrink(self, Phi: torch.Tensor, n_extra: int) -> None:
        """FD shrink of the ``n_rows + n_extra`` buffered rows to ``l`` rows.

        ``Phi`` is the (transient) block of the last ``n_extra`` rows; the
        first ``self.n_rows`` rows are ``self.B[:self.n_rows]``.  The buffer
        Gram is formed in fp32 on the device and eigen-decomposed in fp64 on
        the host (the route of ``src/n5_primal.eigh_primal``).
        """
        a, r = int(self.n_rows), int(n_extra)
        n = a + r
        assert r > 0 and n > self.l, (n, self.l)
        Bv = self.B[:a]
        Ev = Phi[:r]
        H = torch.zeros((n, n), dtype=torch.float32, device=self.device)
        H[:a, :a] = Bv @ Bv.t()
        H[a:, a:] = Ev @ Ev.t()
        if a and r:
            cross = Bv @ Ev.t()
            H[:a, a:] = cross
            H[a:, :a] = cross.t()
        w, U = np.linalg.eigh(H.double().cpu().numpy())
        del H
        w = np.clip(w[::-1], 0.0, None)
        U = U[:, ::-1]
        delta = float(w[self.l - 1])                    # sigma_l^2 (1-based l)
        assert np.isfinite(delta) and delta >= 0.0
        sigma = np.sqrt(w[:self.l])
        new_sigma = np.sqrt(np.clip(w[:self.l] - delta, 0.0, None))
        # rows of the shrunk sketch: new_sigma_i * V_i^T, and
        # V_i^T = (U_i^T [B; E]) / sigma_i
        ratio = np.zeros(self.l, dtype=np.float64)
        pos = sigma > 0.0
        ratio[pos] = new_sigma[pos] / sigma[pos]
        scale = torch.from_numpy(np.ascontiguousarray(
            U[:, :self.l].T * ratio[:, None], dtype=np.float32)).to(
                self.device)
        Bnew = torch.zeros((self.l, self.d), dtype=torch.float32,
                           device=self.device)
        Bnew[:] = scale[:, :a] @ Bv
        if r:
            Bnew += scale[:, a:] @ Ev
        self.B = Bnew
        self.n_rows = self.l
        self.Delta += delta
        self.n_shrinks += 1
        del scale, Bnew, Bv, Ev

    # ---- state update --------------------------------------------------- #
    def add_task(self, Z: np.ndarray, labels: np.ndarray, n_seen_after: int,
                 phi: torch.Tensor | None = None,
                 return_rows: bool = False,
                 chunk: int = n5p.GRAM_CHUNK) -> torch.Tensor | None:
        """Fold one task's rows into ``(B, C, counts)`` and free them.

        ``phi`` (already lifted, on the device) avoids a second lift when the
        caller already lifted the task's block for the other arms.  The N5-RANK
        duplicate-row guard runs on the pre-lift rows ``Z`` exactly as in
        ``src/n5_primal.PrimalLiftRidge.add_task``.
        """
        labels = np.asarray(labels, dtype=np.int64).reshape(-1)
        n_seen_after = int(n_seen_after)
        n_prev = self.n_seen
        assert labels.size > 0
        assert labels.min() >= n_prev, "a task re-used an already seen class"
        assert labels.max() < n_seen_after, (labels.max(), n_seen_after)
        assert Z.shape[0] == labels.size, (Z.shape, labels.size)
        dup = n5p.duplicate_row_count(Z)
        self.dup_rows.append(int(dup))
        if dup > 0:
            self.rank_deficient_evidence = True
        t0 = time.perf_counter()
        if phi is None:
            Phi = self.lift(Z)
        else:
            Phi = phi
            assert Phi.shape == (labels.size, self.d), Phi.shape
            assert Phi.dtype == torch.float32 and Phi.device == self.device
        self.sec["lift"] += time.perf_counter() - t0
        self.add_lifted(Phi, labels, n_seen_after, chunk=chunk)
        if return_rows:
            return Phi
        return None

    def add_lifted(self, Phi: torch.Tensor, labels: np.ndarray,
                   n_seen_after: int, chunk: int = n5p.GRAM_CHUNK) -> None:
        """Fold an already lifted row block: exact ``C``, counts, streaming.

        Split out of :meth:`add_task` so tests (and any caller that already
        lifted the block) can stream arbitrary rows without a second lift; the
        duplicate-row guard belongs to :meth:`add_task`.
        """
        labels = np.asarray(labels, dtype=np.int64).reshape(-1)
        n_seen_after = int(n_seen_after)
        n_prev = self.n_seen
        assert labels.size > 0 and labels.max() < n_seen_after
        assert n_seen_after <= self.n_classes, (n_seen_after, self.n_classes)
        assert Phi.shape == (labels.size, self.d), Phi.shape
        assert Phi.dtype == torch.float32 and Phi.device == self.device
        n_t = int(Phi.shape[0])

        # exact C = Phi^T Y (same algebra and fp64 route as the exact arm)
        Y = x6.one_hot(labels, n_seen_after)
        assert np.array_equal(Y.sum(axis=1), np.ones(n_t))
        t0 = time.perf_counter()
        d = self.d
        Yt = torch.from_numpy(Y).to(self.device)
        C_blk = np.empty((d, n_seen_after), dtype=np.float64)
        for i0 in range(0, d, int(chunk)):
            i1 = min(i0 + int(chunk), d)
            Blk = Phi[:, i0:i1].double()
            C_blk[i0:i1] = (Blk.t() @ Yt).cpu().numpy()
            # exact T = sum ||phi_i||^2 = trace(G), accumulated in fp64
            self.trace_T += float((Blk * Blk).sum())
            del Blk
        if n_prev > 0:
            assert not C_blk[:, :n_prev].any(), \
                "non-zero old-row block in C: targets are not 0/1 one-hot"
        self.C[:, :n_seen_after] += C_blk
        del C_blk, Yt

        # stream the rows: buffer of up to 2l, shrink at 2l and at task end
        i0 = 0
        while i0 < n_t:
            take = min(self.l - self.n_rows, n_t - i0)
            if take > 0:
                self.B[self.n_rows:self.n_rows + take] = Phi[i0:i0 + take]
                self.n_rows += take
                i0 += take
            if i0 >= n_t:
                break
            # the first buffer is full: fill the transient second half
            if self._extra is None:
                self._extra = torch.zeros((self.l, self.d), dtype=torch.float32,
                                          device=self.device)
                self._n_extra = 0
            take = min(self.l - self._n_extra, n_t - i0)
            self._extra[self._n_extra:self._n_extra + take] = Phi[i0:i0 + take]
            self._n_extra += take
            i0 += take
            if self._n_extra == self.l:
                t1 = time.perf_counter()
                self._shrink(self._extra, self._n_extra)
                self.sec["shrink"] += time.perf_counter() - t1
                del self._extra
                self._extra = None
                self._n_extra = 0
        self.sec["stream"] += time.perf_counter() - t0

        if self._n_extra > 0:                       # the end-of-task shrink
            t1 = time.perf_counter()
            self._shrink(self._extra, self._n_extra)
            self.sec["shrink"] += time.perf_counter() - t1
            del self._extra
            self._extra = None
            self._n_extra = 0
        assert self.n_rows <= self.l
        assert self._extra is None

        self.n_samples += n_t
        self.n_seen = n_seen_after
        self.class_counts[:n_seen_after] += np.bincount(
            labels, minlength=n_seen_after)
        assert np.array_equal(self.C[-1, :n_seen_after],
                              self.class_counts[:n_seen_after].astype(
                                  np.float64)), "bias row of C != class counts"
        assert not self.C[-1, n_seen_after:].any()
        assert np.isfinite(self.C).all()
        assert bool(torch.isfinite(self.B[:self.n_rows]).all())
        return None

    # ---- GCV + solve ---------------------------------------------------- #
    def prepare(self) -> dict:
        """fp64 eigendecomposition of the retained sketch (once per task).

        Returns the quantities both variants share: ``S = sigma^2`` of the
        retained span, ``U`` (r x rank), ``Q = V^T C``, and the fp64 copies of
        ``B`` and ``C`` used by the solve.  The caller frees the dict.
        """
        r = int(self.n_rows)
        n = int(self.n_samples)
        assert r > 0 and n > 1 and self.n_seen > 0
        Bv = self.B[:r]
        H = (Bv @ Bv.t()).double().cpu().numpy()
        H = 0.5 * (H + H.T)
        w, U = np.linalg.eigh(H)
        del H
        w = w[::-1]
        U = U[:, ::-1]
        S = np.clip(w, 0.0, None)
        assert S[0] > 0.0, "sketch has no positive eigenvalue"
        keep = np.flatnonzero(S > float(S[0]) * self.rank_rtol)
        assert keep.size > 0
        if keep.size > n:                       # never more directions than rows
            keep = keep[:n]
        S_k = np.ascontiguousarray(S[keep])
        U_k = np.ascontiguousarray(U[:, keep])
        del w, U
        B64 = Bv.double().cpu().numpy()         # (r, d) fp64, transient
        C = np.ascontiguousarray(self.C[:, :self.n_seen])
        BC = B64 @ C
        Q = (U_k.T @ BC) / np.sqrt(S_k)[:, None]
        assert np.isfinite(Q).all()
        # complement bookkeeping (review r2 BLOCKER-1): T is exact, T_perp is
        # its residual outside the retained span (>= 0 by the FD guarantee),
        # c_perp_sq is the C mass the span cannot represent, and the complement
        # is modelled as k_perp equal directions under the n = n_samples budget
        trace_T = float(self.trace_T)
        t_perp = max(trace_T - float(np.sum(B64 * B64)), 0.0)
        c_perp_sq = max(float(np.sum(C * C)) - float(np.sum(Q * Q)), 0.0)
        y_sq = float(np.sum(self.class_counts[:self.n_seen]))
        r_span = int(S_k.size)
        k_perp = max(1, min(self.d - r_span, n - r_span))
        # never more complement directions than the sample count leaves room
        # for (a lossless sketch with r_span = n has no complement at all)
        k_perp = max(0, min(k_perp, n - r_span))
        a_perp = (t_perp / k_perp) if k_perp > 0 else 0.0
        return {"S": S_k, "U": U_k, "Q": Q, "B64": B64, "C": C,
                "sigma": np.sqrt(S_k), "n": int(S_k.size), "n_samples": n,
                "n_gcv": n,
                "n_seen": int(self.n_seen),
                "rank": int(S_k.size), "delta": float(self.Delta),
                "lossless": bool(self.n_shrinks == 0), "r": r,
                "trace_T": trace_T, "t_perp": t_perp,
                "c_perp_sq": c_perp_sq, "y_sq": y_sq,
                "k_perp": int(k_perp), "a_perp": float(a_perp)}

    def weights_at(self, variant: str, prep: dict, lam: float) -> np.ndarray:
        """``W = (G_hat + lam I)^-1 C`` from the retained state, any lambda.

        Same algebra as :meth:`solve` (span plus complement eigenvalue
        ``alpha = 0`` for FD, ``Delta/2`` for RFD), split out so the
        lambda-sweep diagnostic can re-solve without repeating the SVD.  It
        touches no state: ``B``, ``C``, ``Delta`` and the counts are
        lambda-independent.
        """
        assert variant in VARIANTS, variant
        lam = float(lam)
        assert lam > 0.0 and np.isfinite(lam)
        alpha = 0.0 if variant == "fd" else 0.5 * float(prep["delta"])
        S = prep["S"] + alpha
        # W = V diag(1/(s+lam)) Q + (C - V Q)/(alpha+lam), with
        # V = B^T U diag(1/sigma): no (M+1)^2 array and no dense V.
        inv = 1.0 / (S + lam) - 1.0 / (alpha + lam)
        inner = prep["U"] @ (prep["Q"] * (inv / prep["sigma"])[:, None])
        W = prep["B64"].T @ inner + prep["C"] / (alpha + lam)
        W = np.ascontiguousarray(W, dtype=np.float64)
        assert W.shape == (self.d, prep["n_seen"]) and np.isfinite(W).all()
        return W

    def solve(self, variant: str, prep: dict | None = None, grid=None):
        """Choose lambda by GCV and solve; returns (lambda, W, diag).

        The GCV problem models the *full* space with ``n = n_samples``
        (review r2 BLOCKER-1): the retained span with eigenvalues
        ``sigma^2 + alpha`` plus the dropped complement as ``k_perp`` equal
        directions with eigenvalue ``a_perp + alpha`` (``a_perp = T_perp /
        k_perp``, ``T_perp = T - ||B||_F^2``).  ``RSS`` also carries the
        complement component of ``C`` (``||C - V V^T C||^2``), so both the
        ``n - df`` gap and the residual see the sketch's dropped directions;
        see :func:`gcv_curves_sketch`.  For a lossless sketch (no shrink,
        complement empty) this is exactly the exact arm's GCV curve.

        The solve itself is unchanged: ``(B^T B + alpha I + lambda I)^-1 C``,
        ``alpha = 0`` (FD) or ``Delta/2`` (RFD).
        """
        assert variant in VARIANTS, variant
        grid = self.grid if grid is None else np.asarray(grid, dtype=np.float64)
        own = prep is None
        prep = self.prepare() if own else prep
        t0 = time.perf_counter()
        alpha = 0.0 if variant == "fd" else 0.5 * float(prep["delta"])
        S = prep["S"] + alpha
        n = int(prep["n_gcv"])
        k_perp = int(prep["k_perp"])
        a = float(prep["a_perp"]) + alpha
        if k_perp == 0 or a <= 0.0:          # empty complement: no extra terms
            k_perp = 0
            a = 0.0
            c_perp_sq = 0.0
        else:
            c_perp_sq = float(prep["c_perp_sq"])
        if prep["lossless"]:
            # B holds every row (no shrink): B^T B is the exact Gram and there
            # is no complement to model, so the exact arm's rule *is* the right
            # one -- delegate to N5 (identity regime for n <= d, x9-stable form
            # when the data guard saw duplicates).
            curves = n5p.gcv_curves_primal(
                S, prep["Q"], n, grid,
                rank_deficient_evidence=bool(self.rank_deficient_evidence))
            k_perp, a, c_perp_sq = 0, 0.0, 0.0
        else:
            curves = gcv_curves_sketch(S, prep["Q"], c_perp_sq, prep["y_sq"],
                                       n, k_perp, a, grid)
        idx = int(np.argmin(curves["gcv"]))
        lam = float(grid[idx])
        assert lam > 0.0 and np.isfinite(lam)
        # W = V diag(1/(s+lam)) Q + (C - V Q)/(alpha+lam), with
        # V = B^T U diag(1/sigma): no (M+1)^2 array and no dense V.
        W = self.weights_at(variant, prep, lam)
        w_fro = float(np.linalg.norm(W))
        w_col = np.linalg.norm(W, axis=0)
        rss0 = curves.get("rss0")
        diag = {
            "variant": variant, "lambda": lam, "lambda_idx": idx,
            "gcv_min": float(curves["gcv"][idx]),
            "rss": float(curves["rss"][idx]), "df": float(curves["df"][idx]),
            "rss0": (None if rss0 is None else float(rss0)),
            "rss0_raw": float(curves.get("rss0_raw", rss0 or 0.0)),
            "rss0_clipped": bool(float(curves.get("rss0_raw", 0.0)) < 0.0),
            "rss0_mode": str(curves["rss0_mode"]),
            "rss0_reason": str(curves.get("rss0_reason", "")),
            "delta": float(self.Delta), "alpha": float(alpha),
            "delta_eff": float(alpha if variant == "rfd" else self.Delta),
            "n": n, "n_samples": int(prep["n_samples"]),
            "n_seen": int(self.n_seen), "rank": int(prep["rank"]),
            "k_perp": int(k_perp), "a_perp": float(prep["a_perp"]),
            "a": float(a),
            "c_perp_sq": c_perp_sq, "t_perp": float(prep["t_perp"]),
            "trace_T": float(prep["trace_T"]), "y_sq": float(prep["y_sq"]),
            "sketch_rows": int(prep["r"]), "l": int(self.l),
            "lossless": bool(prep["lossless"]),
            "n_shrinks": int(self.n_shrinks),
            "w_fro": w_fro, "max_w_col": float(w_col.max()),
            "dup_rows_in_task": (int(self.dup_rows[-1])
                                 if self.dup_rows else 0),
            "rank_deficient_evidence": bool(self.rank_deficient_evidence),
            "estimator": f"sketch_{variant}", "gram_storage":
                f"frequent_directions_l{self.l}",
            "eigh_dtype": "float64", "eigh_device": "cpu",
            # retained vs reference dense Gram
            "mib_B": mib(self.l * self.d * 4),
            "mib_G_dense_reference": mib(self.d * self.d * 4),
        }
        self.sec["solve"] += time.perf_counter() - t0
        self.lambdas.append(lam)
        self.gcv_diags.append(diag)
        if own:
            del prep
        return lam, W, diag

    # ---- accounting ----------------------------------------------------- #
    def state_bytes(self) -> int:
        """Bytes of the retained state: B (l x d fp32) + C + counts."""
        return int(self.B.numel() * 4 + self.C.nbytes
                   + self.class_counts.nbytes)

    def state_mib(self) -> float:
        return mib(self.state_bytes())

    def state_mib_dense(self) -> float:
        """The (M+1)^2 fp32 Gram of the exact arm, for reference."""
        return mib(self.d * self.d * 4 + self.C.nbytes
                   + self.class_counts.nbytes)


# --------------------------------------------------------------------------- #
# the exact arm, fed by the same lifted block (single feature pass)
# --------------------------------------------------------------------------- #
class ExactArm(n5p.PrimalLiftRidge):
    """``n5_primal.PrimalLiftRidge`` with a pre-lifted task block injected.

    ``lift`` returns the block stashed in ``pending_phi`` when set, so one
    lifted block feeds the exact arm and every sketch arm and the exact arm's
    whole update/solve path stays the untouched N5 code.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pending_phi: torch.Tensor | None = None

    def lift(self, Z: np.ndarray) -> torch.Tensor:
        if self.pending_phi is not None:
            Phi = self.pending_phi
            self.pending_phi = None
            assert Phi.shape == (np.asarray(Z).shape[0], self.d), Phi.shape
            assert Phi.dtype == torch.float32 and Phi.device == self.device
            return Phi
        return super().lift(Z)


# --------------------------------------------------------------------------- #
# accounting helpers
# --------------------------------------------------------------------------- #
def memory_accounting_sketch(*, m: int, n_classes: int, d_raw: int, l: int,
                             params=None, mean=None, std=None,
                             mib_g_branch: float | None = None,
                             minirocket_mib: float | None = None) -> dict:
    """Retained-state accounting of one sketch arm (same fields as N5).

    ``mib_state_R`` = B (l (M+1) fp32) + C + standardiser + MiniRocket params
    + labels/counts; ``state_mib_dense`` is the (M+1)^2 fp32 Gram of the exact
    arm for reference.  FD and RFD at the same ``l`` share one B, so the two
    arms' states overlap; every arm still reports its own full state.
    """
    m, n_classes, d_raw, l = int(m), int(n_classes), int(d_raw), int(l)
    d = m + 1
    b_bytes = l * d * 4
    dense_bytes = d * d * 4
    c_bytes = d * n_classes * 8
    if mean is not None and std is not None:
        std_bytes = int(np.asarray(mean).nbytes) + int(np.asarray(std).nbytes)
        std_source = "measured"
    else:
        std_bytes = 2 * d_raw * 8
        std_source = "formula (2 x d_raw float64)"
    mini = (minirocket_mib if minirocket_mib is not None
            else (mib(n5p.params_nbytes(params)) if params is not None
                  else None))
    counts_bytes = n_classes * 8 + n_classes * n_classes * 8
    state = float(mib(b_bytes) + mib(c_bytes) + mib(std_bytes)
                  + mib(counts_bytes) + (mini or 0.0))
    out = {
        "solver": "sketch", "gram_storage": f"frequent_directions_l{l}",
        "l": l, "mib_G": mib(b_bytes), "mib_B": mib(b_bytes),
        "mib_C": mib(c_bytes),
        "mib_standardizer": mib(std_bytes),
        "mib_minirocket": mini,
        "mib_labels_counts": mib(counts_bytes),
        "mib_state_R": float(state),
        "mib_state_R_complete": bool(mini is not None),
        "standardizer_source": std_source,
        "minirocket_source": ("measured (fitted Params)" if params is not None
                              else ("measured (cache)" if mini is not None
                                    else "not measured")),
        "mib_lift_weights": mib(d_raw * m * 4),
        "mib_G_branch": (None if mib_g_branch is None
                         else float(mib_g_branch)),
        "mib_total_state": (None if mib_g_branch is None
                            else float(state + mib_g_branch)),
        "mib_total_deployment": (None if mib_g_branch is None else
                                 float(state + mib_g_branch
                                       + mib(d_raw * m * 4))),
        "mib_rows_retained": 0.0,
        "state_mib": mib(b_bytes),
        "state_mib_dense": mib(dense_bytes),
        "mib_G_dense": mib(dense_bytes),
        "d": d, "n_classes": n_classes, "d_raw": d_raw,
    }
    assert out["mib_state_R"] > 0.0
    assert out["state_mib"] < out["state_mib_dense"]
    return out


def certified_rate(scores: np.ndarray, phi_norm: np.ndarray, mask: np.ndarray,
                   W: np.ndarray, delta_eff: float, lam: float) -> float:
    """Fraction of ``mask`` rows whose top-2 margin beats the sketch bound.

    ``margin(x) > 2 (Delta_eff/lambda) max_c ||w_c|| ||phi(x)||`` certifies that
    the exact and sketched ridge scores order the top two classes identically.
    """
    scores = np.asarray(scores, dtype=np.float64)
    phi_norm = np.asarray(phi_norm, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    assert scores.ndim == 2 and scores.shape[0] == phi_norm.size
    assert scores.shape[0] == mask.size and scores.shape[1] >= 2
    assert lam > 0.0 and delta_eff >= 0.0
    top2 = np.partition(scores, -2, axis=1)[:, -2:]
    margin = top2.max(axis=1) - top2.min(axis=1)
    max_w = float(np.linalg.norm(np.asarray(W, dtype=np.float64), axis=0).max())
    bound = 2.0 * (float(delta_eff) / float(lam)) * max_w * phi_norm
    assert margin.shape == bound.shape
    if not mask.any():
        return float("nan")
    return float(np.mean(margin[mask] > bound[mask]))


# --------------------------------------------------------------------------- #
# DIAGNOSTIC lambda sweep (oracle; never a selection rule)
# --------------------------------------------------------------------------- #
def sweep_task(mem: SketchLiftRidge, variant: str, prep: dict, *,
               task: int, n_seen: int, test_phi: list, test_idx: list,
               seen_ids, y_test, grid, g_scores_t=None,
               rule: str = "R3", w: float = 0.75,
               col_perm=None) -> dict:
    """Accuracy of one sketch arm at *every* lambda of ``grid`` (diagnostic).

    For each lambda the weights of the retained state are re-solved
    (:meth:`SketchLiftRidge.weights_at`) and the test rows of every class seen
    so far are scored, so the returned rows are the full row ``a[t, s]`` of the
    TSCIL accuracy matrix at task ``t`` for that lambda: ``r_only`` (rule R0b)
    and ``fused`` (the fusion rule on the branch-G scores ``g_scores_t``, NaN
    when they are not supplied).  This is an oracle measurement: it re-solves
    the *same* state at every lambda and changes nothing (no state, no rule).

    ``S = Phi W`` has its columns in the *arrival* order of the seen classes
    (``C`` is ``Phi^T Y`` on the one-hot arrival labels), so ``col_perm``
    (``argsort(arrival class ids)``, as ``run_arms`` applies to every arm's
    scores) must be given to align the columns with ``seen_ids`` (ascending
    class ids) and with the branch-G scores, exactly as the pipeline does.
    """
    grid = np.asarray(grid, dtype=np.float64)
    assert grid.ndim == 1 and grid.size > 0 and (grid > 0.0).all()
    assert 0 <= int(task) and int(n_seen) >= 2
    seen_ids = np.asarray(seen_ids, dtype=np.int64)
    y_test = np.asarray(y_test, dtype=np.int64)
    assert seen_ids.size == int(n_seen)
    if col_perm is not None:
        col_perm = np.asarray(col_perm, dtype=np.int64)
        assert col_perm.size == int(n_seen)
    g_t = None if g_scores_t is None else np.asarray(g_scores_t,
                                                     dtype=np.float64)
    if g_t is not None:
        assert g_t.ndim == 2 and g_t.shape[1] == int(n_seen), g_t.shape
    r_only: list[list[float]] = []
    fused: list[list[float]] = []
    for lam in grid:
        W = mem.weights_at(variant, prep, float(lam))
        Wt = torch.from_numpy(np.ascontiguousarray(
            W, dtype=np.float32)).to(mem.device)
        row_r: list[float] = []
        row_f: list[float] = []
        for s in range(int(task) + 1):
            idx = np.asarray(test_idx[s], dtype=np.int64)
            S = (test_phi[s] @ Wt).double().cpu().numpy()
            if col_perm is not None:            # arrival -> ascending class id
                S = np.ascontiguousarray(S[:, col_perm])
            assert S.shape == (idx.size, int(n_seen)), (S.shape, idx.size)
            pred = seen_ids[np.argmax(S, axis=1)]
            row_r.append(float(np.mean(pred == y_test[idx]) * 100.0))
            if g_t is None:
                row_f.append(float("nan"))
            else:
                fs = rules.fuse(rule, g_t[idx], S, w=w)
                pf = seen_ids[np.argmax(fs, axis=1)]
                row_f.append(float(np.mean(pf == y_test[idx]) * 100.0))
        r_only.append(row_r)
        fused.append(row_f)
        del W, Wt
    alpha = 0.0 if variant == "fd" else 0.5 * float(prep["delta"])
    return {
        "task": int(task) + 1, "n_seen": int(n_seen),
        "lambda_grid": [float(v) for v in grid],
        "r_only": r_only, "fused": fused,
        "delta": float(prep["delta"]),
        "delta_eff": float(alpha if variant == "rfd" else prep["delta"]),
        "trace_T": float(prep["trace_T"]),
        "n_samples": int(prep["n_samples"]), "rank": int(prep["rank"]),
    }


def _acc_matrix(rows: list[dict], variant: str, idx: int) -> np.ndarray:
    """TSCIL accuracy matrix of one lambda index (NaN above the diagonal)."""
    T = len(rows)
    a = np.full((T, T), np.nan, dtype=np.float64)
    for t in range(T):
        vals = np.asarray(rows[t][variant][idx], dtype=np.float64)
        assert vals.size == t + 1, (vals.size, t + 1)
        a[t, :t + 1] = vals
    return a


def _summary_metrics(a: np.ndarray, test_sizes, T: int | None = None) -> dict:
    """``x17_gmm_incr.summarize`` algebra on a (possibly sparse) matrix."""
    T = a.shape[0] if T is None else int(T)
    assert a.shape == (T, T)
    n = np.asarray(test_sizes, dtype=np.float64)[:T]
    assert n.size == T
    pooled = np.array([np.sum(n[:t + 1] * a[t, :t + 1]) / np.sum(n[:t + 1])
                       for t in range(T)])
    best = np.array([np.nanmax(a[t:, t]) for t in range(T)])
    return {"A_T": float(np.mean(a[T - 1])),
            "avg_inc": float(np.mean(pooled)),
            "forgetting": float(np.mean(best - a[T - 1])),
            "pooled_steps": [float(v) for v in pooled],
            "per_task_final": [float(v) for v in a[T - 1]]}


def sweep_summary(rows: list[dict], test_sizes, rule: str = "R3") -> dict:
    """ORACLE / DIAGNOSTIC analysis of a lambda sweep (never a rule).

    For each head (``r_only`` / ``fused``) reports

    * ``gcv``: the GCV-chosen lambda per task and the A_T it reaches;
    * ``best_fixed``: the single lambda (same for every task) maximising the
      final A_T, with its lambda and full metrics;
    * ``per_task_pooled_oracle``: per task, the lambda maximising that task's
      pooled accuracy over the classes seen so far, then ``A_T`` from the last
      task's row at that task's choice;
    * ``per_task_newclass_oracle``: per task, the lambda maximising accuracy on
      the classes *introduced* at that task (the incremental criterion);
    * ``final_curve``: final A_T of every lambda (the shape of the question);
    * ``bound``: Delta/lambda and the spectral bound ``Delta_eff >= ||G - G_hat||
      _2`` relative to ``trace(G)`` at the final task.

    Every number is an oracle quantity computed from the test rows; none of it
    may be used as a lambda rule.
    """
    T = len(rows)
    assert T > 0
    grid = np.asarray(rows[0]["lambda_grid"], dtype=np.float64)
    assert all(np.allclose(r["lambda_grid"], grid) for r in rows), "grid"
    test_sizes = np.asarray(test_sizes, dtype=np.float64)[:T]
    assert test_sizes.size == T and (test_sizes > 0).all()
    out: dict = {"label": "ORACLE / DIAGNOSTIC (never a selection rule)",
                 "rule": str(rule), "lambda_grid": [float(v) for v in grid],
                 "gcv_lambda_per_task": [float(r["gcv_lambda"]) for r in rows],
                 "heads": {}}
    for variant in ("r_only", "fused"):
        mats = [_acc_matrix(rows, variant, j) for j in range(grid.size)]
        curve = [float(_summary_metrics(mats[j], test_sizes)["A_T"])
                 for j in range(grid.size)]
        j_fix = int(np.argmax(curve))
        fixed = {"lambda": float(grid[j_fix]),
                 **_summary_metrics(mats[j_fix], test_sizes)}
        n = test_sizes
        pooled = np.array([[float(np.sum(n[:t + 1] * mats[j][t, :t + 1])
                                  / np.sum(n[:t + 1])) for t in range(T)]
                           for j in range(grid.size)])
        j_pool = np.argmax(pooled, axis=0)
        a_pool = np.full((T, T), np.nan, dtype=np.float64)
        for t in range(T):
            a_pool[t, :t + 1] = mats[j_pool[t]][t, :t + 1]
        new = np.array([[float(mats[j][t, t]) for t in range(T)]
                        for j in range(grid.size)])
        j_new = np.argmax(new, axis=0)
        a_new = np.full((T, T), np.nan, dtype=np.float64)
        for t in range(T):
            a_new[t, :t + 1] = mats[j_new[t]][t, :t + 1]
        out["heads"][variant] = {
            "final_curve": curve,
            "best_fixed": fixed,
            "per_task_pooled_oracle": {
                "lambda_per_task": [float(grid[j]) for j in j_pool],
                **_summary_metrics(a_pool, test_sizes)},
            "per_task_newclass_oracle": {
                "lambda_per_task": [float(grid[j]) for j in j_new],
                **_summary_metrics(a_new, test_sizes)},
        }
    delta = float(rows[-1]["delta"])
    deff = float(rows[-1]["delta_eff"])
    tr = float(rows[-1]["trace_T"])
    lam_fix = out["heads"]["fused"]["best_fixed"]["lambda"]
    bound = {"delta_final": delta, "delta_eff_final": deff,
             "trace_G_final": tr,
             "delta_eff_over_trace_G": (deff / tr if tr > 0.0 else None),
             "lambda_best_fixed": lam_fix,
             "delta_eff_over_lambda_best_fixed": (deff / lam_fix
                                                  if lam_fix > 0.0 else None),
             "delta_eff_over_lambda_per_task": [
                 float(rows[t]["delta_eff"] / rows[t]["gcv_lambda"])
                 for t in range(T)],
             "delta_over_trace_G_per_task": [
                 float(rows[t]["delta"] / rows[t]["trace_T"])
                 if rows[t]["trace_T"] > 0.0 else None for t in range(T)]}
    out["bound"] = bound
    return out


# --------------------------------------------------------------------------- #
# one run: exact arm + every sketch arm from one feature pass
# --------------------------------------------------------------------------- #
def _arm_key(variant: str, l: int) -> str:
    return f"{variant}{int(l)}"


def run_arms(feats: dict, dataset: str, order: int, seed: int, m: int,
             ls, device: str = "cpu", variants=VARIANTS,
             with_exact: bool = True, verbose: bool = True,
             erase_past_rows: bool = True, grid=GCV_GRID,
             lambda_sweep: bool = False, sweep_g_scores=None,
             sweep_rule: str = "R3", sweep_w: float = 0.75) -> dict:
    """Branch-R run of every Gram representation on one lifted pass.

    ``feats`` is ``src.x26_br.features`` (the F2 blocks and the task-0-fitted
    standardiser / MiniRocket parameters).  Task t's lifted block is computed
    once and folded into the exact arm and into every sketch state; the rows
    are zeroed afterwards (as ``src.n5_primal.run_br_primal`` does).

    ``lambda_sweep`` (diagnostic, task N8-DIAG) additionally records, per task
    and per sketch arm, the R-only and fused accuracy at every lambda of
    ``grid`` (:func:`sweep_task`); ``sweep_g_scores`` are the branch-G scores
    per task (needed for the fused rows).  The state and the GCV rule are
    untouched.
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

    ls = [int(v) for v in ls]
    variants = tuple(str(v) for v in variants)
    assert ls and all(v in VARIANTS for v in variants)
    sweep_grid = np.asarray(grid, dtype=np.float64).reshape(-1)
    assert not lambda_sweep or (sweep_grid.size > 0
                                and (sweep_grid > 0.0).all())

    ex = None
    if with_exact:
        ex = ExactArm(d_raw, n_classes, int(m), int(seed), grid=xh.GCV_GRID,
                      device=device)
    # one lift matrix for every arm (the exact arm's own R when it is present:
    # identical values, and the nine copies of a (d_raw x M) fp32 matrix are
    # what makes an M = 40k GPU run impossible)
    R_shared = None if ex is None else ex.R
    mems = {}
    for l in ls:
        for v in variants:
            mem = SketchLiftRidge(d_raw, n_classes, int(m), int(seed), l,
                                  grid=xh.GCV_GRID, device=device,
                                  R=R_shared)
            if R_shared is None:
                R_shared = mem.R
            assert mem.R is R_shared
            mems[_arm_key(v, l)] = mem
    assert R_shared is not None
    lifter = ex if ex is not None else next(iter(mems.values()))
    test_phi = [lifter.lift(Z_tst[test_idx[t]]) for t in range(T)]
    del Z_tst
    phi_norm = np.zeros(n_test, dtype=np.float64)
    for t in range(T):
        phi_norm[test_idx[t]] = np.linalg.norm(
            test_phi[t].double().cpu().numpy(), axis=1)

    keys = list(mems)

    def _empty(variant: str, l):
        return {"arm": ("exact" if variant == "exact" else "sketch"),
                "variant": variant, "l": (None if l is None else int(l)),
                "scores": [None] * T, "lambdas": [], "delta": [],
                "delta_eff": [], "w_fro": [], "max_w_col": [],
                "certified_rate": [], "agreement_with_exact": [],
                "n_shrinks": [], "lossless": [], "gcv_diags": [],
                "per_task": [], "lambda_sweep": []}

    arms = {}
    if ex is not None:
        arms["exact"] = _empty("exact", None)
    for l in ls:
        for v in variants:
            arms[_arm_key(v, l)] = _empty(v, l)
    arm_order = list(arms)
    seen_steps: list[list[int]] = []

    tau = None
    t0 = time.perf_counter()
    for t in range(T):
        Zt = Z_fit[fit_idx[t]]
        lab = labels_fit[t]
        n_seen_t = int(sp["n_seen"][t])
        Phi = lifter.lift(Zt)                 # the single feature pass block
        for k in keys:                        # sketch states (share the block)
            mems[k].add_task(Zt, lab, n_seen_t, phi=Phi)
        rows = None
        if ex is not None:                    # exact arm, same block
            ex.pending_phi = Phi
            rows = ex.add_task(Zt, lab, n_seen_t, return_rows=(t == 0))
        if erase_past_rows:
            Z_fit[fit_idx[t]] = 0.0

        # ---- solves: exact first, then the sketches (one SVD per l) ------ #
        order_ids = np.asarray(flat_ids[:n_seen_t], dtype=np.int64)
        perm = np.argsort(order_ids, kind="stable")
        seen_ids = order_ids[perm]
        g_t = None
        if lambda_sweep and sweep_g_scores is not None:
            g_t = np.asarray(sweep_g_scores[t], dtype=np.float64)
            assert g_t.shape[1] == n_seen_t, g_t.shape
        solved = {}
        if ex is not None:
            lam, W, diag = ex.solve()
            diag = dict(diag)
            diag["w_fro"] = float(np.linalg.norm(W))
            diag["max_w_col"] = float(np.linalg.norm(W, axis=0).max())
            solved["exact"] = (lam, W, diag)
        for l in ls:
            first = _arm_key(variants[0], l)
            prep = mems[first].prepare()
            for v in variants:
                k = _arm_key(v, l)
                lam, W, diag = mems[k].solve(v, prep=prep)
                solved[k] = (lam, W, diag)
            if lambda_sweep:                  # diagnostic: re-solve per lambda
                for v in variants:
                    k = _arm_key(v, l)
                    srow = sweep_task(mems[k], v, prep, task=t,
                                      n_seen=n_seen_t, test_phi=test_phi,
                                      test_idx=test_idx, seen_ids=seen_ids,
                                      y_test=y_te, grid=sweep_grid,
                                      g_scores_t=g_t, rule=sweep_rule,
                                      w=sweep_w, col_perm=perm)
                    srow["gcv_lambda"] = float(solved[k][0])
                    arms[k]["lambda_sweep"].append(srow)
                if verbose:
                    print(f"[n8-sweep] {dataset} o{order} s{seed} t{t + 1}/{T}"
                          f" l={l}: {len(sweep_grid)} lambdas x "
                          f"{len(variants)} variants done "
                          f"[{time.perf_counter() - t0:.0f}s]", flush=True)
            del prep

        # ---- scores of every arm at this step (one stacked product) ------ #
        Wcat = np.concatenate(
            [solved[k][1].astype(np.float32) for k in arm_order], axis=1)
        Wf = torch.from_numpy(np.ascontiguousarray(Wcat)).to(device)
        n_arm = len(arm_order)
        S_arr = np.zeros((n_test, n_seen_t * n_arm), dtype=np.float64)
        for s in range(t + 1):
            sc = (test_phi[s] @ Wf).double().cpu().numpy()
            S_arr[test_idx[s], :] = sc
        del Wf, Wcat
        for a, k in enumerate(arm_order):
            S = np.ascontiguousarray(
                S_arr[:, a * n_seen_t:(a + 1) * n_seen_t][:, perm])
            arms[k]["scores"][t] = S
        del S_arr
        if t == 0 and rows is not None:       # tau, as n5_primal
            fit0 = (rows @ torch.from_numpy(np.ascontiguousarray(
                solved["exact"][1].astype(np.float32))).to(device)
                ).double().cpu().numpy()
            tau = float(np.std(fit0))
            assert tau > 0.0 and np.isfinite(tau)
            del fit0
        del rows

        # ---- per-task records ------------------------------------------- #
        seen_ids = order_ids[perm]
        seen_steps.append([int(c) for c in seen_ids])
        mask = np.isin(y_te, seen_ids)
        assert mask.any()
        exact_pred = None
        if "exact" in solved:
            exact_pred = seen_ids[np.argmax(arms["exact"]["scores"][t],
                                            axis=1)]
        for k in arm_order:
            lam, W, diag = solved[k]
            rec = arms[k]
            rec["lambdas"].append(float(lam))
            rec["gcv_diags"].append(dict(diag))
            row = {"task": t + 1, "n_seen": int(n_seen_t),
                   "lambda": float(lam),
                   "delta": float(diag.get("delta", 0.0)),
                   "delta_eff": float(diag.get("delta_eff", 0.0))}
            if k == "exact":
                # the reference arm is exact by construction
                row.update({"w_fro": float(diag.get("w_fro", float("nan"))),
                            "max_w_col": float(diag.get("max_w_col",
                                                        float("nan"))),
                            "certified_rate": 1.0,
                            "agreement_with_exact": 1.0,
                            "n_shrinks": 0, "lossless": True})
                rec["delta"].append(0.0)
                rec["delta_eff"].append(0.0)
                rec["w_fro"].append(row["w_fro"])
                rec["max_w_col"].append(row["max_w_col"])
                rec["certified_rate"].append(1.0)
                rec["agreement_with_exact"].append(1.0)
                rec["n_shrinks"].append(0)
                rec["lossless"].append(True)
                rec["per_task"].append(row)
                continue
            S = arms[k]["scores"][t]
            pred = seen_ids[np.argmax(S, axis=1)]
            cert = certified_rate(S, phi_norm, mask, W, diag["delta_eff"], lam)
            agree = (float("nan") if exact_pred is None
                     else float(np.mean(pred[mask] == exact_pred[mask])))
            row.update({"w_fro": float(diag["w_fro"]),
                        "max_w_col": float(diag["max_w_col"]),
                        "certified_rate": cert,
                        "agreement_with_exact": agree,
                        "n_shrinks": int(diag["n_shrinks"]),
                        "lossless": bool(diag["lossless"]),
                        "rank": int(diag["rank"]),
                        "rss0_mode": str(diag["rss0_mode"]),
                        # full-space GCV bookkeeping (review r2 BLOCKER-1)
                        "n_gcv": int(diag["n"]),
                        "k_perp": int(diag["k_perp"]),
                        "a": float(diag["a"]),
                        "t_perp": float(diag["t_perp"]),
                        "rss0_raw": float(diag["rss0_raw"]),
                        "predicted_classes": int(np.unique(pred[mask]).size)})
            rec["delta"].append(float(mems[k].Delta))
            rec["delta_eff"].append(float(diag["delta_eff"]))
            rec["w_fro"].append(float(diag["w_fro"]))
            rec["max_w_col"].append(float(diag["max_w_col"]))
            rec["n_shrinks"].append(int(diag["n_shrinks"]))
            rec["lossless"].append(bool(diag["lossless"]))
            rec["certified_rate"].append(cert)
            rec["agreement_with_exact"].append(agree)
            rec["per_task"].append(row)
        if verbose:
            msg = ", ".join(
                f"{k}:lam={solved[k][0]:.3g}"
                + ("" if k == "exact" else
                   f",D={arms[k]['delta'][-1]:.3g}")
                for k in arm_order)
            print(f"[n8-br] {dataset} o{order} s{seed} t{t + 1}/{T} "
                  f"n={int(sp['n_seen'][t])} ({msg}) "
                  f"[{time.perf_counter() - t0:.0f}s]", flush=True)

    assert all(s is not None for rec in arms.values()
               for s in rec["scores"])
    if erase_past_rows:
        assert not np.any(Z_fit[np.concatenate(fit_idx)]), \
            "pre-lift rows of a past task were not erased"
    del test_phi

    # ---- memory of every arm ------------------------------------------- #
    mem_args = dict(m=m, n_classes=n_classes, d_raw=d_raw,
                    params=feats["params"], mean=feats["mean"],
                    std=feats["std"])
    for k in arm_order:
        if k == "exact":
            continue
        arms[k]["memory"] = memory_accounting_sketch(l=int(mems[k].l),
                                                     **mem_args)
        arms[k]["state_bytes"] = int(mems[k].state_bytes())
        arms[k]["retained_mib"] = float(arms[k]["memory"]["mib_state_R"])
        arms[k]["state_mib_dense"] = float(mems[k].state_mib_dense())
        arms[k]["sec"] = dict(mems[k].sec)
        arms[k]["lambdas"] = [float(v) for v in mems[k].lambdas]

    return {
        "branch": "B-R", "dataset": str(dataset), "order": int(order),
        "seed": int(seed), "m": int(m), "ls": ls, "variants": list(variants),
        "device": str(device), "feature": "F2", "d_raw": d_raw,
        "n_classes": n_classes, "n_tasks": T,
        "n_fit": int(sum(f.size for f in fit_idx)), "n_tst": n_test,
        "n_task0_fit": int(fit_idx[0].size),
        "tasks": [[int(c) for c in t] for t in tasks],
        "class_order": [int(c) for c in flat_ids],
        "seen_steps": seen_steps,
        "y_test": y_te, "tau": tau, "arms": arms,
        "cache_hit": bool(feats["cache_hit"]),
        "time_feat_sec": float(feats["sec_feat"]),
        "time_head_sec": float(time.perf_counter() - t0),
        "time_sec": float(time.perf_counter() - t_all),
    }
