"""Spec x25_wisdm Stage 1 heads: exact recursive ridge on ReLU lifts.

H1  one lift, M = 20 000          (the x9 reference head on the F block)
H2  K independent lifts of width M (K = 4, 8), each carrying its own exact
    recursive ridge and its own per-task GCV lambda; class logits averaged
H3  one lift, M = 40 000

Per member the head is the x9 method on the member's own lift
``phi(x) = [relu(z R_k), 1]`` (``z`` = task-0-standardised feature block, R_k
seeded, N(0, 1/d), ``src.x2_probe.random_projection``):

    G = sum_i phi_i phi_i^T   (d' x d', d' = M + 1, fp32, the retained state)
    C = sum_i phi_i y_i^T     (columns appended per task, label expansion)

and after every task the lambda is re-selected by exact GCV from the fit
statistics only (logspace(-3, 7, 41), ``src.x9_gcv`` formulas), then the ridge
is solved and earlier tasks are re-evaluated with the new weights.  Because the
solve is the exact joint ridge on all data seen so far at that lambda, no
parameter overwriting happens: forgetting can only come from the functional
(lift) capacity, not from the lambda schedule.

Computation route.  For every config here the cumulative number of fit rows
stays below d' (WISDM: at most ~14.5k rows vs d' >= 20 001), so the nonzero
spectrum of G equals that of the n x n dual Gram ``K = Phi Phi^T``.  GCV and the
weights are therefore computed from K (``src.x9_gcv._curves_from_spectrum`` is
imported for the stable RSS/df algebra) with a float32 GPU eigensolve, and the
d' x d' state G is nevertheless accumulated exactly as specified, in float32,
one task block per update:

    G += Phi_t^T Phi_t   (GPU float32) -> CPU float32 state

so the retained state is ``K (M+1)^2 * 4`` bytes and membership in the
recursive/joint equality test is checked against a float64 joint solve
(tests/test_x25.py).  No optimizer, no autograd, no gradient step anywhere.

The per-task solve in float64: ``W = Phi^T V (V^T Y) / (s + lambda)``.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from src import x2_probe as x2
from src import x6_incremental as x6
from src import x9_gcv as x9

GCV_GRID = x9.GCV_GRID
LIFT_M = 20_000
LIFT_M_WIDE = 40_000
HEAD_SPECS = {
    "H1": {"k": 1, "m": LIFT_M},
    "H2K4": {"k": 4, "m": LIFT_M},
    "H2K8": {"k": 8, "m": LIFT_M},
    "H3": {"k": 1, "m": LIFT_M_WIDE},
}
HEADS = tuple(HEAD_SPECS)
LIFT_CHUNK = 2048
W_CHUNK = 2048


def one_hot(labels: np.ndarray, n_seen: int) -> np.ndarray:
    return x6.one_hot(labels, n_seen)


def gcv_curves_gv(S, Gv, n: int, grid, device="cpu") -> dict:
    r"""Exact GCV from the dual spectrum in its eigenvalue-free form.

    With ``K = Phi Phi^T = V diag(s) V^T``, ``Gv = V^T Y`` and ``s >= 0`` the
    x9 formulas (:func:`src.x9_gcv._curves_from_spectrum`) are

        RSS(lam) = RSS_0 + sum_k Gv_k^2 lam^2 / (s_k + lam)^2,
        RSS_0    = n - sum_k Gv_k^2,
        n-df(lam)= (n - rank) + sum_k lam / (s_k + lam),
        GCV(lam) = n RSS(lam) / (n-df(lam))^2,

    because ``B_ik^2 / s_i = Gv_ik^2``.  Written this way no division by ``s``
    appears, so numerical null directions (``s = 0`` from an exactly deficient
    lift, or fp32 eigensolver noise clamped to 0) contribute their exact limits
    ``Gv^2`` to RSS and ``1`` to ``n - df`` -- i.e. the rank term -- instead of
    needing a relative eigenvalue cut whose choice biases the selected lambda.
    ``Gv`` carries ``sum_k Gv_k^2 = ||Y||_F^2 = n`` when ``Y`` lies in the span.
    """
    import torch as _t

    grid = np.asarray(grid, dtype=np.float64).reshape(-1)
    assert grid.size > 0 and (grid > 0).all() and n > 1
    S = (S.double() if _t.is_tensor(S)
         else _t.as_tensor(np.array(S, dtype=np.float64, copy=True)))
    Gv = (Gv.double() if _t.is_tensor(Gv)
          else _t.as_tensor(np.array(Gv, dtype=np.float64, copy=True)))
    dev = _t.device(device) if str(device) != "cpu" else _t.device("cpu")
    S = S.to(dev)
    Gv = Gv.to(dev)
    assert S.ndim == 1 and Gv.shape[0] == S.numel() and S.min() >= 0.0
    Gv2 = Gv * Gv
    rss0 = max(float(n) - float(Gv2.sum()), 0.0)
    lams = _t.as_tensor(grid, dtype=_t.float64, device=dev)
    inv = 1.0 / (S.unsqueeze(0) + lams.unsqueeze(1))       # (G, n)
    damp = (lams.unsqueeze(1) * inv).unsqueeze(-1)        # (G, n, 1)
    rss = rss0 + (Gv2.unsqueeze(0) * damp ** 2).sum(dim=(1, 2))
    gap = (lams.unsqueeze(1) * inv).sum(1)
    rss = rss.cpu().numpy()
    gap = gap.cpu().numpy()
    assert np.isfinite(rss).all() and (rss >= 0.0).all()
    assert np.isfinite(gap).all() and (gap > 0.0).all()
    df = float(n) - gap
    gcv = float(n) * rss / gap ** 2
    assert np.isfinite(gcv).all()
    return {"rss": rss, "df": df, "gcv": gcv, "rss0": float(rss0)}


def lift_seed(seed: int, member: int) -> int:
    """Member 0 reuses the single-lift seed, so H1 == member 0 of H2/H3."""
    return int(seed) + int(member)


class MemberLiftRidge:
    """One exact-recursive-ridge member over its own fixed ReLU lift."""

    def __init__(self, in_dim: int, n_classes: int, m: int, seed: int,
                 n_fit_max: int, grid=GCV_GRID, device="cpu",
                 eigh_dtype=torch.float32, gram_dtype=torch.float32):
        assert in_dim > 0 and n_classes > 0 and m > 0 and n_fit_max > 0
        assert n_fit_max < 2 ** 31
        self.in_dim = int(in_dim)
        self.n_classes = int(n_classes)
        self.m = int(m)
        self.seed = int(seed)
        self.d = self.m + 1
        self.grid = np.asarray(grid, dtype=np.float64)
        self.device = torch.device(device)
        self.eigh_dtype = eigh_dtype
        self.gram_dtype = gram_dtype
        R = x2.random_projection(self.in_dim, self.m, self.seed)
        self.R = torch.from_numpy(R.astype(np.float32)).to(self.device)
        del R
        self.phi = torch.zeros((int(n_fit_max), self.d), dtype=torch.float32,
                              device=self.device)
        self.labels = np.zeros(int(n_fit_max), dtype=np.int64)
        self.G = np.zeros((self.d, self.d), dtype=np.float32)   # CPU state
        self.n_samples = 0
        self.n_seen = 0
        self.lambdas: list[float] = []
        self.gcv_diags: list[dict] = []
        self.sec = {"lift": 0.0, "gram": 0.0, "solve": 0.0}

    # ---- features ------------------------------------------------------- #
    def lift(self, Z: np.ndarray) -> torch.Tensor:
        """``[relu(z R), 1]`` float32 on the device."""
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

    def lift_into(self, Z: np.ndarray, start: int) -> int:
        """Lift rows into the pre-allocated fit buffer; returns the end row."""
        start = int(start)
        end = start + int(Z.shape[0])
        assert 0 <= start < end <= self.phi.shape[0], (start, end)
        t0 = time.perf_counter()
        self.phi[start:end] = self.lift(Z)
        self.sec["lift"] += time.perf_counter() - t0
        return end

    def free_projection(self) -> None:
        """Drop the projection matrix once every row of this member is lifted."""
        self.R = torch.zeros((0, 0), dtype=torch.float32, device=self.device)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    # ---- incremental state --------------------------------------------- #
    def add_task(self, start: int, end: int, labels: np.ndarray,
                 n_seen_after: int) -> None:
        """Accumulate one task's rows into the fp32 Gram G and record labels."""
        start, end = int(start), int(end)
        labels = np.asarray(labels, dtype=np.int64).reshape(-1)
        assert 0 <= start < end <= self.phi.shape[0]
        assert labels.shape == (end - start,), (labels.shape, end - start)
        n_seen_after = int(n_seen_after)
        assert n_seen_after >= self.n_seen
        assert labels.min() >= 0 and labels.max() < n_seen_after
        t0 = time.perf_counter()
        block = self.phi[start:end]
        self.G += (block.T @ block).cpu().numpy()
        self.labels[start:end] = labels
        self.sec["gram"] += time.perf_counter() - t0
        self.n_samples = end
        self.n_seen = n_seen_after

    def labels_seen(self) -> np.ndarray:
        return self.labels[:self.n_samples]

    # ---- GCV + solve (dual route) --------------------------------------- #
    def solve(self, grid=None) -> tuple[float, np.ndarray, dict]:
        """Choose lambda by exact GCV, return float64 weights (d' x n_seen)."""
        grid = self.grid if grid is None else np.asarray(grid, dtype=np.float64)
        n = int(self.n_samples)
        assert n > 1 and self.n_seen > 0
        t0 = time.perf_counter()
        Phi = self.phi[:n]
        if self.gram_dtype == torch.float64:
            Kd = Phi.double() @ Phi.double().T
            K = Kd
        else:
            K = Phi @ Phi.T
            Kd = K.to(self.eigh_dtype)
        S, U = torch.linalg.eigh(Kd)
        S = S.clamp(min=0.0)
        assert float(S.max()) > 0.0
        Y = torch.from_numpy(one_hot(self.labels_seen(), self.n_seen)).to(
            self.device)
        Gv = U.double().T @ Y                      # V^T Y
        Sd = S.double()
        curves = gcv_curves_gv(Sd, Gv, n, grid, device=self.device)
        idx = int(np.argmin(curves["gcv"]))
        lam = float(grid[idx])
        coef = U.double() @ (Gv / (Sd + lam).unsqueeze(1))
        W = torch.zeros((self.d, self.n_seen), dtype=torch.float64,
                        device=self.device)
        for i0 in range(0, n, W_CHUNK):
            i1 = min(i0 + W_CHUNK, n)
            W += Phi[i0:i1].double().T @ coef[i0:i1]
        diag = {
            "lambda": lam, "lambda_idx": idx,
            "gcv_min": float(curves["gcv"][idx]),
            "rss": float(curves["rss"][idx]), "df": float(curves["df"][idx]),
            "n": n, "n_seen": int(self.n_seen),
            "rank": int((Sd > 0).sum()),
            "estimator": "dual_gv",
            "eigh_dtype": str(self.eigh_dtype).split(".")[-1],
            "gram_dtype": str(self.gram_dtype).split(".")[-1],
            "K_solve_mib": float(K.numel() * K.element_size() / 2 ** 20),
        }
        self.sec["solve"] += time.perf_counter() - t0
        self.lambdas.append(lam)
        self.gcv_diags.append(diag)
        assert np.isfinite(W.cpu().numpy()).all()
        return lam, W.cpu().numpy(), diag

    # ---- joint (non-incremental) reference for the equality test -------- #
    def C_matrix(self, n_seen: int) -> np.ndarray:
        """``C = Phi^T Y`` in float64 (test / diagnostics only)."""
        n = int(self.n_samples)
        Y = torch.from_numpy(one_hot(self.labels_seen(), int(n_seen))).to(
            self.device)
        C = torch.zeros((self.d, int(n_seen)), dtype=torch.float64,
                        device=self.device)
        for i0 in range(0, n, W_CHUNK):
            i1 = min(i0 + W_CHUNK, n)
            C += self.phi[i0:i1].double().T @ Y[i0:i1]
        return C.cpu().numpy()

    def primal_weights(self, lam: float, n_seen: int | None = None) -> np.ndarray:
        """``(G + lam I)^-1 C`` in float64 from the fp32-accumulated state."""
        n_seen = self.n_seen if n_seen is None else int(n_seen)
        G = np.asarray(self.G, dtype=np.float64)
        C = self.C_matrix(n_seen)
        A = G + float(lam) * np.eye(self.d, dtype=np.float64)
        return np.linalg.solve(A, C)

    def state_bytes(self) -> int:
        return int(self.d * self.d * 4)


def joint_primal_state(Phi: np.ndarray, labels: np.ndarray,
                       n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    """Float64 joint ``(G, C)`` of a stacked lifted block (no task split)."""
    Phi = np.asarray(Phi, dtype=np.float64)
    Y = one_hot(labels, int(n_classes))
    G = Phi.T @ Phi
    C = Phi.T @ Y
    assert G.shape == (Phi.shape[1], Phi.shape[1])
    assert C.shape == (Phi.shape[1], int(n_classes))
    return G, C


def primal_solve(G: np.ndarray, C: np.ndarray, lam: float) -> np.ndarray:
    A = np.asarray(G, dtype=np.float64) + float(lam) * np.eye(len(G))
    return np.linalg.solve(A, np.asarray(C, dtype=np.float64))


class EnsembleLiftRidge:
    """K independent members; class logits averaged (spec H2)."""

    def __init__(self, in_dim: int, n_classes: int, m: int, k: int, seed: int,
                 n_fit_max: int, grid=GCV_GRID, device="cpu",
                 eigh_dtype=torch.float32, gram_dtype=torch.float32):
        assert k >= 1
        self.k = int(k)
        self.m = int(m)
        self.d = int(m) + 1
        self.in_dim = int(in_dim)
        self.n_classes = int(n_classes)
        self.n_fit_max = int(n_fit_max)
        self.grid = grid
        self.device = torch.device(device)
        self.eigh_dtype = eigh_dtype
        self.gram_dtype = gram_dtype
        self.seeds = [lift_seed(seed, j) for j in range(self.k)]

    def make_member(self, j: int) -> MemberLiftRidge:
        """One member, allocated on demand (members are processed one at a time)."""
        assert 0 <= int(j) < self.k
        return MemberLiftRidge(self.in_dim, self.n_classes, self.m,
                               self.seeds[int(j)], self.n_fit_max,
                               grid=self.grid, device=self.device,
                               eigh_dtype=self.eigh_dtype,
                               gram_dtype=self.gram_dtype)

    def state_mib(self) -> float:
        """Deployment state: K fp32 Grams of (M+1)^2 entries (spec x25)."""
        return self.k * (self.m + 1) ** 2 * 4 / 2 ** 20

    def project_mib(self) -> float:
        return self.k * self.in_dim * self.m * 4 / 2 ** 20

    def run(self, Z_fit: np.ndarray, fit_idx, labels_fit, Z_test: np.ndarray,
            test_idx, labels_test, n_seen, verbose: bool = True) -> dict:
        """Feed tasks in order to every member; average logits per task step.

        ``fit_idx`` / ``test_idx`` are row-index lists into ``Z_fit`` /
        ``Z_test``; ``labels_fit`` / ``labels_test`` are the global class
        positions (arrival order) of those rows.
        """
        T = len(n_seen)
        assert len(fit_idx) == len(labels_fit) == T
        assert len(test_idx) == len(labels_test) == T
        n_test_cum = np.cumsum([len(g) for g in test_idx])
        assert int(sum(len(f) for f in fit_idx)) == self.n_fit_max
        test_labels = np.concatenate([np.asarray(g, dtype=np.int64)
                                      for g in labels_test])
        # logits accumulated over members, per task step (float64 CPU)
        ens = [np.zeros((int(n_test_cum[t]), int(n_seen[t])), dtype=np.float64)
               for t in range(T)]
        lambdas: list[list[float]] = []
        self.gcv_diags: list[list[dict]] = []
        sec_acc: list[dict] = []
        t0 = time.perf_counter()
        ranges: list[tuple[int, int]] = []
        start = 0
        for t in range(T):
            ranges.append((start, start + int(len(fit_idx[t]))))
            start += int(len(fit_idx[t]))
        for j in range(self.k):
            mem = self.make_member(j)
            # 1. lift this member's rows up front, then drop its projection
            #    matrix: the d' x d' Gram block of step 2 is the peak allocation
            for t in range(T):
                a, b = ranges[t]
                end = mem.lift_into(Z_fit[fit_idx[t]], a)
                assert end == b
            test_phi: list[torch.Tensor] = [
                mem.lift(Z_test[test_idx[t]]) for t in range(T)]
            mem.free_projection()
            lams_j: list[float] = []
            for t in range(T):
                a, b = ranges[t]
                mem.add_task(a, b, labels_fit[t], n_seen[t])
                lam, W, _ = mem.solve()
                lams_j.append(float(lam))
                Wf = torch.from_numpy(W.astype(np.float32)).to(self.device)
                offset = 0
                for s in range(t + 1):
                    sc = (test_phi[s] @ Wf).double()
                    n_s = int(test_idx[s].size)
                    ens[t][offset:offset + n_s] += sc.cpu().numpy()
                    offset += n_s
                del Wf, sc
                if verbose:
                    print(f"[x25] member {j + 1}/{self.k} t{t + 1}/{T}: "
                          f"lambda={lam:.4g} n={mem.n_samples} "
                          f"({time.perf_counter() - t0:.0f}s)", flush=True)
            assert mem.n_samples == start
            lambdas.append(lams_j)
            self.gcv_diags.append(mem.gcv_diags)
            sec_acc.append(dict(mem.sec))
            del test_phi, mem
            # free the member's buffers before the next member
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        ens = [e / float(self.k) for e in ens]

        acc_matrix = [[None] * T for _ in range(T)]
        acc_per_task: list[float] = []
        pooled_steps: list[float] = []
        for t in range(T):
            pred = np.argmax(ens[t][:, :int(n_seen[t])], axis=1)
            offset = 0
            for s in range(t + 1):
                n_s = int(test_idx[s].size)
                acc_matrix[t][s] = float(np.mean(
                    pred[offset:offset + n_s] == test_labels[offset:offset + n_s])
                    * 100.0)
                offset += n_s
            pooled_steps.append(float(np.mean(
                pred == test_labels[:offset]) * 100.0))
            acc_per_task.append(pooled_steps[-1])
        return {
            "acc_matrix": acc_matrix,
            "acc_per_task": acc_per_task,
            "pooled_steps": pooled_steps,
            "lambdas": lambdas,
            "gcv_diags": self.gcv_diags,
            "sec": {
                "lift": float(sum(x["lift"] for x in sec_acc)),
                "gram": float(sum(x["gram"] for x in sec_acc)),
                "solve": float(sum(x["solve"] for x in sec_acc)),
                "total": float(time.perf_counter() - t0),
            },
        }


def summarize(acc_matrix, acc_per_task) -> dict:
    """A_T, avg incremental accuracy and forgetting, as x6/x9."""
    A = np.asarray(acc_matrix, dtype=np.float64)
    T = A.shape[0]
    assert A.shape == (T, T)
    last = A[-1]
    final_acc = float(np.mean(last))
    forgetting = [max(A[t][j] for t in range(j, T - 1)) - last[j]
                  for j in range(T - 1)]
    return {
        "final_acc": final_acc,
        "avg_inc_acc": float(np.mean(acc_per_task)),
        "avg_forgetting": float(np.mean(forgetting)),
        "per_task_final": [float(x) for x in last],
    }
