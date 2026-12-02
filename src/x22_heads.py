"""Spec x22_freerocket N1: the two incremental heads.

H-G  per-class full-covariance GMM (K = 16, x14 Ledoit-Wolf EM) on the frozen
     task-0 PCA-128 block, fitted when the class arrives, never updated,
     equal priors, argmax log-likelihood over the classes seen so far.
H-R  ridge on a seeded ReLU lift (M = 20 000) with the lambda re-chosen after
     every task by exact GCV from the recursive sufficient statistics (x9
     maths), on the same frozen PCA-128 block.

Both heads are exemplar free: H-G stores per-class GMM parameters, H-R stores
``G = sum phi phi^T`` and ``C = sum phi y^T`` only.  No SGD, no autograd, no
optimiser anywhere (tests/test_x22.py scans these modules).

Specification note (recorded in the report): the spec asks for a 20k ReLU lift
of the pooled features.  The raw pooled block is up to 120 000 wide (K2 x p5),
so a 20k lift there is a 2.4e9-entry matrix; both heads therefore act on the
same frozen task-0 PCA-128 block, which keeps the comparison between poolings
head-agnostic and the memory report finite.
"""

from __future__ import annotations

import time

import numpy as np
import torch

GCV_GRID = np.logspace(-3, 7, 41)
LIFT_M_DEFAULT = 20_000
GMM_K = 16
RANK_CUT = 1e-7          # float32 noise floor on the eigenvalue ratio


# --------------------------------------------------------------------------- #
# H-R: exact-GCV ridge on a fixed ReLU lift (float32 GPU state)
# --------------------------------------------------------------------------- #
class GCVLiftRidge:
    """Incremental ridge over a fixed random ReLU lift with per-task GCV."""

    def __init__(self, in_dim: int, n_classes: int, m: int = LIFT_M_DEFAULT,
                 seed: int = 0, grid=GCV_GRID, device="cpu"):
        assert in_dim > 0 and n_classes > 0 and m > 0
        self.in_dim = int(in_dim)
        self.n_classes = int(n_classes)
        self.m = int(m)
        self.grid = np.asarray(grid, dtype=np.float64)
        self.device = torch.device(device)
        self.d = int(m) + 1
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        R = torch.randn(in_dim, m, generator=gen, dtype=torch.float32)
        R /= float(np.sqrt(in_dim))
        self.R = R.to(self.device)
        self.G = torch.zeros((self.d, self.d), dtype=torch.float32,
                             device=self.device)
        self.C = torch.zeros((self.d, 0), dtype=torch.float32,
                             device=self.device)
        self.n_seen = 0
        self.n_samples = 0

    # ---- features ------------------------------------------------------- #
    def lift(self, Z: np.ndarray, chunk: int = 4096) -> np.ndarray:
        """phi(Z) = [relu(Z R), 1] float32 on the CPU (n, m + 1)."""
        Z = np.asarray(Z, dtype=np.float32)
        assert Z.ndim == 2 and Z.shape[1] == self.in_dim
        out = np.empty((Z.shape[0], self.d), dtype=np.float32)
        for i in range(0, Z.shape[0], int(chunk)):
            j = min(i + int(chunk), Z.shape[0])
            Zb = torch.from_numpy(np.ascontiguousarray(Z[i:j])).to(self.device)
            Lb = torch.relu(Zb @ self.R)
            out[i:j, :self.m] = Lb.cpu().numpy()
            out[i:j, self.m] = 1.0
        assert np.isfinite(out).all()
        return out

    def _accumulate(self, Phi: np.ndarray, Y: np.ndarray,
                    chunk: int = 2048) -> None:
        Phi = np.asarray(Phi, dtype=np.float32)
        for i in range(0, Phi.shape[0], int(chunk)):
            j = min(i + int(chunk), Phi.shape[0])
            Pb = torch.from_numpy(np.ascontiguousarray(Phi[i:j])).to(self.device)
            Yb = torch.from_numpy(np.ascontiguousarray(Y[i:j])).to(self.device)
            self.G += Pb.T @ Pb
            self.C += Pb.T @ Yb

    def add_task(self, Phi: np.ndarray, labels: np.ndarray,
                 n_seen_after: int) -> None:
        """Add one task's lifted rows; ``labels`` are positions 0..n_seen-1."""
        Phi = np.asarray(Phi, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.int64).reshape(-1)
        assert Phi.ndim == 2 and Phi.shape[1] == self.d
        assert labels.shape[0] == Phi.shape[0]
        assert n_seen_after >= self.n_seen
        assert labels.size == 0 or labels.max() < n_seen_after
        if n_seen_after > self.n_seen:
            add = torch.zeros((self.d, n_seen_after - self.n_seen),
                              dtype=torch.float32, device=self.device)
            self.C = torch.cat([self.C, add], dim=1)
        Y = np.zeros((Phi.shape[0], n_seen_after), dtype=np.float32)
        Y[np.arange(Phi.shape[0]), labels] = 1.0
        self._accumulate(Phi, Y)
        self.n_seen = int(n_seen_after)
        self.n_samples += int(Phi.shape[0])

    # ---- GCV + solve ---------------------------------------------------- #
    def _equilibrate(self) -> torch.Tensor:
        """Jacobi-scale G in place and return the scale vector.

        The 20k ReLU lift has a condition number around 1e6 (measured on
        GrabMyo), so a float32 eigensolver of the raw Gram returns garbage in
        the small-eigenvalue directions and poisons GCV.  Dividing G by
        ``d d^T`` with ``d = sqrt(diag G)`` makes the diagonal exactly 1 and
        keeps every eigenvalue in ``[0, d']``; the ridge solution is then
        recovered as ``W = W_scaled / d``.  The transform is pure linear
        algebra on the sufficient statistics (no data, no fit).
        """
        diag = torch.diagonal(self.G).clone()
        assert torch.isfinite(diag).all() and float(diag.min()) >= 0.0
        d = torch.sqrt(torch.clamp(diag, min=1e-12))
        self.G /= d
        self.G /= d.unsqueeze(1)
        return d

    def _unequilibrate(self, d: torch.Tensor) -> None:
        self.G *= d
        self.G *= d.unsqueeze(1)

    def spectrum(self):
        """Eigen-decomposition of the equilibrated Gram (clamped at 0)."""
        S, U = torch.linalg.eigh(self.G)
        return S.clamp(min=0.0), U

    def gcv_curves(self, S: torch.Tensor, U: torch.Tensor) -> dict:
        """Exact GCV over the grid from the (frozen) spectrum of G.

        Uses the algebraically identical stable form of x9 (eq. *): the naive
        ``tr(S) - sum B^2 (2/(s+lam) - s/(s+lam)^2)`` subtracts two O(n)
        quantities and its float32 residual is pure round-off, which produces
        spurious GCV minima at the grid edge (measured: every lambda collapsed
        to 1e-3).  Here

            RSS(lam)   = RSS_0 + sum_ik B_ik^2 lam^2 / (s_i (s_i + lam)^2)
            n - df(l)  = (n - rank) + sum_i lam / (s_i + lam)

        with ``RSS_0`` the residual outside the numerical feature span and
        ``rank`` the number of eigenvalues above the float32 noise floor.
        """
        B = U.T @ self.C
        Sd = S.double().unsqueeze(1)                       # (d, 1)
        B2 = B.double() ** 2
        n = float(self.n_samples)
        smax = float(Sd.max())
        assert smax > 0.0
        pos = Sd.squeeze(1) > smax * RANK_CUT
        Sp = Sd[pos]
        B2p = B2[pos]
        rank = int(pos.sum())
        assert rank > 0
        rss0 = max(n - float((B2p / Sp).sum()), 0.0)
        out_gcv, out_rss, out_df = [], [], []
        for lam in self.grid:
            inv = 1.0 / (Sp + lam)
            rss = rss0 + float((B2p * (lam * lam * inv * inv / Sp)).sum())
            gap = (n - rank) + float((lam * inv).sum())
            gap = max(gap, 1e-12)
            out_rss.append(float(rss))
            out_df.append(float(n - gap))
            out_gcv.append(float(n * rss / (gap ** 2)))
        return {"grid": self.grid.tolist(), "rss": out_rss, "df": out_df,
                "gcv": out_gcv, "B": B, "S": S, "U": U, "rank": rank,
                "rss0": float(rss0), "n": n}

    def select_lambda(self) -> tuple[float, dict]:
        d = self._equilibrate()
        try:
            S, U = self.spectrum()
            C_raw = self.C.clone()
            self.C = self.C / d.unsqueeze(1)
            cur = self.gcv_curves(S, U)
            self.C = C_raw
        finally:
            self._unequilibrate(d)
        k = int(np.argmin(cur["gcv"]))
        lam = float(self.grid[k])
        cur["gcv_min"] = cur["gcv"][k]
        cur["lambda"] = lam
        cur["d"] = d
        return lam, cur

    def weights(self, cur: dict, lam: float) -> torch.Tensor:
        inv = (1.0 / (cur["S"] + float(lam))).unsqueeze(1)
        W = cur["U"] @ (cur["B"] * inv)
        return W / cur["d"].unsqueeze(1)

    def state_bytes(self) -> int:
        return int(self.G.numel() * 4 + self.C.numel() * 4
                   + self.R.numel() * 4)

    def joint_weights(self, Phi: np.ndarray, labels: np.ndarray,
                      n_seen: int, lam: float) -> np.ndarray:
        """Batch (non-incremental) ridge weights for the equality test.

        Uses the same equilibrated penalty as :meth:`weights`: lambda acts on
        the unit-diagonal scaling of the feature Gram.
        """
        Y = np.zeros((Phi.shape[0], int(n_seen)), dtype=np.float32)
        Y[np.arange(Phi.shape[0]), labels] = 1.0
        Pt = torch.from_numpy(np.ascontiguousarray(Phi)).to(self.device)
        Yt = torch.from_numpy(Y).to(self.device)
        G = Pt.T @ Pt
        C = Pt.T @ Yt
        d = torch.sqrt(torch.clamp(torch.diagonal(G).clone(), min=1e-12))
        Gs = G / d / d.unsqueeze(1)
        Cs = C / d.unsqueeze(1)
        A = Gs + float(lam) * torch.eye(self.d, dtype=torch.float32,
                                        device=self.device)
        Ws = torch.linalg.solve(A, Cs)
        return ((Ws / d.unsqueeze(1)).cpu().numpy(),
                G.cpu().numpy(), C.cpu().numpy())


# --------------------------------------------------------------------------- #
# H-G: GMM head factory (x14 H3-full, unchanged)
# --------------------------------------------------------------------------- #
def make_gmm(n_classes: int, seed: int, device, K: int = GMM_K,
             max_iter: int = 10):
    from src import x14_heads as x14

    return x14.GMMHead(int(n_classes), "full", int(K), seed=int(seed),
                       max_iter=int(max_iter), device=device)


# --------------------------------------------------------------------------- #
# incremental protocol
# --------------------------------------------------------------------------- #
def column_map(n_classes: int, order) -> np.ndarray:
    """Fixed class -> ridge column index: the position in the global order.

    A class keeps the same column of ``C`` for the whole run, so the recursive
    ridge state is never permuted when a new task arrives.  (Using "position
    among the classes seen so far" permutes earlier columns and silently
    corrupts every class that arrived before the current task.)
    """
    order = [int(c) for c in order]
    assert sorted(order) == list(range(int(n_classes)))
    pos = np.full(int(n_classes), -1, dtype=np.int64)
    for i, c in enumerate(order):
        pos[c] = i
    assert (pos >= 0).all() and len(set(pos.tolist())) == int(n_classes)
    return pos



def run_protocol(dataset: str, kernel: str, pool: str, head_name: str,
                 order_idx: int, seed: int, device, blocks: dict,
                 pca_dim_raw: int, n_kernels: int,
                 lift_m: int = LIFT_M_DEFAULT) -> dict:
    """One (dataset, kernel, pooling, head, order) incremental run."""
    from src import x14_heads as x14
    from src import x17_gmm_incr as x17
    from src.tscil_data import DATASETS, class_order, task_classes

    assert head_name in ("H-G", "H-R")
    info = DATASETS[dataset]
    n_classes = int(info["n_classes"])
    order = class_order(dataset, int(order_idx))
    tasks = task_classes(dataset, order, "all")
    assert len(tasks) * len(tasks[0]) == n_classes
    y_fit, y_tst = blocks["y_fit"], blocks["y_tst"]
    Zf, Zt = blocks["Z_fit"], blocks["Z_test"]
    assert Zf.shape[0] == y_fit.size and Zt.shape[0] == y_tst.size

    rows0 = np.flatnonzero(np.isin(y_fit, tasks[0]))
    assert rows0.size > 10
    # fixed class -> column map: the position in the full class order.  Using
    # "position among the classes seen so far" would permute the columns of C
    # whenever a new task arrives and silently corrupt earlier classes.
    pos_of_class = column_map(n_classes, order)

    t0 = time.perf_counter()
    if head_name == "H-G":
        head = make_gmm(n_classes, seed, device)
        lam_per_task: list[float] = []
    else:
        mean, std = _fit_std(Zf[rows0])
        Zs_f = _apply_std(Zf, mean, std)
        Zs_t = _apply_std(Zt, mean, std)
        head = GCVLiftRidge(Zs_f.shape[1], n_classes, m=int(lift_m),
                            seed=int(seed), device=device)
        Phi_f = head.lift(Zs_f)
        Phi_t = head.lift(Zs_t)
        del Zs_f, Zs_t
        lam_per_task = []
    t_setup = time.perf_counter() - t0

    task_idx = [np.flatnonzero(np.isin(y_tst, tcs)) for tcs in tasks]
    T = len(tasks)
    a = np.full((T, T), np.nan, dtype=np.float64)
    pooled_steps: list[float] = []
    seen: list[int] = []
    t_head = 0.0
    for t, tcs in enumerate(tasks):
        th = time.perf_counter()
        for c in tcs:
            seen.append(int(c))
        n_seen = len(seen)
        seen_sorted = np.asarray(sorted(seen), dtype=np.int64)
        assert n_seen == len(seen_sorted)
        if head_name == "H-G":
            for c in tcs:
                rows = y_fit == int(c)
                assert rows.sum() > GMM_K
                head.fit_class(int(c), Zf[rows])
            assert head.fitted == [int(c) for c in seen_sorted]
            scores = head.scores(Zt)
            pred = np.asarray(head.fitted)[scores.argmax(axis=1)]
        else:
            # only the new task's rows enter the recursive statistics; labels
            # are the fixed positions of the global class order
            new = np.flatnonzero(np.isin(y_fit, tcs))
            labels = pos_of_class[y_fit[new]]
            assert labels.size == new.size
            assert labels.max() < n_seen and labels.min() >= n_seen - len(tcs)
            head.add_task(Phi_f[new], labels, n_seen_after=n_seen)
            lam, cur = head.select_lambda()
            W = head.weights(cur, lam)
            Pt = torch.from_numpy(np.ascontiguousarray(Phi_t)).to(device)
            scores = (Pt @ W).cpu().numpy()
            col_class = np.asarray(order[:n_seen], dtype=np.int64)
            assert np.array_equal(np.sort(col_class), seen_sorted)
            pred = col_class[scores.argmax(axis=1)]
            lam_per_task.append(float(lam))
            del cur, W, Pt, scores
        for s in range(t + 1):
            idx = task_idx[s]
            a[t, s] = x14.accuracy(pred[idx], y_tst[idx])
        mask = np.isin(y_tst, seen)
        pooled_steps.append(x14.accuracy(pred[mask], y_tst[mask]))
        t_head += time.perf_counter() - th

    out = x17.summarize(a, pooled_steps)
    if head_name == "H-G":
        mem = (head.state_bytes() + 4 * pca_dim_raw * 128) / 2 ** 20
    else:
        mem = (head.state_bytes() + 4 * pca_dim_raw * 128) / 2 ** 20
    out.update({
        "dataset": dataset, "kernel": kernel, "pool": pool, "head": head_name,
        "order": int(order_idx), "seed": int(seed),
        "n_kernels": int(n_kernels), "pca_dim_raw": int(pca_dim_raw),
        "lift_m": int(lift_m) if head_name == "H-R" else None,
        "lambda_per_task": lam_per_task or None,
        "retained_mib": float(mem),
        "time_sec": float(time.perf_counter() - t0),
        "setup_sec": float(t_setup), "head_sec": float(t_head),
        "class_order": [int(c) for c in order],
        "n_task0_fit": int(rows0.size),
    })
    return out


def _fit_std(Z: np.ndarray):
    Z = np.asarray(Z, dtype=np.float64)
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def _apply_std(Z: np.ndarray, mean, std) -> np.ndarray:
    out = (np.asarray(Z, dtype=np.float32) - mean) / std
    assert np.isfinite(out).all()
    return out
