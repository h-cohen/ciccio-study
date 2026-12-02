"""Spec x22_freerocket N1: bias-free kernel convolution + poolings.

Everything here is *training free*: no bias, no threshold other than 0, no
optimiser.  Two kernel families are provided:

    K1  the 84 fixed MiniRocket kernels (weights -1 x6 / 2 x3, sum to zero)
        applied at aeon's fitted dilations and channel combinations.  Because
        aeon repeats the same convolution once per quantile bias, the bias-free
        column set keeps one column per distinct (kernel, dilation) pair:
        F1 = 84 * n_dilations.
    K2  ROCKET-style random kernels: length in {7, 9, 11}, weights ~ N(0, 1)
        mean-centred to sum to zero, a random channel subset, a random
        log-uniform dilation and symmetric padding (same output length L).
        ``n_kernels`` = 10 000 by default.

Pooling sets (per convolution output, per sample, no fitted state):

    p1  MPV0 = mean over the L convolution values of C * 1[C > 0]
    p2  MAX  = max over L of C
    p3  PPV0 = mean over L of 1[C > 0]
    p4  shape: spread s = q90 - q10, L-skew (q90 + q10 - 2 q50)/s, tail
        (q90 - q10)/(q75 - q25), zero-crossing rate, and the normalised
        quantiles q10/q25/q50/q75/q90 divided by s      (9 columns)
    p5  concat(p1, p2, p3, p4)                          (12 columns)
    p1l log1p(p1);  p2l signed log1p(p2);  p4l p4 with log1p(s) as column 0

``p0`` is the reference only: aeon MiniRocket PPV with the task-0 quantile
biases (served by ``src.x13_minirocket.transform_poolings``).

Every pooling is a pure per-row function of one convolution output: the same
sample pooled alone or inside a batch gives bit-identical values
(tests/test_x22.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

POOL_NAMES = ("p1", "p2", "p3", "p4", "p5", "p1l", "p2l", "p4l")
POOL_COLS = {"p0": 1, "p1": 1, "p2": 1, "p3": 1, "p4": 9, "p5": 12,
             "p1l": 1, "p2l": 1, "p4l": 9}
KERNELS = ("K1", "K2", "K1b")
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
EPS_SPREAD = 1e-6
N_K2_DEFAULT = 10_000
K2_LENGTHS = (7, 9, 11)


# --------------------------------------------------------------------------- #
# poolings (single sample or batch; no fitted state)
# --------------------------------------------------------------------------- #
def _signed_log1p(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def quantiles(C: torch.Tensor, qs=QUANTILES) -> torch.Tensor:
    """Linear-interpolation quantiles over the last axis, (len(qs), B, F).

    Implemented with a per-row sort (torch.quantile refuses tensors above
    2**24 elements, and the bias-free blocks are larger than that per batch).
    A per-row sort is independent of the batch, so a sample pooled alone and
    inside a batch gives bit-identical values.
    """
    assert C.ndim == 3 and C.shape[-1] > 1
    L = int(C.shape[-1])
    x = torch.sort(C, dim=-1).values
    out = []
    for q in qs:
        p = float(q) * float(L - 1)
        lo = int(np.floor(p))
        hi = min(lo + 1, L - 1)
        frac = p - lo
        out.append(x[..., lo] + frac * (x[..., hi] - x[..., lo]))
    return torch.stack(out, dim=0)


def pool_sets(C: torch.Tensor) -> dict[str, torch.Tensor]:
    """All bias-free poolings of one convolution block.

    C : (B, F, L) float32 conv output (B = 1 for a single sample).
    Returns {name: (B, F, k)} with k = POOL_COLS[name] for the non-p5 sets.
    """
    assert C.ndim == 3 and C.shape[0] > 0 and C.shape[2] > 1, tuple(C.shape)
    B, F, L = C.shape
    pos = C > 0
    p1 = torch.where(pos, C, torch.zeros((), dtype=C.dtype, device=C.device)) \
        .sum(dim=-1, keepdim=True) / float(L)
    p2 = C.amax(dim=-1, keepdim=True)
    p3 = pos.to(torch.float32).mean(dim=-1, keepdim=True)

    q = quantiles(C)                                               # (5, B, F)
    q10, q25, q50, q75, q90 = (q[i] for i in range(5))
    spread = q90 - q10
    safe = torch.clamp(spread, min=EPS_SPREAD)
    lskew = (q90 + q10 - 2.0 * q50) / safe
    tail = (q90 - q10) / torch.clamp(q75 - q25, min=EPS_SPREAD)
    zcr = ((C[..., 1:] * C[..., :-1]) < 0).to(torch.float32).mean(dim=-1)
    p4 = torch.stack([
        spread, lskew, tail, zcr,
        q10 / safe, q25 / safe, q50 / safe, q75 / safe, q90 / safe,
    ], dim=-1)                                                     # (B, F, 9)
    p5 = torch.cat([p1, p2, p3, p4], dim=-1)                       # (B, F, 12)
    p1l = torch.log1p(torch.clamp(p1, min=0.0))
    p2l = _signed_log1p(p2)
    p4l = torch.cat([torch.log1p(torch.clamp(spread, min=0.0)).unsqueeze(-1),
                     p4[..., 1:]], dim=-1)
    out = {"p1": p1, "p2": p2, "p3": p3, "p4": p4, "p5": p5,
           "p1l": p1l, "p2l": p2l, "p4l": p4l}
    assert p5.shape == (B, F, 12)
    for k, v in out.items():
        assert v.shape == (B, F, POOL_COLS[k]), (k, v.shape)
        assert torch.isfinite(v).all(), k
    return out


def flatten_pools(pools: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """(B, F, k) -> (B, F*k) with a fixed column order (kernel-major)."""
    return {k: v.reshape(v.shape[0], -1) for k, v in pools.items()}


# --------------------------------------------------------------------------- #
# K1: MiniRocket fixed kernels (aeon parameters)
# --------------------------------------------------------------------------- #
def k1_params(X_fit_rows: np.ndarray, n_kernels: int = 10_000, seed: int = 0):
    """aeon MiniRocket parameters fitted on the given rows (biases included)."""
    from src import x13_minirocket as mr

    return mr.fit_params(np.asarray(X_fit_rows, dtype=np.float32),
                         n_kernels=int(n_kernels), seed=int(seed))


def k1_conv_biasfree(xb: torch.Tensor, params, device) -> list[torch.Tensor]:
    """One bias-free convolution block (84, L) per dilation, for a batch xb."""
    from src import x13_minirocket as mr

    dev = torch.device(device)
    kidx_t = torch.as_tensor(mr.KERNEL_INDICES, device=dev)
    A = -xb
    G = 3.0 * xb
    blocks = []
    for j in range(params.n_dilations):
        dilation = int(params.dilations[j])
        C_alpha, C_gamma = mr._convolution_stack(A, G, dilation)
        C = C_alpha.shape[1]
        chp = torch.as_tensor(params.chan_pad[j], device=dev)
        mask = torch.as_tensor(params.chan_mask[j], device=dev,
                               dtype=torch.float32)
        Bb, ncmax = C_alpha.shape[0], chp.shape[1]
        a_sel = C_alpha.index_select(1, chp.reshape(-1)).view(
            Bb, mr.N_KERNELS_MINI, ncmax, -1)
        Cgf = C_gamma.permute(1, 0, 2, 3).reshape(Bb, 9 * C, -1)
        terms = []
        for gpos in range(3):
            idx = (kidx_t[:, gpos][:, None] * C + chp)
            terms.append(Cgf.index_select(
                1, torch.as_tensor(idx.reshape(-1), device=dev)).view(
                    Bb, mr.N_KERNELS_MINI, ncmax, -1))
        T = ((a_sel + terms[0]) + terms[1]) + terms[2]
        del a_sel, terms, Cgf, C_gamma, C_alpha
        Tm = T * mask.unsqueeze(0).unsqueeze(-1)
        seq = Tm[:, :, 0, :].clone()
        for c in range(1, ncmax):
            seq = seq + Tm[:, :, c, :]
        if ncmax >= 8:
            tree = (((Tm[:, :, 0, :] + Tm[:, :, 1, :])
                     + (Tm[:, :, 2, :] + Tm[:, :, 3, :]))
                    + ((Tm[:, :, 4, :] + Tm[:, :, 5, :])
                       + (Tm[:, :, 6, :] + Tm[:, :, 7, :])))
            if ncmax == 9:
                tree = tree + Tm[:, :, 8, :]
            nc = torch.as_tensor(
                params.channels_per_comb[j * mr.N_KERNELS_MINI:
                                         (j + 1) * mr.N_KERNELS_MINI],
                device=dev).view(1, mr.N_KERNELS_MINI, 1)
            Csum = torch.where(nc >= 8, tree, seq)
            del tree
        else:
            Csum = seq
        del Tm, T, seq
        blocks.append(Csum)
    assert len(blocks) == params.n_dilations
    return blocks


# --------------------------------------------------------------------------- #
# K2: ROCKET-style random kernels (data free)
# --------------------------------------------------------------------------- #
@dataclass
class K2Params:
    n_channels: int
    n_timepoints: int
    n_kernels: int
    seed: int
    lengths: np.ndarray          # (K,) kernel length per kernel
    dilations: np.ndarray        # (K,)
    left_pad: np.ndarray         # (K,)
    groups: list[dict]           # conv groups (weight tensor + kernel ids)


def k2_params(n_channels: int, n_timepoints: int, n_kernels: int,
              seed: int, device="cpu") -> K2Params:
    """Draw the random kernel bank (parameters only read the input shape)."""
    assert n_channels > 0 and n_timepoints > max(K2_LENGTHS) and n_kernels > 0
    rng = np.random.default_rng(int(seed))
    C, L, K = int(n_channels), int(n_timepoints), int(n_kernels)
    lengths = rng.choice(np.asarray(K2_LENGTHS), size=K).astype(np.int64)
    max_ratio = (L - 1) / (lengths - 1)
    dilations = (2.0 ** rng.uniform(0.0, np.log2(max_ratio))).astype(np.int64)
    dilations = np.maximum(dilations, 1)
    total_pad = (lengths - 1) * dilations
    left_pad = total_pad // 2
    n_ch = np.maximum(
        1, np.minimum(C, np.floor(2.0 ** rng.uniform(
            0.0, np.log2(C + 1), size=K)).astype(np.int64)))
    weights = np.empty((K, max(K2_LENGTHS)), dtype=np.float32)
    weights[:] = np.nan
    for k in range(K):
        w = rng.standard_normal(int(lengths[k]))
        w = w - w.mean()
        weights[k, :lengths[k]] = w.astype(np.float32)
    chans = [None] * K
    for k in range(K):
        chans[k] = np.sort(rng.choice(C, size=int(n_ch[k]), replace=False))

    # group kernels by (length, dilation, left padding) for dense conv1d calls
    groups: list[dict] = []
    for length in K2_LENGTHS:
        for dilation in np.unique(dilations[lengths == length]):
            for lp in np.unique(left_pad[(lengths == length)
                                         & (dilations == dilation)]):
                ids = np.flatnonzero((lengths == length)
                                     & (dilations == dilation)
                                     & (left_pad == lp))
                W = np.zeros((ids.size, C, length), dtype=np.float32)
                for row, k in enumerate(ids):
                    W[row, chans[k], :length] = weights[k, :length]
                groups.append({
                    "ids": ids, "length": int(length),
                    "dilation": int(dilation), "left_pad": int(lp),
                    "right_pad": int((length - 1) * dilation - lp),
                    "weight": torch.from_numpy(W).to(device),
                })
    assert sum(g["ids"].size for g in groups) == K
    p = K2Params(n_channels=C, n_timepoints=L, n_kernels=K, seed=int(seed),
                 lengths=lengths, dilations=dilations, left_pad=left_pad,
                 groups=groups)
    assert np.isfinite(weights[np.arange(K), lengths - 1]).all()
    return p


def k2_conv_biasfree(xb: torch.Tensor, params: K2Params,
                     device) -> torch.Tensor:
    """Bias-free K2 convolution output (B, K, L) for one batch."""
    dev = torch.device(device)
    B, C, L = xb.shape
    assert C == params.n_channels and L == params.n_timepoints
    out = torch.empty((B, params.n_kernels, L), dtype=torch.float32, device=dev)
    for g in params.groups:
        xp = torch.nn.functional.pad(
            xb, (int(g["left_pad"]), int(g["right_pad"])))
        y = torch.nn.functional.conv1d(xp, g["weight"],
                                       dilation=int(g["dilation"]))
        assert y.shape == (B, g["ids"].size, L), (y.shape, g["ids"].size, L)
        out[:, torch.as_tensor(g["ids"], device=dev)] = y
    assert torch.isfinite(out).all()
    return out


# --------------------------------------------------------------------------- #
# unified block builder
# --------------------------------------------------------------------------- #
class KernelBank:
    """Conv + pooling for one kernel family on one input layout."""

    def __init__(self, kernel: str, n_channels: int, n_timepoints: int,
                 n_kernels: int, seed: int, device, fit_rows: np.ndarray | None = None):
        assert kernel in KERNELS, kernel
        self.kernel = kernel
        self.device = device
        self.n_channels = int(n_channels)
        self.n_timepoints = int(n_timepoints)
        self.n_kernels = int(n_kernels)
        self.params = None
        if kernel == "K1":
            self.params = k1_params(fit_rows, n_kernels, seed)
            self.n_features = 84 * int(self.params.n_dilations)
            self.pools = POOL_NAMES
        elif kernel == "K1b":
            self.params = k1_params(fit_rows, n_kernels, seed)
            self.n_features = int(self.params.n_features)
            self.pools = ("p0",)
        else:
            self.params = k2_params(n_channels, n_timepoints, n_kernels, seed,
                                    device=device)
            self.n_features = int(n_kernels)
            self.pools = POOL_NAMES

    def blocks(self, X: np.ndarray, batch: int = 64) -> dict[str, np.ndarray]:
        """Pooled feature blocks for every pooling set of this bank."""
        X = np.asarray(X, dtype=np.float32)
        assert X.ndim == 3 and X.shape[0] > 0 and X.shape[1] == self.n_channels
        assert X.shape[2] == self.n_timepoints
        n = X.shape[0]
        out: dict[str, list[np.ndarray]] = {p: [] for p in self.pools}
        for i0 in range(0, n, int(batch)):
            i1 = min(i0 + int(batch), n)
            xb = torch.from_numpy(np.ascontiguousarray(X[i0:i1])).to(self.device)
            if self.kernel == "K1b":
                from src import x13_minirocket as mr

                got = mr.transform_poolings(
                    X[i0:i1], self.params, poolings=("ppv",),
                    device=str(self.device), batch=int(batch))
                out["p0"].append(np.asarray(got["ppv"], dtype=np.float32))
                del xb
                continue
            if self.kernel == "K1":
                blocks = k1_conv_biasfree(xb, self.params, self.device)
                C = torch.cat(blocks, dim=1)          # (b, 84*D, L)
                del blocks
            else:
                C = k2_conv_biasfree(xb, self.params, self.device)
            assert C.shape[1] == self.n_features, (C.shape, self.n_features)
            pools = flatten_pools(pool_sets(C))
            for p in self.pools:
                v = pools[p]
                assert v.shape[1] == self.n_features * POOL_COLS[p]
                out[p].append(v.to(torch.float32).cpu().numpy())
            del C, pools
        res = {}
        for p in self.pools:
            res[p] = np.concatenate(out[p], axis=0)
            assert res[p].shape == (n, self.n_features * POOL_COLS[p]), \
                (p, res[p].shape)
        return res
