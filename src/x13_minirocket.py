"""Spec x13_novel N1: torch MiniRocket transform with amplitude-aware poolings.

The convolution parameters (84 length-9 kernels with weights {-1 x 6, 2 x 3},
dilations, per-(kernel, dilation) quantile biases, multivariate channel
combinations) are fitted *exactly* as aeon MiniRocket fits them
(``MiniRocket.fit`` on the fit split).  The transform itself is re-implemented
in torch so that the pooling step can be replaced/extended:

    PPV   proportion of positive values            (aeon's pooling)
    MAX   max value
    MPV   mean of positive values
    LSPV  longest stretch of positive values

Each (kernel, dilation, bias) convolution output is pooled, so a pooling block
has the same 84 * sum(n_features_per_dilation) columns and the same column
order as aeon's ``transform`` output; the PPV block is validated against aeon
to < 1e-5 (tests/test_x13.py).
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

POOLINGS = ("ppv", "max", "mpv", "lspv")
N_KERNELS_MINI = 84          # MiniRocket always uses the 84 fixed kernels
MAX_DILATIONS = 32
KERNEL_INDICES = np.array(list(combinations(np.arange(9), 3)), dtype=np.int64)


# --------------------------------------------------------------------------- #
# parameters
# --------------------------------------------------------------------------- #
@dataclass
class Params:
    """Fitted MiniRocket parameters + precomputed per-dilation gather tables."""

    channels_per_comb: np.ndarray      # (n_comb,) int64
    channel_indices: np.ndarray        # (sum(nc),) int64
    dilations: np.ndarray              # (D,) int64
    n_features_per_dilation: np.ndarray  # (D,) int64
    biases: np.ndarray                 # (F,) float32
    n_channels: int
    n_timepoints: int
    kernel_indices: np.ndarray | None = None

    def __post_init__(self):
        if self.kernel_indices is None:
            self.kernel_indices = KERNEL_INDICES
        D = int(self.dilations.size)
        ncmax = int(self.channels_per_comb.max())
        chan_pad = np.zeros((D, N_KERNELS_MINI, ncmax), dtype=np.int64)
        mask = np.zeros((D, N_KERNELS_MINI, ncmax), dtype=bool)
        pos = 0
        for j in range(D):
            for k in range(N_KERNELS_MINI):
                nc = int(self.channels_per_comb[j * N_KERNELS_MINI + k])
                chan_pad[j, k, :nc] = self.channel_indices[pos:pos + nc]
                mask[j, k, :nc] = True
                pos += nc
        assert pos == self.channel_indices.size
        self.chan_pad = chan_pad
        self.chan_mask = mask
        # bias block of one dilation: (84, n_features_per_dilation[j])
        self.bias_blocks = []
        off = 0
        for j in range(D):
            nf = int(self.n_features_per_dilation[j])
            self.bias_blocks.append(
                np.ascontiguousarray(
                    self.biases[off:off + N_KERNELS_MINI * nf], dtype=np.float32
                ).reshape(N_KERNELS_MINI, nf))
            off += N_KERNELS_MINI * nf
        assert off == self.biases.size

    @property
    def n_dilations(self) -> int:
        return int(self.dilations.size)

    @property
    def n_features(self) -> int:
        return int(N_KERNELS_MINI * self.n_features_per_dilation.sum())

    def save(self, path: str | Path) -> None:
        np.savez(path,
                 channels_per_comb=self.channels_per_comb,
                 channel_indices=self.channel_indices,
                 dilations=self.dilations,
                 n_features_per_dilation=self.n_features_per_dilation,
                 biases=self.biases,
                 n_channels=np.int64(self.n_channels),
                 n_timepoints=np.int64(self.n_timepoints))

    @classmethod
    def load(cls, path: str | Path) -> "Params":
        z = np.load(path)
        return cls(channels_per_comb=z["channels_per_comb"],
                   channel_indices=z["channel_indices"],
                   dilations=z["dilations"],
                   n_features_per_dilation=z["n_features_per_dilation"],
                   biases=z["biases"],
                   n_channels=int(z["n_channels"]),
                   n_timepoints=int(z["n_timepoints"]))


def fit_params(X_fit, n_kernels: int = 10_000, max_dilations: int = MAX_DILATIONS,
               seed: int = 0) -> Params:
    """Fit MiniRocket parameters on the fit split (aeon's exact routine).

    aeon ``MiniRocket.fit`` draws the channel combinations and the quantile
    biases with ``np.random.seed(seed)``; the returned ``parameters`` tuple is
    exactly (n_channels_per_comb, channel_indices, dilations,
    n_features_per_dilation, biases).
    """
    from aeon.transformations.collection.convolution_based import MiniRocket

    X = np.asarray(X_fit, dtype=np.float32)
    assert X.ndim == 3 and X.shape[0] > 0 and X.shape[2] >= 9
    assert np.isfinite(X).all()
    tr = MiniRocket(n_kernels=int(n_kernels),
                    max_dilations_per_kernel=int(max_dilations),
                    n_jobs=1, random_state=int(seed))
    tr.fit(X)
    ncc, ci, dil, nfpd, bias = tr.parameters
    p = Params(channels_per_comb=np.asarray(ncc, dtype=np.int64),
               channel_indices=np.asarray(ci, dtype=np.int64),
               dilations=np.asarray(dil, dtype=np.int64),
               n_features_per_dilation=np.asarray(nfpd, dtype=np.int64),
               biases=np.asarray(bias, dtype=np.float32),
               n_channels=int(X.shape[1]), n_timepoints=int(X.shape[2]))
    nk = max(int(n_kernels), N_KERNELS_MINI)
    assert p.n_features == N_KERNELS_MINI * (nk // N_KERNELS_MINI), \
        (p.n_features, nk)
    return p


# --------------------------------------------------------------------------- #
# pooling
# --------------------------------------------------------------------------- #
def pool_convolution(C: torch.Tensor, biases: torch.Tensor,
                     window: tuple[int, int] | None = None) -> dict:
    """Pool one dilation's convolution output.

    C        (N, K, L) float32, one row per kernel
    biases   (K, M) float32, M biases per kernel (aeon's feature layout)
    window   optional (lo, hi) slice applied along L (aeon's padding parity)

    Returns {"ppv","max","mpv","lspv"} each (N, K, M).
    """
    assert C.ndim == 3 and biases.ndim == 2
    assert C.shape[1] == biases.shape[0]
    if window is not None:
        lo, hi = int(window[0]), int(window[1])
        assert 0 <= lo < hi <= C.shape[2], (lo, hi, C.shape[2])
        Cw = C[:, :, lo:hi]
    else:
        Cw = C
    B = biases.unsqueeze(0).unsqueeze(-1)                # (1, K, M, 1)
    vals = Cw.unsqueeze(2)                               # (N, K, 1, L)
    pos = vals > B                                       # strict, as aeon _PPV
    L = Cw.shape[-1]
    out = {}
    out["ppv"] = pos.to(torch.float32).mean(dim=-1)
    out["max"] = Cw.amax(dim=-1).unsqueeze(-1).expand(-1, -1, biases.shape[1])
    s = torch.where(pos, vals, torch.zeros((), dtype=vals.dtype,
                                           device=vals.device)).sum(dim=-1)
    cnt = pos.sum(dim=-1)
    out["mpv"] = s / cnt.clamp(min=1).to(s.dtype)
    assert out["mpv"].shape == out["ppv"].shape
    if L <= 1:
        out["lspv"] = torch.where(pos, torch.ones_like(vals),
                                  torch.zeros_like(vals)).amax(dim=-1)
    else:
        idx = torch.arange(L, dtype=torch.float32, device=C.device)
        idx = idx.view(1, 1, 1, L)
        last_neg = torch.cummax(torch.where(pos, torch.full_like(vals, -1.0),
                                            idx.expand_as(vals)),
                                dim=-1).values
        run = torch.where(pos, idx - last_neg, torch.zeros_like(vals))
        out["lspv"] = run.amax(dim=-1)
    for k, v in out.items():
        assert v.shape == (C.shape[0], C.shape[1], biases.shape[1]), (k, v.shape)
        assert torch.isfinite(v).all(), k
    return out


# --------------------------------------------------------------------------- #
# transform
# --------------------------------------------------------------------------- #
def _convolution_stack(A: torch.Tensor, G: torch.Tensor, dilation: int):
    """aeon's shifted cumulative sums for one dilation.

    A = -X, G = 3X (both (N, C, L)).  Element order is identical to aeon's
    numba loops so the float32 result is bit-comparable.
    """
    B, C, L = A.shape
    padding = (8 * int(dilation)) // 2
    assert padding >= 0 and 2 * padding < L, (dilation, L)
    C_alpha = A.clone()
    C_gamma = torch.zeros((9, B, C, L), dtype=A.dtype, device=A.device)
    C_gamma[4] = G
    end = L - padding
    start = int(dilation)
    for gi in range(4):
        assert end > 0 and end <= L
        C_alpha[:, :, L - end:] = C_alpha[:, :, L - end:] + A[:, :, :end]
        C_gamma[gi, :, :, L - end:] = G[:, :, :end]
        end += int(dilation)
    for gi in range(5, 9):
        assert start > 0 and start <= L
        C_alpha[:, :, :L - start] = C_alpha[:, :, :L - start] + A[:, :, start:]
        C_gamma[gi, :, :, :L - start] = G[:, :, start:]
        start += int(dilation)
    return C_alpha, C_gamma


def transform_poolings(X, params: Params, poolings=("ppv",), device="cpu",
                       batch: int = 64, progress: bool = False) -> dict:
    """MiniRocket convolution + all requested poolings, GPU/CPU, batched.

    X : (N, C, L) float32-like array, C == params.n_channels
    Returns {pooling: (N, params.n_features) float32 numpy}.
    """
    X = np.asarray(X, dtype=np.float32)
    assert X.ndim == 3 and X.shape[0] > 0
    assert X.shape[1:] == (params.n_channels, params.n_timepoints), \
        (X.shape, params.n_channels, params.n_timepoints)
    assert np.isfinite(X).all()
    for p in poolings:
        assert p in POOLINGS, p
    dev = torch.device(device)
    n = X.shape[0]
    D = params.n_dilations
    kidx_t = torch.as_tensor(params.kernel_indices, device=dev)
    out_blocks = {p: [[] for _ in range(D)] for p in poolings}
    t0 = time.perf_counter()
    for i0 in range(0, n, int(batch)):
        i1 = min(i0 + int(batch), n)
        xb = torch.from_numpy(np.ascontiguousarray(X[i0:i1])).to(dev)
        A = -xb
        G = 3.0 * xb
        del xb
        for j in range(D):
            dilation = int(params.dilations[j])
            C_alpha, C_gamma = _convolution_stack(A, G, dilation)
            C = C_alpha.shape[1]
            chp = torch.as_tensor(params.chan_pad[j], device=dev)
            mask = torch.as_tensor(params.chan_mask[j], device=dev,
                                   dtype=torch.float32)
            Bb, ncmax = C_alpha.shape[0], chp.shape[1]
            # per-channel convolution values for each kernel's channel subset
            a_sel = C_alpha.index_select(1, chp.reshape(-1)).view(
                Bb, N_KERNELS_MINI, ncmax, -1)
            Cgf = C_gamma.permute(1, 0, 2, 3).reshape(Bb, 9 * C, -1)
            terms = []
            for gpos in range(3):
                idx = (kidx_t[:, gpos][:, None] * C + chp)
                g_sel = Cgf.index_select(1, torch.as_tensor(
                    idx.reshape(-1), device=dev)).view(Bb, N_KERNELS_MINI,
                                                       ncmax, -1)
                terms.append(g_sel)
            T = ((a_sel + terms[0]) + terms[1]) + terms[2]
            del a_sel, terms, Cgf, C_gamma, C_alpha
            Tm = T * mask.unsqueeze(0).unsqueeze(-1)
            # channel reduction with numpy/numba's summation order:
            # n < 8 -> sequential from 0 ; n >= 8 -> pairwise tree of 8 (+9th)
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
                    params.channels_per_comb[j * N_KERNELS_MINI:
                                             (j + 1) * N_KERNELS_MINI],
                    device=dev).view(1, N_KERNELS_MINI, 1)
                Csum = torch.where(nc >= 8, tree, seq)
                del tree
            else:
                Csum = seq
            del Tm, seq
            del T

            biases = torch.as_tensor(params.bias_blocks[j], device=dev)
            padding = (8 * dilation) // 2
            full = pool_convolution(Csum, biases, window=None)
            # aeon's per-kernel padding parity for this dilation
            pad0 = j % 2
            parity = torch.as_tensor(
                ((pad0 + np.arange(N_KERNELS_MINI)) % 2) == 1, device=dev)
            sliced = None
            if bool(parity.any()):
                sliced = pool_convolution(Csum, biases,
                                          window=(padding, Csum.shape[2] - padding))
            for p in poolings:
                block = full[p]
                if sliced is not None:
                    sel = parity.view(1, -1, 1)
                    block = torch.where(sel, sliced[p], block)
                out_blocks[p][j].append(
                    block.reshape(block.shape[0], -1).to(torch.float32)
                    .cpu().numpy())
            del full, sliced, Csum, biases
        if progress and (i0 // int(batch)) % 50 == 0:
            print(f"[x13mr] {i1}/{n} rows {time.perf_counter() - t0:.1f}s",
                  flush=True)
    if progress:
        print(f"[x13mr] {n} rows in {time.perf_counter() - t0:.1f}s", flush=True)
    res = {}
    for p in poolings:
        per_dilation = [np.concatenate(out_blocks[p][j], axis=0)
                        for j in range(D)]
        res[p] = np.concatenate(per_dilation, axis=1)
        assert res[p].shape == (n, params.n_features), (p, res[p].shape)
        assert np.isfinite(res[p]).all(), p
    return res


# --------------------------------------------------------------------------- #
# CLI (smoke / debugging only; production runs go through src.x13_probe)
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--npz", required=True, help="X array .npy (N, C, L)")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--poolings", default="ppv")
    p.add_argument("--batch", type=int, default=64)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    X = np.load(args.npz)
    dev = torch.device(args.device)
    params = fit_params(X, seed=0)
    out = transform_poolings(X, params,
                             poolings=tuple(args.poolings.split(",")),
                             device=dev, batch=args.batch, progress=True)
    np.savez(args.out, **out)
    print(f"[x13mr] {args.npz} -> {args.out} "
          f"{ {k: v.shape for k, v in out.items()} }", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
