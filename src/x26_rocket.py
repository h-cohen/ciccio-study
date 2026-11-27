"""Spec x26_dualhead: fast, mathematically identical MiniRocket convolution.

The pre-registered branches run MiniRocket's 84 fixed kernels (length 9,
weights {-1, 2}) at aeon's fitted dilations and channel combinations, with
either

    MPV0  bias-free threshold 0      (B-G, ``src.n2_method.pool_mpv0``), or
    PPV + MPV at the task-0 biases   (B-R, ``src.x13_minirocket``).

Both existing implementations compute the convolution through aeon's shifted
cumulative sums and a chain of index_select / permute temporaries, which is
what they were written for (bit-comparable to aeon's numba loops) and is
memory-bound on a CPU.  x26 needs the same convolution for five datasets and,
when the tie condition of the spec triggers, for class orders 1-4 as well, so
this module computes the *same* convolution with a single ``conv1d`` per
dilation:

    out_j[t] = sum_{p=0..8} w[j, k, p] * x[t + (p - 4) * d_j]
    w = -1 over the kernel's channel subset, +2 at its three alpha positions

which is exactly ``-sum_all + 3 sum_alpha`` (aeon's ``C_alpha + 3 C_gamma``),
with zero padding of 4 * d_j on both sides so that the output length is L.
Only the order of the float32 additions differs: the conv values agree with
the reference implementation to ~1e-6 relative, and ``tests/test_x26.py``
checks both poolings against ``n2_method.pool_mpv0`` and
``x13_minirocket.transform_poolings``.

No fitted state: the only fitted quantities are aeon's MiniRocket parameters,
which the callers fit on the task-0 fit rows exactly as before.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from src import x13_minirocket as mr

N_KERNELS_MINI = mr.N_KERNELS_MINI
LENGTH = 9


def _kernel_weights(params, j: int, device) -> torch.Tensor:
    """``(84, C, 9)`` float32 kernel bank of dilation ``j`` (cached)."""
    dev = torch.device(device)
    cache = getattr(params, "_x26_weights", None)
    if cache is None:
        cache = {}
        params._x26_weights = cache
    key = (int(j), str(dev))
    if key in cache:
        return cache[key]
    C = int(params.n_channels)
    W = np.zeros((N_KERNELS_MINI, C, LENGTH), dtype=np.float32)
    chp = np.asarray(params.chan_pad[int(j)], dtype=np.int64)
    ncomb = np.asarray(
        params.channels_per_comb[int(j) * N_KERNELS_MINI:
                                 (int(j) + 1) * N_KERNELS_MINI],
        dtype=np.int64)
    kidx = np.asarray(mr.KERNEL_INDICES, dtype=np.int64)
    for k in range(N_KERNELS_MINI):
        nc = int(ncomb[k])
        assert 1 <= nc <= chp.shape[1]
        chans = chp[k, :nc]
        W[k, chans, :] = -1.0
        W[k, chans[:, None], kidx[k][None, :]] = 2.0
    Wt = torch.from_numpy(W).to(dev)
    assert bool(torch.isfinite(Wt).all())
    cache[key] = Wt
    return Wt


def conv_blocks(xb: torch.Tensor, params, device=None) -> list[torch.Tensor]:
    """One bias-free convolution block ``(B, 84, L)`` per dilation.

    Column order and dilation order match ``x22_rocket.k1_conv_biasfree`` /
    ``x13_minirocket.transform_poolings`` (dilations concatenated in order).
    """
    if device is None:
        device = xb.device
    dev = torch.device(device)
    assert xb.ndim == 3 and xb.shape[1] == params.n_channels
    assert xb.shape[2] == params.n_timepoints
    xb = xb.to(dev)
    blocks = []
    for j in range(int(params.n_dilations)):
        d = int(params.dilations[j])
        W = _kernel_weights(params, j, dev)
        pad = 4 * d
        xp = F.pad(xb, (pad, pad))
        y = F.conv1d(xp, W, dilation=d)
        assert y.shape == (xb.shape[0], N_KERNELS_MINI, xb.shape[2]), y.shape
        blocks.append(y)
    return blocks


def mpv0(X: np.ndarray, params, device="cpu", batch: int = 64) -> np.ndarray:
    """Bias-free MPV0 block, ``(N, 84 * n_dilations)`` float32."""
    X = np.asarray(X, dtype=np.float32)
    assert X.ndim == 3 and X.shape[0] > 0 and np.isfinite(X).all()
    assert X.shape[1:] == (params.n_channels, params.n_timepoints)
    cols = int(params.n_dilations) * N_KERNELS_MINI
    out = np.empty((X.shape[0], cols), dtype=np.float32)
    dev = torch.device(device)
    for i0 in range(0, X.shape[0], int(batch)):
        i1 = min(i0 + int(batch), X.shape[0])
        xb = torch.from_numpy(np.ascontiguousarray(X[i0:i1])).to(dev)
        parts = []
        for C in conv_blocks(xb, params, dev):
            p1 = torch.clamp_min(C, 0.0).sum(dim=-1) / float(C.shape[2])
            parts.append(p1.to(torch.float32))
        out[i0:i1] = torch.cat(parts, dim=1).cpu().numpy()
        del xb, parts
    assert out.shape == (X.shape[0], cols) and np.isfinite(out).all()
    return out


def _pool_block(C: torch.Tensor, biases: torch.Tensor, window, chunk: int,
                want_mpv: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """PPV / MPV of one dilation block, aeon semantics (see x13)."""
    if window is not None:
        lo, hi = int(window[0]), int(window[1])
        assert 0 <= lo < hi <= C.shape[2], (lo, hi, C.shape[2])
        Cw = C[:, :, lo:hi]
    else:
        Cw = C
    Bn, K, Lw = Cw.shape
    M = int(biases.shape[1])
    ppv = torch.empty((Bn, K, M), dtype=torch.float32, device=C.device)
    mpv = torch.empty_like(ppv) if want_mpv else ppv
    for m0 in range(0, M, int(chunk)):
        m1 = min(m0 + int(chunk), M)
        b = biases[:, m0:m1].unsqueeze(0).unsqueeze(-1)      # (1, K, m, 1)
        vals = Cw.unsqueeze(2)                               # (Bn, K, 1, Lw)
        pos = vals > b                                       # strict
        ppv[:, :, m0:m1] = pos.to(torch.float32).mean(dim=-1)
        if want_mpv:
            s = torch.where(pos, vals, torch.zeros((), dtype=vals.dtype,
                                                   device=vals.device)).sum(-1)
            cnt = pos.sum(dim=-1)
            mpv[:, :, m0:m1] = s / cnt.clamp(min=1).to(s.dtype)
        del pos, vals
    return ppv, mpv


def ppv_mpv(X: np.ndarray, params, device="cpu", batch: int = 64,
            bias_chunk: int = 16) -> dict[str, np.ndarray]:
    """MiniRocket PPV and MPV at the fitted biases, aeon column order."""
    X = np.asarray(X, dtype=np.float32)
    assert X.ndim == 3 and X.shape[0] > 0 and np.isfinite(X).all()
    assert X.shape[1:] == (params.n_channels, params.n_timepoints)
    n = X.shape[0]
    D = int(params.n_dilations)
    out = {p: [np.empty((n, N_KERNELS_MINI
                         * int(params.n_features_per_dilation[j])),
                        dtype=np.float32) for j in range(D)]
           for p in ("ppv", "mpv")}
    dev = torch.device(device)
    bias_blocks = [torch.as_tensor(np.asarray(params.bias_blocks[j]),
                                   dtype=torch.float32, device=dev)
                   for j in range(D)]
    for i0 in range(0, n, int(batch)):
        i1 = min(i0 + int(batch), n)
        xb = torch.from_numpy(np.ascontiguousarray(X[i0:i1])).to(dev)
        blocks = conv_blocks(xb, params, dev)
        assert len(blocks) == D
        for j, Csum in enumerate(blocks):
            d = int(params.dilations[j])
            padding = (8 * d) // 2
            ppv_full, mpv_full = _pool_block(Csum, bias_blocks[j], None,
                                             bias_chunk)
            pad0 = j % 2
            parity = ((pad0 + np.arange(N_KERNELS_MINI)) % 2) == 1
            ppv = ppv_full
            mpv = mpv_full
            if bool(parity.any()):
                ppv_sl, mpv_sl = _pool_block(
                    Csum, bias_blocks[j], (padding, Csum.shape[2] - padding),
                    bias_chunk)
                sel = torch.as_tensor(parity, device=dev).view(1, -1, 1)
                ppv = torch.where(sel, ppv_sl, ppv_full)
                mpv = torch.where(sel, mpv_sl, mpv_full)
                del ppv_sl, mpv_sl
            out["ppv"][j][i0:i1] = ppv.reshape(ppv.shape[0], -1).cpu().numpy()
            out["mpv"][j][i0:i1] = mpv.reshape(mpv.shape[0], -1).cpu().numpy()
            del ppv_full, mpv_full, ppv, mpv, Csum
        del xb, blocks
    res = {p: np.concatenate(out[p], axis=1) for p in ("ppv", "mpv")}
    for p in res:
        assert res[p].shape == (n, int(params.n_features)), (p, res[p].shape)
        assert np.isfinite(res[p]).all(), p
    return res
