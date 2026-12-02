"""Spec x20_kestrel_encoder: KESTREL phase 2, a task-0-trained encoder probe.

Hypothesis
    A compact encoder trained by SGD on **task-0 data only** (supervised, plus
    optionally a self-supervised NT-Xent term), then frozen, recovers TRACE's
    transfer on GrabMyo (TRACE 82.46, TRACE random-CNN 73.82, legit
    training-free ridge lift ~73.6, leak-free GMM ~74), where every later task
    is served by an exact recursive ridge head on the frozen embedding.

Protocol (strict task-0-only)
    * dataset GrabMyo (16 classes, 28 channels, L=128), TSCIL dev split
      (per-class 80/10/10 fit / early-stop / val, ``default_rng(seed)``);
    * class orders ``o = 0..4`` = ``RandomState(1234 + o).permutation(16)``,
      2 classes per task;
    * everything fitted reads task-0 **fit** rows of that order only: encoder
      weights, augmentation noise scale, embedding standardisation, the
      task-0-val lambda, and (implicitly) BatchNorm running statistics;
    * early stopping uses the task-0 **early-stop** rows; input variant and
      ``lambda_ssl`` are selected on task-0 **val** rows only (never test);
    * the encoder is frozen after task 0 (hash-checked before/after the
      incremental loop).

Encoder
    Input variants (selected on task-0 val):
      I1   [x, |x|, MA(|x|, 8)]               (3 C channels, identity norm)
      I2   [x, |rFFT(x)| resampled to L]      (2 C channels, identity norm)
      I1n  I1 on the TSCIL LayerNorm input    (3 C channels; the spec's
           "also try TSCIL LayerNorm as an input variant")
    Backbone: stem conv (k=5) + 4 dilated residual 1D-conv blocks
    (dilation 1,2,4,8; width 64; kernel 5; BatchNorm; GELU) + multi-scale GAP
    concat over the four blocks (256) -> linear embedding 128.  Head features
    are [embedding (128), multi-scale concat (256)] = 384 (the spec's
    "embedding and its multi-scale concat").  The SSL projection head
    (128 -> 128 -> 128) is discarded.  Encoder state is < 2 MiB fp32.

Training
    Loss ``CE(2 task-0 classes) + lambda_ssl * NT-Xent`` (temperature 0.2,
    two augmented views, the other windows of the batch as negatives),
    ``lambda_ssl in {0, 0.5, 1}``; augmentations on the raw waveform only:
    Gaussian noise (sigma = 0.05 channel std from task-0 fit rows), amplitude
    log-uniform 0.5-2 per channel, time masking <= 15 %, channel dropout
    p=0.1, time warp +-10 %, circular shift <= 10 %.  AdamW lr 1e-3,
    wd 1e-4, batch 256, <= 100 epochs, early stop on the task-0 early-stop CE
    (patience 10, best weights restored).

Head
    Frozen [embedding, multi-scale] -> task-0 standardisation -> exact
    recursive ridge with label expansion (``src.head.RecursiveRidge``).
    Lambda A: task-0 val over logspace(-3, 7, 21), frozen for the stream.
    Lambda B: per-task GCV from the recursive sufficient statistics (x9).
    Extra: ReLU lift M=8000 (``relu(Z R)``, R ~ N(0, 1/d)) before the ridge,
    GCV per task, lifted statistics frozen from task-0 fit rows.

Metrics per run
    A_T, pooled accuracy, average incremental accuracy, forgetting,
    encoder MiB, head MiB (fp32 ridge state), encoder train time.

CLI
    uv run --project gpu python -m src.x20_kestrel --stage 1 \\
        --variants I1,I2,I1n --ssl 0,0.5,1 --orders 0 --seed 0 \\
        --gpu-uuid GPU-...
    uv run --project gpu python -m src.x20_kestrel --select
    uv run --project gpu python -m src.x20_kestrel --stage 2 --orders 0,1,2,3,4
    uv run --project gpu python -m src.x20_kestrel --report-only
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
)


def _preparse_threads(argv):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--threads", type=int, default=None)
    known, _ = p.parse_known_args(argv)
    return known.threads


_THREADS = _preparse_threads(sys.argv[1:])
if _THREADS is not None:
    for _v in THREAD_ENV_VARS:
        os.environ[_v] = str(int(_THREADS))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_ID = "x20_kestrel_encoder"
REPORT = REPO_ROOT / "experiments" / "reports" / "x20_report.md"
RESULTS_DIR = REPO_ROOT / "results"
RAW = RESULTS_DIR / "raw_x20"
SELECTION = RESULTS_DIR / "x20_kestrel" / "selection.json"
DATASET = "grabmyo"
VARIANTS = ("I1", "I2", "I1n")
LAMBDA_SSL_GRID = (0.0, 0.5, 1.0)
LAMBDA_GRID = np.logspace(-3, 7, 21)          # spec: variant A (task-0 val)
GCV_GRID = np.logspace(-3, 7, 41)             # x9 grid, variant B
TRACE = 82.46
TRACE_RANDOM_CNN = 73.82
LEGIT_RIDGE_LIFT = 73.6
LEAK_FREE_GMM = 74.0
SEED = 0
WIDTH = 64
EMB = 128
LIFT_M = 8000
LIFT_SEED = 0
T_SSL = 0.2
NOISE_FRAC = 0.05
CHANNEL_DROPOUT = 0.1
TIME_MASK_MAX = 0.15
WARP_MAX = 0.10
SHIFT_MAX = 0.10
BATCH = 256
LR = 1e-3
WD = 1e-4
MAX_EPOCHS = 100
PATIENCE = 10
MIN_DELTA = 1e-4


# --------------------------------------------------------------------------- #
# device: one free GPU chosen by UUID (< 500 MiB used, 0 % util)
# --------------------------------------------------------------------------- #
def _smi_gpus() -> list[tuple[int, str]]:
    out = subprocess.run(["nvidia-smi", "-L"], check=False,
                         capture_output=True, text=True).stdout
    gpus = []
    for line in out.splitlines():
        m = re.match(r"GPU (\d+): .*\(UUID: (GPU-[0-9a-fA-F-]+)\)", line)
        if m:
            gpus.append((int(m.group(1)), m.group(2)))
    return gpus


def pick_free_gpu(max_used_mib: int = 500) -> str | None:
    """Least-used idle GPU (<= max_used_mib, 0 % util) as a CUDA UUID."""
    best = None
    for smi, _uuid in _smi_gpus():
        try:
            out = subprocess.run(
                ["nvidia-smi", "-i", str(int(smi)),
                 "--query-gpu=uuid,memory.used,utilization.gpu",
                 "--format=csv,noheader,nounits"],
                check=True, capture_output=True, text=True).stdout.strip()
            uuid, used, util = [v.strip() for v in out.splitlines()[0].split(",")]
            used, util = int(used), int(util)
        except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
            continue
        if used <= max_used_mib and util == 0:
            if best is None or used < best[0]:
                best = (used, uuid, smi)
    return None if best is None else best[1]


def select_device(cpu: bool, gpu_uuid: str | None, max_used_mib: int = 500):
    """Bind CUDA_VISIBLE_DEVICES to one GPU UUID and verify torch sees it."""
    if cpu:
        return "cpu", {"device": "cpu"}
    uuid = gpu_uuid
    if uuid is None:
        try:
            uuid = pick_free_gpu(max_used_mib)
        except OSError:
            uuid = None
    if uuid is None:
        return "cpu", {"device": "cpu", "note": "no free GPU; CPU"}
    uuid = uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    import torch

    if not torch.cuda.is_available():
        return "cpu", {"device": "cpu", "note": "torch sees no CUDA; CPU"}
    got = str(torch.cuda.get_device_properties(0).uuid)
    assert got.replace("GPU-", "") == uuid.replace("GPU-", ""), (got, uuid)
    return "cuda:0", {"device": "cuda:0", "uuid": uuid,
                      "gpu_name": torch.cuda.get_device_name(0)}


# --------------------------------------------------------------------------- #
# data: TSCIL dev split (fit / early-stop / val) + test
# --------------------------------------------------------------------------- #
def load_blocks(seed: int = SEED) -> dict:
    """Raw GrabMyo blocks and index arrays of the x1/x18 dev split.

    ``fit`` / ``early`` / ``val`` are the global rows of the TSCIL train split
    (per-class 80/10/10, ``np.random.default_rng(seed)``, all classes at once,
    exactly ``src.featcache.dev_split``); ``test`` is the official TSCIL test
    split.
    """
    from src.run_n1 import split_indices
    from src.tscil_data import DATASETS, load_dataset

    X_tr, y_tr, X_te, y_te = load_dataset(DATASET)
    n_classes = int(DATASETS[DATASET]["n_classes"])
    fit_idx, early_idx, val_idx = split_indices(
        y_tr, list(range(n_classes)), np.random.default_rng(int(seed)))
    blocks = {
        "X_fit": np.ascontiguousarray(X_tr[fit_idx]),
        "X_early": np.ascontiguousarray(X_tr[early_idx]),
        "X_val": np.ascontiguousarray(X_tr[val_idx]),
        "X_tst": np.ascontiguousarray(X_te),
        "y_fit": np.asarray(y_tr[fit_idx], dtype=np.int64),
        "y_early": np.asarray(y_tr[early_idx], dtype=np.int64),
        "y_val": np.asarray(y_tr[val_idx], dtype=np.int64),
        "y_tst": np.asarray(y_te, dtype=np.int64),
        "n_classes": n_classes,
        "fit_idx": fit_idx, "early_idx": early_idx, "val_idx": val_idx,
    }
    assert blocks["X_fit"].shape[0] == fit_idx.size > 0
    assert blocks["X_fit"].shape[1:] == (28, 128)
    return blocks


def resolve_task0_rows(y: np.ndarray, task0_classes, name: str = "fit") -> np.ndarray:
    """Rows of a split whose label is a task-0 class; asserts nothing else."""
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    t0 = sorted({int(c) for c in task0_classes})
    rows = np.flatnonzero(np.isin(y, t0))
    assert rows.size > 1, f"{name}: only {rows.size} task-0 rows"
    seen = np.unique(y[rows])
    assert np.isin(seen, t0).all() and seen.size == len(t0), (name, seen, t0)
    return rows


def position_space(y: np.ndarray, order) -> np.ndarray:
    """Map canonical labels to positions in the class order (TSCIL permutation)."""
    order = np.asarray(order, dtype=np.int64)
    inv = np.empty(order.size, dtype=np.int64)
    inv[order] = np.arange(order.size, dtype=np.int64)
    return inv[np.asarray(y, dtype=np.int64).reshape(-1)]


# --------------------------------------------------------------------------- #
# input variants (torch, per sample, no fitted statistic)
# --------------------------------------------------------------------------- #
def _ma8(a):
    """Centered moving average over 8 samples, edge replicate (scipy 'nearest')."""
    import torch.nn.functional as F

    return F.avg_pool1d(F.pad(a, (4, 3), mode="replicate"), kernel_size=8,
                        stride=1)


def layer_norm_channels(x):
    """TSCIL LayerNorm over channels, per sample and time step (eps 1e-5)."""
    assert x.ndim == 3
    mean = x.mean(dim=1, keepdim=True)
    var = x.var(dim=1, keepdim=True, unbiased=False)
    return (x - mean) / (var + 1e-5).sqrt()


def variant_channels(x, variant: str):
    """``(B, C, L)`` raw waveform -> ``(B, C_in, L)`` encoder input channels."""
    import torch
    import torch.nn.functional as F

    assert variant in VARIANTS, variant
    x = x.float()
    if variant == "I1n":
        x = layer_norm_channels(x)
    if variant == "I2":
        mag = torch.fft.rfft(x, dim=2).abs()
        res = F.interpolate(mag, size=x.shape[2], mode="linear",
                            align_corners=True)
        return torch.cat([x, res], dim=1)
    a = x.abs()
    return torch.cat([x, a, _ma8(a)], dim=1)


def n_input_channels(variant: str, n_channels: int = 28) -> int:
    return 2 * n_channels if variant == "I2" else 3 * n_channels


# --------------------------------------------------------------------------- #
# augmentation (raw waveform, training rows only)
# --------------------------------------------------------------------------- #
def augment(x, noise_sigma, generator=None):
    """One augmented view of a raw ``(B, C, L)`` batch (all torch ops).

    Gaussian noise, amplitude scaling, time masking, channel dropout, time warp
    (+-10 %) and a circular shift (<= 10 %).  ``noise_sigma`` is the per-channel
    std measured on the task-0 fit rows.
    """
    import torch

    B, C, L = x.shape
    dev = x.device
    assert noise_sigma.shape == (C,)
    y = x + torch.randn(x.shape, device=dev, generator=generator) \
        * noise_sigma.view(1, C, 1)
    # amplitude scaling: log-uniform 0.5 - 2 per channel
    amp = torch.empty((B, C, 1), device=dev).uniform_(math.log(0.5),
                                                      math.log(2.0))
    y = y * amp.exp()
    # time masking: one contiguous span of up to 15 %
    frac = torch.rand(B, device=dev) * TIME_MASK_MAX
    length = (frac * L).long()
    start = (torch.rand(B, device=dev) * (L - length).clamp(min=0).float()).long()
    t = torch.arange(L, device=dev)
    mask = (t[None, :] >= start[:, None]) & (
        t[None, :] < (start + length)[:, None])
    y = y.masked_fill(mask[:, None, :], 0.0)
    # channel dropout p = 0.1
    keep = (torch.rand((B, C, 1), device=dev) >= CHANNEL_DROPOUT).to(y.dtype)
    y = y * keep
    # time warp +-10 % (linear read with clamped ends) then circular shift
    warp = torch.empty(B, device=dev).uniform_(1.0 - WARP_MAX, 1.0 + WARP_MAX)
    pos = t[None, :].float() * warp[:, None]
    lo = pos.floor().long().clamp(0, L - 1)
    hi = (lo + 1).clamp(0, L - 1)
    w = pos - lo.float()
    a = y.gather(2, lo[:, None, :].expand(B, C, L))
    b = y.gather(2, hi[:, None, :].expand(B, C, L))
    y = a * (1.0 - w[:, None, :]) + b * w[:, None, :]
    shift = (torch.rand(B, device=dev) * 2.0 - 1.0) * (SHIFT_MAX * L)
    idx = (t[None, :] + shift.long()[:, None]) % L
    return y.gather(2, idx[:, None, :].expand(B, C, L))


# --------------------------------------------------------------------------- #
# encoder
# --------------------------------------------------------------------------- #
def build_encoder(n_channels_in: int, width: int = WIDTH, emb: int = EMB):
    """Dilated residual 1D-conv encoder; returns ``(emb, ms_concat)``."""
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, w, dil):
            super().__init__()
            pad = 2 * dil
            self.c1 = nn.Conv1d(w, w, 5, dilation=dil, padding=pad)
            self.b1 = nn.BatchNorm1d(w)
            self.c2 = nn.Conv1d(w, w, 5, dilation=dil, padding=pad)
            self.b2 = nn.BatchNorm1d(w)
            self.act = nn.GELU()

        def forward(self, x):
            h = self.act(self.b1(self.c1(x)))
            h = self.b2(self.c2(h))
            return self.act(x + h)

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv1d(n_channels_in, width, 5, padding=2),
                nn.BatchNorm1d(width), nn.GELU())
            self.blocks = nn.ModuleList(
                [Block(width, d) for d in (1, 2, 4, 8)])
            self.embed = nn.Linear(width * 4, emb)
            self.classifier = nn.Linear(emb, 2)
            self.ssl_head = nn.Sequential(
                nn.Linear(emb, emb), nn.GELU(), nn.Linear(emb, emb))

        def features(self, x):
            import torch

            h = self.stem(x)
            pooled = []
            for blk in self.blocks:
                h = blk(h)
                pooled.append(h.mean(dim=2))
            ms = torch.cat(pooled, dim=1)
            return self.embed(ms), ms

        def forward(self, x):
            emb, _ms = self.features(x)
            return self.classifier(emb)

    model = Encoder()
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params * 4 < 2 * 2 ** 20, f"{n_params} params >= 2 MiB"
    return model


def encoder_signature(model) -> str:
    """SHA-256 over the encoder state (all parameters and buffers)."""
    import torch

    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().to("cpu", torch.float32).contiguous()
                 .numpy().tobytes())
    return h.hexdigest()


def assert_encoder_frozen(sig_before: str, model) -> None:
    sig_after = encoder_signature(model)
    assert sig_after == sig_before, "encoder changed after task 0"
    for p in model.parameters():
        assert not p.requires_grad or p.grad is None


def nt_xent(z1, z2, tau: float = T_SSL):
    """NT-Xent over 2B projections; the other window is the positive."""
    import torch
    import torch.nn.functional as F

    B = z1.shape[0]
    if B < 2:
        return z1.sum() * 0.0
    z = torch.cat([F.normalize(z1.float(), dim=1),
                   F.normalize(z2.float(), dim=1)], dim=0)
    sim = z @ z.t() / float(tau)
    sim = sim.masked_fill(torch.eye(2 * B, dtype=torch.bool,
                                    device=z.device), -1e4)
    target = torch.cat([torch.arange(B, 2 * B, device=z.device),
                        torch.arange(0, B, device=z.device)])
    return F.cross_entropy(sim, target)


def train_task0(model, X0: np.ndarray, y0: np.ndarray, Xe: np.ndarray,
                ye: np.ndarray, variant: str, lambda_ssl: float,
                seed: int, device, epochs: int = MAX_EPOCHS,
                lr: float = LR, wd: float = WD, batch: int = BATCH,
                patience: int = PATIENCE) -> dict:
    """Train on task-0 rows only; ``y0``/``ye`` are task-0 local labels (0/1).

    Early stopping monitors the unaugmented CE on the task-0 early-stop rows;
    the best state (lowest early-stop loss) is restored at the end.
    """
    import torch
    import torch.nn.functional as F

    assert X0.ndim == 3 and X0.shape[0] == y0.size
    assert Xe.ndim == 3 and Xe.shape[0] == ye.size
    assert y0.size > 1 and ye.size > 1
    assert set(np.unique(y0)).issubset({0, 1}), np.unique(y0)
    assert set(np.unique(ye)).issubset({0, 1}), np.unique(ye)

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    random.seed(int(seed))
    model.to(device)
    model.train()

    sigma = torch.from_numpy(
        np.asarray(X0, dtype=np.float32).std(axis=(0, 2))).to(device)
    sigma = torch.where(sigma < 1e-8, torch.ones_like(sigma), sigma) * NOISE_FRAC

    X0t = torch.from_numpy(np.ascontiguousarray(X0, dtype=np.float32)).to(device)
    y0t = torch.from_numpy(np.asarray(y0, dtype=np.int64)).to(device)
    Xet = torch.from_numpy(np.ascontiguousarray(Xe, dtype=np.float32)).to(device)
    yet = torch.from_numpy(np.asarray(ye, dtype=np.int64)).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=float(lr),
                            weight_decay=float(wd))
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    def early_loss():
        model.eval()
        with torch.no_grad():
            out = 0.0
            for i in range(0, Xet.shape[0], 1024):
                a = variant_channels(Xet[i:i + 1024], variant)
                out += float(F.cross_entropy(model(a), yet[i:i + 1024],
                                             reduction="sum"))
        model.train()
        return out / Xet.shape[0]

    best, best_epoch, best_state, stale, t0 = math.inf, -1, None, 0, time.time()
    hist = []
    for epoch in range(int(epochs)):
        model.train()
        perm = torch.randperm(X0t.shape[0], generator=gen, device=device)
        tot, n = 0.0, 0
        for i in range(0, perm.numel(), int(batch)):
            idx = perm[i:i + int(batch)]
            if idx.numel() < 2:
                continue
            xb, yb = X0t[idx], y0t[idx]
            a1 = variant_channels(augment(xb, sigma, gen), variant)
            emb1, _ms = model.features(a1)
            loss = F.cross_entropy(model.classifier(emb1), yb)
            if lambda_ssl > 0:
                a2 = variant_channels(augment(xb, sigma, gen), variant)
                emb2, _ms2 = model.features(a2)
                loss = loss + float(lambda_ssl) * nt_xent(
                    model.ssl_head(emb1), model.ssl_head(emb2))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * idx.numel()
            n += int(idx.numel())
        el = early_loss()
        hist.append({"epoch": epoch, "train_loss": tot / max(n, 1),
                     "early_ce": el})
        if el < best - MIN_DELTA:
            best, best_epoch, stale = el, epoch, 0
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= int(patience):
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return {"best_epoch": int(best_epoch), "early_ce": float(best),
            "epochs_run": len(hist), "history": hist,
            "train_sec": float(time.time() - t0),
            "n_train": int(X0.shape[0]), "n_early": int(Xe.shape[0]),
            "noise_sigma": [float(v) for v in sigma.cpu().numpy()]}


# --------------------------------------------------------------------------- #
# frozen-embedding extraction
# --------------------------------------------------------------------------- #
def encode(model, X: np.ndarray, variant: str, device, batch: int = 512,
           chunk: int = 2048) -> np.ndarray:
    """Frozen ``[embedding, multi-scale concat]`` features, ``(N, 384)`` fp32."""
    import torch

    assert X.ndim == 3
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, X.shape[0], int(chunk)):
            xb = torch.from_numpy(
                np.ascontiguousarray(X[i:i + int(chunk)], dtype=np.float32))
            xb = xb.to(device)
            parts = []
            for j in range(0, xb.shape[0], int(batch)):
                emb, ms = model.features(variant_channels(xb[j:j + int(batch)],
                                                          variant))
                parts.append(torch.cat([emb, ms], dim=1).float().cpu().numpy())
            out.append(np.concatenate(parts, axis=0))
    Z = np.concatenate(out, axis=0).astype(np.float32)
    assert Z.shape[0] == X.shape[0] and np.isfinite(Z).all()
    return Z


# --------------------------------------------------------------------------- #
# heads: lambda A (task-0 val), lambda B (per-task GCV), ReLU lift (GCV)
# --------------------------------------------------------------------------- #
def select_task0_lambda(Zf, yf_pos, Zv, yv_pos, grid=LAMBDA_GRID) -> dict:
    """Lambda A: exact ridge on task-0 only, chosen on task-0 val accuracy."""
    from src.head import RecursiveRidge, accuracy, add_bias, select_lambda

    rows = np.flatnonzero(np.isin(yf_pos, [0, 1]))
    head = RecursiveRidge(int(Zf.shape[1]) + 1, 2)
    head.update(add_bias(Zf[rows]), yf_pos[rows], 2)
    vrows = np.flatnonzero(np.isin(yv_pos, [0, 1]))
    grid = np.asarray(grid, dtype=np.float64)
    accs = []
    for W in head.solve_all(grid):
        accs.append(accuracy(head.predict(add_bias(Zv[vrows]), W),
                             yv_pos[vrows]))
    idx = select_lambda(accs, grid)
    return {"lambda": float(grid[idx]), "val_acc": float(accs[idx]),
            "val_accs": [float(a) for a in accs],
            "n_fit": int(rows.size), "n_val": int(vrows.size)}


def stream_eval(Zf, yf_pos, Zt, yt_pos, n_tasks: int, lam: float) -> dict:
    """Lambda A: recursive ridge over the stream with the frozen task-0 lambda."""
    from src.head import RecursiveRidge, add_bias

    d = int(Zf.shape[1]) + 1
    head = RecursiveRidge(d, 2 * n_tasks)
    T = int(n_tasks)
    a = np.full((T, T), np.nan)
    pooled = []
    bias_f, bias_t = None, None
    for t in range(T):
        cls = [2 * t, 2 * t + 1]
        rows = np.flatnonzero(np.isin(yf_pos, cls))
        assert rows.size > 1
        if bias_f is None:
            bias_f = add_bias(Zf)
            bias_t = add_bias(Zt)
        head.update(bias_f[rows], yf_pos[rows], 2 * (t + 1))
        W = head.solve(float(lam))
        pred = head.predict(bias_t, W)
        _score_tasks(a, pred, yt_pos, t, T)
        seen = np.arange(2 * (t + 1))
        pooled.append(_acc(pred[np.isin(yt_pos, seen)],
                           yt_pos[np.isin(yt_pos, seen)]))
    return {"a": a, "pooled_steps": pooled, "lam": float(lam),
            "head_d": d, "head_k": 2 * T}


def stream_eval_gcv(Zf, yf_pos, Zt, yt_pos, n_tasks: int,
                    grid=GCV_GRID) -> dict:
    """Lambda B: per-task GCV from the recursive sufficient statistics (x9)."""
    from src import x9_gcv as x9
    from src.head import RecursiveRidge, add_bias

    d = int(Zf.shape[1]) + 1
    head = RecursiveRidge(d, 2 * n_tasks)
    bias_f, bias_t = add_bias(Zf), add_bias(Zt)
    T = int(n_tasks)
    a = np.full((T, T), np.nan)
    pooled, lams = [], []
    for t in range(T):
        cls = [2 * t, 2 * t + 1]
        rows = np.flatnonzero(np.isin(yf_pos, cls))
        head.update(bias_f[rows], yf_pos[rows], 2 * (t + 1))
        lam, W, _diag, _ = x9.gcv_solve(head, np.asarray(grid))
        lams.append(float(lam))
        pred = head.predict(bias_t, W)
        _score_tasks(a, pred, yt_pos, t, T)
        seen = np.arange(2 * (t + 1))
        pooled.append(_acc(pred[np.isin(yt_pos, seen)],
                           yt_pos[np.isin(yt_pos, seen)]))
    return {"a": a, "pooled_steps": pooled, "lams": lams,
            "head_d": d, "head_k": 2 * T}


def _acc(pred, target) -> float:
    pred = np.asarray(pred).reshape(-1)
    target = np.asarray(target).reshape(-1)
    assert pred.shape == target.shape and pred.size > 0
    return float(np.mean(pred == target) * 100.0)


def _score_tasks(a, pred, yt_pos, t, T):
    for s in range(t + 1):
        idx = np.flatnonzero(np.isin(yt_pos, [2 * s, 2 * s + 1]))
        a[t, s] = _acc(pred[idx], yt_pos[idx])


class GpuLift:
    """ReLU lift ``relu(Z R)`` with task-0-frozen standardisation (M = 8000)."""

    def __init__(self, Z0: np.ndarray, M: int, seed: int, device,
                 chunk: int = 2048):
        import torch

        self.M = int(M)
        self.device = device
        self.chunk = int(chunk)
        d = int(Z0.shape[1])
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        self.R = (torch.randn((d, self.M), generator=g,
                              dtype=torch.float32)
                  / math.sqrt(d)).to(device)
        # statistics over the task-0 fit rows only, frozen
        s1 = np.zeros(self.M, dtype=np.float64)
        s2 = np.zeros(self.M, dtype=np.float64)
        n = 0
        for i in range(0, Z0.shape[0], self.chunk):
            L = self._raw(Z0[i:i + self.chunk])
            s1 += L.sum(axis=0, dtype=np.float64)
            s2 += np.square(L, dtype=np.float64).sum(axis=0)
            n += L.shape[0]
        assert n == Z0.shape[0] > 1
        mean = s1 / n
        var = np.maximum(s2 / n - mean ** 2, 0.0)
        std = np.sqrt(var)
        std = np.where(std < 1e-8, 1.0, std)
        self.mean = torch.from_numpy(mean.astype(np.float32)).to(device)
        self.std = torch.from_numpy(std.astype(np.float32)).to(device)

    def _raw(self, Z: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            z = torch.from_numpy(
                np.ascontiguousarray(Z, dtype=np.float32)).to(self.device)
            out = torch.relu(z @ self.R)
            return out.double().cpu().numpy()

    def transform(self, Z: np.ndarray) -> np.ndarray:
        """Standardised lifted block, float64."""
        L = self._raw(Z)
        m = self.mean.double().cpu().numpy()
        s = self.std.double().cpu().numpy()
        return (L - m) / s

    def update(self, head, Z: np.ndarray, labels: np.ndarray,
               n_seen_after: int) -> None:
        from src.head import add_bias

        labels = np.asarray(labels, dtype=np.int64).reshape(-1)
        assert labels.size == Z.shape[0]
        for i in range(0, Z.shape[0], self.chunk):
            Phi = add_bias(self.transform(Z[i:i + self.chunk]))
            head.update(Phi, labels[i:i + self.chunk], int(n_seen_after))

    def predict(self, head, W: np.ndarray, Z: np.ndarray) -> np.ndarray:
        """Predictions for rows shown so far (``head.n_seen`` columns)."""
        from src.head import add_bias

        preds = []
        for i in range(0, Z.shape[0], self.chunk):
            Phi = add_bias(self.transform(Z[i:i + self.chunk]))
            preds.append(np.argmax(Phi @ W, axis=1))
        return np.concatenate(preds)


def stream_eval_lift(Zf, yf_pos, Zt, yt_pos, n_tasks: int, lift: GpuLift,
                     grid=GCV_GRID) -> dict:
    """ReLU lift + per-task GCV ridge (does the embedding need a nonlinear head?)."""
    from src import x9_gcv as x9
    from src.head import RecursiveRidge

    d = lift.M + 1
    head = RecursiveRidge(d, 2 * n_tasks)
    T = int(n_tasks)
    a = np.full((T, T), np.nan)
    pooled, lams = [], []
    for t in range(T):
        cls = [2 * t, 2 * t + 1]
        rows = np.flatnonzero(np.isin(yf_pos, cls))
        lift.update(head, Zf[rows], yf_pos[rows], 2 * (t + 1))
        lam, W, _diag, _ = x9.gcv_solve(head, np.asarray(grid))
        lams.append(float(lam))
        pred = lift.predict(head, W, Zt)
        _score_tasks(a, pred, yt_pos, t, T)
        seen = np.arange(2 * (t + 1))
        pooled.append(_acc(pred[np.isin(yt_pos, seen)],
                           yt_pos[np.isin(yt_pos, seen)]))
    return {"a": a, "pooled_steps": pooled, "lams": lams,
            "head_d": d, "head_k": 2 * T}


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #
def _summ(res: dict, prefix: str, d_head: int, k: int) -> dict:
    from src import x17_gmm_incr as x17

    s = x17.summarize(res["a"], res["pooled_steps"])
    out = {f"{prefix}_at": s["final_acc"],
           f"{prefix}_pooled": s["pooled_acc"],
           f"{prefix}_avg_inc": s["avg_inc_acc"],
           f"{prefix}_forget": s["forgetting"],
           f"{prefix}_mib": (d_head * d_head + d_head * k) * 4 / 2 ** 20}
    if "lam" in res:
        out[f"{prefix}_lambda"] = float(res["lam"])
    if "lams" in res:
        out[f"{prefix}_lambdas"] = [float(v) for v in res["lams"]]
    return out


def run_one(stage: str, variant: str, lambda_ssl: float, order_idx: int,
            seed: int, blocks: dict, device, epochs: int = MAX_EPOCHS,
            lift_m: int = LIFT_M, max_task0: int | None = None,
            max_test: int | None = None) -> dict:
    import torch

    from src.tscil_data import class_order, task_classes

    t_start = time.time()
    order = class_order(DATASET, order_idx)
    tasks = task_classes(DATASET, order, "all")
    n_classes = int(blocks["n_classes"])
    assert len(tasks) * len(tasks[0]) == n_classes
    n_tasks = len(tasks)
    assert tasks == [[2 * t, 2 * t + 1] for t in range(n_tasks)]

    y_fit = blocks["y_fit"]
    yf_pos = position_space(y_fit, order)
    yt_pos = position_space(blocks["y_tst"], order)
    yv_pos = position_space(blocks["y_val"], order)

    rows0 = resolve_task0_rows(yf_pos, [0, 1], "fit")
    rows0e = resolve_task0_rows(position_space(blocks["y_early"], order),
                                [0, 1], "early")
    rows0v = resolve_task0_rows(yv_pos, [0, 1], "val")
    if max_task0 is not None:
        rows0 = rows0[:int(max_task0)]
        rows0e = rows0e[:int(max_task0) // 2 + 1]
        rows0v = rows0v[:int(max_task0) // 2 + 1]
        assert np.unique(yf_pos[rows0]).size == 2

    model = build_encoder(n_input_channels(variant))
    train = train_task0(
        model, blocks["X_fit"][rows0], yf_pos[rows0],
        blocks["X_early"][rows0e],
        position_space(blocks["y_early"], order)[rows0e],
        variant, float(lambda_ssl), int(seed), device, epochs=int(epochs))
    sig_before = encoder_signature(model)

    Xt = blocks["X_tst"] if max_test is None else blocks["X_tst"][:int(max_test)]
    yt_pos = yt_pos if max_test is None else yt_pos[:int(max_test)]
    Pf = encode(model, blocks["X_fit"], variant, device)
    Pv = encode(model, blocks["X_val"], variant, device)
    Pt = encode(model, Xt, variant, device)
    d = int(Pf.shape[1])
    assert d == EMB + 256

    # standardisation: task-0 fit rows only, frozen
    from src.head import standardize_apply, standardize_fit

    mean, std = standardize_fit(Pf[rows0])
    Zf = standardize_apply(Pf, mean, std)
    Zv = standardize_apply(Pv, mean, std)
    Zt = standardize_apply(Pt, mean, std)
    del Pf, Pv, Pt

    sel = select_task0_lambda(Zf, yf_pos, Zv, yv_pos)
    resA = stream_eval(Zf, yf_pos, Zt, yt_pos, n_tasks, sel["lambda"])
    resB = stream_eval_gcv(Zf, yf_pos, Zt, yt_pos, n_tasks)
    out = {"stage": stage, "variant": variant,
           "lambda_ssl": float(lambda_ssl), "order": int(order_idx),
           "seed": int(seed), "n_classes": n_classes, "n_tasks": n_tasks,
           "d": d, "task0_val_acc": sel["val_acc"],
           "task0_lambda": sel["lambda"],
           "task0_n_fit": sel["n_fit"], "task0_n_val": sel["n_val"],
           "best_epoch": train["best_epoch"],
           "epochs_run": train["epochs_run"],
           "train_sec": train["train_sec"],
           "n_task0_train": train["n_train"],
           "lambda_grid": [float(v) for v in LAMBDA_GRID],
           "val_accs": sel["val_accs"]}
    out.update(_summ(resA, "A", resA["head_d"], resA["head_k"]))
    out.update(_summ(resB, "B", resB["head_d"], resB["head_k"]))
    if lift_m and lift_m > 0:
        resL = stream_eval_lift(
            Zf, yf_pos, Zt, yt_pos, n_tasks,
            GpuLift(Zf[rows0], int(lift_m), LIFT_SEED, device))
        out.update(_summ(resL, "lift", resL["head_d"], resL["head_k"]))
        out["lift_m"] = int(lift_m)
        if device != "cpu":
            torch.cuda.empty_cache()
    else:
        out.update({"lift_at": None, "lift_pooled": None,
                    "lift_avg_inc": None, "lift_forget": None,
                    "lift_mib": None, "lift_m": 0})

    assert_encoder_frozen(sig_before, model)
    out["encoder_sha"] = sig_before
    out["encoder_mib"] = (
        sum(p.numel() for p in model.parameters()) * 4 / 2 ** 20)
    out["run_sec"] = float(time.time() - t_start)
    out["run_id"] = (f"x20_{stage}_{variant}_ssl{lambda_ssl:g}"
                     f"_o{order_idx}_s{seed}")
    out["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    out["class_order"] = [int(c) for c in order]
    out["gpu_device"] = str(device)
    return out


# --------------------------------------------------------------------------- #
# bookkeeping
# --------------------------------------------------------------------------- #
def write_metrics(row: dict, dry: bool = False) -> Path:
    run_dir = RESULTS_DIR / ("raw_x20_dry" if dry else "raw_x20") / row["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(row, indent=2) + "\n")
    if dry:
        return run_dir
    path = REPO_ROOT / "experiments" / "results.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(json.dumps({
                "run_id": row["run_id"], "exp_id": EXP_ID,
                "timestamp": row["timestamp"],
                "gpu": row.get("gpu", {}) or row.get("gpu_device"),
                "models": {"impl": "opencode-go/deepseek-v4.1-flash#high",
                           "review": None},
                "params": {"dataset": DATASET, "stage": row["stage"],
                           "variant": row["variant"],
                           "lambda_ssl": row["lambda_ssl"],
                           "order": row["order"], "seed": row["seed"],
                           "lambda_A": row["task0_lambda"],
                           "lift_m": row.get("lift_m")},
                "metrics": {"A_T": row["A_at"],
                            "pooled_acc": row["A_pooled"],
                            "avg_inc_acc": row["A_avg_inc"],
                            "forgetting": row["A_forget"],
                            "A_T_gcv": row["B_at"],
                            "A_T_lift": row.get("lift_at"),
                            "encoder_mib": row["encoder_mib"],
                            "head_mib": row["A_mib"],
                            "task0_val_acc": row["task0_val_acc"]},
                "duration_sec": row["run_sec"], "status": "ok",
                "notes": "task0_encoder_probe",
            }) + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    return run_dir


def load_rows() -> list[dict]:
    rows = []
    if not RAW.is_dir():
        return rows
    for f in sorted(RAW.glob("*/metrics.json")):
        try:
            rows.append(json.loads(f.read_text()))
        except (OSError, ValueError):
            continue
    return rows


def select_config() -> dict:
    """Stage-1 selection on task-0 val only; ties -> lower ssl, then VARIANTS."""
    rows = [r for r in load_rows() if r["stage"] == "s1"]
    if not rows:
        raise RuntimeError("no stage-1 rows yet")
    rank = {v: i for i, v in enumerate(VARIANTS)}
    best = sorted(rows, key=lambda r: (-float(r["task0_val_acc"]),
                                       float(r["lambda_ssl"]),
                                       rank[r["variant"]]))[0]
    # the specified 6-cell grid {I1, I2} x {0, 0.5, 1} decides the primary
    grid = [r for r in rows if r["variant"] in ("I1", "I2")]
    assert grid, "stage 1 needs the {I1, I2} x lambda_ssl grid"
    best_grid = sorted(grid, key=lambda r: (-float(r["task0_val_acc"]),
                                           float(r["lambda_ssl"]),
                                           rank[r["variant"]]))[0]
    sel = {
        "selected": {k: best[k] for k in
                     ("variant", "lambda_ssl", "task0_val_acc",
                      "task0_lambda", "order", "seed", "run_id")},
        "estimated_on": "task-0 VAL rows only",
        "grid_I1_I2_best": {k: best_grid[k] for k in
                            ("variant", "lambda_ssl", "task0_val_acc",
                             "task0_lambda", "run_id")},
        "n_stage1_rows": len(rows),
        "table": sorted(
            [{"run_id": r["run_id"], "variant": r["variant"],
              "lambda_ssl": r["lambda_ssl"],
              "task0_val_acc": r["task0_val_acc"],
              "task0_lambda": r["task0_lambda"]} for r in rows],
            key=lambda r: (-r["task0_val_acc"], r["lambda_ssl"], r["variant"])),
        "chosen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    SELECTION.parent.mkdir(parents=True, exist_ok=True)
    tmp = SELECTION.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(sel, indent=2) + "\n")
    tmp.replace(SELECTION)
    print(f"[x20] selection -> {sel['selected']}", flush=True)
    return sel


def read_selection() -> dict:
    if not SELECTION.is_file():
        raise RuntimeError(f"{SELECTION} missing; run --select after stage 1")
    return json.loads(SELECTION.read_text())


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def _agg(vals):
    v = np.asarray([x for x in vals if x is not None], dtype=np.float64)
    if v.size == 0:
        return float("nan"), float("nan")
    sd = float(v.std(ddof=1)) if v.size > 1 else 0.0
    return float(v.mean()), sd


def _fmt(m, s, nd=2):
    if not np.isfinite(m):
        return "n/a"
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def render_report(rows: list[dict]) -> str:
    rows = sorted(rows, key=lambda r: (r["stage"], r["variant"],
                                       r["lambda_ssl"], r["order"], r["seed"]))
    s1 = [r for r in rows if r["stage"] == "s1"]
    s2 = [r for r in rows if r["stage"] == "s2"]
    lines = [
        "# x20_kestrel_encoder — KESTREL phase 2: task-0 encoder probe "
        "(GrabMyo, EXPLORATORY)",
        "",
        "Hypothesis: a compact encoder trained by SGD on task-0 data only "
        "(supervised + optional NT-Xent), then frozen, recovers TRACE's "
        "transfer where training-free legitimate recipes reach ~74. "
        "References: TRACE 82.46, TRACE random-CNN 73.82, legit "
        "training-free ridge lift ~73.6, leak-free GMM ~74.",
        "",
        "Protocol: GrabMyo, TSCIL dev split (per-class 80/10/10 fit / "
        "early-stop / val); 2 classes/task, class order "
        "`RandomState(1234+o)`, o=0..4. Every fitted object (encoder weights, "
        "BatchNorm running stats, augmentation noise scale, embedding "
        "standardiser, lambda A) reads task-0 **fit** rows of the order only; "
        "early stopping reads the task-0 **early-stop** rows; input variant "
        "and `lambda_ssl` are chosen on task-0 **val** rows. The encoder is "
        "frozen after task 0 (SHA-256 of the state is compared before/after "
        "the incremental loop). Heads: A = lambda from task-0 val "
        "(logspace(-3,7,21), frozen); B = per-task GCV from the recursive "
        "sufficient statistics; lift = ReLU lift M=8000 + per-task GCV.",
        "",
    ]
    if s1:
        lines += [
            "## Stage 1 — grid (order 0, seed 0), selected on task-0 val",
            "",
            "| run | input | lambda_ssl | task-0 val acc | lambda A | "
            "A_T (A) | pooled (A) | avg inc (A) | forget (A) | A_T (B) | "
            "A_T (lift) | encoder MiB | head MiB | train s |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in s1:
            lines.append(
                f"| {r['run_id']} | {r['variant']} | {r['lambda_ssl']:g} | "
                f"{r['task0_val_acc']:.2f} | {r['task0_lambda']:.3g} | "
                f"{r['A_at']:.2f} | {r['A_pooled']:.2f} | "
                f"{r['A_avg_inc']:.2f} | {r['A_forget']:.2f} | "
                f"{r['B_at']:.2f} | "
                f"{'n/a' if r.get('lift_at') is None else format(r['lift_at'], '.2f')} | "
                f"{r['encoder_mib']:.2f} | {r['A_mib']:.2f} | "
                f"{r['train_sec']:.0f} |")
        if SELECTION.is_file():
            sel = json.loads(SELECTION.read_text())
            lines += ["", "Selection file `results/x20_kestrel/selection.json`: "
                      f"**{sel['selected']['variant']}, "
                      f"lambda_ssl={sel['selected']['lambda_ssl']:g}** "
                      f"(task-0 val acc {sel['selected']['task0_val_acc']:.2f}, "
                      f"lambda A {sel['selected']['task0_lambda']:.3g}); "
                      f"best of the specified {{I1, I2}} grid: "
                      f"{sel['grid_I1_I2_best']['variant']}, "
                      f"lambda_ssl={sel['grid_I1_I2_best']['lambda_ssl']:g} "
                      f"(val {sel['grid_I1_I2_best']['task0_val_acc']:.2f})."]
        lines.append("")

    if s2:
        lines += [
            "## Stage 2 — selected config, orders 0-4 (seed 0), one row per run",
            "",
            "| run | order | seed | A_T (A) | pooled (A) | avg inc (A) | "
            "forget (A) | A_T (B/GCV) | A_T (lift/GCV) | encoder MiB | "
            "head MiB (A) | train s | total s |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in s2:
            lines.append(
                f"| {r['run_id']} | {r['order']} | {r['seed']} | "
                f"{r['A_at']:.2f} | {r['A_pooled']:.2f} | "
                f"{r['A_avg_inc']:.2f} | {r['A_forget']:.2f} | "
                f"{r['B_at']:.2f} | "
                f"{'n/a' if r.get('lift_at') is None else format(r['lift_at'], '.2f')} | "
                f"{r['encoder_mib']:.2f} | {r['A_mib']:.2f} | "
                f"{r['train_sec']:.0f} | {r['run_sec']:.0f} |")

        lines += [
            "",
            "## Stage 2 summary (mean ± SD over runs)",
            "",
            "| seed set | head | n | A_T | pooled | avg inc | forgetting |",
            "|---|---|---|---|---|---|---|",
        ]
        seeds = sorted({r["seed"] for r in s2})
        groups = [("seed 0 (primary)", [r for r in s2 if r["seed"] == 0])]
        if len(seeds) > 1:
            groups.append((f"seeds {min(seeds)}-{max(seeds)}",
                           s2))
        for label, sub in groups:
            if not sub:
                continue
            for head, prefix in (("A (task-0 val lambda)", "A"),
                                 ("B (per-task GCV)", "B"),
                                 ("lift M=8000 + GCV", "lift")):
                if sub[0].get(f"{prefix}_at") is None:
                    continue
                cells = []
                for key in ("at", "pooled", "avg_inc", "forget"):
                    m, sd = _agg([r.get(f"{prefix}_{key}") for r in sub])
                    cells.append(_fmt(m, sd))
                lines.append(f"| {label} | {head} | {len(sub)} | "
                             + " | ".join(cells) + " |")
        m_a, sd_a = _agg([r["A_at"] for r in s2 if r["seed"] == 0])
        lines += [
            "",
            f"**Stage 2 mean ± SD (lambda A, seed 0, 5 orders): "
            f"{m_a:.2f} ± {sd_a:.2f}** (TRACE 82.46: {m_a - TRACE:+.2f}; "
            f"TRACE random-CNN 73.82: {m_a - TRACE_RANDOM_CNN:+.2f}; "
            f"legit ridge lift 73.6: {m_a - LEGIT_RIDGE_LIFT:+.2f}; "
            f"leak-free GMM 74: {m_a - LEAK_FREE_GMM:+.2f}).",
            "",
            "A_T = mean over tasks of that task's test accuracy at the end of "
            "the stream; pooled = accuracy over all test samples; avg inc = "
            "mean over steps of seen-class pooled test accuracy; forgetting = "
            "mean over tasks of (best post-arrival accuracy − final "
            "accuracy); encoder MiB = fp32 encoder parameters; head MiB = "
            "fp32 ridge state (G plus C, final label count).",
            "",
            "Methods note: lambda A is the mean of a 21-point grid chosen on "
            "task-0 val and frozen; lambda B is re-chosen by GCV at every task "
            "step from G/C only; the lift head applies `relu(Z R)` (M=8000, "
            "R~N(0,1/d), seed 0) with task-0-frozen lifted statistics and "
            "per-task GCV.",
        ]
    return "\n".join(lines) + "\n"


def write_report() -> Path:
    rows = load_rows()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    text = render_report(rows)
    tmp = REPORT.with_suffix(".md.tmp")
    tmp.write_text(text)
    tmp.replace(REPORT)
    print(f"[x20] report {REPORT} ({len(rows)} runs)", flush=True)
    return REPORT


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stage", choices=("1", "2"), default="1")
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--ssl", default=",".join(f"{v:g}" for v in LAMBDA_SSL_GRID))
    p.add_argument("--orders", default="0")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    p.add_argument("--lift-m", type=int, default=LIFT_M)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--gpu-uuid", default=None,
                   help="CUDA UUID of the GPU to use (default: least-used idle)")
    p.add_argument("--max-gpu-used-mib", type=int, default=500)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--select", action="store_true")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--no-report", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.report_only:
        write_report()
        return 0
    if args.select:
        select_config()
        write_report()
        return 0
    for var in THREAD_ENV_VARS:
        os.environ[var] = str(int(args.threads))

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    ssls = [float(v) for v in args.ssl.split(",") if v.strip()]
    orders = [int(v) for v in args.orders.split(",") if v.strip()]
    for v in variants:
        assert v in VARIANTS, v
    dry = bool(args.dry_run)

    if args.stage == "2" and not dry:
        sel = read_selection()
        want_v = sel["selected"]["variant"]
        want_s = float(sel["selected"]["lambda_ssl"])
        assert variants == [want_v], (variants, want_v)
        assert ssls == [want_s], (ssls, want_s)

    epochs = 2 if dry else int(args.epochs)
    lift_m = min(int(args.lift_m), 200) if dry else int(args.lift_m)
    max_task0 = 400 if dry else None
    max_test = 600 if dry else None

    device, ginfo = select_device(bool(args.cpu), args.gpu_uuid,
                                  int(args.max_gpu_used_mib))
    print(f"[x20] stage={args.stage} device={device} {ginfo} "
          f"variants={variants} ssl={ssls} orders={orders} "
          f"epochs={epochs} lift_m={lift_m}", flush=True)
    import torch

    if device == "cpu":
        torch.set_num_threads(int(args.threads))

    blocks = load_blocks(int(args.seed))
    if dry:
        rng = np.random.default_rng(int(args.seed))
        for k in ("X_fit", "X_early", "X_val", "X_tst"):
            n = blocks[k].shape[0]
            keep = np.sort(rng.choice(n, size=min(n, 4000), replace=False))
            blocks[k] = blocks[k][keep]
            yk = "y_" + k[2:]
            blocks[yk] = blocks[yk][keep]
    print(f"[x20] grabmyo n={blocks['y_fit'].size}/"
          f"{blocks['y_early'].size}/{blocks['y_val'].size}/"
          f"{blocks['y_tst'].size}", flush=True)

    for variant in variants:
        for ssl in ssls:
            for order in orders:
                row = run_one(args.stage, variant, ssl, order, int(args.seed),
                              blocks, device, epochs=epochs, lift_m=lift_m,
                              max_task0=max_task0, max_test=max_test)
                row["gpu"] = ginfo
                write_metrics(row, dry=dry)
                print(f"[x20] {row['run_id']} val0={row['task0_val_acc']:.2f} "
                      f"lamA={row['task0_lambda']:.3g} "
                      f"A_T={row['A_at']:.2f} pooled={row['A_pooled']:.2f} "
                      f"avg_inc={row['A_avg_inc']:.2f} "
                      f"forget={row['A_forget']:.2f} "
                      f"B_T={row['B_at']:.2f} "
                      f"lift_T={row.get('lift_at')} "
                      f"train={row['train_sec']:.0f}s "
                      f"total={row['run_sec']:.0f}s", flush=True)
                if not dry and not args.no_report:
                    write_report()
    if not dry and args.stage == "1" and not args.no_report:
        write_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
