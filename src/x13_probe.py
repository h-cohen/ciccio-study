"""Spec x13_novel probe runner: features + head -> metrics, results.jsonl, report.

Feature variants (all built from the x4 [x, |x|, env] EMG channel stack, the
dev split of src.featcache, seed 0):

    base   conv input = [x, |x|, env]
    spec   conv input = base + per-channel log rFFT magnitude resampled to L
           plus per-channel log band powers (8 bands) as extra features  (N2)
    spat   conv input = base + bipolar adjacent-electrode differences
           (forearm 0..15, wrist 16..27) plus the 4-band filter-bank
           covariance log-map (406 features per band)                    (N3)
    all    spec + spat                                                 (N6)

Each variant caches, per split, the four pooling blocks of the N1 transform
(ppv, max, mpv, lspv) and the extra descriptor blocks, as float32 .npy under
``cache/features/x13_<variant>/<dataset>_s0/``.  A run selects a pooling subset
(e.g. ``ppv+max``) and a head; lambda is chosen on val over
logspace(-6, 7, 27), the test split is reporting only.

CLI
    uv run --project gpu python -m src.x13_probe --probe N1 --dataset grabmyo \\
        --variant base --pooling ppv+max --head lift --gpu 0
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
)


def _preparse(argv):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--threads", type=int, default=None)
    k, _ = p.parse_known_args(argv)
    return k.threads


_THREADS = _preparse(sys.argv[1:])
if _THREADS is not None:
    for _v in THREAD_ENV_VARS:
        os.environ[_v] = str(_THREADS)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402

from src import featcache  # noqa: E402
from src import gpu_ridge as gr  # noqa: E402
from src import x4_grabmyo as x4  # noqa: E402
from src import x13_heads as xh  # noqa: E402
from src import x13_minirocket as mr  # noqa: E402
from src import x2_probe as x2  # noqa: E402
from src.tscil_data import DATASETS, load_dataset, preset_order  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_ID = "x13_novel"
POOL_BLOCKS = mr.POOLINGS
EXTRA_BLOCKS = ("bandpower", "fbcov")
VARIANTS = ("base", "spec", "spat", "all", "desc")
N_BANDS_POWER = 8
N_BANDS_FB = 4
LOG_EPS = 1e-6
SPLITS = ("fit", "val", "test")

# Two of the eight GPU slots on this node are broken, so CUDA ordinals (the
# values of CUDA_VISIBLE_DEVICES) do not equal nvidia-smi indices.  Map verified
# by matching torch's device UUID with `nvidia-smi -L` on this machine; the
# mapping is re-verified at run start in select_device().
CUDA_TO_SMI = {0: 0, 1: 1, 2: 2, 3: 4, 4: 6, 5: 7}
MAX_GPU_USED_MIB = 500


def _smi_used_mib(smi: int) -> int:
    out = subprocess.run(
        ["nvidia-smi", "-i", str(int(smi)), "--query-gpu=memory.used",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True).stdout.strip()
    return int(out.splitlines()[0])


def _smi_uuid(smi: int) -> str:
    out = subprocess.run(
        ["nvidia-smi", "-i", str(int(smi)), "--query-gpu=uuid",
         "--format=csv,noheader"],
        check=True, capture_output=True, text=True).stdout.strip()
    return out.splitlines()[0].replace("GPU-", "")


def select_device(ordinal: int):
    """Bind torch to CUDA ordinal ``ordinal``; verify it is the intended GPU."""
    import torch

    ordinal = int(ordinal)
    smi = CUDA_TO_SMI.get(ordinal, ordinal)
    used = _smi_used_mib(smi)
    if used > MAX_GPU_USED_MIB:
        raise RuntimeError(f"GPU smi={smi} already uses {used} MiB "
                           f"(> {MAX_GPU_USED_MIB}); pick another GPU")
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is not None and vis.strip() != str(ordinal):
        raise RuntimeError(f"CUDA_VISIBLE_DEVICES={vis!r} conflicts with "
                           f"--gpu {ordinal}")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(ordinal)
    if not torch.cuda.is_available():
        raise RuntimeError(f"torch sees no CUDA device for ordinal {ordinal}")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    uuid = str(torch.cuda.get_device_properties(0).uuid)
    assert uuid == _smi_uuid(smi), (uuid, smi)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    free, total = torch.cuda.mem_get_info(device)
    info = {"cuda_ordinal": ordinal, "smi_index": int(smi),
            "gpu_name": torch.cuda.get_device_name(device),
            "gpu_used_mib_before": int(used),
            "vram_free_mib": int(free // 2 ** 20),
            "vram_total_mib": int(total // 2 ** 20),
            "uuid": uuid,
            "torch_version": torch.__version__,
            "torch_cuda": torch.version.cuda}
    return device, info


# --------------------------------------------------------------------------- #
# derived channels / features (all data free, per sample)
# --------------------------------------------------------------------------- #
def log_rfft_channels(X: np.ndarray) -> np.ndarray:
    """log |rFFT(x)| resampled to length L (TRACE-style spectral input series)."""
    X = np.asarray(X, dtype=np.float32)
    n, C, L = X.shape
    mag = np.log(np.abs(np.fft.rfft(X, axis=2)) + LOG_EPS).astype(np.float32)
    F = mag.shape[2]
    pos = np.linspace(0.0, F - 1.0, L)
    i0 = np.clip(np.floor(pos).astype(np.int64), 0, F - 2)
    i1 = i0 + 1
    frac = (pos - i0).astype(np.float32)
    out = mag[:, :, i0] * (1.0 - frac) + mag[:, :, i1] * frac
    out = out.astype(np.float32)
    assert out.shape == (n, C, L) and np.isfinite(out).all()
    return out


def band_powers(X: np.ndarray, n_bands: int = N_BANDS_POWER) -> np.ndarray:
    """Per-channel log band power over n_bands equal FFT bands: (n, C*n_bands)."""
    X = np.asarray(X, dtype=np.float64)
    n, C, _ = X.shape
    spec = np.fft.rfft(X, axis=2)
    power = spec.real ** 2 + spec.imag ** 2
    bands = np.array_split(np.arange(power.shape[2]), n_bands)
    assert len(bands) == n_bands and all(b.size > 0 for b in bands)
    feats = np.stack([np.log(power[:, :, b].sum(axis=2) + LOG_EPS)
                      for b in bands], axis=2)
    out = feats.reshape(n, C * n_bands).astype(np.float32)
    assert out.shape == (n, C * n_bands) and np.isfinite(out).all()
    return out


def bipolar_channels(X: np.ndarray) -> np.ndarray:
    """Adjacent-electrode differences inside the forearm (0..15) and wrist
    (16..27) blocks of the GrabMyo montage: 15 + 11 = 26 channels."""
    X = np.asarray(X, dtype=np.float32)
    n, C, L = X.shape
    assert C == 28, f"GrabMyo montage expected, got C={C}"
    parts = [X[:, i] - X[:, i + 1] for i in range(0, 15)]
    parts += [X[:, i] - X[:, i + 1] for i in range(16, 27)]
    out = np.stack(parts, axis=1).astype(np.float32)
    assert out.shape == (n, 26, L) and np.isfinite(out).all()
    return out


def fbcov_features(X: np.ndarray, n_bands: int = N_BANDS_FB,
                   chunk: int = 4096) -> np.ndarray:
    """Filter-bank covariance log-map (numpy reference; see fbcov_features_gpu)."""
    X = np.asarray(X, dtype=np.float64)
    n, C, L = X.shape
    spec = np.fft.rfft(X, axis=2)
    bands = np.array_split(np.arange(spec.shape[2]), n_bands)
    assert len(bands) == n_bands and all(b.size > 0 for b in bands)
    d = C * (C + 1) // 2
    out = np.empty((n, n_bands * d), dtype=np.float32)
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        for bi, band in enumerate(bands):
            Fb = np.zeros_like(spec[i0:i1])
            Fb[:, :, band] = spec[i0:i1][:, :, band]
            xb = np.fft.irfft(Fb, n=L, axis=2).astype(np.float32)
            out[i0:i1, bi * d:(bi + 1) * d] = x4.cov_tangent_features(xb)
    assert out.shape == (n, n_bands * d) and np.isfinite(out).all()
    return out


def fbcov_features_gpu(X: np.ndarray, device, n_bands: int = N_BANDS_FB,
                       chunk: int = 8192) -> np.ndarray:
    """Filter-bank covariance log-map computed with batched GPU eigh (float64).

    For each of n_bands equal rFFT bands: band-limit the signal, covariance
    x x^T / L + eps I, symmetric matrix log, upper triangle (406 features).
    Matches fbcov_features() to float32 precision.
    """
    import torch

    X = np.asarray(X, dtype=np.float32)
    n, C, L = X.shape
    d = C * (C + 1) // 2
    F = L // 2 + 1
    bands = np.array_split(np.arange(F), n_bands)
    assert len(bands) == n_bands and all(b.size > 0 for b in bands)
    iu = torch.triu_indices(C, C, device=device)
    eye = torch.eye(C, dtype=torch.float64, device=device)
    out = np.empty((n, n_bands * d), dtype=np.float32)
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        Fc = torch.fft.rfft(torch.from_numpy(np.ascontiguousarray(X[i0:i1]))
                            .to(device=device, dtype=torch.float64), dim=2)
        for bi, band in enumerate(bands):
            Fb = torch.zeros_like(Fc)
            Fb[:, :, band] = Fc[:, :, band]
            xb = torch.fft.irfft(Fb, n=L, dim=2)
            cov = (xb @ xb.transpose(1, 2)) / float(L) + 1e-6 * eye
            evals, evecs = torch.linalg.eigh(cov)
            assert bool((evals > 0).all())
            lg = (evecs * evals.log().unsqueeze(1)) @ evecs.transpose(1, 2)
            out[i0:i1, bi * d:(bi + 1) * d] = \
                lg[:, iu[0], iu[1]].cpu().numpy()
        del Fc
    assert out.shape == (n, n_bands * d) and np.isfinite(out).all()
    return out


def conv_inputs(variant: str, X: np.ndarray, device=None):
    """(conv input channels, extra descriptor blocks) for one variant."""
    assert variant in VARIANTS, variant
    A = [x4.emg_channels(X)]
    extras = {}
    if variant in ("spec", "all"):
        A.append(log_rfft_channels(X))
        extras["bandpower"] = band_powers(X)
    if variant in ("spat", "all"):
        A.append(bipolar_channels(X))
        extras["fbcov"] = (fbcov_features(X) if device is None
                           else fbcov_features_gpu(X, device))
    if variant == "desc":            # N6: descriptors only, base conv channels
        extras["bandpower"] = band_powers(X)
        extras["fbcov"] = (fbcov_features(X) if device is None
                           else fbcov_features_gpu(X, device))
    out = np.concatenate(A, axis=1).astype(np.float32)
    assert out.ndim == 3 and np.isfinite(out).all()
    return out, extras


# --------------------------------------------------------------------------- #
# feature cache
# --------------------------------------------------------------------------- #
def cache_dir(variant: str, dataset: str, seed: int, dry: bool,
              cache_root: str) -> Path:
    tag = "_dry" if dry else ""
    return Path(cache_root) / "features" / f"x13_{variant}" / \
        f"{dataset}_s{seed}{tag}"


def _expected_meta(variant, dataset, seed, dry, blocks, n_kernels):
    return {"version": 1, "variant": variant, "dataset": dataset,
            "seed": int(seed), "dry_run": bool(dry),
            "split": featcache.SPLIT_DESC, "n_kernels": int(n_kernels),
            "n_fit": int(blocks["X_fit"].shape[0]),
            "n_val": int(blocks["X_val"].shape[0]),
            "n_test": int(blocks["X_tst"].shape[0]),
            "n_classes": int(blocks["n_classes"]),
            "length": int(blocks["X_fit"].shape[2])}


def load_cached(variant, dataset, seed, dry, cache_root, blocks, n_kernels):
    cdir = cache_dir(variant, dataset, seed, dry, cache_root)
    man = cdir / "meta.json"
    if not man.is_file():
        return None
    try:
        got = json.loads(man.read_text())
        exp = _expected_meta(variant, dataset, seed, dry, blocks, n_kernels)
        if any(got.get(k) != v for k, v in exp.items()):
            return None
        out = {}
        for blk in POOL_BLOCKS + EXTRA_BLOCKS:
            f = cdir / f"{blk}_fit.npy"
            if not f.is_file():
                if blk in EXTRA_BLOCKS:
                    continue
                return None
            per_split = {}
            for split in SPLITS:
                arr = np.load(cdir / f"{blk}_{split}.npy", mmap_mode="r")
                per_split[split] = np.asarray(arr, dtype=np.float32)
            out[blk] = per_split
        return out, got
    except (OSError, ValueError, KeyError, TypeError):
        return None


def build_cached(variant, dataset, seed, dry, cache_root, blocks, n_kernels,
                 device, batch=64):
    from src import x4_grabmyo as _x4  # noqa: F401  (documented reuse)

    cdir = cache_dir(variant, dataset, seed, dry, cache_root)
    cdir.mkdir(parents=True, exist_ok=True)
    Xs = [blocks["X_fit"], blocks["X_val"], blocks["X_tst"]]
    t0 = time.perf_counter()
    A, extras = [], {k: [] for k in EXTRA_BLOCKS}
    for X in Xs:
        a, ex = conv_inputs(variant, X, device=device)
        A.append(a)
        for k in EXTRA_BLOCKS:
            if k in ex:
                extras[k].append(ex[k])
        del ex
    t_conv = time.perf_counter() - t0
    params = mr.fit_params(A[0], n_kernels=n_kernels, seed=seed)
    params.save(cdir / "params.npz")
    t0 = time.perf_counter()
    out = {blk: {s: None for s in SPLITS} for blk in POOL_BLOCKS}
    for s, a in zip(SPLITS, A):
        res = mr.transform_poolings(a, params, poolings=POOL_BLOCKS,
                                    device=device, batch=batch, progress=True)
        for blk in POOL_BLOCKS:
            out[blk][s] = res[blk]
            np.save(cdir / f"{blk}_{s}.npy", res[blk])
        del res
    t_conv += time.perf_counter() - t0
    for k in EXTRA_BLOCKS:
        if extras[k]:
            out[k] = {s: extras[k][i] for i, s in enumerate(SPLITS)}
            for s in SPLITS:
                np.save(cdir / f"{k}_{s}.npy", out[k][s])
    meta = {**_expected_meta(variant, dataset, seed, dry, blocks, n_kernels),
            "conv_channels": int(params.n_channels),
            "conv_seconds": float(t_conv),
            "d_pooling": int(params.n_features),
            "extra_dims": {k: int(v[0].shape[1]) for k, v in extras.items() if v},
            "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (cdir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[x13] built {cdir} conv_channels={params.n_channels} "
          f"d={params.n_features} extras={meta['extra_dims']} "
          f"conv={t_conv:.1f}s", flush=True)
    return out, meta


# --------------------------------------------------------------------------- #
# heads
# --------------------------------------------------------------------------- #
def retained_mib(head: str, d: int, n_fit: int, M: int, K: int, pca: int,
                 n_classes: int) -> float:
    """fp32 incremental-deployment state (bytes -> MiB), documented in report."""
    if head == "ridge":
        return (d + 1) ** 2 * 4 / 2 ** 20
    if head == "lift":
        return (M + 1) ** 2 * 4 / 2 ** 20
    if head == "ens":
        return K * (M + 1) ** 2 * 4 / 2 ** 20
    if head == "width":
        return n_fit ** 2 * 4 / 2 ** 20
    if head in ("qda", "lda"):
        return (d * pca + n_classes * (pca * pca + pca)) * 4 / 2 ** 20
    raise ValueError(head)


def run_head(args, Phi, y, device, n_classes, head, dry):
    Pf, Pv, Pt = Phi
    Zf, Zv, Zt, _ = gr.standardize_np((Pf, Pv, Pt))
    del Pf, Pv, Pt
    d = int(Zf.shape[1])
    Y = gr.one_hot(y["fit"], n_classes)
    lam = np.array(xh.LAMBDA_GRID, dtype=np.float64)
    t0 = time.perf_counter()
    extra = {}
    if head == "ridge":
        res = xh.solve_ridge(Zf, Y, Zv, y["val"], Zt, y["test"], lam, device)
    elif head == "lift":
        R = np.asarray(x2.random_projection(d, args.M, args.seed),
                       dtype=np.float32)
        res = xh.solve_lift(Zf, Y, Zv, y["val"], Zt, y["test"], R, lam, device)
        del R
    elif head == "ens":
        H = (d + 1) * args.M
        assert H * 4 < 8 * (2 ** 30), "ensemble rows too large"
        res = xh.solve_lift_ensemble(Zf, Y, Zv, y["val"], Zt, y["test"],
                                     args.M, list(range(args.K)), lam, device)
    elif head == "width":
        res = xh.solve_lift_width(Zf, Y, Zv, y["val"], Zt, y["test"],
                                  args.M, args.seed, lam, device)
    elif head in ("qda", "lda"):
        t_order = preset_order(args.dataset)
        cpt = int(DATASETS[args.dataset]["classes_per_task"])
        task0 = set(t_order[:cpt])
        rows = np.flatnonzero(np.isin(y["fit"], list(task0)))
        assert rows.size > args.pca + 10, rows.size
        proj = xh.PCAProjector(args.pca, device=device, seed=args.seed)
        proj.fit(Zf[rows])
        head_g = xh.GaussianHead(args.pca, n_classes, kind=head)
        Pfit = proj.transform(Zf)
        for c in range(n_classes):
            sel = y["fit"] == c
            assert sel.sum() > args.pca, (c, sel.sum())
            head_g.add_class(c, Pfit[sel])
        head_g.finalize()
        Pv = proj.transform(Zv)
        Pt = proj.transform(Zt)
        val_logits = head_g.logits(Pv)
        test_logits = head_g.logits(Pt)
        val_acc = gr.accuracy(val_logits.argmax(1), y["val"])
        pred = test_logits.argmax(1)
        res = {"lambda": float("nan"), "lambda_idx": -1, "edge": False,
               "val_acc": float(val_acc), "val_accs": [float(val_acc)],
               "test_acc": gr.accuracy(pred, y["test"]),
               "macro_test": gr.macro_accuracy(pred, y["test"]),
               "solver": f"pca{args.pca}_{head}", "eigh_dtype": "n/a",
               "eigh_plan": {}, "checks": {}, "path": f"gaussian_{head}"}
        extra = {"pca": int(args.pca), "task0_classes": sorted(task0),
                 "n_task0_rows": int(rows.size),
                 "shrinkage_per_class": [float(head_g.stats[c].shrunk()[1])
                                         for c in range(n_classes)]}
    else:
        raise SystemExit(f"unknown head {head}")
    t_head = time.perf_counter() - t0
    res["peak_mib"] = int(torch_peak(device))
    res["time_sec"] = {**res.get("time_sec", {}), "head": float(t_head)}
    return res, d, extra, Zf.shape[0]


def torch_peak(device):
    import torch

    return int(torch.cuda.max_memory_allocated(device) // 2 ** 20)


# --------------------------------------------------------------------------- #
# bookkeeping
# --------------------------------------------------------------------------- #
def _append_results_jsonl(row: dict) -> None:
    import fcntl

    path = REPO_ROOT / "experiments" / "results.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(json.dumps(row) + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--probe", default="N1")
    p.add_argument("--dataset", default="grabmyo")
    p.add_argument("--variant", default="base", choices=VARIANTS)
    p.add_argument("--pooling", default="ppv")
    p.add_argument("--extras", default="all",
                   help="comma list of cached descriptor blocks to append "
                        "(bandpower,fbcov) or 'none'")
    p.add_argument("--head", default="ridge",
                   choices=("ridge", "lift", "ens", "width", "qda", "lda"))
    p.add_argument("--M", type=int, default=xh.LIFT_M)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--pca", type=int, default=512)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--n-kernels", type=int, default=10_000)
    p.add_argument("--cache-root", default=str(REPO_ROOT / "cache"))
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force-build", action="store_true")
    p.add_argument("--notes", default="")
    p.add_argument("--build-only", action="store_true",
                   help="build/validate the feature cache and exit")
    p.add_argument("--no-report", action="store_true")
    return p


def main(argv=None) -> dict:
    args = build_parser().parse_args(argv)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    from src import x13_report

    dry = bool(args.dry_run)
    pooling = [s for s in args.pooling.split("+") if s]
    for s in pooling:
        assert s in POOL_BLOCKS, s
    assert len(set(pooling)) == len(pooling)

    t_start = time.perf_counter()
    blocks = featcache.dev_split(args.dataset, args.seed, dry)
    y = {"fit": blocks["y_fit"], "val": blocks["y_val"], "test": blocks["y_tst"]}
    n_classes = int(blocks["n_classes"])
    n_kernels = 1000 if dry else int(args.n_kernels)

    device, ginfo = select_device(args.gpu)
    print(f"[x13] cuda={args.gpu} smi={ginfo['smi_index']} "
          f"{ginfo['gpu_name']} free={ginfo['vram_free_mib']}MiB "
          f"torch={ginfo['torch_version']}/cu{ginfo['torch_cuda']}", flush=True)

    t0 = time.perf_counter()
    hit = None if args.force_build else load_cached(
        args.variant, args.dataset, args.seed, dry, args.cache_root, blocks,
        n_kernels)
    if hit is not None:
        cache, meta = hit
        cache_hit = True
    else:
        cache, meta = build_cached(args.variant, args.dataset, args.seed, dry,
                                   args.cache_root, blocks, n_kernels, device,
                                   batch=args.batch)
        cache_hit = False
    t_feat = time.perf_counter() - t0

    if args.build_only:
        print(f"[x13] build-only {args.variant}/{args.dataset} "
              f"conv={meta.get('conv_channels')} "
              f"extras={meta.get('extra_dims')} {t_feat:.1f}s", flush=True)
        return {"run_id": f"build_{args.variant}_{args.dataset}", "build": True}

    want = [s for s in args.extras.split(",") if s]
    if args.extras.strip() == "all":
        want = list(EXTRA_BLOCKS)
    if args.extras.strip() == "none":
        want = []
    for b in want:
        assert b in EXTRA_BLOCKS, b
    extras_used = [b for b in EXTRA_BLOCKS if b in cache and b in want]
    Phi = tuple(np.hstack([cache[b][s] for b in pooling]
                          + [cache[b][s] for b in extras_used])
                for s in SPLITS)
    for z in Phi:
        assert np.isfinite(z).all()
    d_raw = int(Phi[0].shape[1])
    print(f"[x13] features={args.variant}+{args.pooling}"
          f"{'+' + '+'.join(extras_used) if extras_used else ''} d={d_raw} "
          f"n={Phi[0].shape[0]}/{Phi[1].shape[0]}/{Phi[2].shape[0]} "
          f"cache={'hit' if cache_hit else 'built'} feat_time={t_feat:.1f}s",
          flush=True)

    res, d, extra, n_fit = run_head(args, Phi, y, device, n_classes, args.head,
                                    dry)
    mem = retained_mib(args.head, d, n_fit, args.M, args.K, args.pca,
                       n_classes)
    total = time.perf_counter() - t_start

    head_tag = {"ridge": "ridge", "lift": f"lift{args.M // 1000}k",
                "ens": f"ens{args.K}x{args.M // 1000}k",
                "width": f"width{args.M // 1000}k" if args.M >= 1000
                else f"width{args.M}",
                "qda": f"qda{args.pca}", "lda": f"lda{args.pca}"}[args.head]
    extras_tag = ("_" + "+".join(extras_used)) if extras_used else ""
    run_id = (f"x13_{args.probe}_{args.dataset}_{args.variant}"
              f"{extras_tag}_{args.pooling}_{head_tag}_s{args.seed}"
              + ("_dry" if dry else ""))
    run_dir = Path(args.results_dir) / "raw_x13" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "run_id": run_id, "exp_id": EXP_ID, "probe": args.probe,
        "dataset": args.dataset, "variant": args.variant,
        "pooling": args.pooling, "extras": extras_used, "head": args.head,
        "head_tag": head_tag, "M": int(args.M) if args.head in
        ("lift", "ens", "width") else None,
        "K": int(args.K) if args.head == "ens" else None,
        "pca": int(args.pca) if args.head in ("qda", "lda") else None,
        "seed": int(args.seed), "dry_run": dry, "d": int(d),
        "d_raw": d_raw, "n_classes": n_classes, "n_fit": int(n_fit),
        "n_val": int(Phi[1].shape[0]), "n_test": int(Phi[2].shape[0]),
        "lambda": float(res["lambda"]), "edge": bool(res["edge"]),
        "val_acc": float(res["val_acc"]), "test_acc": float(res["test_acc"]),
        "macro_test": float(res["macro_test"]),
        "solver": res["solver"], "path": res.get("path"),
        "eigh_dtype": res.get("eigh_dtype"), "eigh_plan": res.get("eigh_plan"),
        "checks": res.get("checks"), "members": res.get("members"),
        "retained_mib": float(mem), "peak_mib": int(res.get("peak_mib", 0)),
        "split": featcache.SPLIT_DESC, "test_used_for_reporting_only": True,
        "lambda_grid": [float(v) for v in xh.LAMBDA_GRID],
        "val_accs": [float(v) for v in res["val_accs"]],
        "time_sec": {"features": float(t_feat), **res["time_sec"],
                     "total": float(total)},
        "gpu": ginfo, "cache": "hit" if cache_hit else "built",
        "feature_meta": {k: v for k, v in meta.items()},
        "notes": args.notes,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        **extra,
    }
    assert np.isfinite([metrics["val_acc"], metrics["test_acc"],
                        metrics["macro_test"]]).all()
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    if not dry:
        _append_results_jsonl({
            "run_id": run_id, "exp_id": EXP_ID,
            "timestamp": metrics["timestamp"], "gpu": int(args.gpu),
            "models": {"impl": "opencode-go/deepseek-v4.1-flash#high",
                       "review": None},
            "params": {"dataset": args.dataset, "variant": args.variant,
                       "pooling": args.pooling, "head": args.head,
                       "M": metrics["M"], "K": metrics["K"],
                       "pca": metrics["pca"], "seed": int(args.seed),
                       "d": int(d), "n_fit": int(n_fit)},
            "metrics": {"val_acc": metrics["val_acc"],
                        "test_acc": metrics["test_acc"],
                        "macro_test": metrics["macro_test"],
                        "lambda": metrics["lambda"],
                        "retained_mib": metrics["retained_mib"]},
            "duration_sec": float(total),
            "status": "ok",
            "notes": f"{args.probe} {res['solver']}",
        })
    print(f"[x13] {run_id}: d={d} solver={res['solver']} "
          f"val={res['val_acc']:.2f} test={res['test_acc']:.2f} "
          f"macro={res['macro_test']:.2f} lam={res['lambda']:.4g}"
          f"{'*' if res['edge'] else ''} mem={mem:.0f}MiB "
          f"time={total:.1f}s", flush=True)
    if not args.no_report and not dry:
        x13_report.write_report(results_dir=args.results_dir)
    return metrics


if __name__ == "__main__":
    raise SystemExit(0 if main() is not None else 1)
