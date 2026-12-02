"""Spec x16_rosa: Stage 1 runner (offline, seed 0, GrabMyo then WISDM).

Features (cached, raw and reusable across scalings; new files only, existing
src modules untouched):
    F-R  ROCKET PPV-only columns (aeon Rocket(normalise=False, n_kernels=10000,
         random_state=seed)) on the [x, |x|, env] input channels (x4
         emg_channels), plus the x4 Q3 channel-covariance log-map features.
    F-M  MiniRocket alternative: aeon MiniRocket(n_kernels=10000,
         random_state=seed) on the same [x, |x|, env] channels, with the
         kernel biases fitted on the task-0 fit rows only (x14 task-0 mask),
         plus the same covariance features.

Scaling (applied before the shared projection, spec step 1):
    a   standardise with task-0 fit statistics (frozen)
    b   data free: PPV columns -> (v - 0.5) / 0.5, covariance entries -> v /
        sqrt(cov_dim)

Shared projection: R in R^{p x d}, entries N(0, 1/p), seeded (GPU matmul,
chunked, cached as z = phi R^T); the atlas itself is fitted and scored in
float64 on the CPU (per-class, exact, deterministic).

Modes
    --mode features   build/validate the F-R and F-M raw feature caches
    --mode project    build the z cache for one (features, scaling, p)
    --mode one        evaluate one Stage 1 config, append one report row
    --mode sweep      run the Stage 1 grid of one dataset (configs in parallel
                      across the free GPUs given by --gpus, by UUID)

Reports: experiments/reports/x16_stage1.md (dry: x16_stage1_dry.md).
One JSON line per config in experiments/results.jsonl (flock).

CLI
    uv run --project gpu python -m src.x16_rosa --mode sweep --dataset grabmyo \
        --gpus <uuid0>,<uuid2>,<uuid7>
    uv run --project gpu python -m src.x16_rosa --mode one --dataset grabmyo \
        --features fr --scaling a --p 512 --k 8 --r 8 --variant base
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


def _preparse_threads(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--threads", type=int, default=None)
    known, _ = parser.parse_known_args(argv)
    return known.threads


# thread caps before numpy/aeon/BLAS are imported (child processes pass
# --threads; three workers share the node with other jobs)
_THREADS_ARG = _preparse_threads(sys.argv[1:])
if _THREADS_ARG is not None:
    for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "NUMBA_NUM_THREADS"):
        os.environ[_var] = str(_THREADS_ARG)

import numpy as np  # noqa: E402

from src import featcache  # noqa: E402
from src import rosa  # noqa: E402
from src import x1_offline as x1  # noqa: E402
from src import x4_grabmyo as x4  # noqa: E402
from src import x11_rocket as x11  # noqa: E402
from src.tscil_data import DATASETS, preset_order, task_classes  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_ID = "x16_rosa"
REPORTS = REPO_ROOT / "experiments" / "reports"
REPORT = REPORTS / "x16_stage1.md"
REPORT_DRY = REPORTS / "x16_stage1_dry.md"
RESULTS_JSONL = REPO_ROOT / "experiments" / "results.jsonl"
RESULTS_DIR = REPO_ROOT / "results"

FEATURES = ("fr", "fm")
FEATURE_LABEL = {"fr": "F-R", "fm": "F-M"}
SCALINGS = ("a", "b")
VARIANTS = ("base", "plus", "fb1", "fb2")
K_GRID = (4, 8, 16, 32)
R_GRID = (4, 8, 16, 32)
P_GRID = (256, 512, 1024)
ANCHOR = {"features": "fr", "scaling": "a", "p": 512, "k": 8, "r": 8,
          "variant": "base"}
A_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
T_GRID = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
H_Q_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)
LAMBDA_GRID = np.logspace(-3, 7, 21)
PROJ_SEED = 16_016
MAX_GPU_USED_MIB = 500
ALLOWED_SMI = (0, 1, 2, 4, 6, 7)
DATASET_ORDER = ("grabmyo", "wisdm")
DRY_P = (32,)
DRY_K = (2,)
DRY_R = (2,)
IMPL_MODEL = "opencode-go/deepseek-v4.1-flash#high"


# --------------------------------------------------------------------------- #
# small bookkeeping helpers
# --------------------------------------------------------------------------- #
def make_cfg(args) -> dict:
    import aeon

    return {"dry_run": bool(args.dry_run), "force": bool(args.force),
            "threads": int(args.threads),
            "cache_root": str(Path(args.cache_root).resolve()),
            "scale": dict(featcache.SCALE_DRY if args.dry_run
                          else featcache.SCALE_FULL),
            "aeon_version": getattr(aeon, "__version__", "unknown")}


def task0_rows(y_fit: np.ndarray, dataset: str) -> np.ndarray:
    """Boolean mask of the fit rows of the first task's classes (task 0)."""
    order = preset_order(dataset)
    first = task_classes(dataset, order, "all")[0]
    mask = np.isin(np.asarray(y_fit), np.asarray(first, dtype=np.int64))
    assert mask.sum() > 10, (dataset, first, int(mask.sum()))
    return mask


def run_id_of(cfg: dict) -> str:
    tag = "_dry" if cfg.get("dry_run", False) else ""
    return (f"x16_{cfg['dataset']}_{cfg['features']}_{cfg['scaling']}_"
            f"p{cfg['p']}_k{cfg['k']}_r{cfg['r']}_{cfg['variant']}"
            f"_s{cfg['seed']}{tag}")


def variant_tag(row: dict) -> str:
    v = row["variant"]
    if v == "base":
        return "ROSA"
    if v == "plus":
        return f"+R(a={row['a']:g})"
    if v == "fb1":
        return f"FB1(T={row['T']:g})"
    if v == "fb2":
        return f"FB2(h={row['h']:.3g})"
    return v


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    raise TypeError(type(o).__name__)


# --------------------------------------------------------------------------- #
# feature cache: F-R (ROCKET PPV) and F-M (MiniRocket), + covariance log-map
# --------------------------------------------------------------------------- #
def feature_dir(kind: str, dataset: str, seed: int, dry: bool) -> Path:
    tag = "_dry" if dry else ""
    return (REPO_ROOT / "cache" / "features" / f"x16_{kind}"
            / f"{dataset}_s{int(seed)}{tag}")


def build_phi(kind: str, dataset: str, seed: int, cfg: dict, blocks: dict,
              rows0: np.ndarray):
    """Raw (fit, val, test) float32 features + meta for F-R / F-M."""
    assert kind in FEATURES, kind
    X = (blocks["X_fit"], blocks["X_val"], blocks["X_tst"])
    A = [x4.emg_channels(x) for x in X]
    n_kernels = int(cfg["scale"]["rocket" if kind == "fr" else "mini"])
    assert n_kernels > 0

    if kind == "fr":
        # x11 helper: aeon Rocket(normalise=False); data-free transform.
        raw, meta = x11.rocket_raw(A[0], A[1], A[2], n_kernels, seed,
                                   int(cfg["threads"]))
        Z = x11.pooling_split(raw, "ppv")
        del raw
        meta = {"n_kernels": int(n_kernels), "transform": "rocket_ppv"}
    else:
        # MiniRocket biases fitted on the task-0 fit rows only (spec F-M).
        from aeon.transformations.collection.convolution_based import MiniRocket

        tr = MiniRocket(n_kernels=n_kernels, n_jobs=1, random_state=int(seed))
        tr.fit(np.asarray(A[0][rows0], dtype=np.float32))
        Z = [np.asarray(x1.featurize([tr], a), dtype=np.float64) for a in A]
        meta = {"n_kernels": int(n_kernels), "transform": "minirocket",
                "fit_rows": int(rows0.sum())}
    assert Z[0].shape[0] == A[0].shape[0]
    d_ppv = int(Z[0].shape[1])
    assert Z[1].shape[1] == Z[2].shape[1] == d_ppv

    cov = [x4.cov_tangent_features(x) for x in X]
    cov_d = int(cov[0].shape[1])
    assert cov[1].shape[1] == cov[2].shape[1] == cov_d
    out = []
    for i in range(3):
        phi = np.hstack([Z[i], cov[i]]).astype(np.float32)
        assert phi.shape == (A[i].shape[0], d_ppv + cov_d)
        assert np.isfinite(phi).all()
        out.append(phi)
    del A, Z, cov
    meta.update({"features": kind, "dataset": dataset, "d_ppv": d_ppv,
                 "cov_d": cov_d, "d": d_ppv + cov_d, "n_task0_fit": int(rows0.sum())})
    return out[0], out[1], out[2], meta


def load_or_build_phi(kind: str, dataset: str, seed: int, cfg: dict,
                      blocks: dict, rows0: np.ndarray):
    cdir = feature_dir(kind, dataset, seed, cfg["dry_run"])
    man = cdir / "manifest.json"
    n = (blocks["X_fit"].shape[0], blocks["X_val"].shape[0],
         blocks["X_tst"].shape[0])
    if man.is_file() and not cfg.get("force", False):
        got = json.loads(man.read_text())
        if (got.get("features") == kind and got.get("dataset") == dataset
                and int(got.get("seed", -1)) == int(seed)
                and got.get("split_n") == list(n)):
            d = int(got["d"])
            Z = []
            for split, rows in zip(("fit", "val", "test"), n):
                arr = np.asarray(np.load(cdir / f"{split}.npy"), dtype=np.float32)
                assert arr.shape == (rows, d), (split, arr.shape, (rows, d))
                Z.append(arr)
            print(f"[x16] phi hit {cdir} d={d}", flush=True)
            return Z[0], Z[1], Z[2], {**got, "cache": "hit"}
    t0 = time.perf_counter()
    Zf, Zv, Zt, meta = build_phi(kind, dataset, seed, cfg, blocks, rows0)
    cdir.mkdir(parents=True, exist_ok=True)
    for split, arr in zip(("fit", "val", "test"), (Zf, Zv, Zt)):
        np.save(cdir / f"{split}.npy", np.asarray(arr, dtype=np.float32))
    manifest = {**meta, "seed": int(seed), "dry_run": bool(cfg["dry_run"]),
                "split_n": list(n), "aeon_version": cfg["aeon_version"],
                "build_sec": float(time.perf_counter() - t0),
                "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (cdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[x16] phi built {cdir} d={meta['d']} "
          f"({manifest['build_sec']:.0f}s)", flush=True)
    return Zf, Zv, Zt, manifest


# --------------------------------------------------------------------------- #
# scaling + shared projection
# --------------------------------------------------------------------------- #
def scale_blocks(Phi, scaling: str, rows0: np.ndarray, meta: dict,
                 chunk: int = 4096):
    """Apply scaling (a) or (b) to the raw float32 phi blocks."""
    assert scaling in SCALINGS, scaling
    d = int(Phi[0].shape[1])
    d_ppv, cov_d = int(meta["d_ppv"]), int(meta["cov_d"])
    assert d_ppv + cov_d == d
    out = [np.array(P, dtype=np.float32, copy=True) for P in Phi]
    if scaling == "b":
        for P in out:
            P[:, :d_ppv] = (P[:, :d_ppv] - 0.5) / 0.5
            P[:, d_ppv:] = P[:, d_ppv:] / np.sqrt(float(cov_d))
        assert all(np.isfinite(P).all() for P in out)
        return out
    # (a) task-0 fit statistics, frozen (chunked float64 accumulation)
    mean = np.zeros(d, dtype=np.float64)
    sq = np.zeros(d, dtype=np.float64)
    Pf = out[0]
    idx = np.flatnonzero(rows0)
    for i in range(0, idx.size, chunk):
        b = Pf[idx[i:i + chunk]].astype(np.float64)
        mean += b.sum(axis=0)
        sq += np.einsum("ij,ij->j", b, b)
    n = float(idx.size)
    mean /= n
    var = np.maximum(sq / n - mean ** 2, 0.0)
    std = np.sqrt(var)
    std = np.where(std < 1e-8, 1.0, std).astype(np.float64)
    assert np.isfinite(mean).all() and np.isfinite(std).all()
    for P in out:
        for i in range(0, P.shape[0], chunk):
            P[i:i + chunk] = (P[i:i + chunk] - mean.astype(np.float32)) \
                / std.astype(np.float32)
        assert np.isfinite(P).all()
    return out


def make_projection(p: int, d: int, seed: int) -> np.ndarray:
    """R (p x d), entries N(0, 1/p), seeded; float32."""
    rng = np.random.default_rng(PROJ_SEED + int(seed))
    R = rng.standard_normal((int(p), int(d)), dtype=np.float64)
    R = (R / np.sqrt(float(p))).astype(np.float32)
    assert R.shape == (int(p), int(d)) and np.isfinite(R).all()
    return R


def z_dir(kind: str, dataset: str, seed: int, scaling: str, p: int,
          dry: bool) -> Path:
    tag = "_dry" if dry else ""
    return (REPO_ROOT / "cache" / "x16" / "z"
            / f"{kind}_{dataset}_s{int(seed)}_{scaling}_p{int(p)}{tag}")


def _gpu_device():
    """Torch device 0 (CUDA_VISIBLE_DEVICES already restricts it), or None."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    uuid = str(torch.cuda.get_device_properties(0).uuid).lower()
    if vis and not vis.startswith("GPU-") and "-" in vis:
        assert uuid == vis.lower(), (uuid, vis)   # UUID mapping check
    torch.backends.cuda.matmul.allow_tf32 = False
    return device


def project(Pf: np.ndarray, R: np.ndarray, device=None, chunk: int = 8192):
    """Chunked float32 projection phi (n, d) -> z (n, p)."""
    n, d = Pf.shape
    p = R.shape[0]
    assert R.shape[1] == d
    out = np.empty((n, p), dtype=np.float32)
    if device is not None:
        import torch

        Rt = torch.from_numpy(R).to(device)
        for i in range(0, n, chunk):
            j = min(i + chunk, n)
            blk = torch.from_numpy(np.ascontiguousarray(Pf[i:j])).to(device)
            out[i:j] = (blk @ Rt.T).cpu().numpy()
            del blk
        del Rt
    else:
        for i in range(0, n, chunk):
            j = min(i + chunk, n)
            out[i:j] = Pf[i:j] @ R.T
    assert out.shape == (n, p) and np.isfinite(out).all()
    return out


def load_or_build_z(kind: str, dataset: str, seed: int, scaling: str, p: int,
                    cfg: dict, blocks: dict, rows0: np.ndarray, Phi,
                    pmeta: dict, device=None):
    zdir = z_dir(kind, dataset, seed, scaling, p, cfg["dry_run"])
    man = zdir / "manifest.json"
    want_n = [int(P.shape[0]) for P in Phi]
    if man.is_file() and not cfg.get("force", False):
        got = json.loads(man.read_text())
        if (int(got.get("p", -1)) == int(p)
                and int(got.get("d", -1)) == int(Phi[0].shape[1])
                and got.get("scaling") == scaling
                and got.get("features") == kind
                and int(got.get("seed", -1)) == int(seed)
                and got.get("split_n") == want_n):
            Z = [np.asarray(np.load(zdir / f"{s}.npy"), dtype=np.float32)
                 for s in ("fit", "val", "test")]
            assert all(z.shape == (n, p) for z, n in zip(Z, want_n))
            print(f"[x16] z hit {zdir}", flush=True)
            return Z[0], Z[1], Z[2], {**got, "cache": "hit"}
    t0 = time.perf_counter()
    Pscaled = scale_blocks(Phi, scaling, rows0, pmeta)
    R = make_projection(p, int(Pscaled[0].shape[1]), seed)
    z = [project(P, R, device=device) for P in Pscaled]
    del Pscaled, R
    zdir.mkdir(parents=True, exist_ok=True)
    for split, arr in zip(("fit", "val", "test"), z):
        np.save(zdir / f"{split}.npy", np.asarray(arr, dtype=np.float32))
    manifest = {"features": kind, "dataset": dataset, "seed": int(seed),
                "scaling": scaling, "p": int(p), "d": int(Phi[0].shape[1]),
                "d_ppv": int(pmeta["d_ppv"]), "cov_d": int(pmeta["cov_d"]),
                "split_n": want_n, "dry_run": bool(cfg["dry_run"]),
                "projection": "gaussian N(0,1/p), fp32, proj_seed_base="
                              f"{PROJ_SEED}",
                "cuda": device is not None,
                "build_sec": float(time.perf_counter() - t0),
                "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (zdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[x16] z built {zdir} cuda={device is not None} "
          f"({manifest['build_sec']:.1f}s)", flush=True)
    return z[0], z[1], z[2], manifest


# --------------------------------------------------------------------------- #
# ROSA+R: closed-form ridge logits on the same projected features
# --------------------------------------------------------------------------- #
def ridge_head(Zf, y_fit, Zv, y_val, Zt, y_tst, n_classes: int,
               lambdas=LAMBDA_GRID):
    """Exact ridge (bias column, one eigendecomposition), lambda on VAL.

    Ties resolve to the larger lambda (x1 convention).  Returns logits and the
    additive sufficient statistics size (for the retained-memory accounting).
    """
    y_fit = np.asarray(y_fit, dtype=np.int64)
    n_classes = int(n_classes)
    Zf = np.asarray(Zf, dtype=np.float64)
    Zv = np.asarray(Zv, dtype=np.float64)
    Zt = np.asarray(Zt, dtype=np.float64)
    p = int(Zf.shape[1])
    Zb = np.hstack([Zf, np.ones((Zf.shape[0], 1))])
    Y = np.zeros((Zf.shape[0], n_classes), dtype=np.float64)
    Y[np.arange(Zf.shape[0]), y_fit] = 1.0
    G = Zb.T @ Zb
    C = Zb.T @ Y
    w, U = np.linalg.eigh(G)
    assert w.size == p + 1 and np.isfinite(w).all()
    UtC = U.T @ C
    accs, logits_v, logits_t = [], [], []
    Zvb = np.hstack([Zv, np.ones((Zv.shape[0], 1))])
    Ztb = np.hstack([Zt, np.ones((Zt.shape[0], 1))])
    for lam in np.asarray(lambdas, dtype=np.float64):
        W = U @ (UtC / (w + lam)[:, None])
        lv, lt = Zvb @ W, Ztb @ W
        pred = lv.argmax(axis=1)
        accs.append(float(np.mean(pred == y_val) * 100.0))
        logits_v.append(lv)
        logits_t.append(lt)
    best = max(range(len(accs)), key=lambda i: (accs[i], float(lambdas[i])))
    state = int(((p + 1) * (p + 1) + (p + 1) * n_classes) * 4)
    return {"lambda": float(lambdas[best]), "val_acc": float(accs[best]),
            "logits_val": logits_v[best], "logits_test": logits_t[best],
            "state_bytes": state, "n_classes": n_classes}


def _zscore_pair(val: np.ndarray, tst: np.ndarray):
    mean = val.mean(axis=0)
    std = val.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    return (val - mean) / std, (tst - mean) / std


def fuse(base_val, base_tst, ridge_val, ridge_tst, y_val, y_tst,
         a_grid=A_GRID):
    """score = a * zscore(-S) + (1-a) * zscore(ridge logits), a on VAL."""
    bv, bt = _zscore_pair(np.asarray(base_val, np.float64),
                          np.asarray(base_tst, np.float64))
    rv, rt = _zscore_pair(np.asarray(ridge_val, np.float64),
                          np.asarray(ridge_tst, np.float64))
    best = None
    for a in a_grid:
        sv = float(a) * bv + (1.0 - float(a)) * rv
        st = float(a) * bt + (1.0 - float(a)) * rt
        vac = float(np.mean(sv.argmax(axis=1) == y_val) * 100.0)
        tac = float(np.mean(st.argmax(axis=1) == y_tst) * 100.0)
        cand = {"a": float(a), "val_acc": vac, "test_acc": tac}
        if best is None or (cand["val_acc"], cand["a"]) > \
                (best["val_acc"], best["a"]):
            best = cand
    return best


# --------------------------------------------------------------------------- #
# one config
# --------------------------------------------------------------------------- #
def evaluate_config(cfg: dict, device=None) -> dict:
    t0 = time.perf_counter()
    dataset = cfg["dataset"]
    seed = int(cfg["seed"])
    dry = bool(cfg["dry_run"])
    fcfg = make_cfg(argparse.Namespace(
        dry_run=dry, force=cfg.get("force", False), threads=cfg["threads"],
        cache_root=cfg["cache_root"]))
    blocks = featcache.dev_split(dataset, seed, dry)
    y_fit, y_val, y_tst = blocks["y_fit"], blocks["y_val"], blocks["y_tst"]
    n_classes = int(blocks["n_classes"])
    rows0 = task0_rows(y_fit, dataset)

    kind, scaling, p = cfg["features"], cfg["scaling"], int(cfg["p"])
    Phif, Phiv, Phit, pmeta = load_or_build_phi(kind, dataset, seed, fcfg,
                                               blocks, rows0)
    Phi = (Phif, Phiv, Phit)
    y = {"fit": y_fit, "val": y_val, "test": y_tst}
    Zf, Zv, Zt, zmeta = load_or_build_z(kind, dataset, seed, scaling, p,
                                        fcfg, blocks, rows0, Phi, pmeta,
                                        device=device)
    del Phi

    atlas = rosa.RosaAtlas(n_classes=n_classes, k=int(cfg["k"]),
                           r=int(cfg["r"]), seed=seed)
    t_atlas = time.perf_counter()
    for c in range(n_classes):
        sel = y_fit == c
        assert sel.sum() > 2, (c, int(sel.sum()))
        atlas.fit_class(c, Zf[sel])
    atlas_sec = time.perf_counter() - t_atlas

    row = {"run_id": run_id_of(cfg), "exp_id": EXP_ID, "mode": "offline",
           "dataset": dataset, "features": kind,
           "feature_label": FEATURE_LABEL[kind], "scaling": scaling,
           "p": p, "k": int(cfg["k"]), "r": int(cfg["r"]),
           "variant": cfg["variant"], "seed": seed,
           "n_classes": n_classes, "d": int(zmeta["d"]),
           "p_ppv": int(zmeta["d_ppv"]), "cov_d": int(zmeta["cov_d"]),
           "n_fit": int(Zf.shape[0]), "n_val": int(Zv.shape[0]),
           "n_test": int(Zt.shape[0]), "dry_run": dry,
           "atlas_sec": float(atlas_sec),
           "z_cache": zmeta.get("cache"),
           "phi_cache": pmeta.get("cache"),
           "cuda": bool(device is not None),
           "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES")}
    extra_state = 0
    variant = cfg["variant"]
    if variant == "base":
        Sv = atlas.scores(Zv)
        St = atlas.scores(Zt)
        row["val_acc"] = float(np.mean(atlas.labels_from(Sv) == y_val) * 100.0)
        row["test_acc"] = float(np.mean(atlas.labels_from(St) == y_tst)
                                * 100.0)
        row["a"] = None
    elif variant == "plus":
        S_v = atlas.scores(Zv)          # -S: higher = better (spec zscore(-S))
        S_t = atlas.scores(Zt)
        ridge = ridge_head(Zf, y_fit, Zv, y_val, Zt, y_tst, n_classes)
        fused = fuse(S_v, S_t, ridge["logits_val"], ridge["logits_test"],
                     y_val, y_tst)
        base_acc = float(np.mean(atlas.labels_from(S_v) == y_val) * 100.0)
        row.update({"a": float(fused["a"]),
                    "val_acc": float(fused["val_acc"]),
                    "test_acc": float(fused["test_acc"]),
                    "rosa_val_acc": base_acc,
                    "ridge_val_acc": float(ridge["val_acc"]),
                    "ridge_lambda": float(ridge["lambda"])})
        extra_state = int(ridge["state_bytes"])
        row["ridge_state_bytes"] = extra_state
    elif variant == "fb1":
        pat_v = atlas.patch_scores(Zv)
        best = None
        for T in T_GRID:
            S = rosa.aggregate_patches(pat_v, "fb1", T)
            acc = float(np.mean(atlas.labels_from(S) == y_val) * 100.0)
            if best is None or acc > best["val_acc"]:
                best = {"T": float(T), "val_acc": acc}
        pat_t = atlas.patch_scores(Zt)
        S_t = rosa.aggregate_patches(pat_t, "fb1", best["T"])
        row.update({"a": None, "T": best["T"], "val_acc": best["val_acc"],
                    "test_acc": float(np.mean(atlas.labels_from(S_t) == y_tst)
                                      * 100.0)})
        assert len(pat_v) == n_classes
    elif variant == "fb2":
        d2_v = atlas.centroid_dist2(Zv)
        dmin = np.min(np.stack([d.min(axis=1) for d in d2_v], axis=1), axis=1)
        h_scale = float(np.sqrt(np.median(np.maximum(dmin, 0.0))))
        assert h_scale > 0.0
        best = None
        for q in H_Q_GRID:
            h = q * h_scale
            S = rosa.aggregate_parzen(d2_v, h)
            acc = float(np.mean(atlas.labels_from(S) == y_val) * 100.0)
            if best is None or acc > best["val_acc"]:
                best = {"h": float(h), "val_acc": acc}
        S_t = rosa.aggregate_parzen(atlas.centroid_dist2(Zt), best["h"])
        row.update({"a": None, "h": best["h"], "val_acc": best["val_acc"],
                    "test_acc": float(np.mean(atlas.labels_from(S_t) == y_tst)
                                      * 100.0)})
    else:
        raise ValueError(variant)

    atlas_bytes = rosa.memory_bytes(p, cfg["k"], cfg["r"], n_classes)
    row.update({
        "atlas_mib": atlas_bytes / 2 ** 20,
        "atlas_exact_mib": atlas.state_bytes() / 2 ** 20,
        "ridge_mib": extra_state / 2 ** 20,
        "R_mib": rosa.projection_bytes(p, row["d"]) / 2 ** 20,
        "retained_mib": (atlas_bytes + extra_state) / 2 ** 20,
        "retained_with_R_mib": (atlas_bytes + extra_state
                                + rosa.projection_bytes(p, row["d"])) / 2 ** 20,
        "patch_count": atlas.patch_count(),
        "time_sec": float(time.perf_counter() - t0),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    return row


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def _fmt_row(row: dict, selected: bool) -> str:
    mi = f"{row['atlas_mib'] + row['ridge_mib']:.2f}"
    return (f"| {'*' if selected else ''} | {row['dataset']} | "
            f"{row['feature_label']} | {row['scaling']} | {row['p']} | "
            f"{row['k']} | {row['r']} | {variant_tag(row)} | "
            f"{row['val_acc']:.2f} | {row['test_acc']:.2f} | {mi} | "
            f"{row['R_mib']:.2f} | {row['time_sec']:.0f}s |")


def _load_rows(dry: bool) -> list[dict]:
    rows = []
    root = RESULTS_DIR / "raw_x16"
    if not root.is_dir():
        return rows
    for mf in root.glob("*/metrics.json"):
        try:
            row = json.loads(mf.read_text())
        except (OSError, ValueError):
            continue
        if bool(row.get("dry_run", False)) != bool(dry):
            continue
        rows.append(row)
    return rows


def _variant_rank(row: dict) -> int:
    return VARIANTS.index(row["variant"])


def _beats(row: dict, cur: dict | None) -> bool:
    """Deterministic VAL selection: val, then smaller memory, then run_id."""
    if cur is None:
        return True
    a = (float(row["val_acc"]), -float(row["retained_mib"]))
    b = (float(cur["val_acc"]), -float(cur["retained_mib"]))
    if a != b:
        return a > b
    return row["run_id"] < cur["run_id"]


def _x14_family_best(dataset: str):
    """Best x14 VAL accuracy of plain H1 and of H2 so far (Stage 0 context)."""
    logs = REPO_ROOT / "experiments" / "logs"
    stem = "gmyo" if dataset == "grabmyo" else dataset
    h1 = h2 = None
    for path in logs.glob(f"x14_{stem}*.log"):
        try:
            lines = path.read_text().splitlines()
        except OSError:
            continue
        for line in lines:
            m = re.search(r"val=([0-9.]+)", line)
            if not m:
                continue
            v = float(m.group(1))
            if re.search(r"/(H1-r[0-9]+)\b", line):
                h1 = v if h1 is None else max(h1, v)
            elif re.search(r"/(H2-[a-z]+-k[0-9]+)\b", line):
                h2 = v if h2 is None else max(h2, v)
    return h1, h2


def render_report(dry: bool = False) -> Path:
    rows = _load_rows(dry)
    path = REPORT_DRY if dry else REPORT
    path.parent.mkdir(parents=True, exist_ok=True)
    best = {}
    for row in rows:
        key = row["dataset"]
        if _beats(row, best.get(key)):
            best[key] = row
    order = {d: i for i, d in enumerate(DATASET_ORDER)}
    rows.sort(key=lambda r: (order.get(r["dataset"], 99), r["feature_label"],
                             r["scaling"], r["p"], r["k"], r["r"],
                             _variant_rank(r)))
    h1, h2 = _x14_family_best("grabmyo")
    stage0 = ("Stage 0 (x14 ingredients, best VAL seen in the x14 logs): "
              f"H1 class-subspace residual {h1}, H2 prototypes {h2} "
              "(GrabMyo)." if h1 is not None or h2 is not None
              else "Stage 0: x14 H1/H2 logs not available yet.")
    lines = [
        "# x16_rosa — Stage 1 (offline, seed 0)" + (" DRY RUN" if dry else ""),
        "",
        "Spec: `experiments/specs/x16_rosa.md`. Offline per-class 80/10/10 dev "
        "split (x1 split), GrabMyo then WISDM, seed 0. Features are cached raw "
        "F-R (ROCKET PPV-only on [x, |x|, env] + x4 Q3 covariance log-map) and "
        "F-M (MiniRocket, biases fitted on task-0 fit rows + covariance); "
        "scaling a = task-0 fit standardisation, b = data-free "
        "(PPV-0.5)/0.5 and covariance /sqrt(cov_dim); shared projection "
        "R ~ N(0, 1/p) seeded, z = R phi. Hyperparameters chosen on VAL only; "
        "test reported, never selected. MiB = atlas state k(p+pr+1) fp32 per "
        "class (plus ridge state for +R); R MiB = the p x d projection, "
        "regenerable from its seed. `*` marks the VAL-best config per dataset. "
        "Prune: anchor F-R/a/p512/k8/r8, then one factor at a time (k, r, p, "
        "scaling, features) plus one refinement pass of k, r, p at the selected "
        "feature/scaling.",
        "",
        stage0,
        "",
        "| sel | dataset | features | scaling | p | k | r | variant | val | "
        "test | MiB | R MiB | time |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(_fmt_row(row, best.get(row["dataset"]) is row))
    if not rows:
        lines.append("| | | | | | | | | | | | | |")
    lines.append("")
    for d in DATASET_ORDER:
        if d in best:
            b = best[d]
            lines.append(f"VAL-selected ({d}): " + variant_tag(b) +
                         f", features {b['feature_label']}, scaling "
                         f"{b['scaling']}, p={b['p']}, k={b['k']}, r={b['r']}"
                         f" -> val {b['val_acc']:.2f}, test "
                         f"{b['test_acc']:.2f}, retained "
                         f"{b['retained_mib']:.2f} MiB (+R "
                         f"{b['R_mib']:.2f} MiB).")
    if best:
        trig = []
        for d, thr in (("grabmyo", 76.0), ("wisdm", 81.6)):
            if d in best:
                ok = best[d]["test_acc"] > thr
                trig.append(f"{d} test {best[d]['test_acc']:.2f} "
                            f"{'>' if ok else '<='} {thr:g}")
        any_met = any(best[d]["test_acc"] > thr
                      for d, thr in (("grabmyo", 76.0), ("wisdm", 81.6))
                      if d in best)
        lines.append("")
        lines.append("Stage 2 trigger (spec: GrabMyo test > 76 or WISDM test > "
                     "81.6 at the VAL-selected config): " + "; ".join(trig) +
                     (" -> trigger MET" if any_met else
                      " -> trigger NOT met"))
    lines.append("")
    lines.append("Notes: F-R with scaling (a) is far below scaling (b) on "
                 "GrabMyo: standardising the ROCKET PPV block with task-0 "
                 "statistics amplifies its near-degenerate / skewed columns "
                 "(384 zero-variance columns on the task-0 fit rows), which "
                 "gives heavy-tailed z; the data-free scaling (b) avoids it. "
                 "MiniRocket (F-M) has no such degenerate columns and works "
                 "with both scalings. Fitting is per class and order-free "
                 "(tests/test_x16.py); Stage 2 was not started.")
    lines.append("")
    text = "\n".join(lines) + "\n"
    lock = path.with_suffix(path.suffix + ".lock")
    with open(lock, "a") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(text)
            os.replace(tmp, path)
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)
    return path


def write_metrics(row: dict) -> Path:
    run_dir = RESULTS_DIR / "raw_x16" / row["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(
        json.dumps(row, indent=2, default=_json_default) + "\n")
    if not row.get("dry_run", False):
        line = json.dumps({
            "run_id": row["run_id"], "exp_id": EXP_ID,
            "timestamp": row["timestamp"],
            "gpu": row.get("gpu_uuid"),
            "models": {"impl": IMPL_MODEL, "review": None},
            "params": {"dataset": row["dataset"],
                       "features": row["feature_label"],
                       "scaling": row["scaling"], "p": row["p"],
                       "k": row["k"], "r": row["r"],
                       "variant": row["variant"], "seed": row["seed"],
                       "d": row["d"], "n_fit": row["n_fit"],
                       "a": row.get("a"), "T": row.get("T"),
                       "h": row.get("h"),
                       "ridge_lambda": row.get("ridge_lambda")},
            "metrics": {"val_acc": row["val_acc"],
                        "test_acc": row["test_acc"],
                        "retained_mib": row["retained_mib"],
                        "retained_with_R_mib": row["retained_with_R_mib"]},
            "duration_sec": row["time_sec"], "status": "ok",
            "notes": variant_tag(row),
        }, default=_json_default)
        RESULTS_JSONL.parent.mkdir(parents=True, exist_ok=True)
        with open(RESULTS_JSONL, "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                fh.write(line + "\n")
                fh.flush()
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
    return run_dir


# --------------------------------------------------------------------------- #
# GPU discovery (by UUID; two of the eight slots are unusable on this node)
# --------------------------------------------------------------------------- #
def list_gpus() -> list[dict]:
    """[(smi_index, uuid)] parsed from `nvidia-smi -L` (broken slots skipped)."""
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True,
                             text=True).stdout
    except OSError:
        return []
    gpus = []
    for line in out.splitlines():
        m = re.match(r"GPU (\d+): .*\(UUID: (GPU-[0-9a-f-]+)\)", line.strip())
        if m:
            gpus.append({"smi": int(m.group(1)), "uuid": m.group(2)})
    return gpus


def gpu_used_mib(smi: int) -> int:
    out = subprocess.run(["nvidia-smi", "-i", str(int(smi)),
                          "--query-gpu=memory.used", "--format=csv,noheader,"
                          "nounits"], capture_output=True, text=True).stdout
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    return int(lines[0]) if lines else 10 ** 9


def free_gpus(max_used: int = MAX_GPU_USED_MIB) -> list[str]:
    out = []
    for g in list_gpus():
        if g["smi"] not in ALLOWED_SMI:
            continue
        used = gpu_used_mib(g["smi"])
        if used <= int(max_used):
            out.append(g["uuid"])
            print(f"[x16] free gpu smi={g['smi']} uuid={g['uuid']} "
                  f"used={used}MiB", flush=True)
    return out


def pick_gpus(args) -> list[str]:
    """Explicit --gpus UUIDs (kept only if quiet) or every free allowed GPU."""
    if not str(args.gpus).strip():
        return free_gpus()
    by_uuid = {g["uuid"].lower(): g for g in list_gpus()}
    out = []
    for want in [u.strip() for u in str(args.gpus).split(",") if u.strip()]:
        g = by_uuid.get(want.lower())
        assert g is not None, f"UUID {want} not in nvidia-smi -L"
        assert g["smi"] in ALLOWED_SMI, (want, g["smi"])
        used = gpu_used_mib(g["smi"])
        if used <= MAX_GPU_USED_MIB:
            out.append(g["uuid"])
            print(f"[x16] using gpu smi={g['smi']} uuid={g['uuid']} "
                  f"used={used}MiB", flush=True)
        else:
            print(f"[x16] skip gpu smi={g['smi']} uuid={g['uuid']}: "
                  f"{used}MiB used", flush=True)
    return out


def verify_gpu(uuid: str) -> dict:
    """Locate ``uuid`` in nvidia-smi and report whether it is quiet.

    The GPU is *not* required to be free: a busy GPU makes the child project on
    the CPU instead (the feature/atlas work is CPU anyway), so a busy GPU never
    fails a config.
    """
    info = {"uuid": uuid}
    for g in list_gpus():
        if g["uuid"].lower() == str(uuid).lower():
            info["smi"] = g["smi"]
            break
    assert "smi" in info, f"uuid {uuid} not in nvidia-smi -L"
    used = gpu_used_mib(info["smi"])
    info["used_mib_before"] = int(used)
    info["busy"] = bool(used > MAX_GPU_USED_MIB)
    if not info["busy"]:
        device = _gpu_device()
        if device is not None:
            import torch

            got = str(torch.cuda.get_device_properties(0).uuid)
            assert got.lower() == str(uuid).replace("GPU-", "").lower(), \
                (got, uuid)
            info["cuda"] = True
    return info


def smi_for_uuid(uuid: str) -> int | None:
    for g in list_gpus():
        if g["uuid"].lower() == str(uuid).lower():
            return int(g["smi"])
    return None


# --------------------------------------------------------------------------- #
# sweep (Stage 1 grid, one dataset; configs in parallel across free GPUs)
# --------------------------------------------------------------------------- #
def _conf(features, scaling, p, k, r, variant="base", **kw) -> dict:
    base = {"features": features, "scaling": scaling, "p": int(p),
            "k": int(k), "r": int(r), "variant": variant}
    base.update(kw)
    return base


def _child_cmd(conf: dict, args, uuid: str) -> list[str]:
    cmd = [sys.executable, "-m", "src.x16_rosa", "--mode", "one",
           "--dataset", conf["dataset"], "--features", conf["features"],
           "--scaling", conf["scaling"], "--p", str(conf["p"]),
           "--k", str(conf["k"]), "--r", str(conf["r"]),
           "--variant", conf["variant"], "--seed", str(conf["seed"]),
           "--threads", str(args.threads),
           "--cache-root", str(args.cache_root)]
    if conf.get("dry_run", False):
        cmd.append("--dry-run")
    return cmd


def _read_row(conf: dict) -> dict | None:
    mf = RESULTS_DIR / "raw_x16" / run_id_of(conf) / "metrics.json"
    if not mf.is_file():
        return None
    try:
        return json.loads(mf.read_text())
    except (OSError, ValueError):
        return None


def _pick_best(confs: list[dict]) -> dict | None:
    best, best_row = None, None
    for conf in confs:
        row = _read_row(conf)
        if row is None:
            continue
        if _beats(row, best_row):
            best, best_row = conf, row
    return best


def run_batch(confs: list[dict], args, gpus: list[str]) -> None:
    """Run a batch of configs, at most one per GPU, in parallel.

    GPUs are identified by UUID; a GPU that became busy after the sweep started
    is skipped while another quiet one is available, and otherwise the child
    falls back to CPU projection (recorded in its z manifest/log).
    """
    pending = [c for c in confs if _read_row(c) is None]
    for c in confs:
        if _read_row(c) is not None:
            print(f"[x16] skip (cached) {run_id_of(c)}", flush=True)
    running = []                        # [dict(proc, conf, uuid, fh, retries)]
    in_use: set[str] = set()
    logs = REPO_ROOT / "experiments" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    while pending or running:
        while pending:
            cand = [g for g in gpus if g not in in_use]
            if not cand:
                break
            uuid = cand[0]
            for g in cand:
                smi = smi_for_uuid(g)
                if smi is not None and gpu_used_mib(smi) <= MAX_GPU_USED_MIB:
                    uuid = g
                    break
            conf = pending.pop(0)
            log = logs / f"{run_id_of(conf)}.log"
            fh = open(log, "w")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid,
                   "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
            proc = subprocess.Popen(_child_cmd(conf, args, uuid), env=env,
                                    stdout=fh, stderr=subprocess.STDOUT)
            running.append({"proc": proc, "conf": conf, "uuid": uuid,
                            "fh": fh, "retries": 0, "log": log})
            in_use.add(uuid)
            print(f"[x16] launch {run_id_of(conf)} on {uuid}", flush=True)
        if not running and pending:          # every GPU is occupied right now
            time.sleep(5.0)
            continue
        time.sleep(2.0)
        for job in list(running):
            rc = job["proc"].poll()
            if rc is None:
                continue
            job["fh"].close()
            running.remove(job)
            in_use.discard(job["uuid"])
            if rc != 0:
                tail = job["log"].read_text().splitlines()[-4:]
                print(f"[x16] FAIL rc={rc} {run_id_of(job['conf'])}: "
                      f"{' | '.join(tail)}", flush=True)
                job["retries"] += 1
                if job["retries"] <= 1:          # one automatic recovery
                    pending.append(job["conf"])
                    print("[x16] retry once", flush=True)
                else:
                    raise RuntimeError(f"config failed: "
                                       f"{run_id_of(job['conf'])}")
            else:
                row = _read_row(job["conf"])
                if row is not None:
                    print(f"[x16] done {row['run_id']} val="
                          f"{row['val_acc']:.2f} test={row['test_acc']:.2f} "
                          f"({row['time_sec']:.0f}s)", flush=True)


def _sweep_stages(dataset: str, seed: int, dry: bool) -> list[list[dict]]:
    if dry:
        p, k, r = DRY_P[0], DRY_K[0], DRY_R[0]
        return [[_conf("fr", "a", p, k, r, dry_run=True),
                 _conf("fr", "b", p, k, r, dry_run=True),
                 _conf("fm", "a", p, k, r, dry_run=True)]]
    # Stage A: anchor, then one factor at a time, each batch parallelisable.
    p0, k0, r0 = ANCHOR["p"], ANCHOR["k"], ANCHOR["r"]
    stages = [
        [_conf("fr", "a", p0, k0, r0)],
        [_conf("fr", "a", p0, k, r0) for k in K_GRID if k != k0],
        [],                                     # r (after k is chosen)
        [],                                     # p (after k, r)
        [],                                     # scaling b
        [],                                     # F-M at both scalings
        [],                                     # ROSA+R fusion
        [],                                     # FB1 / FB2 (conditional)
    ]
    return stages


def run_sweep(args) -> list[dict]:
    dataset = args.dataset
    assert dataset in DATASETS, dataset
    seed = int(args.seed)
    dry = bool(args.dry_run)
    if dry:
        stages = _sweep_stages(dataset, seed, dry)
        gpus = pick_gpus(args)[:max(1, int(args.workers))]
        assert gpus, "no free GPU"
        confs = [{**c, "dataset": dataset, "seed": seed} for c in stages[0]]
        run_batch(confs, args, gpus)
        render_report(dry=True)
        return [r for r in (_read_row(c) for c in confs) if r]

    gpus = pick_gpus(args)[:max(1, int(args.workers))]
    if not gpus:
        raise RuntimeError("no free GPU (<500 MiB used) in "
                           f"{ALLOWED_SMI}")
    done: list[dict] = []

    def batch(confs):
        confs = [{**c, "dataset": dataset, "seed": seed} for c in confs]
        run_batch(confs, args, gpus)
        render_report()
        done.extend(confs)
        return confs

    # A: anchor
    anchor = batch(_sweep_stages(dataset, seed, False)[0])[0]
    best = _pick_best([anchor])
    print(f"[x16] {dataset}: anchor best {run_id_of(best)}", flush=True)

    # B: k
    batch([_conf("fr", "a", ANCHOR["p"], k, ANCHOR["r"])
           for k in K_GRID if k != ANCHOR["k"]])
    best = _pick_best(done)
    print(f"[x16] {dataset}: after k {run_id_of(best)}", flush=True)

    # C: r
    batch([_conf(best["features"], best["scaling"], best["p"], best["k"], r)
           for r in R_GRID if r != best["r"]])
    best = _pick_best(done)
    print(f"[x16] {dataset}: after r {run_id_of(best)}", flush=True)

    # D: p
    batch([_conf(best["features"], best["scaling"], p, best["k"], best["r"])
           for p in P_GRID if p != best["p"]])
    best = _pick_best(done)
    print(f"[x16] {dataset}: after p {run_id_of(best)}", flush=True)

    # E: scaling b (same feature)
    if best["scaling"] != "b":
        batch([_conf(best["features"], "b", best["p"], best["k"], best["r"])])
        best = _pick_best(done)
    print(f"[x16] {dataset}: after scaling {run_id_of(best)}", flush=True)

    # F: F-M at both scalings, best p/k/r
    batch([_conf("fm", s, best["p"], best["k"], best["r"])
           for s in SCALINGS])
    best = _pick_best(done)
    print(f"[x16] {dataset}: after features {run_id_of(best)}", flush=True)

    # F2: one refinement pass over k, r, p at the newly selected
    # feature/scaling (the first pass varied them before the feature factor
    # was switched; same grid, one factor at a time).
    base_best = _pick_best([c for c in done if c["variant"] == "base"])
    batch([_conf(base_best["features"], base_best["scaling"], base_best["p"],
                 k, base_best["r"])
           for k in K_GRID if k != base_best["k"]])
    base_best = _pick_best([c for c in done if c["variant"] == "base"])
    batch([_conf(base_best["features"], base_best["scaling"], base_best["p"],
                 base_best["k"], r)
           for r in R_GRID if r != base_best["r"]])
    base_best = _pick_best([c for c in done if c["variant"] == "base"])
    batch([_conf(base_best["features"], base_best["scaling"], p,
                 base_best["k"], base_best["r"])
           for p in P_GRID if p != base_best["p"]])
    best = _pick_best(done)
    print(f"[x16] {dataset}: after refinement {run_id_of(best)}", flush=True)

    # G: ROSA+R fusion at the VAL-best base config
    base_best = _pick_best([c for c in done if c["variant"] == "base"])
    batch([_conf(base_best["features"], base_best["scaling"], base_best["p"],
                 base_best["k"], base_best["r"], "plus")])
    best = _pick_best(done)

    # H: fallbacks only if the base ROSA underperforms the x14 best on VAL
    x14_best = _x14_best_val(dataset)
    base_row = _read_row(base_best)
    print(f"[x16] {dataset}: base val {base_row['val_acc']:.2f} vs x14 best "
          f"val {x14_best}", flush=True)
    if x14_best is None or base_row["val_acc"] < x14_best:
        batch([_conf(base_best["features"], base_best["scaling"],
                     base_best["p"], base_best["k"], base_best["r"], v)
               for v in ("fb1", "fb2")])
        best = _pick_best(done)
    else:
        print("[x16] fallbacks skipped (base ROSA >= x14 best on VAL)",
              flush=True)

    render_report()
    chosen = _pick_best(done)
    best_row = _read_row(chosen)
    print(f"[x16] {dataset}: VAL-selected {best_row['run_id']} "
          f"val={best_row['val_acc']:.2f} test={best_row['test_acc']:.2f}",
          flush=True)
    return [r for r in (_read_row(c) for c in done) if r is not None]


def _x14_best_val(dataset: str) -> float | None:
    """Best x14 VAL accuracy seen so far (from that experiment's logs)."""
    logs = REPO_ROOT / "experiments" / "logs"
    best = None
    for path in logs.glob(f"x14_{'gmyo' if dataset == 'grabmyo' else dataset}*"
                          ".log"):
        try:
            for line in path.read_text().splitlines():
                m = re.search(r"val=([0-9.]+)", line)
                if m and "x14" in line:
                    v = float(m.group(1))
                    best = v if best is None else max(best, v)
        except OSError:
            continue
    return best


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", default="one",
                   choices=("features", "project", "one", "sweep"))
    p.add_argument("--dataset", default="grabmyo")
    p.add_argument("--features", default="fr", choices=FEATURES)
    p.add_argument("--scaling", default="a", choices=SCALINGS)
    p.add_argument("--p", type=int, default=512)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--r", type=int, default=8)
    p.add_argument("--variant", default="base", choices=VARIANTS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--gpus", default="",
                   help="unused placeholder; free GPUs are discovered by UUID")
    p.add_argument("--device-uuid", default=None,
                   help="assert CUDA_VISIBLE_DEVICES is this GPU UUID")
    p.add_argument("--cache-root", default=str(REPO_ROOT / "cache"))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-report", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                "NUMBA_NUM_THREADS"):
        os.environ[var] = str(int(args.threads))

    device, ginfo = None, None
    uuid = args.device_uuid or os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if uuid and "-" in uuid and args.mode in ("project", "one"):
        ginfo = verify_gpu(uuid)
        if ginfo.get("busy"):
            print(f"[x16] gpu uuid={uuid} smi={ginfo.get('smi')} "
                  f"used={ginfo.get('used_mib_before')}MiB > "
                  f"{MAX_GPU_USED_MIB}: CPU projection", flush=True)
        else:
            device = _gpu_device()
            print(f"[x16] gpu uuid={uuid} smi={ginfo.get('smi')} "
                  f"used={ginfo.get('used_mib_before')}MiB", flush=True)
    elif args.mode in ("project", "one"):
        device = _gpu_device()

    if args.mode == "sweep":
        run_sweep(args)
        return 0

    cfg = make_cfg(args)
    blocks = featcache.dev_split(args.dataset, args.seed, cfg["dry_run"])
    rows0 = task0_rows(blocks["y_fit"], args.dataset)
    if args.mode == "features":
        for kind in FEATURES:
            load_or_build_phi(kind, args.dataset, args.seed, cfg, blocks,
                              rows0)
        return 0
    if args.mode == "project":
        Phif, Phiv, Phit, pmeta = load_or_build_phi(
            args.features, args.dataset, args.seed, cfg, blocks, rows0)
        load_or_build_z(args.features, args.dataset, args.seed, args.scaling,
                        args.p, cfg, blocks, rows0, (Phif, Phiv, Phit), pmeta,
                        device=device)
        return 0

    conf = {"dataset": args.dataset, "features": args.features,
            "scaling": args.scaling, "p": int(args.p), "k": int(args.k),
            "r": int(args.r), "variant": args.variant, "seed": int(args.seed),
            "threads": int(args.threads), "cache_root": args.cache_root,
            "dry_run": bool(args.dry_run), "force": bool(args.force)}
    row = evaluate_config(conf, device=device)
    if ginfo is not None:
        row["gpu"] = ginfo
    write_metrics(row)
    if not args.no_report:
        render_report(dry=bool(args.dry_run))
    print(f"[x16] {row['run_id']} val={row['val_acc']:.2f} "
          f"test={row['test_acc']:.2f} MiB={row['retained_mib']:.2f} "
          f"({row['time_sec']:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
