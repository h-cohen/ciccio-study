"""Spec x23_l2_incr: exact (no-SGD) incremental heads on the leak-free L2 features.

Protocol
    * dataset GrabMyo, 16 classes, 8 tasks of 2 classes, class order
      ``class_order('grabmyo', order)`` = ``RandomState(1234 + order)``;
    * features = x19 ``L2`` blocks: x16 F-R ROCKET PPV (10000 data-free kernels
      on ``[x, |x|, env]``) + channel-covariance log-map extras (406), with the
      *data-free* scaling ``b`` of the x16 spec: PPV centred at 0.5 and divided
      by 0.5, covariance entries divided by ``sqrt(406)``.  No task-0 z-score of
      the L2 block (that is the x16 scaling variant "a", not used here);
    * every statistic that is not the classifier itself (the PCA basis of
      H1/H2 and the lift standardiser of H3/H4/H5) is fitted on the **task-0
      fit rows of the order under test only** and frozen; no val/test row is
      read;
    * a class is fitted from its own fit rows when its task arrives and is never
      updated; the ridge accumulates exact sufficient statistics.

Heads
    H1  per-class full-covariance GMM, K=16, on PCA-128 of the L2 block.
    H2  the same with PCA-256 and with K=8 (two rows of the report).
    H3  exact recursive ridge on ``relu(Z R)``, M=20000, R ~ N(0, 1/d), lambda
        re-chosen per task by the x9 GCV formulas (fit statistics only).
    H4  the same with M=40000.
    H5  ensemble of 8 independent 20k lifts, each with its own per-task GCV
        lambda; logits averaged.
    H6  fusion of H1 and H3, weight chosen on task-0 VAL rows only.

Reported per run: final A_T, average incremental accuracy, forgetting, retained
MiB counted in fp32 (ridge primal state ``(M+1)^2``), wall time.

CLI
    uv run --project gpu python -m src.x23_l2_incr --heads H1,H3 --orders 0
    uv run --project gpu python -m src.x23_l2_incr --report-only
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
EXP_ID = "x23_l2_incr"
DATASET = "grabmyo"
SEED = 0
NCPT = 2                       # classes per task
N_CLASSES = 16
P_PCA = 128
K_GMM = 16
GMM_MAX_ITER = 10
LIFT_M = 20_000
LIFT_M_WIDE = 40_000
N_LIFTS = 8
GCV_GRID = tuple(float(v) for v in np.logspace(-3, 7, 41))
A_GRID = tuple(float(v) for v in np.linspace(0.0, 1.0, 11))
TRACE = 82.46
GATE = 78.0                    # order-0 A_T that triggers the 5-order run
T95_DF4 = 2.776                # two-sided 95% t quantile, df = 4
REPORT = REPO_ROOT / "experiments" / "reports" / "x23_report.md"
RESULTS_DIR = REPO_ROOT / "results"
RAW_DIR = RESULTS_DIR / "raw_x23"

CORE_HEADS = ("H1", "H2-256", "H2-K8", "H3", "H4", "H5", "H6")
# diagnostics: the same heads WITH the task-0 z-score of the L2 block
# (variant "a" of the x16 spec; not part of the required H1-H6 table)
DIAG_HEADS = ("H1z", "H3z", "H5z")
HEADS = CORE_HEADS + DIAG_HEADS

# dry-run scale; everything else in the code is scale invariant
DRY = {"fit_per_class": 60, "val_per_class": 12, "tst_per_class": 25,
       "p": 32, "M": 512, "K": 4, "max_iter": 3, "lifts": 2}


# --------------------------------------------------------------------------- #
# device: one free physical GPU chosen and bound by UUID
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


def _smi_state(smi: int) -> tuple[str, int, int]:
    out = subprocess.run(
        ["nvidia-smi", "-i", str(int(smi)),
         "--query-gpu=uuid,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True).stdout.strip()
    uuid, used, util = [v.strip() for v in out.splitlines()[0].split(",")]
    return uuid, int(used), int(util)


def pick_free_gpu(max_used_mib: int = 500) -> str | None:
    """Idle GPU (<= max_used_mib, 0% util) as a CUDA UUID string, or None."""
    best = None
    for smi, _uuid in _smi_gpus():
        try:
            uuid, used, util = _smi_state(smi)
        except (OSError, subprocess.CalledProcessError, ValueError,
                IndexError):
            continue
        if used <= max_used_mib and util == 0:
            if best is None or used < best[0]:
                best = (used, uuid, smi)
    return None if best is None else best[1]


def select_device(cpu: bool, gpu_uuid: str | None,
                  max_used_mib: int = 500) -> tuple[str, dict]:
    """Bind CUDA_VISIBLE_DEVICES to one UUID and verify torch sees it."""
    if cpu:
        return "cpu", {"device": "cpu"}
    preferred = gpu_uuid or pick_free_gpu(max_used_mib)
    if preferred is None:
        return "cpu", {"device": "cpu", "note": "no free GPU; CPU"}
    preferred = (preferred if preferred.startswith("GPU-")
                 else f"GPU-{preferred}")
    order = [preferred] + [u for _s, u in _smi_gpus() if u != preferred]
    import torch

    for uuid in order:
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        try:
            if not torch.cuda.is_available():
                continue
            got = str(torch.cuda.get_device_properties(0).uuid)
            assert got.replace("GPU-", "") == uuid.replace("GPU-", "")
        except Exception:                      # noqa: BLE001
            continue
        torch.set_grad_enabled(False)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        info = {"device": "cuda:0", "uuid": uuid,
                "gpu_name": torch.cuda.get_device_name(0),
                "vram_free_mib": int(torch.cuda.mem_get_info(0)[0] // 2 ** 20),
                "torch_version": torch.__version__}
        return "cuda:0", info
    return "cpu", {"device": "cpu", "note": "CUDA probe failed; CPU"}


# --------------------------------------------------------------------------- #
# data: L2 blocks (x19 loader) + task-0 bookkeeping
# --------------------------------------------------------------------------- #
def _subsample_per_class(y: np.ndarray, n_per_class: int, seed: int):
    rng = np.random.default_rng(int(seed))
    keep = []
    for c in np.unique(y):
        rows = np.flatnonzero(y == c)
        keep.append(rng.choice(rows, size=min(int(n_per_class), rows.size),
                               replace=False))
    return np.sort(np.concatenate(keep))


def load_l2(dry: bool) -> dict:
    """L2 data-free-scaled feature blocks + labels, aligned row for row."""
    from src import featcache
    from src import x19_calibration as x19

    blocks = featcache.dev_split(DATASET, SEED, False)
    Z, meta = x19.load_x16_fr(blocks)
    out = {
        "f": np.asarray(Z[0], dtype=np.float32),
        "v": np.asarray(Z[1], dtype=np.float32),
        "t": np.asarray(Z[2], dtype=np.float32),
        "y_fit": np.asarray(blocks["y_fit"], dtype=np.int64),
        "y_val": np.asarray(blocks["y_val"], dtype=np.int64),
        "y_tst": np.asarray(blocks["y_tst"], dtype=np.int64),
        "n_classes": int(blocks["n_classes"]),
        "meta": meta,
    }
    assert out["f"].shape[0] == out["y_fit"].size
    assert out["v"].shape[0] == out["y_val"].size
    assert out["t"].shape[0] == out["y_tst"].size
    assert out["n_classes"] == N_CLASSES
    assert (out["meta"]["d_kernel"] + out["meta"]["d_extras"]
            == out["f"].shape[1])
    if dry:
        for split, key in (("fit", "f"), ("val", "v"), ("tst", "t")):
            rows = _subsample_per_class(out[f"y_{split}"],
                                        DRY[f"{split}_per_class"], SEED)
            out[key] = out[key][rows]
            out[f"y_{split}"] = out[f"y_{split}"][rows]
    return out


def task_setup(order_idx: int, y_fit: np.ndarray, n_classes: int = N_CLASSES):
    """Class order, task lists, task-0 fit rows, class -> arrival position."""
    from src.tscil_data import class_order, task_classes

    order = [int(c) for c in class_order(DATASET, int(order_idx))]
    tasks = [[int(c) for c in t]
             for t in task_classes(DATASET, order, "all")]
    assert sorted(c for t in tasks for c in t) == list(range(int(n_classes)))
    assert all(len(t) == NCPT for t in tasks)
    t0 = np.sort(np.asarray(tasks[0], dtype=np.int64))
    rows0 = np.flatnonzero(np.isin(y_fit, t0))
    # leak guards: task-0 rows are exactly the fit rows of the task-0 classes
    assert rows0.size > 2
    assert np.isin(y_fit[rows0], t0).all()
    assert rows0.size == int(np.isin(y_fit, t0).sum())
    pos = np.full(int(n_classes), -1, dtype=np.int64)
    for i, c in enumerate(order):
        pos[c] = i
    assert (pos >= 0).all()
    return order, tasks, rows0, pos


def assert_task0_stat_rows(rows, y_fit, t0) -> None:
    """Guard for every fitted statistic: task-0 classes only."""
    rows = np.asarray(rows, dtype=np.int64)
    y = np.asarray(y_fit)[rows]
    assert rows.size > 1
    assert np.isin(y, np.asarray(t0)).all(), np.unique(y)


def class_task_blocks(y_fit: np.ndarray, tasks) -> list[np.ndarray]:
    """Fit row indices of every task, in arrival order."""
    return [np.flatnonzero(np.isin(y_fit, tcs)) for tcs in tasks]


# --------------------------------------------------------------------------- #
# exact PCA on task-0 fit rows only (no z-score)
# --------------------------------------------------------------------------- #
def fit_pca_task0(Zf: np.ndarray, rows0: np.ndarray, p: int,
                  seed: int = 0, be: "Backend | None" = None) -> dict:
    """Top-p PCA of ``Zf[rows0]``; float64 Gram, deterministic signs."""
    rows0 = np.asarray(rows0, dtype=np.int64)
    X = np.ascontiguousarray(Zf[rows0], dtype=np.float32)
    n, d = X.shape
    assert n > 1 and 0 < int(p) <= min(n, d)
    mean = X.mean(axis=0, dtype=np.float64).astype(np.float32)
    if be is not None and be.is_gpu:
        Xg = be.f64(X)
        mg = be.f64(mean)
        Xg = Xg - mg
        G = be.to_np(Xg @ Xg.T).astype(np.float64)
        w, U = np.linalg.eigh(G)
        del G
        V = be.to_np(Xg.T @ be.f64(U[:, np.argsort(w)[::-1][:int(p)]]))
        w_sorted = np.maximum(w[np.argsort(w)[::-1][:int(p)]], 0.0)
        s_sorted = np.sqrt(np.maximum(w_sorted, 1e-30))
        V = V / s_sorted
        sign = np.sign(V[np.argmax(np.abs(V), axis=0), np.arange(int(p))])
        sign[sign == 0.0] = 1.0
        V = (V * sign).astype(np.float32)
        total = float(np.sum(w))
        del Xg
        return {"mean": mean, "V": V, "p": int(p), "d": int(d),
                "seed": int(seed),
                "explained": float(w_sorted.sum() / total) if total > 0 else 0.0}
    Xc = (X.astype(np.float64) - mean.astype(np.float64))
    G = Xc @ Xc.T                                   # (n, n); n < d here
    w, U = np.linalg.eigh(G)
    idx = np.argsort(w)[::-1][:int(p)]
    w = np.maximum(w[idx], 0.0)
    U = U[:, idx]
    s = np.sqrt(np.maximum(w, 1e-30))
    V = (Xc.T @ U) / s                              # (d, p), unit columns
    sign = np.sign(V[np.argmax(np.abs(V), axis=0), np.arange(int(p))])
    sign[sign == 0.0] = 1.0
    V = (V * sign).astype(np.float32)
    total = float(np.trace(G))
    assert V.shape == (d, int(p)) and np.isfinite(V).all()
    return {"mean": mean, "V": V, "p": int(p), "d": int(d), "seed": int(seed),
            "explained": float(w.sum() / total) if total > 0 else 0.0}


def pca_transform(model: dict, Z: np.ndarray, chunk: int = 8192) -> np.ndarray:
    Z = np.asarray(Z, dtype=np.float32)
    out = np.empty((Z.shape[0], model["p"]), dtype=np.float32)
    for i in range(0, Z.shape[0], chunk):
        j = min(i + chunk, Z.shape[0])
        out[i:j] = (Z[i:j] - model["mean"]) @ model["V"]
    assert np.isfinite(out).all()
    return out


def pca_state_bytes(model: dict) -> int:
    return int((model["d"] + model["d"] * model["p"]) * 4)


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def metrics_from_scores(tasks, y_tst, score_steps,
                        n_per_task: int = NCPT,
                        col_classes: list | None = None) -> tuple[dict, int]:
    """A_T / avg-inc / forgetting from per-step score matrices.

    ``col_classes[t]`` maps score column j of step t to a global class id
    (default: columns are global class ids themselves).
    """
    from src import x14_heads as x14
    from src import x17_gmm_incr as x17

    task_idx = [np.flatnonzero(np.isin(y_tst, tcs)) for tcs in tasks]
    T = len(tasks)
    a = np.full((T, T), np.nan, dtype=np.float64)
    pooled = []
    for t in range(T):
        S = np.asarray(score_steps[t])
        assert S.shape[0] == y_tst.size and S.shape[1] == n_per_task * (t + 1)
        raw = S.argmax(axis=1)
        pred = (np.asarray(col_classes[t])[raw] if col_classes is not None
                else raw)
        for s in range(t + 1):
            idx = task_idx[s]
            a[t, s] = x14.accuracy(pred[idx], y_tst[idx])
        mask = np.isin(y_tst, np.concatenate(tasks[:t + 1]))
        pooled.append(x14.accuracy(pred[mask], y_tst[mask]))
    out = x17.summarize(a, pooled)
    wins = sum(int(a[t, t] == a[:, t].max()) for t in range(T))
    return out, int(wins)


# --------------------------------------------------------------------------- #
# H1 / H2: per-class full-covariance GMM on PCA of the task-0 rows
# --------------------------------------------------------------------------- #
def gmm_stream(Zpf: np.ndarray, y_fit: np.ndarray, tasks, K: int, seed: int,
               max_iter: int, Zpt: np.ndarray, Zpv: np.ndarray | None = None,
               val0: np.ndarray | None = None, device=None) -> dict:
    """Fit one full-cov GMM per class when its task arrives; score every step."""
    from src import x14_heads as x14

    head = x14.GMMHead(N_CLASSES, "full", int(K), seed=int(seed),
                       max_iter=int(max_iter), device=device)
    seen: list[int] = []
    test_steps, val_steps = [], []
    for tcs in tasks:
        for c in tcs:
            sel = y_fit == int(c)
            assert int(sel.sum()) > int(K), (int(c), int(sel.sum()))
            head.fit_class(int(c), Zpf[sel])
            seen.append(int(c))
        assert sorted(head.fitted) == sorted(seen)
        col = {c: j for j, c in enumerate(head.fitted)}
        seen_sorted = sorted(seen)
        order_cols = [col[c] for c in seen_sorted]
        test_steps.append(head.scores(Zpt)[:, order_cols].astype(np.float32))
        if Zpv is not None and val0 is not None:
            val_steps.append(
                head.scores(Zpv[val0])[:, order_cols].astype(np.float32))
    return {"head": head, "test": test_steps, "val": val_steps}


def zscore_task0(data: dict, rows0: np.ndarray) -> dict:
    """L2 blocks standardised with task-0 fit-row statistics (variant a).

    Diagnostic only: all three blocks share the frozen task-0 mean/std, fitted
    on ``rows0`` (task-0 fit rows of the order under test) and nothing else.
    """
    from src import x14_heads as x14

    mean, std = x14.fit_standardizer(data["f"][rows0])
    floor = STD_FLOOR_REL * float(np.median(std[std > 1e-8]))
    std = np.where(std < floor, 1.0, std).astype(np.float32)
    out = dict(data)
    for key in ("f", "v", "t"):
        out[key] = x14.apply_standardizer(data[key], mean, std)
    out["zscore"] = {"mean": float(np.mean(mean)), "std": float(np.mean(std))}
    return out


def run_gmm(data: dict, order_idx: int, p: int, K: int, seed: int,
            max_iter: int, dry: bool, tag: str,
            zscore0: bool = False, device=None, be=None) -> dict:
    t_start = time.perf_counter()
    y_fit, y_val, y_tst = data["y_fit"], data["y_val"], data["y_tst"]
    _order, tasks, rows0, _pos = task_setup(order_idx, y_fit)
    if zscore0:
        data = zscore_task0(data, rows0)
    model = fit_pca_task0(data["f"], rows0, p, seed, be=be)
    Zpf = pca_transform(model, data["f"])
    Zpv = pca_transform(model, data["v"])
    Zpt = pca_transform(model, data["t"])
    val0 = np.flatnonzero(np.isin(y_val, tasks[0]))
    assert val0.size > 0
    res = gmm_stream(Zpf, y_fit, tasks, K, seed, max_iter, Zpt, Zpv, val0,
                     device=device)
    sec = time.perf_counter() - t_start
    out, wins = metrics_from_scores(
        tasks, y_tst, res["test"],
        col_classes=[np.sort(np.concatenate(tasks[:t + 1]))
                     for t in range(len(tasks))])
    mem = (pca_state_bytes(model) + res["head"].state_bytes()
           + (4 if zscore0 else 2) * int(data["f"].shape[1]) * 4) / 2 ** 20
    out.update({
        "run_id": f"{tag}_o{order_idx}_s{seed}", "head": tag,
        "order": int(order_idx), "seed": int(seed), "family": "gmm",
        "p": int(p), "K": int(K), "max_iter": int(max_iter),
        "retained_mib": float(mem), "time_sec": float(sec),
        "n_fit": int(y_fit.size), "gmm_task_wins": int(wins),
        "pca_explained": float(model["explained"]),
        "class_order": [int(c) for c in _order],
        "task_classes": [[int(c) for c in t] for t in tasks],
    })
    return {"metrics": out, "test": res["test"], "val": res["val"],
            "rows0": rows0}


# --------------------------------------------------------------------------- #
# array backend: numpy on CPU, torch on one CUDA device
# --------------------------------------------------------------------------- #
class Backend:
    """Minimal f32/f64 array backend (numpy CPU or torch CUDA)."""

    def __init__(self, device: str):
        self.device = str(device)
        self.is_gpu = self.device != "cpu"
        self.torch = None
        if self.is_gpu:
            import torch

            self.torch = torch
            self.dev = torch.device(self.device)

    # ---- construction / conversion ---------------------------------------- #
    def f32(self, x):
        if self.is_gpu:
            a = self.torch.as_tensor(np.ascontiguousarray(x))
            return a.to(device=self.dev, dtype=self.torch.float32)
        return np.asarray(x, dtype=np.float32)

    def f64(self, x):
        if self.is_gpu:
            a = self.torch.as_tensor(np.ascontiguousarray(x))
            return a.to(device=self.dev, dtype=self.torch.float64)
        return np.asarray(x, dtype=np.float64)

    def idx(self, rows):
        rows = np.asarray(rows, dtype=np.int64)
        if self.is_gpu:
            return self.torch.as_tensor(rows, dtype=self.torch.long,
                                        device=self.dev)
        return rows

    def take(self, A, rows):
        """Rows of a backend array, or of a host block uploaded on demand."""
        if isinstance(A, np.ndarray):
            sub = np.ascontiguousarray(A[np.asarray(rows, dtype=np.int64)])
            return self.f32(sub) if self.is_gpu else sub
        return A[self.idx(rows)]

    def zeros(self, shape, kind="f64"):
        if self.is_gpu:
            dt = self.torch.float64 if kind == "f64" else self.torch.float32
            return self.torch.zeros(tuple(shape), dtype=dt, device=self.dev)
        return np.zeros(tuple(shape), dtype=np.float64 if kind == "f64"
                        else np.float32)

    def empty(self, shape, kind="f32"):
        if self.is_gpu:
            dt = self.torch.float64 if kind == "f64" else self.torch.float32
            return self.torch.empty(tuple(shape), dtype=dt, device=self.dev)
        return np.empty(tuple(shape), dtype=np.float64 if kind == "f64"
                        else np.float32)

    def to_np(self, a):
        if self.is_gpu:
            return a.detach().cpu().numpy()
        return np.asarray(a)

    def cast(self, a, kind):
        dt = np.float64 if kind == "f64" else np.float32
        if not self.is_gpu or isinstance(a, np.ndarray):
            return np.asarray(a).astype(dt)
        return a.to(self.torch.float64 if kind == "f64"
                    else self.torch.float32)

    def add_into(self, dst, src):
        """dst += src, keeping dst's dtype; src may be float32 anywhere."""
        if not self.is_gpu or isinstance(src, np.ndarray):
            dst += np.asarray(src, dtype=dst.dtype)
            return
        dst += src.to(dst.dtype) if src.dtype != dst.dtype else src

    def concat_cols(self, a, k):
        extra = self.zeros((a.shape[0], int(k)), "f64")
        if self.is_gpu:
            return self.torch.cat([a, extra], dim=1)
        return np.concatenate([a, extra], axis=1)

    def relu(self, a):
        if self.is_gpu:
            return self.torch.relu(a)
        return np.maximum(a, 0.0)

    def rowsum(self, a):
        return a.sum(dim=0) if self.is_gpu else a.sum(axis=0)

    def add_bias_part(self, G, s, count, M):
        """G[:M, M] += sum(rows); G[M, :M] += sum(rows); G[M, M] += count."""
        if self.is_gpu:
            sv = s.to(G.dtype)
            G[:M, M] += sv
            G[M, :M] += sv
            G[M, M] += float(count)
        else:
            sv = np.asarray(s, dtype=G.dtype)
            G[:M, M] += sv
            G[M, :M] += sv
            G[M, M] += float(count)

    def free(self):
        if self.is_gpu:
            self.torch.cuda.empty_cache()

    def free_mib(self) -> float:
        if not self.is_gpu:
            return 0.0
        return float(self.torch.cuda.mem_get_info(0)[0] / 2 ** 20)

    def wait_free(self, need_mib: float, timeout_sec: float | None = None,
                  poll_sec: float = 15.0) -> bool:
        """Wait until the device has ``need_mib`` free (other jobs come and go)."""
        if not self.is_gpu:
            return True
        timeout_sec = (WAIT_VRAM_SEC if timeout_sec is None
                       else float(timeout_sec))
        t0 = time.time()
        while True:
            free = self.free_mib()
            if free >= float(need_mib):
                return True
            if time.time() - t0 > float(timeout_sec):
                return False
            print(f"[x23]   waiting for VRAM: {free:.0f} MiB free, "
                  f"need {need_mib:.0f} MiB", flush=True)
            time.sleep(float(poll_sec))

    def eigh_safe(self, A, mode: str = "auto"):
        """eigh with a host fallback when the device runs out of memory."""
        try:
            return self.eigh(A, mode=mode)
        except Exception as exc:                   # noqa: BLE001
            if not self.is_gpu:
                raise
            print(f"[x23]   device eigh failed ({type(exc).__name__}); "
                  f"falling back to the host", flush=True)
            self.free()
            return self.eigh(A, mode="host")

    # ---- eigh ------------------------------------------------------------- #
    def eigh(self, A, mode: str = "auto"):
        """(w float64, V backend-or-numpy, dtype). f64 unless it will not fit."""
        n = int(A.shape[0])
        if not self.is_gpu:
            A = np.asarray(A)
            w, V = np.linalg.eigh(A)
            return w.astype(np.float64), V, ("f64" if A.dtype == np.float64
                                             else "f32")
        if mode == "host":
            A32 = A if A.dtype == self.torch.float32 else A.to(self.torch.float32)
            w, V = np.linalg.eigh(A32.detach().cpu().numpy())
            return w.astype(np.float64), V, "f32-host"
        need64 = 3.0 * n * n * 8 / 2 ** 20
        if need64 <= 0.75 * self.free_mib():
            try:
                w, V = self.torch.linalg.eigh(A)
                return w.detach().cpu().numpy().astype(np.float64), V, "f64"
            except Exception:                  # noqa: BLE001
                self.free()
        A32 = A if A.dtype == self.torch.float32 else A.to(self.torch.float32)
        w, V = self.torch.linalg.eigh(A32)
        return w.detach().cpu().numpy().astype(np.float64), V, "f32"


# --------------------------------------------------------------------------- #
# H3 / H4 / H5: exact recursive ridge with per-task GCV lambda
# --------------------------------------------------------------------------- #
def lift_block(Z: np.ndarray, R: np.ndarray, be: Backend, chunk: int = 4096,
               out_host: bool = False):
    """relu(Z R), float32, computed in row chunks.

    ``out_host`` keeps the result in host RAM (computed on the GPU when there is
    one) so a run can hold its lift blocks outside the VRAM budget.
    """
    Z = np.asarray(Z, dtype=np.float32)
    assert Z.ndim == 2 and R.shape[0] == Z.shape[1]
    out = (np.empty((Z.shape[0], R.shape[1]), dtype=np.float32)
           if (out_host and be.is_gpu) else be.empty((Z.shape[0], R.shape[1]),
                                                     "f32"))
    if be.is_gpu:
        be.wait_free(1.3 * (R.size * 4 + chunk * R.shape[0] * 4) / 2 ** 20)
        Rt = be.f32(R)
        for i in range(0, Z.shape[0], chunk):
            j = min(i + chunk, Z.shape[0])
            B = be.relu(be.torch.as_tensor(
                np.ascontiguousarray(Z[i:j])).to(be.dev) @ Rt)
            if out_host:
                out[i:j] = B.cpu().numpy()
            else:
                out[i:j] = B
            del B
        del Rt
    else:
        for i in range(0, Z.shape[0], chunk):
            j = min(i + chunk, Z.shape[0])
            out[i:j] = np.maximum(Z[i:j] @ R, 0.0)
    assert out.shape == (Z.shape[0], R.shape[1])
    return out


STD_FLOOR_REL = 1e-2     # std floor as a fraction of the median column std
WAIT_VRAM_SEC = 600.0    # how long to wait for free VRAM before degrading


def lift_stats(L, rows0: np.ndarray, be: Backend):
    """Task-0 fit-row mean/std of the lifted block.

    A ReLU lift has dead columns (relu of a negative projection) and columns that
    are almost constant on the task-0 rows.  Dividing by a near-zero std would
    amplify them by many orders of magnitude (with x14's 1e-8 floor a single
    1e-9-std column reaches 1e5 and destroys the ridge/GCV), so the std is
    floored at ``STD_FLOOR_REL * median(std)`` and such columns are left
    unscaled.  The floor is a function of the task-0 fit rows only.
    """
    if isinstance(L, np.ndarray):
        X = np.asarray(L[np.asarray(rows0, dtype=np.int64)], dtype=np.float64)
        assert X.shape[0] > 1
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        pos = std[std > 0]
        floor = (STD_FLOOR_REL * float(np.median(pos)) if pos.size
                 else 1e-6)
        std = np.where(std < floor, 1.0, std)
        return mean.astype(np.float32), std.astype(np.float32)
    if be.is_gpu:
        sub = be.take(L, rows0).to(be.torch.float64)
        mean = sub.mean(dim=0)
        std = sub.std(dim=0, unbiased=False)
        pos = std[std > 0]
        floor = (STD_FLOOR_REL * float(pos.median()) if pos.numel() else 1e-6)
        std = be.torch.where(std < floor, be.torch.ones_like(std), std)
        return mean.to(be.torch.float32), std.to(be.torch.float32)
    X = np.asarray(L[np.asarray(rows0, np.int64)], dtype=np.float64)
    assert X.shape[0] > 1
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    pos = std[std > 0]
    floor = STD_FLOOR_REL * float(np.median(pos)) if pos.size else 1e-6
    std = np.where(std < floor, 1.0, std)
    assert np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()
    return mean.astype(np.float32), std.astype(np.float32)


def standardize_inplace(L, mean, std, be: Backend, chunk: int = 8192):
    for i in range(0, L.shape[0], chunk):
        j = min(i + chunk, L.shape[0])
        L[i:j] = (L[i:j] - mean) / std
    return L


def _curves(S: np.ndarray, B: np.ndarray, n: int, grid) -> dict:
    from src import x9_gcv as x9

    return x9._curves_from_spectrum(np.asarray(S, np.float64),
                                    np.asarray(B, np.float64), int(n), grid)


class RidgeStream:
    """Exact recursive ridge (``G = sum phi phi^T``, ``C = sum phi y^T``).

    ``lambda`` is re-chosen after every task by the x9 GCV formulas from the fit
    statistics only.  The eigendecomposition is taken of the primal ``G`` once
    ``n_samples > M + 1`` and of the dual sample Gram before that (identical
    nonzero spectrum, as in x9).
    """

    def __init__(self, M: int, n_classes: int, be: Backend,
                 gram_kind: str = "f64"):
        self.M = int(M)
        self.d = self.M + 1
        self.be = be
        self.gram_kind = str(gram_kind)
        self.n_classes = int(n_classes)
        self.G = None                 # built lazily at the first primal task
        self.C = be.zeros((self.d, 0), "f64")
        self.n_seen = 0
        self.n_samples = 0
        self.rows: list[np.ndarray] = []
        self.labels: list[np.ndarray] = []
        self.L = None                 # full (n_fit, M) f32 lift on the device
        self.eigh_dtypes: list[str] = []
        self.spectra: list[float] = []

    # -- sufficient statistics --------------------------------------------- #
    def add_task(self, L, rows: np.ndarray, labels: np.ndarray,
                 n_seen_after: int, chunk: int = 4096) -> None:
        be = self.be
        rows = np.asarray(rows, dtype=np.int64)
        labels = np.asarray(labels, dtype=np.int64).reshape(-1)
        assert rows.ndim == 1 and labels.shape == rows.shape and rows.size > 0
        assert labels.min() >= 0 and labels.max() < int(n_seen_after)
        assert L.shape[1] == self.M
        assert self.L is not None
        n = int(rows.size)
        if n_seen_after > self.n_seen:
            self.C = be.concat_cols(self.C, int(n_seen_after) - self.n_seen)
        Y = np.zeros((n, int(n_seen_after)), dtype=np.float32)
        Y[np.arange(n), labels] = 1.0
        if self.G is None and self.n_samples + n > self.d:
            self._build_G()
        for i in range(0, n, chunk):
            j = min(i + chunk, n)
            Lc = be.take(self.L, rows[i:j])                  # (chunk, M) f32
            if self.G is not None:
                be.add_into(self.G[:self.M, :self.M], Lc.T @ Lc)
                be.add_bias_part(self.G, be.rowsum(Lc), int(j - i), self.M)
            blk = Lc.T @ be.f32(Y[i:j])                      # (M, n_seen) f32
            be.add_into(self.C[:self.M, :], blk)
            del Lc, blk
        ys = Y.sum(axis=0).astype(np.float64)
        if be.is_gpu:
            self.C[self.M, :] += be.torch.as_tensor(ys, device=be.dev)
        else:
            self.C[self.M, :] += ys
        self.rows.append(rows)
        self.labels.append(labels)
        self.n_seen = int(n_seen_after)
        self.n_samples += n
        assert (self.G is None) or (self.n_samples > self.d)

    def _build_G(self) -> None:
        """Build the primal Gram from all rows accumulated so far."""
        be = self.be
        assert self.G is None and self.L is not None
        kind = self.gram_kind
        if kind == "auto":
            kind = "f64" if be.free_mib() >= 8700 else "f32"
        if be.is_gpu:
            be.wait_free(1.15 * self.d * self.d * (8 if kind == "f64"
                                                   else 4) / 2 ** 20)
        self.G = be.zeros((self.d, self.d), kind)
        seen = (np.sort(np.concatenate(self.rows)) if self.rows
                else np.zeros(0, dtype=np.int64))
        for i in range(0, seen.size, 4096):
            rows = seen[i:i + 4096]
            Lc = be.take(self.L, rows)
            be.add_into(self.G[:self.M, :self.M], Lc.T @ Lc)
            be.add_bias_part(self.G, be.rowsum(Lc), int(rows.size), self.M)
            del Lc

    # -- GCV / solve -------------------------------------------------------- #
    def gcv(self, grid, mode: str = "auto", lam: float | None = None):
        """(lambda, W float64 numpy); ``lam`` overrides the GCV choice."""
        if self.n_samples < self.d:
            lam, W, diag, dtype = self._gcv_dual(grid, mode, lam)
        else:
            lam, W, diag, dtype = self._gcv_primal(grid, mode, lam)
        self.eigh_dtypes.append(dtype)
        return lam, W, diag

    def _gcv_primal(self, grid, mode, lam=None):
        be = self.be
        n = self.n_samples
        assert self.G is not None and n >= self.d
        S, V, dtype = be.eigh_safe(self.G, mode=mode)
        if isinstance(V, np.ndarray):            # host eigendecomposition
            Cnp = be.to_np(self.C).astype(np.float64)
            V64 = V.astype(np.float64)
            B = V64.T @ Cnp
            cur = _curves(S, B, n, grid)
            idx = int(np.argmin(cur["gcv"]))
            lam = float(grid[idx]) if lam is None else float(lam)
            W = (V64 @ (B / (S + lam)[:, None])).astype(np.float64)
        else:
            Cv = be.cast(self.C, "f32") if dtype == "f32" else self.C
            B = be.to_np(V.T @ Cv).astype(np.float64)
            cur = _curves(S, B, n, grid)
            idx = int(np.argmin(cur["gcv"]))
            lam = float(grid[idx]) if lam is None else float(lam)
            coef = B / (S + lam)[:, None]
            Wv = V @ (be.f32(coef) if dtype == "f32" else be.f64(coef))
            W = be.to_np(Wv).astype(np.float64)
        diag = {"estimator": "primal", "gcv_min": float(cur["gcv"][idx]),
                "df": float(cur["df"][idx]), "n": int(n), "dtype": dtype}
        return lam, W, diag, dtype

    def _gcv_dual(self, grid, mode, lam=None):
        from src import x6_incremental as x6

        be = self.be
        n = self.n_samples
        assert 0 < n < self.d
        offs = np.cumsum([0] + [int(r.size) for r in self.rows])
        labels = np.concatenate(self.labels)
        Y = x6.one_hot(labels, self.n_seen).astype(np.float32)
        # float64 Gram only when the eigensolver will certainly fit in VRAM
        need64 = 3.0 * n * n * 8 / 2 ** 20
        host = bool(be.is_gpu and mode == "host")
        kind = "f64" if (not host and need64 <= 0.75 * be.free_mib()) else "f32"
        on_host = False
        if be.is_gpu and not be.wait_free(1.25 * n * n * 4 / 2 ** 20):
            if not isinstance(self.L, np.ndarray):
                raise RuntimeError("no VRAM for the dual Gram and no host lift")
            print(f"[x23]   no VRAM for the dual Gram (n={n}); "
                  f"building it on the host", flush=True)
            on_host = True
        if on_host:
            blocks = [self.L[r] for r in self.rows]
            K = np.zeros((n, n), dtype=np.float32)
            for i in range(len(blocks)):
                for j in range(i + 1):
                    A = blocks[i] @ blocks[j].T + 1.0
                    K[offs[i]:offs[i + 1], offs[j]:offs[j + 1]] = A
                    if i != j:
                        K[offs[j]:offs[j + 1], offs[i]:offs[i + 1]] = A.T
                    del A
            del blocks
            S, V = np.linalg.eigh(K)
            S = S.astype(np.float64)
            dtype = "f32-host"
            del K
        else:
            K = be.zeros((n, n), kind)
            for i in range(len(self.rows)):
                Li = be.take(self.L, self.rows[i])
                for j in range(i + 1):
                    Lj = be.take(self.L, self.rows[j])
                    A = be.cast(Li @ Lj.T, kind) + 1.0
                    K[offs[i]:offs[i + 1], offs[j]:offs[j + 1]] = A
                    if i != j:
                        K[offs[j]:offs[j + 1], offs[i]:offs[i + 1]] = A.T
                    del Lj, A
                del Li
            S, V, dtype = be.eigh_safe(K, mode=mode)
            del K
        smax = float(S.max())
        thresh = 1e-10 if dtype == "f64" else 1e-6
        _ = thresh
        pos = S > smax * thresh
        S = S[pos]
        Vp = V[:, pos]
        if isinstance(Vp, np.ndarray):            # host eigendecomposition
            Gv = (Vp.astype(np.float64).T @ Y.astype(np.float64))
            B = np.sqrt(S)[:, None] * Gv
            cur = _curves(S, B, n, grid)
            idx = int(np.argmin(cur["gcv"]))
            lam = float(grid[idx]) if lam is None else float(lam)
            coefb = (Vp.astype(np.float64)
                     @ (Gv / (S + lam)[:, None])).astype(np.float32)
        else:
            Yv = be.f32(Y) if Vp.dtype != be.torch.float64 else be.f64(Y)
            Gv = be.to_np(Vp.T @ Yv).astype(np.float64)
            B = np.sqrt(S)[:, None] * Gv
            cur = _curves(S, B, n, grid)
            idx = int(np.argmin(cur["gcv"]))
            lam = float(grid[idx]) if lam is None else float(lam)
            coef = (Gv / (S + lam)[:, None]).astype(np.float32)
            coefb = be.to_np(Vp @ (be.f64(coef) if Vp.dtype == be.torch.float64
                                   else be.f32(coef))).astype(np.float32)
        assert coefb.shape == (n, self.n_seen), coefb.shape
        del Vp
        rows_all = np.concatenate(self.rows)      # same order as the dual Gram
        W = np.zeros((self.d, self.n_seen), dtype=np.float64)
        step = 8192
        for i in range(0, rows_all.size, step):
            Lc = be.take(self.L, rows_all[i:i + step])
            blk = Lc.T @ be.f32(coefb[i:i + step])
            W[:self.M, :] += be.to_np(blk).astype(np.float64)
            del Lc, blk
        W[self.M, :] = coefb.sum(axis=0).astype(np.float64)
        diag = {"estimator": "dual", "gcv_min": float(cur["gcv"][idx]),
                "df": float(cur["df"][idx]), "n": int(n), "dtype": dtype}
        return lam, W, diag, dtype


def ridge_retained_mib(M: int, n_classes_seen: int) -> float:
    """fp32 retained state: primal (M+1)^2 + (M+1) x classes + 2 x (M+1)."""
    d = int(M) + 1
    return float((d * d + d * int(n_classes_seen) + 2 * d) * 4 / 2 ** 20)


def mtag(M: int) -> str:
    """Short lift-width tag: M20k / M512."""
    M = int(M)
    return f"M{M // 1000}k" if M >= 1000 else f"M{M}"


def score_block(L, Wb, M: int, be: Backend, chunk: int = 4096,
                rows=None) -> np.ndarray:
    """``L @ W[:M] + W[M]`` for a host or device block, streamed in chunks."""
    idx = (np.arange(L.shape[0]) if rows is None
           else np.asarray(rows, dtype=np.int64))
    out = np.empty((idx.size, Wb.shape[1]), dtype=np.float64)
    for i in range(0, idx.size, chunk):
        j = min(i + chunk, idx.size)
        A = be.take(L, idx[i:j])
        out[i:j] = be.to_np(A @ Wb[:M] + Wb[M])
        del A
    return out


FIXED_LAMBDA: float | None = None      # diagnostic override (None = GCV)


def ridge_pass(data: dict, order_idx: int, M: int, seed: int, be: Backend,
               grid, eigh_mode: str = "auto", low_mem: bool = False,
               zscore0: bool = False) -> dict:
    """One independent lift: per-task score matrices + GCV lambdas."""
    from src import x2_probe as x2

    t_start = time.perf_counter()
    y_fit, y_val = data["y_fit"], data["y_val"]
    _order, tasks, rows0, pos = task_setup(order_idx, y_fit)
    if zscore0:
        data = zscore_task0(data, rows0)
    d = int(data["f"].shape[1])
    R = np.asarray(x2.random_projection(d, int(M), int(seed)),
                   dtype=np.float32)
    host = bool(be.is_gpu and low_mem)       # keep lift blocks in host RAM
    t_lift = time.perf_counter()
    Lf = lift_block(data["f"], R, be, out_host=host)
    mean, std = lift_stats(Lf, rows0, be)
    standardize_inplace(Lf, mean, std, be)
    Lv = standardize_inplace(lift_block(data["v"], R, be, out_host=host),
                             mean, std, be)
    Lt = standardize_inplace(lift_block(data["t"], R, be, out_host=host),
                             mean, std, be)
    del R
    if host:
        be.free()
    t_lift = time.perf_counter() - t_lift

    stream = RidgeStream(M, N_CLASSES, be,
                         gram_kind=("auto" if host else "f64"))
    stream.L = Lf
    val0 = np.flatnonzero(np.isin(y_val, tasks[0]))
    test_steps, val_steps, lambdas, diags = [], [], [], []
    for t, tcs in enumerate(tasks):
        rows = np.flatnonzero(np.isin(y_fit, tcs))
        stream.add_task(Lf, rows, pos[y_fit[rows]], NCPT * (t + 1))
        lam, W, diag = stream.gcv(grid, mode=eigh_mode,
                                  lam=FIXED_LAMBDA)
        Wb = be.f32(W)
        S = score_block(Lt, Wb, M, be)
        Sv = score_block(Lv, Wb, M, be, rows=val0)
        del Wb
        # columns are arrival positions: relabel them to global class ids
        arrival = [c for tcs in tasks[:t + 1] for c in tcs]
        seen_sorted = np.sort(np.asarray(arrival))
        col = [arrival.index(int(g)) for g in seen_sorted]
        S = S[:, col]
        Sv = Sv[:, col]
        assert S.shape == (data["t"].shape[0], NCPT * (t + 1))
        test_steps.append(S.astype(np.float32))
        val_steps.append(Sv.astype(np.float32))
        lambdas.append(float(lam))
        diags.append(diag)
        print(f"[x23]   seed={seed} task {t + 1}/{len(tasks)} "
              f"n={stream.n_samples} lam={lam:.4g} "
              f"{diag['estimator']}/{diag['dtype']} "
              f"({time.perf_counter() - t_start:.0f}s)", flush=True)
    sec = time.perf_counter() - t_start
    dtypes = list(stream.eigh_dtypes)
    del stream, Lf, Lv, Lt
    be.free()
    return {"test": test_steps, "val": val_steps, "lambdas": lambdas,
            "diags": diags, "eigh_dtypes": dtypes, "time_sec": float(sec),
            "lift_sec": float(t_lift), "val_rows0": val0}


def part_path(part_key: str, r: int) -> Path:
    return RAW_DIR / "parts" / f"{part_key}_lift{r}.npz"


def save_part(part_key: str, r: int, out: dict) -> Path:
    pth = part_path(part_key, r)
    pth.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        pth,
        lambdas=np.asarray(out["lambdas"], dtype=np.float64),
        **{f"t{t}_test": np.asarray(s, dtype=np.float32)
           for t, s in enumerate(out["test"])},
        **{f"t{t}_val": np.asarray(s, dtype=np.float32)
           for t, s in enumerate(out["val"])},
        meta=np.asarray(json.dumps({"diags": out["diags"],
                                    "eigh_dtypes": out["eigh_dtypes"],
                                    "lift_sec": out["lift_sec"],
                                    "time_sec": out["time_sec"]})),
    )
    return pth


def load_part(part_key: str, r: int) -> dict | None:
    pth = part_path(part_key, r)
    if not pth.is_file():
        return None
    with np.load(pth) as z:
        meta = json.loads(str(z["meta"]))
        test = [np.asarray(z[k]) for k in sorted(
            (k for k in z.files if k.endswith("_test")), key=_step_key)]
        val = [np.asarray(z[k]) for k in sorted(
            (k for k in z.files if k.endswith("_val")), key=_step_key)]
        return {"lambdas": [float(v) for v in z["lambdas"]],
                "test": test, "val": val, **meta}


def run_ridge(data: dict, order_idx: int, M: int, seed: int, be: Backend,
              grid, n_lifts: int = 1, eigh_mode: str = "auto",
              low_mem: bool = False, part_key: str | None = None,
              force: bool = False, zscore0: bool = False,
              lift_ids: list[int] | None = None) -> dict | None:
    """One lift (H3/H4) or the averaged logits of ``n_lifts`` lifts (H5).

    With ``lift_ids`` only those lifts are computed (each is saved as its own
    part); the metrics row is returned only once every lift part exists.
    """
    t_start = time.perf_counter()
    _order, tasks, rows0, _pos = task_setup(order_idx, data["y_fit"])
    todo = list(range(int(n_lifts))) if lift_ids is None else list(lift_ids)
    passes: list[dict] = []
    for r in todo:
        out = (None if (part_key is None or force)
               else load_part(part_key, r))
        if out is not None:
            print(f"[x23]   reuse lift part {part_key} r={r}", flush=True)
        else:
            out = ridge_pass(data, order_idx, M, int(seed) + r, be, grid,
                             eigh_mode=eigh_mode, low_mem=low_mem,
                             zscore0=zscore0)
            if part_key is not None:
                save_part(part_key, r, out)
        passes.append(out)
    assembled = False
    if lift_ids is not None and len(todo) < int(n_lifts):
        have = (len([r for r in range(int(n_lifts))
                     if part_key and part_path(part_key, r).is_file()]))
        print(f"[x23]   lift parts {have}/{n_lifts} present", flush=True)
        if have < int(n_lifts):
            return None
        passes = [load_part(part_key, r) for r in range(int(n_lifts))]
        assembled = True
    total = None
    for out in passes:
        cur = [s.astype(np.float64) for s in out["test"]]
        if total is None:
            total = cur
        else:
            assert len(total) == len(cur)
            for t in range(len(total)):
                assert total[t].shape == cur[t].shape
                total[t] += cur[t]
        del cur
    mean_steps = [s / float(n_lifts) for s in total]
    out, wins = metrics_from_scores(
        tasks, data["y_tst"], mean_steps,
        col_classes=[np.sort(np.concatenate(tasks[:t + 1]))
                     for t in range(len(tasks))])
    sec = time.perf_counter() - t_start
    if assembled:      # parts were computed by several processes
        sec = float(sum(float(p.get("time_sec", 0.0)) for p in passes))
    mean_val = [np.mean([p["val"][t] for p in passes], axis=0)
                for t in range(len(tasks))]
    out.update({
        "head": (f"ridge-{mtag(M)}" if n_lifts == 1
                 else f"ens{n_lifts}-{mtag(M)}"),
        "order": int(order_idx), "seed": int(seed), "family": "ridge",
        "M": int(M), "n_lifts": int(n_lifts),
        "retained_mib": float(ridge_retained_mib(M, N_CLASSES) * n_lifts),
        "time_sec": float(sec), "n_fit": int(data["y_fit"].size),
        "lambda_per_task": passes[0]["lambdas"],
        "lambda_per_task_all_lifts": [p["lambdas"] for p in passes],
        "eigh_dtypes_per_task": [p["eigh_dtypes"] for p in passes],
        "gcv_per_task": [[{k: v for k, v in g.items() if k != "n"}
                          for g in p["diags"]] for p in passes],
        "lift_sec": float(sum(p["lift_sec"] for p in passes)),
        "class_order": [int(c) for c in _order],
        "task_classes": [[int(c) for c in t] for t in tasks],
        "ridge_task_wins": int(wins),
        "lift_matrix_mib_fp32": float(
            int(data["f"].shape[1]) * int(M) * 4 / 2 ** 20),
    })
    return {"metrics": out, "test": mean_steps, "val": mean_val,
            "rows0": rows0, "passes": passes}


# --------------------------------------------------------------------------- #
# H6: fusion of H1 and H3, weight chosen on task-0 VAL rows only
# --------------------------------------------------------------------------- #
def _zscore_rows(stat: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Scale X by one scalar mean/std taken from ``stat`` only.

    A single scalar keeps the transform argmax-invariant, so a fusion weight of
    1 (0) reproduces H1 (H3) exactly; per-column z-scoring would silently
    re-scale every class against the others.
    """
    mu = float(stat.mean())
    sd = float(stat.std())
    sd = sd if sd >= 1e-12 else 1.0
    return (X - mu) / sd


def run_fusion(order_idx: int, seed: int, h1: dict, h3: dict,
               a_grid=A_GRID) -> dict:
    """Fuse z-scored H1 GMM log-likelihood with H3 ridge logits."""
    from src import x14_heads as x14

    t_start = time.perf_counter()

    y_val, y_tst = h1["y_val"], h1["y_tst"]
    _order, tasks, _rows0, _pos = task_setup(order_idx, h1["y_fit"])
    val0 = np.flatnonzero(np.isin(y_val, tasks[0]))
    t0cols = np.arange(NCPT)
    T = len(tasks)
    picks = []
    for t in range(T):
        V1 = np.asarray(h1["val"][t], dtype=np.float64)
        V3 = np.asarray(h3["val"][t], dtype=np.float64)
        assert V1.shape == V3.shape and V1.shape[1] == NCPT * (t + 1)
        Z1 = _zscore_rows(V1, V1)
        Z3 = _zscore_rows(V3, V3)
        best = None
        for a in a_grid:
            f = float(a) * Z1[:, t0cols] + (1.0 - float(a)) * Z3[:, t0cols]
            acc = x14.accuracy(f.argmax(axis=1), y_val[val0])
            if best is None or (acc, float(a)) > (best[0], best[1]):
                best = (float(acc), float(a))
        picks.append(best)
    a_star = float(np.median([p[1] for p in picks]))
    a_star = min(a_grid, key=lambda v: abs(v - a_star))
    test_steps = []
    for t in range(T):
        T1 = np.asarray(h1["test"][t], dtype=np.float64)
        T3 = np.asarray(h3["test"][t], dtype=np.float64)
        V1 = np.asarray(h1["val"][t], dtype=np.float64)
        V3 = np.asarray(h3["val"][t], dtype=np.float64)
        f = (a_star * _zscore_rows(V1, T1)
             + (1.0 - a_star) * _zscore_rows(V3, T3))
        test_steps.append(f.astype(np.float32))
    out, wins = metrics_from_scores(
        tasks, y_tst, test_steps,
        col_classes=[np.sort(np.concatenate(tasks[:t + 1]))
                     for t in range(len(tasks))])
    out.update({
        "head": "H6", "order": int(order_idx), "seed": int(seed),
        "family": "fusion", "a": a_star,
        "a_per_task": [p[1] for p in picks],
        "task0_val_acc_per_task": [p[0] for p in picks],
        "retained_mib": float(h1["retained_mib"] + h3["retained_mib"]),
        "time_sec": float(time.perf_counter() - t_start),
        "n_fit": int(h1["y_fit"].size),
        "fusion_task_wins": int(wins), "a_selected_on": "task-0 VAL only",
    })
    return {"metrics": out, "test": test_steps, "val": h3["val"]}


# --------------------------------------------------------------------------- #
# run bookkeeping
# --------------------------------------------------------------------------- #
def run_dir(run_id: str) -> Path:
    return RAW_DIR / run_id


def has_run(run_id: str) -> bool:
    return (run_dir(run_id) / "metrics.json").is_file()


def _suffix(dry: bool) -> str:
    return "_dry" if dry else ""


def save_run(row: dict, test_steps, val_steps, extra: dict | None = None,
             dry: bool = False) -> Path:
    rid = row["run_id"] + _suffix(dry)
    rdir = run_dir(rid)
    rdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        rdir / "scores.npz",
        **{f"t{t}_test": np.asarray(s, dtype=np.float32)
           for t, s in enumerate(test_steps)},
        **{f"t{t}_val": np.asarray(s, dtype=np.float32)
           for t, s in enumerate(val_steps)},
    )
    payload = {**row, "dry_run": bool(dry)}
    if extra:
        payload.update(extra)
    (rdir / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
    if not dry:
        path = REPO_ROOT / "experiments" / "results.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                fh.write(json.dumps({
                    "run_id": row["run_id"], "exp_id": EXP_ID,
                    "timestamp": row["timestamp"],
                    "gpu": row.get("gpu", {}).get("uuid", -1)
                    if isinstance(row.get("gpu"), dict) else -1,
                    "models": {"impl": "opencode-go/deepseek-v4.1-flash#high",
                               "review": None},
                    "params": {"dataset": DATASET, "features": "L2",
                               "head": row["head"], "order": row["order"],
                               "seed": row["seed"], "M": row.get("M"),
                               "p": row.get("p"), "K": row.get("K"),
                               "n_lifts": row.get("n_lifts")},
                    "metrics": {"final_acc": row["final_acc"],
                                "avg_inc_acc": row["avg_inc_acc"],
                                "forgetting": row["forgetting"],
                                "retained_mib": row["retained_mib"]},
                    "duration_sec": row["time_sec"],
                    "status": "ok", "notes": "incremental",
                }) + "\n")
                fh.flush()
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
    return rdir


def _step_key(name: str) -> int:
    return int(name[1:].split("_")[0])


def load_run(run_id: str, dry: bool = False) -> dict | None:
    rdir = run_dir(run_id + _suffix(dry))
    mpath, spath = rdir / "metrics.json", rdir / "scores.npz"
    if not (mpath.is_file() and spath.is_file()):
        return None
    out = {"metrics": json.loads(mpath.read_text())}
    with np.load(spath) as z:
        test = [np.asarray(z[k]) for k in sorted(
            (k for k in z.files if k.endswith("_test")), key=_step_key)]
        val = [np.asarray(z[k]) for k in sorted(
            (k for k in z.files if k.endswith("_val")), key=_step_key)]
    out["test"], out["val"] = test, val
    return out


def load_rows(dry: bool = False) -> list[dict]:
    rows = []
    if not RAW_DIR.is_dir():
        return rows
    for f in sorted(RAW_DIR.glob("*/metrics.json")):
        try:
            row = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if bool(row.get("dry_run", False)) == bool(dry):
            rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
FINDINGS = [
    "## Findings",
    "",
    "1. **Leak contract.** Only the task-0 fit rows of the order feed the PCA "
    "basis (H1/H2) and the lift standardiser (H3/H4/H5); the GCV lambda uses "
    "fit statistics only (`G`, `C`, `n`); val/test are never read by a fitted "
    "quantity. `tests/test_x23.py` asserts this (corrupting every non-task-0 "
    "row leaves the PCA basis and the lift mean/std bit-identical; corrupting "
    "val/test leaves the lambda sequence and the ridge weights identical), "
    "plus GMM batch == incremental, recursive ridge == one-shot statistics == "
    "closed-form solve, and dual-Gram GCV == x9 sample GCV.",
    "",
    "2. **Two numerical bugs were found and fixed during the run** (they changed "
    "the numbers, so they are recorded):",
    "   * the x14 standardiser floor (1e-8) is unsafe for a ReLU lift: "
    "4894/20000 lifted columns are identically 0 on the task-0 rows and ~5500 "
    "have std < 1e-3 (median 0.064), so three near-degenerate columns were "
    "amplified to |value| ~ 4.7e5 and dominated the ridge/GCV (A_T 7.5). The "
    "std is now floored at 1e-2 x median(std) over task-0 rows and such "
    "columns are left unscaled;",
    "   * the ridge emits score columns in class-arrival order while test "
    "labels are global class ids; the first evaluation compared the two "
    "directly (A_T near chance). Columns are now relabelled to global class "
    "ids (the GMM path had the same mistake).",
    "   `experiments/results.jsonl` is append-only, so it also contains the "
    "superseded first-pass rows (same `run_id`, A_T 7-15); the values in this "
    "report are the corrected ones.",
    "",
    "3. **Head comparison (order 0).** The per-class full-covariance GMM on "
    "PCA-128 is the best and cheapest head (A_T 73.84, 21.3 MiB); PCA-256 "
    "costs 3.5x the memory for -0.7 pt and K=8 loses 3.6 pt. The exact "
    "recursive ridge on the 20k ReLU lift reaches 66.0 at 1527 MiB and its "
    "8-lift ensemble 68.6 at 12219 MiB, i.e. the ensemble buys 2.6 pt for 8x "
    "the memory and still trails the GMM. The H6 fusion weight chosen on "
    "task-0 VAL collapses to a = 1.0 (all GMM), so H6 reproduces H1 exactly "
    "(its 0 s is the fusion step only, the component heads are counted once).",
    "",
    "4. **Why the generative head is not the ceiling here.** The data-free PPV "
    "block is strongly low-rank (PCA-128 explains 86% of the variance; top PC "
    "std 10.4 vs 1.6-3.1 for the next ones) and none of the heads reaches the "
    "offline arc-cos 84.43: a linear ridge on the same 128-d subspace gets "
    "52.3 offline, nearest-centroid 27.3, and the exact arc-cos kernel ridge "
    "on the full 10406-d block 84.43 (x19). The gap between 73.8 (GMM) and "
    "84.4 (kernel ridge) is head capacity, not feature information.",
    "",
    "5. **Caveat on the 84.43 reference.** `x19_calibration.arc_cos_ridge` "
    "calls `fit_task0_stats(..., with_pca=False)` and `transform_frozen`, i.e. "
    "the 84.43 row *does* apply a task-0 z-score on top of the data-free "
    "scaling `b`, although the x19 spec text says scaling `b` only. H1-H5 here "
    "follow the instruction and skip that z-score; the `-z` rows above repeat "
    "H1/H3 with it (task-0 fit rows only): the GMM loses 1.6 pt, the ridge "
    "gains 6.3 pt (H3z 72.34), so the z-score matters mostly for the lift.",
    "",
    "6. **H4 (M = 40000) is missing from the table.** Its last two tasks need "
    "the dual sample Gram (28888^2 float32 = 3.3 GiB) plus the cuSOLVER "
    "eigenvector/workspace buffers (~10 GiB in total) on an 11 GiB card; on the "
    "shared 2080 Ti pool every attempt was pre-empted by another job before the "
    "final task (eight attempts, documented in `experiments/logs/x23_h4_*.log`), "
    "and the CPU fallback costs ~10 h per run. The 20k-vs-8x20k comparison "
    "(H3 66.0 vs H5 68.6) and H1 73.8 carry the conclusion; H4 (a single 40k "
    "lift, ~6.1 GiB of primal state) was not obtained. `--wait-vram-sec` and "
    "`--eigh-mode host` exist to retry it on an idle card.",
    "",
    "7. **Time** includes waiting for free VRAM and CPU starvation (load "
    "average 35-110 on 40 shared cores during the runs), so it is an upper "
    "bound rather than a throughput measurement.",
    "",
    "8. **Gate.** No head reaches the 78.0 order-0 gate (best: H1 = 73.84), so "
    "the pre-registered follow-up (orders 0-4, mean ± SD, 95% CI vs TRACE "
    "82.46) is not triggered. All runs are order 0, seed 0.",
    "",
]


def _agg(vals):
    v = np.asarray(vals, dtype=np.float64)
    return float(v.mean()), (float(v.std(ddof=1)) if v.size > 1 else 0.0)


def render_report(rows: list[dict]) -> str:
    lines = [
        "# x23_l2_incr — exact (no-SGD) incremental heads on the leak-free L2 "
        "features",
        "",
        "GrabMyo, 2 classes/task, real task-incremental stream (A_T), seed 0. "
        "Features: x19 `L2` = x16 F-R ROCKET PPV (10k data-free kernels on "
        "`[x, |x|, env]`) + channel-covariance log-map extras, data-free "
        "scaling `b` (PPV centred at 0.5 then / 0.5, covariance entries / "
        "sqrt(406)); no task-0 z-score of the L2 block. Every fitted statistic "
        "that is not the classifier itself (PCA basis, lift standardiser) uses "
        "the task-0 fit rows of the order under test only; test is reporting "
        "only; the GCV lambda sees fit statistics only.",
        "",
        "| head | order | A_T | avg inc | forgetting | mem MiB | time s |",
        "|---|---|---|---|---|---|---|",
    ]
    horder = {h: i for i, h in enumerate(CORE_HEADS)}
    for grp in (CORE_HEADS, DIAG_HEADS):
        sub = [r for r in rows if r["head"] in grp]
        if not sub:
            continue
        if grp is DIAG_HEADS:
            lines += ["", "### Diagnostic (not part of H1-H6): the same heads "
                      "with the **task-0 z-score** of the L2 block (x16 "
                      "variant \"a\", fitted on task-0 fit rows only)", "",
                      "| head | order | A_T | avg inc | forgetting | "
                      "mem MiB | time s |", "|---|---|---|---|---|---|---|"]
        for r in sorted(sub, key=lambda r: (horder.get(r["head"],
                                                       list(grp).index(r["head"])
                                                       if r["head"] in grp
                                                       else 99),
                                            int(r["order"]))):
            lines.append(
                f"| {r['head']} | {int(r['order'])} | {r['final_acc']:.2f} | "
                f"{r['avg_inc_acc']:.2f} | {r['forgetting']:.2f} | "
                f"{r['retained_mib']:.1f} | {r['time_sec']:.0f} |")
    lines += [
        "",
        "A_T = mean over tasks of that task's test accuracy after the final "
        "task; avg inc = mean over steps of the seen-class pooled accuracy; "
        "forgetting = mean over tasks of (best post-arrival accuracy − final "
        "accuracy); mem = fp32 retained state (ridge: primal `(M+1)^2` + "
        "`(M+1)`×classes + 2(M+1); GMM: PCA mean/basis + weights/means/"
        "Cholesky factors). The Gaussian `R` lift of H3/H4/H5 is regenerable "
        "from its seed; its fp32 size is recorded in `results/raw_x23`.",
        "",
    ] + FINDINGS + [
        "",
        "## Gate (> 78.0 at order 0): orders 0-4, mean ± SD, 95% CI vs TRACE "
        "82.46",
        "",
    ]
    order0 = {r["head"]: r for r in rows if int(r["order"]) == 0}
    gated = [h for h in HEADS
             if h in order0 and order0[h]["final_acc"] > GATE
             and h not in DIAG_HEADS]
    if not gated:
        lines += ["No head cleared the gate at order 0 so far.", ""]
    for h in gated:
        sub = sorted([r for r in rows if r["head"] == h],
                     key=lambda r: int(r["order"]))
        vals = [r["final_acc"] for r in sub]
        m, s = _agg(vals)
        n = len(vals)
        ci = T95_DF4 * s / np.sqrt(n) if n > 1 else float("nan")
        diff = f"{m - TRACE:+.2f}" if n > 1 else "pending"
        lines += [f"### {h} — orders {[int(r['order']) for r in sub]}", "",
                  f"mean A_T {m:.2f} ± SD {s:.2f} over n={n}; 95% CI ±{ci:.2f} "
                  f"(t, df=4) → [{m - ci:.2f}, {m + ci:.2f}]; vs TRACE "
                  f"{TRACE:.2f}: {diff}.", "",
                  "| order | A_T | avg inc | forgetting | mem MiB | time s |",
                  "|---|---|---|---|---|---|"]
        for r in sub:
            lines.append(
                f"| {int(r['order'])} | {r['final_acc']:.2f} | "
                f"{r['avg_inc_acc']:.2f} | {r['forgetting']:.2f} | "
                f"{r['retained_mib']:.1f} | {r['time_sec']:.0f} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def write_report(dry: bool = False) -> Path:
    rows = load_rows(dry=dry)
    path = REPORT if not dry else REPORT.with_name("x23_report_dry.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".md.tmp")
    tmp.write_text(render_report(rows))
    tmp.replace(path)
    print(f"[x23] report {path} ({len(rows)} runs)", flush=True)
    return path


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


GMM_TAGS = {"H1": ("H1", f"gmm-p{P_PCA}-K{K_GMM}"),
            "H2-256": ("H2-256", f"gmm-p{2 * P_PCA}-K{K_GMM}"),
            "H2-K8": ("H2-K8", f"gmm-p{P_PCA}-K{K_GMM // 2}"),
            "H1z": ("H1z", f"gmmz-p{P_PCA}-K{K_GMM}")}


def run_head(head: str, data: dict, order_idx: int, seed: int, be: Backend,
             dry: bool, device_info: dict, force: bool = False,
             eigh_mode: str = "auto", low_mem: bool = False,
             lift_ids: list[int] | None = None) -> dict | None:
    p = DRY["p"] if dry else P_PCA
    K = DRY["K"] if dry else K_GMM
    m_iter = DRY["max_iter"] if dry else GMM_MAX_ITER
    M = DRY["M"] if dry else LIFT_M
    M_wide = DRY["M"] if dry else LIFT_M_WIDE
    n_lifts = DRY["lifts"] if dry else N_LIFTS

    if head in GMM_TAGS:
        label, tag = GMM_TAGS[head]
        if dry:
            tag = (tag.replace(f"p{P_PCA}", f"p{p}")
                      .replace(f"K{K_GMM}", f"K{K}"))
        rid = f"{label}_{tag}_o{order_idx}_s{seed}"
        if has_run(rid + _suffix(dry)) and not force:
            print(f"[x23] skip {rid} (cached)", flush=True)
            return load_run(rid, dry)["metrics"]
        pp = p if head != "H2-256" else 2 * p
        kk = K if head != "H2-K8" else max(2, K // 2)
        res = run_gmm(data, order_idx, pp, kk, seed, m_iter, dry, tag,
                      zscore0=(head == "H1z"),
                      device=(None if be.device == "cpu" else be.device),
                      be=(None if be.device == "cpu" else be))
        row = res["metrics"]
        row.update({"head": label, "tag": tag, "gpu": device_info,
                    "timestamp": _now(), "features": "L2",
                    "order": int(order_idx), "dry_run": bool(dry),
                    "run_id": rid})
        save_run(row, res["test"], res["val"], dry=dry)
        print(f"[x23] {rid} A_T={row['final_acc']:.2f} "
              f"avg={row['avg_inc_acc']:.2f} "
              f"forget={row['forgetting']:.2f} "
              f"mem={row['retained_mib']:.1f}MiB "
              f"({row['time_sec']:.0f}s)", flush=True)
        return row

    if head in ("H3", "H4", "H5", "H3z", "H5z"):
        base = head.rstrip("z")
        mm = {"H3": M, "H4": M_wide, "H5": M}[base]
        nl = {"H3": 1, "H4": 1, "H5": n_lifts}[base]
        lam_tag = ("" if FIXED_LAMBDA is None
                   else f"-lam{float(FIXED_LAMBDA):g}")
        label = head + lam_tag
        rid = (f"{label}_ridge-{mtag(mm)}"
               + (f"-x{nl}" if nl > 1 else "") + f"_o{order_idx}_s{seed}")
        if has_run(rid + _suffix(dry)) and not force:
            print(f"[x23] skip {rid} (cached)", flush=True)
            return load_run(rid, dry)["metrics"]
        res = run_ridge(data, order_idx, mm, seed, be, GCV_GRID, n_lifts=nl,
                        eigh_mode=eigh_mode, low_mem=low_mem,
                        part_key=rid + _suffix(dry), force=force,
                        zscore0=head.endswith("z"), lift_ids=lift_ids)
        if res is None:
            print(f"[x23] {rid}: this process computed a subset of the "
                  f"lifts; no metrics row yet", flush=True)
            return None
        row = res["metrics"]
        row.update({"head": label, "gpu": device_info, "timestamp": _now(),
                    "features": "L2", "order": int(order_idx),
                    "fixed_lambda": FIXED_LAMBDA,
                    "dry_run": bool(dry), "device": be.device,
                    "run_id": rid})
        save_run(row, res["test"], res["val"], dry=dry)
        print(f"[x23] {rid} A_T={row['final_acc']:.2f} "
              f"avg={row['avg_inc_acc']:.2f} "
              f"forget={row['forgetting']:.2f} "
              f"mem={row['retained_mib']:.1f}MiB "
              f"lambda={row['lambda_per_task']} "
              f"({row['time_sec']:.0f}s)", flush=True)
        return row

    assert head == "H6", head
    rid = f"H6_fuse-H1H3_o{order_idx}_s{seed}"
    if has_run(rid + _suffix(dry)) and not force:
        print(f"[x23] skip {rid} (cached)", flush=True)
        return load_run(rid, dry)["metrics"]
    h1_tag = GMM_TAGS["H1"][1]
    if dry:
        h1_tag = h1_tag.replace(f"p{P_PCA}", f"p{p}").replace(
            f"K{K_GMM}", f"K{K}")
    h1 = load_run(f"H1_{h1_tag}_o{order_idx}_s{seed}", dry)
    h3 = load_run(f"H3_ridge-{mtag(M)}_o{order_idx}_s{seed}", dry)
    assert h1 is not None and h3 is not None, (
        "H6 needs the H1 and H3 runs of the same order first")
    joined = {"y_fit": data["y_fit"], "y_val": data["y_val"],
              "y_tst": data["y_tst"], "val": h1["val"], "test": h1["test"],
              "retained_mib": h1["metrics"]["retained_mib"]}
    h3j = {"val": h3["val"], "test": h3["test"],
           "retained_mib": h3["metrics"]["retained_mib"]}
    res = run_fusion(order_idx, seed, joined, h3j)
    row = res["metrics"]
    row.update({"gpu": device_info, "timestamp": _now(), "features": "L2",
                "order": int(order_idx), "dry_run": bool(dry),
                "run_id": rid})
    save_run(row, res["test"], res["val"], dry=dry)
    print(f"[x23] {rid} A_T={row['final_acc']:.2f} "
          f"avg={row['avg_inc_acc']:.2f} "
          f"forget={row['forgetting']:.2f} a={row['a']:.1f}", flush=True)
    return row


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--heads", default="H1,H2-256,H2-K8,H3,H4,H5,H6")
    p.add_argument("--orders", default="0")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--gpu-uuid", default=None)
    p.add_argument("--max-gpu-used-mib", type=int, default=500)
    p.add_argument("--eigh-mode", default="auto",
                   choices=("auto", "host"),
                   help="host = CPU eigendecomposition (low VRAM, e.g. H4)")
    p.add_argument("--fixed-lambda", type=float, default=None,
                   help="diagnostic: use this ridge lambda at every task "
                        "instead of the per-task GCV choice (H3/H4/H5 only)")
    p.add_argument("--wait-vram-sec", type=float, default=WAIT_VRAM_SEC,
                   help="seconds to wait for free VRAM before falling back to "
                        "a host eigendecomposition / host Gram")
    p.add_argument("--lift-ids", default=None,
                   help="H5 only: compute just these lift indices (0-based, "
                        "comma separated); parts are cached and the row is "
                        "written once all lifts are present")
    p.add_argument("--low-mem", action="store_true",
                   help="keep the lift blocks in host RAM and stream chunks "
                        "(needs ~3-5 GiB of VRAM instead of ~10)")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--no-report", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.report_only:
        write_report(dry=bool(args.dry_run))
        return 0
    heads = [h.strip() for h in args.heads.split(",") if h.strip()]
    for h in heads:
        assert h in HEADS, (h, HEADS)
    orders = [int(v) for v in str(args.orders).split(",") if str(v).strip()]
    global FIXED_LAMBDA, WAIT_VRAM_SEC
    WAIT_VRAM_SEC = float(args.wait_vram_sec)
    FIXED_LAMBDA = (None if args.fixed_lambda is None
                    else float(args.fixed_lambda))
    device, info = select_device(bool(args.cpu), args.gpu_uuid,
                                 int(args.max_gpu_used_mib))
    print(f"[x23] device={device} {info}", flush=True)
    be = Backend(device)
    data = load_l2(bool(args.dry_run))
    print(f"[x23] L2 d={data['f'].shape[1]} "
          f"n={data['f'].shape[0]}/{data['v'].shape[0]}/{data['t'].shape[0]} "
          f"classes={data['n_classes']}", flush=True)
    lift_ids = (None if args.lift_ids is None
                else [int(v) for v in str(args.lift_ids).split(",")
                      if str(v).strip()])
    for order_idx in orders:
        for head in heads:
            row = run_head(head, data, order_idx, int(args.seed), be,
                           bool(args.dry_run), info, force=bool(args.force),
                           eigh_mode=str(args.eigh_mode),
                           low_mem=bool(args.low_mem), lift_ids=lift_ids)
            if not args.no_report:
                write_report(dry=bool(args.dry_run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
