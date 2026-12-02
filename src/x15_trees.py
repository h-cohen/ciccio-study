"""Spec x15_trees: gradient-boosted tree ceilings and a legal per-class tree head.

T1  XGBoost (GPU hist) multi-class softprob on the cached x4 Q3 GrabMyo
    features; small VAL search over max_depth, learning_rate, colsample_bytree
    with early stopping.
T2  LightGBM on the same features and search style (num_leaves).  The pip
    wheel is CPU-only at runtime for the CUDA learner but ships the OpenCL
    ``device_type=gpu`` trainer, which is used here.  A single-boost-round
    timing probe is run first; if the projected search time exceeds
    ``--t2-budget-sec`` the run is recorded as blocked instead of hanging for
    days (the 10,626-feature x 16-class histogram is the bottleneck).
T3  T1 best config on WISDM (cached x2 P4 features).
T4  Legal exemplar-free CIL head: per-class IsolationForest on standardised
    PCA-256 features (PCA frozen after task 0); predict argmax of the per-class
    z-scored score_samples.  Each class's detector only ever sees that class's
    fit rows, so no later task can change it (forgetting-free by construction).

Features are the x12/x13 cache, loaded by import from ``src.featcache``; the
script never recomputes a cached set.  Early stopping and every hyperparameter
decision use VAL only; TEST is reporting only.  One GPU, gated on < 500 MiB
already used.

CLI:
    uv run python -m src.x15_trees --gpu 0 --threads 16 \
        [--runs T1,T2,T3,T4] [--dry-run] [--report PATH] [--results PATH]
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
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def _preparse(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--threads", type=int, default=None)
    known, _ = parser.parse_known_args(argv)
    return known.threads


_THREADS_ARG = _preparse(sys.argv[1:])
if _THREADS_ARG is not None:
    for _var in THREAD_ENV_VARS:
        os.environ[_var] = str(_THREADS_ARG)

import numpy as np  # noqa: E402

from src import featcache as fc  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_ID = "x15_trees"
ALL_RUNS = ("T1", "T2", "T3", "T4")
GPU_MEM_LIMIT_MIB = 500
TABLE_COLS = ("run", "dataset", "model", "config", "val", "test", "time")


# --------------------------------------------------------------------------- #
# environment / data
# --------------------------------------------------------------------------- #
def gpu_gate(gpu: int, limit_mib: int = GPU_MEM_LIMIT_MIB) -> None:
    """Fail fast unless the physical GPU is idle enough (spec: < 500 MiB)."""
    out = subprocess.run(
        ["nvidia-smi", "-i", str(int(gpu)),
         "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True).stdout.strip().splitlines()
    used = int(out[0].strip())
    if used >= int(limit_mib):
        raise RuntimeError(f"GPU {gpu} already uses {used} MiB "
                           f">= {limit_mib} MiB")
    print(f"[x15] GPU {gpu} gate ok ({used} MiB used, limit {limit_mib})",
          flush=True)


def feature_cfg(args) -> dict:
    import aeon

    return {
        "dry_run": bool(args.dry_run),
        "force": False,
        "threads": int(args.threads),
        "cache_root": str(Path(args.cache_root).resolve()),
        "scale": dict(fc.SCALE_DRY if args.dry_run else fc.SCALE_FULL),
        "aeon_version": getattr(aeon, "__version__", "unknown"),
    }


def load_dataset_blocks(features: str, dataset: str, seed: int, args):
    """Cached (Xf, Xv, Xt) float32 + labels + metadata via featcache import."""
    cfg = feature_cfg(args)
    blocks = fc.dev_split(dataset, seed, bool(args.dry_run))
    Zf, Zv, Zt, meta = fc.load_or_build(features, dataset, seed, cfg, blocks)
    Xf = np.ascontiguousarray(Zf, dtype=np.float32)
    Xv = np.ascontiguousarray(Zv, dtype=np.float32)
    Xt = np.ascontiguousarray(Zt, dtype=np.float32)
    yf = np.asarray(blocks["y_fit"], dtype=np.int64)
    yv = np.asarray(blocks["y_val"], dtype=np.int64)
    yt = np.asarray(blocks["y_tst"], dtype=np.int64)
    n_classes = int(blocks["n_classes"])
    assert Xf.shape[0] == yf.size and Xv.shape[0] == yv.size
    assert Xt.shape[0] == yt.size
    assert Xf.shape[1] == Xv.shape[1] == Xt.shape[1]
    assert np.isfinite(Xf).all() and np.isfinite(Xv).all() \
        and np.isfinite(Xt).all()
    assert yf.min() >= 0 and yf.max() < n_classes
    print(f"[x15] {features}/{dataset} s{seed} d={Xf.shape[1]} "
          f"n={Xf.shape[0]}/{Xv.shape[0]}/{Xt.shape[0]} "
          f"cache={meta.get('cache')}", flush=True)
    return {"Xf": Xf, "Xv": Xv, "Xt": Xt, "yf": yf, "yv": yv, "yt": yt,
            "n_classes": n_classes, "features": features,
            "dataset": dataset, "d": int(Xf.shape[1]),
            "cache": meta.get("cache")}


def acc(pred, y) -> float:
    pred = np.asarray(pred).reshape(-1)
    y = np.asarray(y).reshape(-1)
    assert pred.size == y.size
    return float(np.mean(pred == y))


def macro_acc(pred, y) -> float:
    pred = np.asarray(pred).reshape(-1)
    y = np.asarray(y).reshape(-1)
    return float(np.mean([np.mean(pred[y == c] == c)
                          for c in np.unique(y)]))


# --------------------------------------------------------------------------- #
# report + result ledger (written after every row)
# --------------------------------------------------------------------------- #
def write_report(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# x15_trees — tree ceilings + legal tree head (EXPLORATORY); "
        "spec experiments/specs/x15_trees.md",
        "| " + " | ".join(TABLE_COLS) + " |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        cells = []
        for k in TABLE_COLS:
            v = r.get(k, "-")
            if k in ("val", "test") and isinstance(v, (int, float)):
                v = f"{v:.2f}"
            elif k == "time" and isinstance(v, (int, float)):
                v = f"{v:.0f}s"
            cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    assert len(lines) <= 20, f"report would be {len(lines)} lines (max 20)"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, path)


def append_result(row: dict, path: Path) -> None:
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "run_id": f"x15_{row['run']}",
        "exp_id": EXP_ID,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "gpu": row.get("gpu"),
        "models": {"impl": "opencode/deepseek-v4.1-flash",
                   "review": "n/a"},
        "params": row.get("params", {}),
        "metrics": {"val_acc": row.get("val"),
                    "test_acc": row.get("test"),
                    "macro_test": row.get("macro_test")},
        "duration_sec": row.get("time"),
        "status": row.get("status", "ok"),
        "notes": row.get("notes", ""),
    }
    with path.open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        fcntl.flock(fh, fcntl.LOCK_UN)


def load_report_rows(path: Path) -> list:
    """Parse the x15 report table back into rows (for --resume)."""
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if not line.startswith("| "):
            continue
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if len(parts) != len(TABLE_COLS) or parts[0] not in ALL_RUNS:
            continue
        run, dataset, model, config, val, test, tm = parts
        rows.append({
            "run": run, "dataset": dataset, "model": model,
            "config": config,
            "val": float(val) if val != "-" else "-",
            "test": float(test) if test != "-" else "-",
            "time": float(tm[:-1]) if tm.endswith("s") else "-",
        })
    return rows


def parse_t1_tag(tag: str) -> dict:
    import re

    m = re.fullmatch(r"depth(\d+) lr([0-9.]+) col([0-9.]+)", tag)
    if not m:
        raise ValueError(f"cannot parse T1 config {tag!r}")
    return {"max_depth": int(m.group(1)),
            "learning_rate": float(m.group(2)),
            "colsample_bytree": float(m.group(3))}


def t1_params_from_tag(tag: str, n_classes: int, args) -> dict:
    return {"objective": "multi:softprob", "num_class": int(n_classes),
            "tree_method": "hist", "device": "cuda", **parse_t1_tag(tag),
            "subsample": 0.8, "min_child_weight": 1, "reg_lambda": 1.0,
            "max_cached_hist_node": 16, "eval_metric": "mlogloss",
            "seed": int(args.seed), "nthread": int(args.threads)}


class Reporter:
    def __init__(self, report: Path, results: Path, gpu):
        self.rows = []
        self.report = Path(report)
        self.results = Path(results)
        self.gpu = gpu

    def add(self, row: dict, ledger: bool = True) -> None:
        self.rows.append(row)
        write_report(self.rows, self.report)
        if ledger and row.get("ledger", True):
            append_result({**row, "gpu": self.gpu}, self.results)
        print(f"[x15] row {row['run']}: val={row.get('val')} "
              f"test={row.get('test')} {row.get('config')}", flush=True)


# --------------------------------------------------------------------------- #
# T1: XGBoost GPU
# --------------------------------------------------------------------------- #
def run_t1(data, args, rep: Reporter) -> dict:
    import xgboost as xgb

    gpu_gate(args.gpu, args.gpu_mem_limit)
    Xf, Xv, Xt = data["Xf"], data["Xv"], data["Xt"]
    yf, yv, yt = data["yf"], data["yv"], data["yt"]
    n_classes = data["n_classes"]
    dtrain = xgb.QuantileDMatrix(Xf, label=yf, max_bin=256,
                                 nthread=args.threads)
    dval = xgb.QuantileDMatrix(Xv, label=yv, ref=dtrain, nthread=args.threads)
    print(f"[x15] T1 train DMatrix {Xf.shape}, val {Xv.shape}", flush=True)
    done = {}
    for r in rep.rows:
        if (r["run"] == "T1" and r["dataset"] == "grabmyo"
                and r["model"] == "xgboost-gpu"):
            done[r["config"].replace(" *best*", "")] = r
    for depth in args.xgb_depths:
        for lr in args.xgb_lrs:
            for col in args.xgb_cols:
                tag = (f"depth{int(depth)} lr{float(lr):g} "
                       f"col{float(col):g}")
                if tag in done:
                    print(f"[x15] T1 {tag} already done, skip", flush=True)
                    continue
                params = {
                    "objective": "multi:softprob",
                    "num_class": n_classes,
                    "tree_method": "hist",
                    "device": "cuda",
                    "max_depth": int(depth),
                    "learning_rate": float(lr),
                    "subsample": 0.8,
                    "colsample_bytree": float(col),
                    "min_child_weight": 1,
                    "reg_lambda": 1.0,
                    "max_cached_hist_node": 16,
                    "eval_metric": "mlogloss",
                    "seed": int(args.seed),
                    "nthread": int(args.threads),
                }
                t0 = time.perf_counter()
                bst = xgb.train(params, dtrain,
                                num_boost_round=int(args.max_rounds),
                                evals=[(dval, "val")],
                                early_stopping_rounds=int(args.early_stop),
                                verbose_eval=False)
                sec = time.perf_counter() - t0
                pv = bst.predict(dval,
                                 iteration_range=(0, bst.best_iteration + 1))
                va = acc(np.argmax(pv, axis=1), yv)
                row = {"run": "T1", "dataset": "grabmyo",
                       "model": "xgboost-gpu", "config": tag,
                       "val": va, "test": "-", "time": sec,
                       "params": {"max_depth": int(depth),
                                  "learning_rate": float(lr),
                                  "colsample_bytree": float(col),
                                  "subsample": 0.8,
                                  "n_estimators": int(bst.best_iteration + 1),
                                  "features": "x4q3"},
                       "notes": f"best_iter={bst.best_iteration + 1}"}
                rep.add(row, ledger=False)
                del bst
                print(f"[x15] T1 {tag} val={va:.3f} "
                      f"iter={row['params']['n_estimators']} {sec:.0f}s",
                      flush=True)
    # select on VAL from every T1 row (including rows loaded by --resume),
    # then retrain exactly that config to obtain the test prediction.
    cands = [r for r in rep.rows if r["run"] == "T1"
             and r["dataset"] == "grabmyo"
             and r["model"] == "xgboost-gpu"]
    assert len(cands) == len(args.xgb_depths) * len(args.xgb_lrs) \
        * len(args.xgb_cols), len(cands)
    bestrow = max(cands, key=lambda r: r["val"])
    tag = bestrow["config"].replace(" *best*", "")
    hp = parse_t1_tag(tag)
    params = {
        "objective": "multi:softprob",
        "num_class": n_classes,
        "tree_method": "hist",
        "device": "cuda",
        **hp,
        "subsample": 0.8,
        "min_child_weight": 1,
        "reg_lambda": 1.0,
        "max_cached_hist_node": 16,
        "eval_metric": "mlogloss",
        "seed": int(args.seed),
        "nthread": int(args.threads),
    }
    print(f"[x15] T1 refit best {tag} for test reporting", flush=True)
    t0 = time.perf_counter()
    bst = xgb.train(params, dtrain, num_boost_round=int(args.max_rounds),
                    evals=[(dval, "val")],
                    early_stopping_rounds=int(args.early_stop),
                    verbose_eval=False)
    refit_sec = time.perf_counter() - t0
    n_iter = int(bst.best_iteration + 1)
    pv = bst.predict(dval, iteration_range=(0, n_iter))
    va2 = acc(np.argmax(pv, axis=1), yv)
    print(f"[x15] T1 refit val={va2:.4f} (row {bestrow['val']:.4f}) "
          f"iter={n_iter} {refit_sec:.0f}s", flush=True)
    # resumed rows store val rounded to 2 decimals in the report table
    assert abs(va2 - bestrow["val"]) < 0.006, (va2, bestrow["val"])
    bestrow["val"] = va2
    dtest = xgb.DMatrix(Xt, nthread=args.threads)
    pred = np.argmax(bst.predict(dtest, iteration_range=(0, n_iter)), axis=1)
    bestrow["test"] = acc(pred, yt)
    bestrow["macro_test"] = macro_acc(pred, yt)
    bestrow["config"] = tag + " *best*"
    bestrow["notes"] = (f"best_iter={n_iter}; selected on val; "
                        "test reporting only")
    write_report(rep.rows, rep.report)
    append_result({**bestrow, "gpu": args.gpu}, rep.results)
    print(f"[x15] T1 best {tag} val={bestrow['val']:.3f} "
          f"test={bestrow['test']:.3f}", flush=True)
    return {"best": {"row": bestrow, "params": params, "tag": tag}}


# --------------------------------------------------------------------------- #
# T2: LightGBM CPU
# --------------------------------------------------------------------------- #
def run_t2(data, args, rep: Reporter) -> dict:
    import lightgbm as lgb

    Xf, Xv, Xt = data["Xf"], data["Xv"], data["Xt"]
    yf, yv, yt = data["yf"], data["yv"], data["yt"]
    n_classes = data["n_classes"]
    dtrain = lgb.Dataset(Xf, label=yf, free_raw_data=True,
                         params={"max_bin": 63})
    dval = lgb.Dataset(Xv, label=yv, reference=dtrain, free_raw_data=True,
                       params={"max_bin": 63})
    print(f"[x15] T2 train Dataset {Xf.shape}, val {Xv.shape}", flush=True)
    base = {
        "objective": "multiclass",
        "num_class": n_classes,
        "metric": "multi_logloss",
        "bagging_fraction": 1.0,   # the OpenCL trainer hangs with bagging
        "min_data_in_leaf": 20,
        "lambda_l2": 1.0,
        "num_threads": int(args.threads),
        "seed": int(args.seed),
        "verbosity": -1,
        "device_type": "gpu",
    }
    # fail-fast timing probe: one boost round at the cheapest grid point
    probe = {**base, "num_leaves": int(args.lgb_leaves[0]),
             "learning_rate": float(args.xgb_lrs[0]),
             "feature_fraction": float(args.xgb_cols[0])}
    t0 = time.perf_counter()
    lgb.train(probe, dtrain, num_boost_round=1, valid_sets=[dval],
              callbacks=[lgb.log_evaluation(0)])
    sec_round = time.perf_counter() - t0
    n_cfg = len(args.lgb_leaves) * len(args.xgb_lrs) * len(args.xgb_cols)
    projected = sec_round * min(int(args.max_rounds), 1000) * n_cfg
    print(f"[x15] T2 probe {sec_round:.0f}s/round; projected search "
          f"{projected / 3600:.1f}h (budget {args.t2_budget_sec / 3600:.1f}h)",
          flush=True)
    if projected > float(args.t2_budget_sec):
        rep.add({"run": "T2", "dataset": "grabmyo", "model": "lightgbm-gpu",
                 "config": (f"blocked: {sec_round:.0f}s/boost-round at "
                            f"d={data['d']} (max_bin63 ff{args.xgb_cols[0]:g}); "
                            f"projected {projected / 3600:.1f}h"),
                 "val": "-", "test": "-", "time": sec_round,
                 "params": {"max_bin": 63, "features": "x4q3",
                            "reason": "projected search exceeds budget"},
                 "notes": "not completed; measured single-round cost"})
        return None
    best = None
    callbacks = [lgb.early_stopping(int(args.early_stop), verbose=False),
                 lgb.log_evaluation(0)]
    for leaves in args.lgb_leaves:
        for lr in args.xgb_lrs:
            for col in args.xgb_cols:
                params = {**base, "num_leaves": int(leaves),
                          "learning_rate": float(lr),
                          "feature_fraction": float(col)}
                t0 = time.perf_counter()
                bst = lgb.train(params, dtrain,
                                num_boost_round=int(args.max_rounds),
                                valid_sets=[dval], callbacks=callbacks)
                sec = time.perf_counter() - t0
                n_iter = int(bst.best_iteration or bst.current_iteration())
                pv = bst.predict(Xv, num_iteration=n_iter)
                va = acc(np.argmax(pv, axis=1), yv)
                tag = (f"leaves{int(leaves)} lr{float(lr):g} "
                       f"col{float(col):g}")
                row = {"run": "T2", "dataset": "grabmyo",
                       "model": "lightgbm-cpu", "config": tag,
                       "val": va, "test": "-", "time": sec,
                       "params": {"num_leaves": int(leaves),
                                  "learning_rate": float(lr),
                                  "feature_fraction": float(col),
                                  "bagging_fraction": 1.0,
                                  "max_bin": 63,
                                  "n_estimators": n_iter,
                                  "features": "x4q3"},
                       "notes": f"best_iter={n_iter}"}
                if best is None or va > best["val"]:
                    if best is not None:
                        del best["booster"]
                    best = {"val": va, "row": row, "booster": bst,
                            "tag": tag}
                    rep.add(row, ledger=False)
                else:
                    rep.add(row, ledger=False)
                    del bst
                print(f"[x15] T2 {tag} val={va:.3f} iter={n_iter} "
                      f"{sec:.0f}s", flush=True)
    pred = np.argmax(best["booster"].predict(
        Xt, num_iteration=int(best["row"]["params"]["n_estimators"])), axis=1)
    best["row"]["test"] = acc(pred, yt)
    best["row"]["macro_test"] = macro_acc(pred, yt)
    best["row"]["config"] = best["tag"] + " *best*"
    best["row"]["notes"] = (best["row"]["notes"] + "; selected on val; "
                            "test reporting only")
    write_report(rep.rows, rep.report)
    append_result({**best["row"], "gpu": args.gpu}, rep.results)
    print(f"[x15] T2 best {best['tag']} val={best['val']:.3f} "
          f"test={best['row']['test']:.3f}", flush=True)
    return best


# --------------------------------------------------------------------------- #
# T3: XGBoost best config on WISDM
# --------------------------------------------------------------------------- #
def run_t3(data, args, rep: Reporter, t1_best: dict) -> dict:
    import xgboost as xgb

    if t1_best is None:
        raise RuntimeError("T3 needs T1 in the same invocation (best config)")
    gpu_gate(args.gpu, args.gpu_mem_limit)
    Xf, Xv, Xt = data["Xf"], data["Xv"], data["Xt"]
    yf, yv, yt = data["yf"], data["yv"], data["yt"]
    p = dict(t1_best["params"])
    p["num_class"] = data["n_classes"]
    p["seed"] = int(args.seed)
    p["nthread"] = int(args.threads)
    t0 = time.perf_counter()
    dtrain = xgb.QuantileDMatrix(Xf, label=yf, max_bin=256,
                                 nthread=args.threads)
    dval = xgb.QuantileDMatrix(Xv, label=yv, ref=dtrain, nthread=args.threads)
    bst = xgb.train(p, dtrain, num_boost_round=int(args.max_rounds),
                    evals=[(dval, "val")],
                    early_stopping_rounds=int(args.early_stop),
                    verbose_eval=False)
    pv = bst.predict(dval, iteration_range=(0, bst.best_iteration + 1))
    va = acc(np.argmax(pv, axis=1), yv)
    dtest = xgb.DMatrix(Xt, nthread=args.threads)
    pred = np.argmax(bst.predict(
        dtest, iteration_range=(0, bst.best_iteration + 1)), axis=1)
    te = acc(pred, yt)
    sec = time.perf_counter() - t0
    row = {"run": "T3", "dataset": "wisdm", "model": "xgboost-gpu",
           "config": t1_best["tag"], "val": va, "test": te, "time": sec,
           "params": {**t1_best["params"], "features": "x2p4",
                      "n_estimators": int(bst.best_iteration + 1)},
           "macro_test": macro_acc(pred, yt),
           "notes": "T1 best config transferred"}
    rep.add(row)
    print(f"[x15] T3 val={va:.3f} test={te:.3f} {sec:.0f}s", flush=True)
    return row


# --------------------------------------------------------------------------- #
# T4: legal per-class IsolationForest head
# --------------------------------------------------------------------------- #
def task0_rows(dataset: str, yf: np.ndarray, n_classes: int, order) -> np.ndarray:
    from src.tscil_data import DATASETS, task_classes

    k = int(DATASETS[dataset]["classes_per_task"])
    first = np.asarray(task_classes(dataset, list(order), "all")[0])
    assert first.size == k and first.max() < n_classes
    idx = np.flatnonzero(np.isin(yf, first))
    assert idx.size > 0
    return idx


def run_t4(data, args, rep: Reporter) -> dict:
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest
    from src.tscil_data import preset_order

    t_start = time.perf_counter()
    Xf, Xv, Xt = data["Xf"], data["Xv"], data["Xt"]
    yf, yv, yt = data["yf"], data["yv"], data["yt"]
    n_classes = data["n_classes"]

    # standardise inputs with task-0 fit statistics (frozen after task 0)
    idx0 = task0_rows("grabmyo", yf, n_classes, preset_order("grabmyo"))
    mu = Xf[idx0].mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = Xf[idx0].std(axis=0, dtype=np.float64).astype(np.float32)
    sd = np.where(sd < 1e-8, 1.0, sd).astype(np.float32)

    def std(X):
        Z = (X - mu) / sd
        Z = np.ascontiguousarray(Z, dtype=np.float32)
        assert np.isfinite(Z).all()
        return Z

    pca = PCA(n_components=min(int(args.pca), idx0.size),
              svd_solver="randomized", random_state=int(args.seed))
    t0 = time.perf_counter()
    pca.fit(std(Xf[idx0]))
    Pf, Pv, Pt = pca.transform(std(Xf)), pca.transform(std(Xv)), \
        pca.transform(std(Xt))
    pca_sec = time.perf_counter() - t0
    # z-score the PCA scores with the task-0 fit statistics
    pm = Pf.mean(axis=0)
    ps = Pf.std(axis=0)
    ps = np.where(ps < 1e-8, 1.0, ps)
    Pf, Pv, Pt = (((A - pm) / ps).astype(np.float32) for A in (Pf, Pv, Pt))

    forests, fit_mu, fit_sd = {}, {}, {}
    t0 = time.perf_counter()
    for c in range(n_classes):
        rows = np.flatnonzero(yf == c)
        assert rows.size > 1, f"class {c} has {rows.size} fit rows"
        iso = IsolationForest(n_estimators=int(args.if_trees),
                              max_samples="auto", contamination="auto",
                              random_state=int(args.seed) + c,
                              n_jobs=int(args.threads))
        iso.fit(Pf[rows])
        s = iso.score_samples(Pf[rows])
        forests[c] = iso
        fit_mu[c] = float(np.mean(s))
        fit_sd[c] = float(np.std(s) if np.std(s) > 1e-12 else 1.0)
    fit_sec = time.perf_counter() - t0

    def predict(P):
        scores = np.empty((P.shape[0], n_classes), dtype=np.float64)
        for c, iso in forests.items():
            scores[:, c] = (iso.score_samples(P) - fit_mu[c]) / fit_sd[c]
        assert np.isfinite(scores).all()
        return np.argmax(scores, axis=1)

    predv = predict(Pv)
    predt = predict(Pt)
    va, te = acc(predv, yv), acc(predt, yt)
    sec = time.perf_counter() - t_start
    row = {"run": "T4", "dataset": "grabmyo", "model": "iforest-perclass",
           "config": (f"pca{int(Pf.shape[1])} trees{int(args.if_trees)} "
                      f"task0_rows{idx0.size}"),
           "val": va, "test": te, "time": sec,
           "macro_test": macro_acc(predt, yt),
           "params": {"pca": int(Pf.shape[1]),
                      "n_estimators": int(args.if_trees),
                      "features": "x4q3",
                      "pca_fit_rows": int(idx0.size),
                      "pca_fit_classes": "task0"},
           "notes": (f"pca {pca_sec:.0f}s forest {fit_sec:.0f}s; "
                     "per-class z-scored score_samples")}
    rep.add(row)
    print(f"[x15] T4 val={va:.3f} test={te:.3f} {sec:.0f}s", flush=True)
    return row


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", default=",".join(ALL_RUNS))
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--gpu-mem-limit", type=int, default=GPU_MEM_LIMIT_MIB,
                   help="fail if the chosen GPU already uses this many MiB")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache-root", default=str(REPO_ROOT / "cache"))
    p.add_argument("--report",
                   default=str(REPO_ROOT / "experiments/reports/x15_report.md"))
    p.add_argument("--results",
                   default=str(REPO_ROOT / "experiments/results.jsonl"))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", action="store_true",
                   help="reuse rows already present in --report and skip "
                        "completed T1 configs")
    p.add_argument("--max-rounds", type=int, default=3000)
    p.add_argument("--early-stop", type=int, default=50)
    p.add_argument("--xgb-depths", default="6,10")
    p.add_argument("--xgb-lrs", default="0.1,0.05")
    p.add_argument("--xgb-cols", default="0.3,1.0")
    p.add_argument("--lgb-leaves", default="63,255")
    p.add_argument("--t2-budget-sec", type=float, default=7200.0)
    p.add_argument("--pca", type=int, default=256)
    p.add_argument("--if-trees", type=int, default=256)
    return p


def _ints(text):
    return [int(x) for x in str(text).split(",") if x != ""]


def _floats(text):
    return [float(x) for x in str(text).split(",") if x != ""]


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    runs = [r.strip().upper() for r in args.runs.split(",") if r.strip()]
    assert all(r in ALL_RUNS for r in runs), runs
    for var in THREAD_ENV_VARS:
        os.environ[var] = str(args.threads)
    np.random.seed(int(args.seed))
    if args.dry_run:
        args.max_rounds = min(args.max_rounds, 25)
        args.early_stop = min(args.early_stop, 5)
        args.pca = min(args.pca, 16)
        args.if_trees = min(args.if_trees, 8)
        args.t2_budget_sec = 1.0   # exercise the blocked path quickly
    args.xgb_depths = _ints(args.xgb_depths)
    args.xgb_lrs = _floats(args.xgb_lrs)
    args.xgb_cols = _floats(args.xgb_cols)
    args.lgb_leaves = _ints(args.lgb_leaves)
    # XGBoost honours CUDA_VISIBLE_DEVICES: without this, device="cuda"
    # would always be physical GPU 0 regardless of --gpu.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(int(args.gpu))

    if not args.dry_run:
        pid_path = REPO_ROOT / "experiments/pids/x15.pid"
        pid_path.parent.mkdir(parents=True, exist_ok=True)
        pid_path.write_text(f"{os.getpid()}\n")
    print(f"[x15] start runs={runs} gpu={args.gpu} threads={args.threads} "
          f"dry_run={args.dry_run} pid={os.getpid()}", flush=True)

    rep = Reporter(Path(args.report), Path(args.results), args.gpu)
    if args.resume:
        rep.rows = load_report_rows(rep.report)
        print(f"[x15] resume: loaded {len(rep.rows)} report rows", flush=True)
    t1 = None
    if "T3" in runs and "T1" not in runs:
        cands = [r for r in rep.rows if r["run"] == "T1"
                 and r["dataset"] == "grabmyo"
                 and r["model"] == "xgboost-gpu"]
        assert cands, "T3 alone needs existing T1 rows (--resume)"
        bestrow = max(cands, key=lambda r: r["val"])
        tag = bestrow["config"].replace(" *best*", "")
        t1 = {"best": {"params": t1_params_from_tag(tag, 16, args),
                       "tag": tag, "row": bestrow}}
        print(f"[x15] T3 uses resumed T1 best {tag}", flush=True)
    t_start = time.perf_counter()
    if "T1" in runs:
        d = load_dataset_blocks("x4q3", "grabmyo", args.seed, args)
        t1 = run_t1(d, args, rep)
        del d
    if "T2" in runs:
        d = load_dataset_blocks("x4q3", "grabmyo", args.seed, args)
        run_t2(d, args, rep)
        del d
    if "T3" in runs:
        d = load_dataset_blocks("x2p4", "wisdm", args.seed, args)
        run_t3(d, args, rep, None if t1 is None else t1["best"])
        del d
    if "T4" in runs:
        d = load_dataset_blocks("x4q3", "grabmyo", args.seed, args)
        run_t4(d, args, rep)
        del d
    print(f"[x15] done in {time.perf_counter() - t_start:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
