"""N11b: branch-G ablations at M = 18,500 on the frozen N10 grid.

Branch G is recomputed (``src.x26_bg.run_bg``); branch R is **not**: its
scores ``R_t*`` are reused from ``results/raw_n10/m18500/<run>/scores.npz``
(branch R is independent of branch G, the N6/N7 argument).  Nothing in
``src/`` is edited; the input arms monkeypatch ``src.x26_bg.build_features``
with the worker of ``scripts/n7_run.py`` exactly as N7 did.

Arms (everything else identical to N10: MiniRocket 10k MPV0, task-0
standardiser + PCA-64, per-class full-covariance GMM K = 32, w = 0.75):

    align  K = 32, full input stack  -- reproduces the stored G / A_T
    K1     K = 1 (one Gaussian per class), full input stack
    A      no whitening: [x, |x|, MA(|x|, 8)]
    B      x_w only: [x_w]
    AB     raw x only: [x]
    rank   re-fusion only: R4 = -(rank_G + rank_R) on the stored scores

PREREG_N11.md step 0 is the alignment check on one run per dataset: the
recomputed ``G_t*`` must match the stored scores (relative error <= 1e-4) and
the re-fused A_T the stored N10 value (|diff| <= 0.01 pt).  No arm is reported
if the check fails.

    uv run python scripts/n11_ablate.py --stage align
    uv run python scripts/n11_ablate.py --stage dry          # HAR o0 s0
    nohup uv run python scripts/n11_ablate.py --stage run --workers 5 &
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from n6_run import _git, _mem, rid  # noqa: E402
from n7_run import build_features as n7_build_features  # noqa: E402

N10 = ROOT / "results" / "raw_n10" / "m18500"
OUT = ROOT / "results" / "raw_n11"
ALIGN = OUT / "align"
REPORT = ROOT / "experiments" / "reports" / "n11_ablation.md"
LOGS = ROOT / "experiments" / "logs"
PID = ROOT / "experiments" / "pids" / "n11b.pid"
JSONL = ROOT / "experiments" / "results.jsonl"

DATASETS = ("har", "uwave", "dailysports", "wisdm", "grabmyo")
ORDERS = SEEDS = tuple(range(5))
ARMS = ("K1", "A", "B", "AB", "rank")
ARM_LABEL = {"K1": "K = 1 (one Gaussian per class)", "A": "no whitening",
             "B": "x_w only", "AB": "raw x only", "rank": "rank fusion (R4)"}
W, TOL, T_CRIT_DF4 = 0.75, 0.01, 2.7764451051977987
K_FULL, P_PCA = 32, 64
THREADS = int(os.environ.get("N11B_THREADS", "5"))
MIN_GB = 30.0
ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "X26_THREADS")
LABELS = dict(zip(DATASETS, ("HAR", "UWave", "DailySports", "WISDM", "GrabMyo")),
              five="5-dataset mean")


# --------------------------------------------------------------------------- #
# stored N10 inputs
# --------------------------------------------------------------------------- #
def load_n10(dataset: str, order: int, seed: int) -> dict:
    """Stored G/R scores, tasks, seen steps and test labels of one N10 run."""
    from src import featcache
    from src import n2_method as n2

    name = rid(dataset, order, seed)
    z = np.load(N10 / name / "scores.npz")
    rec = json.loads((N10 / name / "metrics.json").read_text())
    y = np.asarray(featcache.dev_split(dataset, seed, dry=False)["y_tst"],
                   dtype=np.int64)
    tasks = [[int(c) for c in t] for t in rec["tasks"]]
    T = len(tasks)
    return {
        "name": name, "rec": rec, "y": y, "tasks": tasks,
        "G": [z[f"G_t{t}"].astype(np.float64) for t in range(T)],
        "R": [z[f"R_t{t}"].astype(np.float64) for t in range(T)],
        "seen": [np.sort(np.asarray(sum(tasks[:t + 1], []), np.int64))
                 for t in range(T)],
        "test_idx": [np.flatnonzero(np.isin(y, t)) for t in tasks],
        "A_T_full": float(rec["rules"]["R3"]["final_acc"]),
    }


def scored(G, R, seen, idx, y, rule="R3", w=W) -> float:
    from src import x26_rules as rules

    preds = rules.rule_predictions(rule, G, R, seen, w=float(w))
    return float(rules.summarize(preds, seen, idx, y)["final_acc"])


# --------------------------------------------------------------------------- #
# branch G of one arm
# --------------------------------------------------------------------------- #
def branch_g(dataset: str, order: int, seed: int, arm: str) -> dict:
    """Run branch G with the arm's K / input stack; return its scores."""
    from src import n2_method as n2
    from src import x26_bg as bgmod

    if arm in ("K1", "align"):
        n2.K_FIXED = 1 if arm == "K1" else K_FULL
        assert n2.variant_a_k(10 ** 6) == n2.K_FIXED
        return bgmod.run_bg(dataset, order, seed, device="cpu", verbose=True)
    assert arm in ("A", "B", "AB"), arm
    n2.K_FIXED = K_FULL
    old = bgmod.build_features
    bgmod.build_features = lambda *a, **k: n7_build_features(*a, arm=arm, **k)
    try:
        return bgmod.run_bg(dataset, order, seed, device="cpu", verbose=True)
    finally:
        bgmod.build_features = old


def run_one(dataset: str, order: int, seed: int, arm: str) -> dict:
    """One N11b arm run: recompute G (or re-fuse), reuse R, score at w = 0.75."""
    import n7_run

    n10 = load_n10(dataset, order, seed)
    name, y = n10["name"], n10["y"]
    T = len(n10["tasks"])
    t0 = time.perf_counter()
    if arm == "rank":
        a_t = scored(n10["G"], n10["R"], n10["seen"], n10["test_idx"], y,
                     rule="R4")
        a_g = scored(n10["G"], n10["R"], n10["seen"], n10["test_idx"], y,
                     rule="R0a")
        G, bg, nch, draw = None, None, None, None
        k_rec = None
        root = OUT / "rank"
    else:
        bg = branch_g(dataset, order, seed, arm)
        G = [np.asarray(S, dtype=np.float64) for S in bg["scores"]]
        y2 = np.asarray(bg["y_test"], dtype=np.int64)
        assert np.array_equal(y2, y)
        seen = [np.asarray(s, np.int64) for s in bg["seen_steps"]]
        idx = [np.flatnonzero(np.isin(y, t)) for t in bg["tasks"]]
        assert all(G[t].shape == n10["R"][t].shape ==
                   (y.size, seen[t].size) for t in range(T))
        a_t = scored(G, n10["R"], seen, idx, y, rule="R3", w=W)
        a_g = scored(G, n10["R"], seen, idx, y, rule="R0a")
        nch = n7_run.LAST.get("n_ch")
        draw = int(bg["d_raw"])
        k_rec = bg["K_mean"]
        root = OUT / (arm if arm != "align" else "align")

    delta = float(a_t - n10["A_T_full"])
    rec = {
        "run_id": name, "exp_id": f"n11_{arm}", "arm": arm,
        "dataset": dataset, "order": int(order), "seed": int(seed),
        "status": "ok", "w": W, "rule": "R4" if arm == "rank" else "R3",
        "K": None if arm == "rank" else (1 if arm == "K1" else K_FULL),
        "K_mean": k_rec, "p_bg": P_PCA, "n_ch": nch, "d_raw": draw,
        "n_kernels": 10_000, "device": "cpu", "git_hash": _git(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_test": int(y.size), "A_T_arm": float(a_t), "A_T_R3": float(a_t),
        "A_T_G_only": float(a_g),
        "A_T_full_N10": float(n10["A_T_full"]), "delta_vs_full": delta,
        "time_sec": float(time.perf_counter() - t0),
        "retained_mib_G": (None if bg is None else float(bg["retained_mib"])),
    }
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    if G is not None:
        np.savez_compressed(d / "scores_G.npz",
                            **{f"G_t{t}": np.asarray(S, np.float32)
                               for t, S in enumerate(G)})
    tmp = d / "metrics.json.tmp"
    tmp.write_text(json.dumps(rec, indent=2) + "\n")
    tmp.replace(d / "metrics.json")
    print(f"[n11b-{arm}] {name}: A_T={a_t:.2f} full={n10['A_T_full']:.2f} "
          f"delta={delta:+.3f} {rec['time_sec']:.0f}s", flush=True)
    return rec


def align_record(rec: dict) -> dict:
    """Recomputed vs stored branch-G scores and N10 A_T of one alignment run."""
    n10 = np.load(N10 / rec["run_id"] / "scores.npz")
    keys = sorted((k for k in n10.files if k.startswith("G_t")),
                  key=lambda k: int(k[3:]))
    ref = [np.asarray(n10[k], np.float64) for k in keys]
    g = np.load(ALIGN / rec["run_id"] / "scores_G.npz")
    new = [np.asarray(g[k], np.float64) for k in keys]
    max_abs = max(float(np.abs(a - b).max()) for a, b in zip(new, ref))
    scale = max(float(np.abs(b).max()) for b in ref)
    s = {"run_id": rec["run_id"], "dataset": rec["dataset"],
         "g_max_abs_diff": max_abs, "g_rel_diff": max_abs / scale,
         "A_T_recomputed": float(rec["A_T_R3"]),
         "A_T_N10": float(rec["A_T_full_N10"]),
         "A_T_diff": float(rec["A_T_R3"] - rec["A_T_full_N10"])}
    s["pass"] = bool(s["g_rel_diff"] <= 1e-4 and abs(s["A_T_diff"]) <= TOL)
    return s


# --------------------------------------------------------------------------- #
# job plumbing (CPU process pool, modelled on scripts/n6_run.py / n7_run.py)
# --------------------------------------------------------------------------- #
def append_jsonl(rec: dict) -> None:
    row = {"run_id": rec["run_id"], "exp_id": rec["exp_id"], "gpu": rec["device"],
           "status": "ok", "timestamp": rec["timestamp"],
           "scores": "scores_G.npz" if rec["arm"] != "rank" else None,
           "models": {"impl": "opencode-go/deepseek-v4.1-flash"},
           "params": {k: rec[k] for k in ("dataset", "order", "seed", "K",
                                          "n_kernels", "p_bg", "n_ch", "w")},
           "metrics": {k: rec[k] for k in ("A_T_R3", "A_T_G_only",
                                           "retained_mib_G")},
           "duration_sec": rec["time_sec"],
           "notes": f"n11b arm {rec['arm']} at M=18500; R reused from raw_n10"}
    with open(JSONL, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(json.dumps(row) + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def spawn(job: dict, record: bool) -> dict:
    key = rid(job["dataset"], job["order"], job["seed"])
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as fh:
        json.dump(job, fh)
    env = dict(os.environ, PYTHONPATH=str(ROOT), N11B_THREADS=str(THREADS),
               CUDA_VISIBLE_DEVICES="", **{v: str(THREADS) for v in ENV_VARS})
    LOGS.mkdir(parents=True, exist_ok=True)
    logfh = open(log := LOGS / f"n11b_{job['arm']}_{key}.log", "a")
    cmd = [sys.executable, str(Path(__file__).resolve()), "--job-file", path]
    if record:
        cmd.append("--record-results")
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=logfh,
                            stderr=subprocess.STDOUT)
    return {"proc": proc, "key": key, "log": log, "logfh": logfh, "tmp": path}


def dispatch(jobs: list[dict], workers: int, record: bool,
             sanity: bool = False) -> list[str]:
    pend = sorted(jobs, key=lambda j: (DATASETS.index(j["dataset"]),
                                       j["order"], j["seed"]))
    running, failed = [], []
    while pend or running:
        while pend and len(running) < workers and _mem() >= MIN_GB:
            running.append(spawn(pend.pop(0), record))
        time.sleep(3)
        still = []
        for r in running:
            code = r["proc"].poll()
            if code is None:
                still.append(r)
                continue
            r["logfh"].close()
            Path(r["tmp"]).unlink(missing_ok=True)
            print(f"[n11b] {'done' if code == 0 else 'FAILED'} {r['key']} "
                  f"rc={code} (log {r['log'].name})", flush=True)
            if code != 0:
                failed.append(r["key"])
        running = still
    return failed


def run_rank(record: bool, datasets=DATASETS, orders=ORDERS,
             seeds=SEEDS) -> None:
    """The rank-fusion arm is a pure re-fusion: no worker process needed."""
    for d in datasets:
        for o in orders:
            for s in seeds:
                rec = run_one(d, o, s, "rank")
                if record:
                    append_jsonl(rec)


# --------------------------------------------------------------------------- #
# aggregate report
# --------------------------------------------------------------------------- #
def _ci(order_vals) -> tuple[float, float, float]:
    om = np.asarray(order_vals, np.float64)
    m = float(om.mean())
    if om.size < 2:
        return m, float("nan"), float("nan")
    half = T_CRIT_DF4 * float(om.std(ddof=1)) / np.sqrt(om.size)
    return m, m - half, m + half


def _ci_txt(lo: float, hi: float) -> str:
    return "—" if not np.isfinite(lo) else f"[{lo:.2f}, {hi:.2f}]"


def _order_means(rows: list[dict], field: str) -> list[float]:
    out = []
    for o in ORDERS:
        v = [float(r.get(field, r.get("A_T_R3"))) for r in rows
             if int(r["order"]) == o]
        if v:
            out.append(float(np.mean(v)))
    return out


def _load_arm(arm: str, root: Path) -> dict:
    out = {}
    for f in sorted(root.glob("*/metrics.json")):
        try:
            r = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if r.get("status") == "ok" and r.get("arm") == arm:
            out[(str(r["dataset"]), int(r["order"]), int(r["seed"]))] = r
    return out


def md_table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(str(c) for c in r) + " |"
                        for r in rows])


def verdict(lo: float, hi: float) -> str:
    if hi < 0.0:
        return "**hurts**"
    if lo > 0.0:
        return "helps (CI > 0)"
    return "no detectable effect"


def build_report() -> Path:
    align_rows = []
    for f in sorted(ALIGN.glob("*_sanity.json")):
        align_rows.append(json.loads(f.read_text()))
    if not align_rows:
        for f in sorted(ALIGN.glob("*/metrics.json")):
            align_rows.append(align_record(json.loads(f.read_text())))
    align_ok = bool(align_rows) and all(a["pass"] for a in align_rows)

    arms = {a: _load_arm(a, OUT / a) for a in ARMS}
    lines = [
        "# N11b — branch-G ablations at M = 18,500 (R scores reused)",
        "",
        "Pre-registration: `PREREG_N11.md`. Branch G recomputed with "
        "`src.x26_bg.run_bg` (no `src/` edit; input arms use the "
        "`scripts/n7_run.py` channel builder); branch R reused from "
        "`results/raw_n10/m18500`. R3 at the frozen w = 0.75, G-only = R0a, "
        "rank fusion = R4 (re-fusion of the stored scores), all through the "
        "unchanged `src/x26_rules.py`.",
        "",
        "## Step 0 — alignment check (K = 32, full input stack)",
        "",
    ]
    if align_rows:
        lines += [md_table(
            ["dataset", "run", "max abs dG", "rel. dG", "A_T recomputed",
             "A_T N10", "diff (pt)", "pass"],
            [[a["dataset"], a["run_id"], f"{a['g_max_abs_diff']:.3g}",
              f"{a['g_rel_diff']:.2e}", f"{a['A_T_recomputed']:.4f}",
              f"{a['A_T_N10']:.4f}", f"{a['A_T_diff']:+.4f}",
              "**PASS**" if a["pass"] else "**FAIL**"] for a in align_rows]),
            "",
            f"**Alignment: {'PASS' if align_ok else 'FAIL'}** "
            f"({len(align_rows)}/5 datasets)." +
            ("" if align_ok else " Ablation arms must not be interpreted."),
            ""]
    else:
        lines += ["Not run yet (`--stage align`).", ""]

    if not any(arms.values()):
        lines += ["## Ablation arms", "",
                  "No arm run yet (`--stage run` / `--stage dry`).", ""]
    else:
        lines += ["## Per dataset (paired to the stored N10 R3 w = 0.75)", "",
                  "Mean A_T, SD over runs, 95 % CI over the order-level means, "
                  "and the paired difference to the full method (same runs; CI "
                  "over the order-level mean differences). Verdict language of "
                  "PREREG_N11: an ablation *hurts* if the paired mean difference "
                  "is negative with the CI excluding 0; a positive CI > 0 is "
                  "labelled descriptively.", ""]
        rows = []
        five = {}
        for d in DATASETS:
            rows.append([f"**{LABELS[d]}**", "", "", "", "", "", "", ""])
            for arm in ARMS:
                rr = [r for (dd, _o, _s), r in arms[arm].items() if dd == d]
                if not rr:
                    continue
                vals = [float(r.get("A_T_arm", r["A_T_R3"])) for r in rr]
                m, lo, hi = _ci(_order_means(rr, "A_T_arm"))
                dlt = [float(r["delta_vs_full"]) for r in rr]
                dm, dlo, dhi = _ci(_order_means(rr, "delta_vs_full"))
                sd = np.std(vals, ddof=1) if len(vals) > 1 else float("nan")
                rows.append([LABELS[d], ARM_LABEL[arm], f"{len(rr)}",
                             f"{m:.2f}", "—" if not np.isfinite(sd)
                             else f"{sd:.2f}",
                             _ci_txt(lo, hi),
                             "—" if not np.isfinite(dlo)
                             else f"{dm:+.2f} [{dlo:+.2f}, {dhi:+.2f}]",
                             "n=1 (dry run)" if not np.isfinite(dlo)
                             else verdict(dlo, dhi)])
                five.setdefault(arm, {})[d] = (_order_means(rr, "A_T_arm"),
                                                _order_means(rr, "delta_vs_full"))
        lines += [md_table(["dataset", "arm", "n", "mean A_T", "SD",
                            "95 % CI", "paired delta [95 % CI]", "verdict"],
                           rows), ""]

        lines += ["## Five-dataset mean", "",
                  "Per order the mean over the datasets that have the arm, "
                  "then t (df = 4) over the five order-level values.", ""]
        frows = []
        for arm in ARMS:
            if arm not in five:
                continue
            ds_ok = sorted(five[arm])
            if len(ds_ok) < 5:
                frows.append([ARM_LABEL[arm], f"{len(ds_ok)}/5", "—", "—",
                              "—", "incomplete (dry run)"])
                continue
            a_ord = [float(np.mean([five[arm][d][0][o] for d in ds_ok]))
                     for o in ORDERS]
            d_ord = [float(np.mean([five[arm][d][1][o] for d in ds_ok]))
                     for o in ORDERS]
            m, lo, hi = _ci(a_ord)
            dm, dlo, dhi = _ci(d_ord)
            frows.append([ARM_LABEL[arm], "5/5", f"{m:.2f}",
                          f"[{lo:.2f}, {hi:.2f}]",
                          f"{dm:+.2f} [{dlo:+.2f}, {dhi:+.2f}]",
                          verdict(dlo, dhi)])
        lines += [md_table(["arm", "datasets", "mean A_T", "95 % CI",
                            "paired delta [95 % CI]", "verdict"], frows), ""]

    lines += [
        "## Notes",
        "",
        "- Full grid: 125 runs per recomputed arm (25 per dataset); rank "
        "fusion is a re-fusion of the stored scores (125 pairs).",
        "- G-only (R0a) values are stored per run in each `metrics.json`; the "
        "per-run paired difference is `A_T_R3 - A_T_full_N10`.",
        "- Test data is used for evaluation only; no arm changes the method.",
        f"- Report generated {time.strftime('%Y-%m-%dT%H:%M:%S')}.",
        "",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    tmp = REPORT.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(REPORT)
    return REPORT


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _jobs(stage: str, arms: list[str], datasets, record: bool,
          orders=ORDERS, seeds=SEEDS) -> None:
    if stage == "align":
        jobs = [{"arm": "align", "dataset": d, "order": 0, "seed": 0}
                for d in datasets
                if not (ALIGN / rid(d, 0, 0) / "metrics.json").is_file()]
        if not jobs:
            return
        failed = dispatch(jobs, min(5, len(jobs)), record=False, sanity=True)
        for j in jobs:
            f = ALIGN / rid(j["dataset"], j["order"], j["seed"]) / "metrics.json"
            if not f.is_file():
                continue
            s = align_record(json.loads(f.read_text()))
            (ALIGN / f"{s['run_id']}_sanity.json").write_text(
                json.dumps(s, indent=2) + "\n")
        out = [json.loads((ALIGN / f"{rid(d, 0, 0)}_sanity.json").read_text())
               for d in datasets if (ALIGN / f"{rid(d, 0, 0)}_sanity.json").is_file()]
        ok = not failed and all(a["pass"] for a in out)
        (ALIGN / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
        print(f"[n11b] alignment {'PASS' if ok else 'FAIL'} "
              f"failed={failed}", flush=True)
        return
    for arm in arms:
        if arm == "rank":
            run_rank(record, datasets, orders, seeds)
            continue
        root = OUT / arm
        done = {f.parent.name for f in root.glob("*/metrics.json")
                if json.loads(f.read_text()).get("status") == "ok"}
        jobs = [{"arm": arm, "dataset": d, "order": o, "seed": s}
                for d in datasets for o in orders for s in seeds
                if rid(d, o, s) not in done]
        print(f"[n11b] arm {arm}: {len(done)} done, {len(jobs)} queued, "
              f"threads={THREADS}, avail={_mem():.0f} GB", flush=True)
        failed = dispatch(jobs, int(os.environ.get("N11B_WORKERS", "5")),
                          record=record)
        print(f"[n11b] arm {arm}: failed={failed}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="N11b: branch-G ablations at M=18500")
    ap.add_argument("--stage", default="run", choices=["run", "align", "dry"])
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--orders", default=",".join(str(o) for o in ORDERS))
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--record-results", action="store_true")
    ap.add_argument("--job-file", default="")
    a = ap.parse_args(argv)
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    datasets = [x.strip() for x in a.datasets.split(",") if x.strip()]
    orders = [int(x) for x in a.orders.split(",") if x.strip()]
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    assert arms and all(x in ARMS for x in arms), arms
    assert datasets and all(x in DATASETS for x in datasets), datasets
    if a.job_file:
        import torch
        torch.set_num_threads(int(os.environ.get("N11B_THREADS", THREADS)))
        job = json.loads(Path(a.job_file).read_text())
        rec = run_one(job["dataset"], job["order"], job["seed"], job["arm"])
        if a.record_results:
            append_jsonl(rec)
        return 0
    os.environ["N11B_WORKERS"] = str(a.workers)
    if a.stage == "align":
        _jobs("align", ["align"], datasets, a.record_results)
        print(f"[n11b] report -> {build_report()}", flush=True)
        return 0
    if a.stage == "dry":
        datasets, arms, orders, seeds = ["har"], list(ARMS), [0], [0]
    PID.parent.mkdir(parents=True, exist_ok=True)
    PID.write_text(f"{os.getpid()}\n")
    _jobs(a.stage, arms, datasets, a.record_results, orders=orders, seeds=seeds)
    print(f"[n11b] report -> {build_report()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
