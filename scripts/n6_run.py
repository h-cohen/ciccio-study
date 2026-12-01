"""N6: branch G with mixture size K on the N4 grid, reusing N4 branch-R scores.

Branch G only (``src.x26_bg.run_bg`` -> ``src.n2_method``) for every N4
(dataset, order, seed) cell, with ``n2_method.K_FIXED`` overridden to K here (no
``src/`` edit); ``R_t*`` comes from ``results/raw_n4/<run>/scores.npz`` and R3
(``w = 0.75`` fixed, PREREG_N6) / G-only are scored with ``src.x26_rules``.
    uv run python scripts/n6_run.py --stage sanity     # K = 32 vs N4, o0s0
    nohup uv run python scripts/n6_run.py --K 1 &      # 125 runs at K = 1
"""
from __future__ import annotations

import argparse, fcntl, json, os, subprocess, sys, tempfile, time
from pathlib import Path

import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATASETS = ("har", "uwave", "dailysports", "wisdm", "grabmyo")
ORDERS = SEEDS = tuple(range(5))
W = 0.75                            # PREREG_N6: fixed, not re-tuned
N4, N6 = ROOT / "results" / "raw_n4", ROOT / "results" / "raw_n6"
SAN = ROOT / "results" / "raw_n6_sanity"
JSONL, LOGS = ROOT / "experiments" / "results.jsonl", ROOT / "experiments" / "logs"
PID = ROOT / "experiments" / "pids" / "n6.pid"
THREADS, MIN_GB, NAN = int(os.environ.get("N6_THREADS", "5")), 30.0, float("nan")
ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "X26_THREADS")
def rid(d, o, s):
    return f"{d}_o{int(o)}_s{int(s)}"
def _mem():
    with open("/proc/meminfo") as fh:
        return next(float(l.split()[1]) for l in fh if l.startswith("MemAvailable:")) / 2 ** 20

def _git():
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()

def run_one(dataset, order, seed, K, root=N6):
    """Branch G at mixture size K, then R3 (w = 0.75) and G-only on N4's R."""
    from src import n2_method as n2, x26_bg as bgmod, x26_rules as rules

    K, name = int(K), rid(dataset, order, seed)
    n2.K_FIXED = K                  # variant_a_k() = min(K_FIXED, floor(n_c/10))
    assert n2.variant_a_k(10 ** 6) == K
    n4 = np.load(N4 / name / "scores.npz")
    t0 = time.perf_counter()
    bg = bgmod.run_bg(dataset, order, seed, device="cpu", verbose=True)
    assert float(bg["K_mean"]) <= K + 1e-9
    T, y = len(bg["tasks"]), np.asarray(bg["y_test"], dtype=np.int64)
    seen = [np.asarray(s, dtype=np.int64) for s in bg["seen_steps"]]
    idx = [np.flatnonzero(np.isin(y, t)) for t in bg["tasks"]]
    G = [np.asarray(S, dtype=np.float64) for S in bg["scores"]]
    R = [np.asarray(n4[f"R_t{t}"], dtype=np.float64) for t in range(T)]
    for t in range(T):
        assert G[t].shape == R[t].shape == (y.size, seen[t].size), t
    r3 = rules.summarize(rules.rule_predictions("R3", G, R, seen, w=W),
                         seen, idx, y)
    g1 = rules.summarize(rules.rule_predictions("R0a", G, [None] * T, seen),
                         seen, idx, y)
    rec = {"run_id": name, "exp_id": "n6", "dataset": dataset, "K": K, "w": W,
           "order": int(order), "seed": int(seed), "status": "ok", "p_bg": int(bg["p"]),
           "device": "cpu", "git_hash": _git(), "K_mean": bg["K_mean"],
           "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "A_T_R3": r3["final_acc"], "A_T_G_only": g1["final_acc"],
           "avg_inc_R3": r3["avg_inc_acc"], "forgetting_R3": r3["forgetting"],
           "n_kernels": int(bg["n_kernels"]), "n_test": int(y.size),
           "retained_mib_G": float(bg["retained_mib"]),
           "time_sec": float(time.perf_counter() - t0)}
    d = Path(root) / name
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "scores_G.npz", **{
        f"G_t{t}": np.asarray(S, dtype=np.float32) for t, S in enumerate(G)})
    (d / "metrics.json.tmp").write_text(json.dumps(rec, indent=2) + "\n")
    (d / "metrics.json.tmp").replace(d / "metrics.json")
    print(f"[n6] {name} K={K}: R3={rec['A_T_R3']:.2f} G={rec['A_T_G_only']:.2f}"
          f" mib={rec['retained_mib_G']:.2f} {rec['time_sec']:.0f}s", flush=True)
    return rec, G

def sanity_record(rec, G):
    """K = 32 alignment deltas vs the stored N4 branch-G scores and R3 A_T."""
    n4 = np.load(N4 / rec["run_id"] / "scores.npz")
    ref = [np.asarray(n4[k], dtype=np.float64) for k in
           sorted((k for k in n4.files if k.startswith("G_t")),
                  key=lambda k: int(k[3:]))]
    scale = max(float(np.abs(r).max()) for r in ref)
    max_abs = max(float(np.abs(g - r).max()) for g, r in zip(G, ref))
    n4m = json.loads((N4 / rec["run_id"] / "metrics.json").read_text())
    s = {"run_id": rec["run_id"], "K": rec["K"], "g_max_abs_diff": max_abs,
         "g_rel_diff": max_abs / scale, "K_mean": rec["K_mean"],
         "K_mean_N4": n4m["branches"]["B-G"]["K_mean"],
         "A_T_R3_n6": rec["A_T_R3"], "A_T_R3_N4": n4m["n4"]["final_A_T"],
         "A_T_R3_diff": rec["A_T_R3"] - n4m["n4"]["final_A_T"]}
    s["pass"] = bool(s["g_rel_diff"] <= 1e-4 and abs(s["A_T_R3_diff"]) <= 0.01)
    return s

def append_jsonl(rec):
    row = {"run_id": rec["run_id"], "exp_id": "n6", "gpu": rec["device"],
           "timestamp": rec["timestamp"], "status": "ok",
           "models": {"impl": "opencode-go/deepseek-v4.1-flash"},
           "params": {k: rec[k] for k in ("dataset", "order", "seed", "K", "n_kernels", "p_bg", "w")},
           "metrics": {k: rec[k] for k in ("A_T_R3", "A_T_G_only", "retained_mib_G")},
           "duration_sec": rec["time_sec"],
           "notes": f"n6 branch-G-only K={rec['K']}; R reused from raw_n4"}
    with open(JSONL, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(json.dumps(row) + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)

def spawn(job, K, sanity):
    key = rid(job["dataset"], job["order"], job["seed"])
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as fh:
        json.dump(job, fh)
    env = dict(os.environ, PYTHONPATH=str(ROOT), N6_THREADS=str(THREADS),
               CUDA_VISIBLE_DEVICES="", **{v: str(THREADS) for v in ENV_VARS})
    LOGS.mkdir(parents=True, exist_ok=True)
    logfh = open(log := LOGS / f"n6_{key}.log", "a")
    cmd = [sys.executable, str(Path(__file__).resolve()), "--job-file", path,
           "--K", str(K)] + (["--sanity"] if sanity else [])
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=logfh,
                            stderr=subprocess.STDOUT)
    return {"proc": proc, "key": key, "log": log, "logfh": logfh, "tmp": path}

def dispatch(jobs, K, workers, sanity=False):
    """CPU process pool: <= workers live workers, >= MIN_GB RAM available."""
    pend = sorted(jobs, key=lambda j: (DATASETS.index(j["dataset"]),
                                       j["order"], j["seed"]))
    running, failed = [], []
    while pend or running:
        while pend and len(running) < workers and _mem() >= MIN_GB:
            running.append(spawn(pend.pop(0), K, sanity))
        time.sleep(5)
        still = []
        for r in running:
            code = r["proc"].poll()
            if code is None:
                still.append(r)
                continue
            r["logfh"].close()
            Path(r["tmp"]).unlink(missing_ok=True)
            print(f"[n6] {'done' if code == 0 else 'FAILED'} {r['key']} rc={code} (log {r['log'].name})", flush=True)
            if code != 0:
                failed.append(r["key"])
        running = still
    return failed

def sanity_main(workers):
    jobs = [{"dataset": d, "order": 0, "seed": 0} for d in DATASETS
            if not (SAN / f"{rid(d, 0, 0)}_sanity.json").is_file()]
    failed = dispatch(jobs, 32, min(workers, len(jobs)), sanity=True)
    out = [json.loads((SAN / f"{rid(d, 0, 0)}_sanity.json").read_text())
           if (SAN / f"{rid(d, 0, 0)}_sanity.json").is_file()
           else {"run_id": rid(d, 0, 0), "pass": False} for d in DATASETS]
    ok = not failed and all(s["pass"] for s in out)
    (SAN / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"[n6] sanity {'PASS' if ok else 'FAIL'} failed_workers={failed}",
          flush=True)
    return 0 if ok else 1

def main(argv=None):
    ap = argparse.ArgumentParser(description="N6: branch G with K on N4 grid")
    ap.add_argument("--stage", default="run", choices=["run", "sanity"])
    ap.add_argument("--K", type=int, default=1)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--job-file", default="")
    ap.add_argument("--sanity", action="store_true")
    a = ap.parse_args(argv)
    if a.job_file:                       # one (dataset, order, seed) worker
        job = json.loads(Path(a.job_file).read_text())
        root = SAN / "scores_K32" if a.sanity else N6
        rec, G = run_one(job["dataset"], job["order"], job["seed"], a.K, root)
        if a.sanity:
            SAN.mkdir(parents=True, exist_ok=True)
            (SAN / f"{rec['run_id']}_sanity.json").write_text(
                json.dumps(sanity_record(rec, G), indent=2) + "\n")
        else:
            append_jsonl(rec)
        return 0
    if a.stage == "sanity":
        return sanity_main(a.workers)
    PID.parent.mkdir(parents=True, exist_ok=True)
    PID.write_text(f"{os.getpid()}\n")
    done = {f.parent.name for f in N6.glob("*/metrics.json")
            if json.loads(f.read_text()).get("K") == a.K and json.loads(f.read_text()).get("status") == "ok"}
    jobs = [{"dataset": d, "order": o, "seed": s} for d in DATASETS
            for o in ORDERS for s in SEEDS if rid(d, o, s) not in done]
    print(f"[n6] K={a.K}: {len(done)} done, {len(jobs)} queued, "
          f"workers={a.workers}, threads={THREADS}, avail={_mem():.0f} GB",
          flush=True)
    failed = dispatch(jobs, a.K, a.workers)
    print(f"[n6] K={a.K}: failed={failed}", flush=True)
    return 0 if not failed else 1

if __name__ == "__main__":
    raise SystemExit(main())
