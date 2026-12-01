"""N7: branch-G input arms A / B / AB on the N4 grid (PREREG_N7).

Branch G only (``src.x26_bg.run_bg``), changing **only the channel construction**
(no ``src/`` edit: the worker monkeypatches ``x26_bg.build_features``).  Input of
MiniRocket (bias-free MPV0), C channels: n4 [x_w, |x|, MA(|x|,8)] 3C |
A [x, |x|, MA(|x|,8)] 3C | B [x_w] C | AB [x] C.  |x| / MA(|x|,8) are the N4
blocks of the unwhitened signal (window 8), as ``x24_combo.whitened_channels``
("wx") builds them; else N4 (K = 32, PCA-64, task-0 standardiser + PCA, same
GMM), ``R_t*`` from ``results/raw_n4``, R3 (w = 0.75) / G-only (R0a) via
``src/x26_rules``.  ``--stage sanity`` (N4 config, o0s0) then ``--arms AB,A,B``.
"""
from __future__ import annotations
import argparse, fcntl, json, os, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from n6_run import _git, _mem, rid                    # shared N6 helpers
DATASETS = ("har", "uwave", "dailysports", "wisdm", "grabmyo")
ORDERS = SEEDS = tuple(range(5)); ARMS = ("AB", "A", "B")
W, K_FIXED, P_PCA, N_KERNELS = 0.75, 32, 64, 10_000      # N4 / PREREG_N7
N4, N7 = ROOT / "results" / "raw_n4", ROOT / "results" / "raw_n7"
SAN = ROOT / "results" / "raw_n7_sanity"
JSONL, LOGS = ROOT / "experiments" / "results.jsonl", ROOT / "experiments" / "logs"
PID = ROOT / "experiments" / "pids" / "n7.pid"
THREADS = int(os.environ.get("N7_THREADS", "5"))
MIN_GB, RESERVE_GB = 30.0, {"grabmyo": 14.0, "wisdm": 8.0}
SPLITS, LAST = ("fit", "val", "tst"), {}     # LAST: build_features -> run_one
ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "X26_THREADS")
def build_channels(norm, Wz, mu, arm, window=8):
    """Branch-G channels of every split; N4's ``wx`` code, per part."""
    from src import x2_probe as x2, x21_feats as f21
    assert arm in ("n4", "A", "B", "AB"), arm
    out = {}
    for split in SPLITS:
        X = np.asarray(norm[f"X_{split}"], dtype=np.float32)
        if arm == "AB":                                        # [x]
            A = X
        elif arm == "B":                                       # [x_w]
            A = f21.apply_zca(X, Wz, mu)
        else:                                                  # [x_w|A x, |x|, MA]
            amp, env = x2.envelope_channels(X, window=int(window))
            A = np.concatenate([X if arm == "A" else f21.apply_zca(X, Wz, mu),
                                amp, env], axis=1)
        out[split] = np.ascontiguousarray(A, dtype=np.float32)
        assert np.isfinite(out[split]).all()
    return out
def build_features(blocks, dataset, order_idx, seed, arm="n4", **kw):
    """``x26_bg.build_features`` with the arm's channels (everything else N4)."""
    from src import n2_method as n2, x13_minirocket as mr, x26_rocket as xr
    n_kernels, p = int(kw.get("n_kernels", N_KERNELS)), int(kw.get("p", P_PCA))
    batch, device = int(kw.get("batch", 64)), kw.get("device", "cpu")
    y_fit = np.asarray(blocks["y_fit"], dtype=np.int64)
    tasks = n2.dataset_tasks(dataset, order_idx)[1]
    rows0 = n2.task0_rows(y_fit, tasks[0])
    t0 = time.perf_counter(); norm = n2.normalized_blocks(blocks, dataset)
    Wz, mu = (n2.fit_whitening(norm["X_fit"], y_fit, rows0, tasks[0])
              if arm in ("n4", "B") else (None, None))      # task-0 ZCA (x21)
    chans = build_channels(norm, Wz, mu, arm, window=int(n2.ENV_WINDOW))
    C = int(norm["X_fit"].shape[1])
    n_ch = C if arm in ("B", "AB") else 3 * C       # what MiniRocket sees
    assert all(chans[s].shape == (norm[f"X_{s}"].shape[0], n_ch, norm[f"X_{s}"].shape[2])
               for s in SPLITS)
    del norm
    params = mr.fit_params(chans["fit"][rows0], n_kernels=n_kernels, seed=int(seed))
    raw = {s: xr.mpv0(chans[s], params, device=device, batch=batch) for s in SPLITS}
    del chans
    Z, frozen = n2.project_blocks(raw, rows0, y_fit, tasks[0], p)
    LAST.update(n_ch=int(n_ch), d_raw=int(raw["fit"].shape[1]))
    del raw
    sec = time.perf_counter() - t0
    assert Z["fit"].shape[1] == int(p)
    return {"Z": Z, "frozen": frozen, "rows0": rows0, "tasks": tasks, "p": int(p),
            "n_ch": int(n_ch), "d_raw": LAST["d_raw"], "n_task0_fit": int(rows0.size),
            "sec_feat": float(sec), "n_dilations": int(params.n_dilations)}
def run_one(dataset, order, seed, arm, root):
    """Branch G for one arm, then R3 (w = 0.75) and G-only on N4's R."""
    from src import n2_method as n2, x26_bg as bgmod, x26_rules as rules
    n2.K_FIXED = K_FIXED                # N4 cap rule: min(32, floor(n_c/10))
    assert arm in ("n4",) + ARMS and n2.variant_a_k(10 ** 6) == K_FIXED
    name = rid(dataset, order, seed); n4 = np.load(N4 / name / "scores.npz")
    bgmod.build_features = lambda *a, **k: build_features(*a, arm=arm, **k)
    t0 = time.perf_counter()
    bg = bgmod.run_bg(dataset, order, seed, device="cpu", verbose=True)
    assert float(bg["K_mean"]) <= K_FIXED + 1e-9
    T, y = len(bg["tasks"]), np.asarray(bg["y_test"], dtype=np.int64)
    seen = [np.asarray(s, dtype=np.int64) for s in bg["seen_steps"]]
    idx = [np.flatnonzero(np.isin(y, t)) for t in bg["tasks"]]
    G = [np.asarray(S, dtype=np.float64) for S in bg["scores"]]
    R = [np.asarray(n4[f"R_t{t}"], dtype=np.float64) for t in range(T)]
    assert all(G[t].shape == R[t].shape == (y.size, seen[t].size) for t in range(T))
    r3 = rules.summarize(rules.rule_predictions("R3", G, R, seen, w=W), seen, idx, y)
    g1 = rules.summarize(rules.rule_predictions("R0a", G, [None] * T, seen), seen, idx, y)
    rec = {"run_id": name, "exp_id": f"n7_{arm}", "arm": arm, "dataset": dataset,
           "order": int(order), "seed": int(seed), "status": "ok", "w": W,
           "K": K_FIXED, "p_bg": P_PCA, "n_ch": int(LAST["n_ch"]), "device": "cpu",
           "d_raw": int(LAST["d_raw"]), "K_mean": bg["K_mean"], "git_hash": _git(),
           "n_dilations": int(bg["n_dilations"]), "n_test": int(y.size), "n_kernels": int(bg["n_kernels"]),
           "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "retained_mib_G": float(bg["retained_mib"]),
           "A_T_R3": r3["final_acc"], "A_T_G_only": g1["final_acc"], "avg_inc_R3": r3["avg_inc_acc"],
           "time_feat_sec": float(bg["time_feat_sec"]), "time_sec": float(time.perf_counter() - t0)}
    d = Path(root) / name; d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "scores_G.npz", **{f"G_t{t}": np.asarray(S, np.float32) for t, S in enumerate(G)})
    (d / "metrics.json.tmp").write_text(json.dumps(rec, indent=2) + "\n")
    (d / "metrics.json.tmp").replace(d / "metrics.json")
    print(f"[n7-{arm}] {name}: R3={rec['A_T_R3']:.2f} G={rec['A_T_G_only']:.2f}"
          f" mib={rec['retained_mib_G']:.2f}", flush=True)
    return rec, G
def sanity_record(rec, G):
    """N4 arm (K = 32) vs the stored N4 branch-G scores / R3 A_T."""
    n4 = np.load(N4 / rec["run_id"] / "scores.npz")
    keys = sorted((k for k in n4.files if k.startswith("G_t")), key=lambda k: int(k[3:]))
    ref = [np.asarray(n4[k], np.float64) for k in keys]
    n4m = json.loads((N4 / rec["run_id"] / "metrics.json").read_text())
    max_abs = max(float(np.abs(g - r).max()) for g, r in zip(G, ref))
    s = {"run_id": rec["run_id"], "arm": rec["arm"], "K": rec["K"], "n_ch": rec["n_ch"],
         "K_mean": rec["K_mean"], "K_mean_N4": n4m["branches"]["B-G"]["K_mean"],
         "g_max_abs_diff": max_abs, "A_T_R3_n7": rec["A_T_R3"],
         "g_rel_diff": max_abs / max(float(np.abs(r).max()) for r in ref),
         "A_T_R3_N4": n4m["n4"]["final_A_T"]}
    s["A_T_R3_diff"] = s["A_T_R3_n7"] - s["A_T_R3_N4"]
    s["pass"] = bool(s["g_rel_diff"] <= 1e-4 and abs(s["A_T_R3_diff"]) <= 0.01)
    return s
def append_jsonl(rec):
    """One line per run, existing schema, exp_id = n7_<arm> (locked append)."""
    row = {"run_id": rec["run_id"], "exp_id": rec["exp_id"], "gpu": rec["device"],
           "status": "ok", "timestamp": rec["timestamp"], "scores": "scores_G.npz",
           "models": {"impl": "opencode-go/deepseek-v4.1-flash"},
           "params": {k: rec[k] for k in ("dataset", "order", "seed", "K", "n_kernels", "p_bg", "n_ch", "w")},
           "metrics": {k: rec[k] for k in ("A_T_R3", "A_T_G_only", "retained_mib_G")},
           "duration_sec": rec["time_sec"], "notes": f"n7 arm {rec['arm']} (G input only, K=32); R from raw_n4"}
    with open(JSONL, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        fcntl.flock(fh, fcntl.LOCK_UN)
def spawn(job, sanity):
    key = rid(job["dataset"], job["order"], job["seed"])
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as fh:
        json.dump(job, fh)
    env = dict(os.environ, PYTHONPATH=str(ROOT), N7_THREADS=str(THREADS),
               CUDA_VISIBLE_DEVICES="", **{v: str(THREADS) for v in ENV_VARS})
    LOGS.mkdir(parents=True, exist_ok=True)
    logfh = open(log := LOGS / f"n7_{'sanity' if sanity else job['arm']}_{key}.log", "a")
    proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--job-file", path],
                            cwd=str(ROOT), env=env, stdout=logfh, stderr=subprocess.STDOUT)
    return {"proc": proc, "key": key, "log": log, "logfh": logfh, "tmp": path}
def dispatch(jobs, workers, sanity=False):
    """<= workers live workers, >= MIN_GB + per-dataset reserve RAM available."""
    pend, running, failed = sorted(jobs, key=lambda j: (DATASETS.index(j["dataset"]),
                                  j["order"], j["seed"])), [], []
    while pend or running:
        while pend and len(running) < workers and \
                _mem() >= MIN_GB + RESERVE_GB.get(pend[0]["dataset"], 8.0):
            running.append(spawn(pend.pop(0), sanity))
        time.sleep(5)
        still = []
        for r in running:
            code = r["proc"].poll()
            if code is None:
                still.append(r); continue
            r["logfh"].close(); Path(r["tmp"]).unlink(missing_ok=True)
            print(f"[n7] {'done' if code == 0 else 'FAILED'} {r['key']} rc={code}"
                  f" (log {r['log'].name})", flush=True)
            failed += [r["key"]] if code != 0 else []
        running = still
    return failed
def sanity_main(workers):
    """N4 configuration through this driver must reproduce N4 (o0s0)."""
    out_files = {d: SAN / f"{rid(d, 0, 0)}_sanity.json" for d in DATASETS}
    jobs = [{"arm": "n4", "dataset": d, "order": 0, "seed": 0, "sanity": True}
            for d in DATASETS if not out_files[d].is_file()]
    failed = dispatch(jobs, min(workers, len(jobs)), sanity=True)
    out = [json.loads(out_files[d].read_text()) if out_files[d].is_file()
           else {"run_id": rid(d, 0, 0), "pass": False} for d in DATASETS]
    ok = not failed and all(s["pass"] for s in out)
    SAN.mkdir(parents=True, exist_ok=True); (SAN / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"[n7] sanity {'PASS' if ok else 'FAIL'} failed={failed}", flush=True)
    return int(not ok)
def main(argv=None):
    ap = argparse.ArgumentParser(description="N7: branch-G input arms A/B/AB")
    ap.add_argument("--stage", default="run", choices=["run", "sanity"])
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--job-file", default="")
    a = ap.parse_args(argv)
    if a.job_file:                        # one (arm, dataset, order, seed) worker
        import torch
        torch.set_num_threads(int(os.environ.get("N7_THREADS", THREADS)))
        job = json.loads(Path(a.job_file).read_text())
        root = SAN / "scores_n4" if job.get("sanity") else N7 / job["arm"]
        rec, G = run_one(job["dataset"], job["order"], job["seed"], job["arm"], root)
        if not job.get("sanity"):
            return append_jsonl(rec) or 0
        SAN.mkdir(parents=True, exist_ok=True)
        (SAN / f"{rec['run_id']}_sanity.json").write_text(
            json.dumps(sanity_record(rec, G), indent=2) + "\n")
        return 0
    if a.stage == "sanity":
        return sanity_main(a.workers)
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    assert arms and all(x in ARMS for x in arms), arms
    PID.parent.mkdir(parents=True, exist_ok=True); PID.write_text(f"{os.getpid()}\n"); rc = 0
    for arm in arms:                      # PREREG_N7 order: AB, A, B
        done = {f.parent.name for f in (N7 / arm).glob("*/metrics.json")
                if json.loads(f.read_text()).get("status") == "ok"}
        jobs = [{"arm": arm, "dataset": d, "order": o, "seed": s} for d in DATASETS
                for o in ORDERS for s in SEEDS if rid(d, o, s) not in done]
        print(f"[n7] arm {arm}: {len(done)} done, {len(jobs)} queued, workers={a.workers}, "
              f"threads={THREADS}, avail={_mem():.0f} GB", flush=True)
        failed = dispatch(jobs, a.workers)
        print(f"[n7] arm {arm}: failed={failed}", flush=True)
        rc = rc or (0 if not failed else 1)
    return rc
if __name__ == "__main__":
    raise SystemExit(main())
