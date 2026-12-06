"""N5B-DIAG: GCV lambda-rule diagnostic near n ~ M (spec Phase 1, D29).

Read-only w.r.t. every existing result tree, the running N5 sweep and the N4
M=40000 run: it reads ``metrics.json`` / ``scores.npz`` records, the shared
feature cache (standard read-only mmap path of ``src/x26_br.features``), and
writes only under ``results/raw_n5b_diag/``.  No existing code is edited and no
test accuracy is ever computed per lambda -- only the chosen-lambda prediction
is scored, exactly as the recorded runs themselves did.

Modes (all CPU; caller nice's the process):

  --mode scan      every task of every recorded N5 run (results/raw_n5_prereg/
                   m*/) and every N4 M=40000 run (results/raw_n4/) whose chosen
                   lambda sits on a grid edge (N5: lambda_idx 0 or 40; N4 has no
                   idx, so the edge values 1e-3 / 1e7), with n rows at that task,
                   n/M, the rss0 path (N5) and the run's final_acc; cells with
                   n/M in [0.8, 1.25] are flagged.  -> scan_edges.json

  --mode records   per-task chosen-point GCV diagnostics of the WISDM o0 s0-s4
                   M=15000 records (lambda_idx, gcv, rss, df, n-df, rank,
                   rss0 path, dup guard) -> records_wisdm_o0.json.

  --mode replay    faithful replay of ONE cell through the exact N5 branch-R
                   path (cached features, same seeds, same grid, same float64
                   host eigh) that additionally dumps, per task, the FULL GCV
                   curve over the 41-point grid (GCV, RSS, df, n-df), n, d,
                   rank, the rss0 path that ran and an eigenvalue summary
                   (min, max, count < 1e-6*max, count < grid[0]); verifies the
                   recorded lambda_idx per task, the recorded chosen-point
                   diagnostics, the recorded R scores and the fused final_acc
                   (recorded branch-G scores + replayed branch R, rule R3,
                   w=0.75, no VAL step).  -> replay_<cell>_<tasks>.json plus a
                   per-task .jsonl written incrementally.  ``--tasks all`` does
                   the eigendecomposition at every task; ``--tasks last`` folds
                   in every task but solves (and eighs) only at the last one,
                   so the verification covers the last-task lambda and the
                   final_acc (intermediate tasks are replayed from their own
                   recorded R scores when fusing).

  --mode dry       --mode replay of the recorded dry run (har o0 s0, 600
                   kernels, M=400, results/raw_n5_dry/m400/har_o0_s0_dry): the
                   recorded dry run is a CPU run, so this validates the whole
                   replay machinery end-to-end (lambda_idx per task, chosen
                   diagnostics, R scores, fused final_acc) at negligible cost.

  --mode footprint  N5B-FOOT: record-level footprint of the two candidate
                   lambda-rule amendments.  For every task of every N5 run
                   (results/raw_n5_prereg/m*/) and every N4 M=40000 run: is
                   the CHOSEN grid point inadmissible under rule A
                   (RSS/||Y||^2 < floor on any path except the analytic
                   zero-identity one; floors 10*2^-24 ~ 6e-7, 1e-6, 1e-5) or
                   rule B (low grid edge idx 0 with n/d in [0.8, 1.25])?
                   Records only, no curves, no model runs: where a pick is
                   inadmissible the new pick is unknown.  -> footprint.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
import re as _re
import sys as _sys

if str(REPO_ROOT) not in _sys.path:            # direct script invocation
    _sys.path.insert(0, str(REPO_ROOT))
OUT_DIR = REPO_ROOT / "results" / "raw_n5b_diag"
N5_ROOT = REPO_ROOT / "results" / "raw_n5_prereg"
N4_ROOT = REPO_ROOT / "results" / "raw_n4"
DRY_RECORDED = REPO_ROOT / "results" / "raw_n5_dry" / "m400" / "har_o0_s0_dry"
W_R3 = 0.75                                   # fixed in N5 (PREREG_N5)
EDGE_IDX = (0, 40)                            # logspace(-3, 7, 41) grid edges
EDGE_LO, EDGE_HI = 1.0e-3, 1.0e7              # same grid, edge values
BAND = (0.8, 1.25)                            # degenerate n/M band (spec)
CELLS = ("wisdm_o0_s0", "wisdm_o0_s1", "wisdm_o0_s2", "wisdm_o0_s3",
         "wisdm_o0_s4")


def out_json(name: str, obj) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / name
    p.write_text(json.dumps(obj, indent=1) + "\n")
    return p


def load_metrics(p: Path) -> dict:
    return json.loads(p.read_text())


def n_rows_per_task(dataset: str, order: int, seed: int,
                    n_kernels: int = 10000) -> list[int] | None:
    """Cumulative fit rows after each task, from the shared cache split.json.

    The split depends only on (dataset, order, seed) and is the same one the
    N4/N5 runs used (asserted at every cache hit in src/x26_br.features), so
    this needs no data loading.  ``None`` if the cache split is absent.
    """
    from src import x25_feats as xf

    sp = xf.cache_dir(dataset, order, seed, n_kernels) / "split.json"
    if not sp.is_file():
        return None
    fit = json.loads(sp.read_text())["fit_idx"]
    out, tot = [], 0
    for f in fit:
        tot += len(f)
        out.append(int(tot))
    return out


def n_rows_per_task_from_data(dataset: str, order: int, seed: int,
                              y_tr, y_te) -> list[int]:
    """Same cumsum via ``src.x25_feats.splits`` on already-loaded labels.

    Identical split (the cache-hit path asserts equality), used when the
    cache dir for a cell predates the split.json convention (N4 cells).
    """
    from src import x25_feats as xf

    sp = xf.splits(dataset, order, seed, y_tr=y_tr, y_te=y_te)
    out, tot = [], 0
    for f in sp["fit_idx"]:
        tot += int(np.asarray(f).size)
        out.append(int(tot))
    return out


# --------------------------------------------------------------------------- #
# scan: every edge-lambda task in the records
# --------------------------------------------------------------------------- #
def mode_scan() -> dict:
    edges = []

    for mdir in sorted(N5_ROOT.glob("m*")):
        M = int(mdir.name[1:])
        for mp in sorted(mdir.glob("*/metrics.json")):
            m = load_metrics(mp)
            if m.get("status") != "ok" or m.get("solver") != "primal":
                continue
            assert int(m["m"]) == M
            fa = float(m["rules"]["R3"]["final_acc"])
            for t, g in enumerate(m["gcv_diags"]):
                if int(g["lambda_idx"]) not in EDGE_IDX:
                    continue
                n = int(g["n"])
                edges.append({
                    "exp": "n5", "cell": mp.parent.name, "dataset": m["dataset"],
                    "order": m["order"], "seed": m["seed"], "M": M, "task": t,
                    "lambda_idx": int(g["lambda_idx"]),
                    "lambda": float(g["lambda"]), "n_rows": n, "n_over_M": n / M,
                    "rss0_mode": g["rss0_mode"], "rss0_reason": g["rss0_reason"],
                    "rank": int(g["rank"]), "n_minus_df_at_pick":
                        float(g["n"]) - float(g["df"]), "rss_at_pick": float(g["rss"]),
                    "gcv_at_pick": float(g["gcv_min"]), "final_acc": fa,
                    "in_band": BAND[0] <= n / M <= BAND[1],
                })

    n4_cells = []
    for mp in sorted(N4_ROOT.glob("*/metrics.json")):
        m = load_metrics(mp)
        M = int(m["branches"]["B-R"]["m"])
        assert M == 40000, (mp, M)
        n4_cells.append((mp, m, M))

    by_ds: dict[str, list] = {}
    for mp, m, M in n4_cells:
        by_ds.setdefault(m["dataset"], []).append((mp, m, M))
    from src.tscil_data import load_dataset as _load

    for ds, items in sorted(by_ds.items()):
        y_cache: list[int] | None = None
        for mp, m, M in items:
            ns = n_rows_per_task(ds, m["order"], m["seed"])
            if ns is None:                     # cache predates split.json
                if y_cache is None:
                    X_tr, y_tr, X_te, y_te = _load(ds)
                    y_cache = [y_tr, y_te, X_tr, X_te]
                else:
                    y_tr, y_te = y_cache[0], y_cache[1]
                ns = n_rows_per_task_from_data(ds, m["order"], m["seed"],
                                                y_cache[0], y_cache[1])
            fa = float(m["rules"]["R3"]["final_acc"])
            for t, lam in enumerate(m["branches"]["B-R"]["lambdas"]):
                if not (lam <= 1.0001 * EDGE_LO or lam >= 0.9999 * EDGE_HI):
                    continue
                n = ns[t]
                edges.append({
                    "exp": "n4", "cell": mp.parent.name, "dataset": ds,
                    "order": m["order"], "seed": m["seed"], "M": M, "task": t,
                    "lambda_idx": (0 if lam <= 1.0001 * EDGE_LO else 40),
                    "lambda": float(lam), "n_rows": int(n),
                    "n_over_M": n / M,
                    "rss0_mode": None, "rss0_reason": None, "rank": None,
                    "n_minus_df_at_pick": None, "rss_at_pick": None,
                    "gcv_at_pick": None, "final_acc": fa,
                    "in_band": BAND[0] <= n / M <= BAND[1],
                })
        if y_cache is not None:
            for arr in y_cache:
                del arr
        print(f"[n5b] n4 split rows: {ds} done", flush=True)

    by = {}
    for e in edges:
        k = (e["exp"], e["dataset"], e["M"])
        by[k] = by.get(k, 0) + 1
    band = [e for e in edges if e["in_band"]]
    out = {"grid": "[logspace(-3,7,41); edges idx 0 (1e-3), 40 (1e7)]",
           "band": f"n/M in [{BAND[0]}, {BAND[1]}]",
           "n_edge_tasks": len(edges),
           "n_edge_tasks_in_band": len(band),
           "counts_by_exp_dataset_M": {f"{k[0]}/{k[1]}/m{k[2]}": v
                                       for k, v in sorted(by.items())},
           "band_cells": band, "edges": edges}
    out_json("scan_edges.json", out)
    print(f"[n5b] scan: {len(edges)} edge-lambda tasks, {len(band)} in band "
          f"{out['band']}", flush=True)
    for k, v in sorted(by.items()):
        print(f"[n5b]   {k[0]} {k[1]:12s} m{k[2]:<6d}: {v}", flush=True)
    for e in band:
        print(f"[n5b]   BAND {e['exp']} {e['cell']} t{e['task']} n={e['n_rows']} "
              f"n/M={e['n_over_M']:.3f} idx={e['lambda_idx']} "
              f"final={e['final_acc']:.2f}", flush=True)
    return out


# --------------------------------------------------------------------------- #
# records: WISDM o0 s0-s4, m15000, per-task chosen-point diagnostics
# --------------------------------------------------------------------------- #
def mode_records() -> dict:
    cells = {}
    for cell in CELLS:
        m = load_metrics(N5_ROOT / "m15000" / cell / "metrics.json")
        assert m["m"] == 15000 and m["solver"] == "primal"
        tasks = []
        for t, g in enumerate(m["gcv_diags"]):
            tasks.append({
                "task": t, "lambda_idx": int(g["lambda_idx"]),
                "lambda": float(g["lambda"]), "n": int(g["n"]),
                "n_over_M": int(g["n"]) / 15000.0, "rank": int(g["rank"]),
                "n_minus_rank": int(g["n"]) - int(g["rank"]),
                "gcv": float(g["gcv_min"]), "rss": float(g["rss"]),
                "rel_rss": float(g["rss"]) / float(g["n"]),
                "df": float(g["df"]), "n_minus_df": float(g["n"]) - float(g["df"]),
                "rss0_mode": g["rss0_mode"], "rss0_reason": g["rss0_reason"],
                "dup_rows_in_task": int(g["dup_rows_in_task"]),
                "rank_deficient_evidence":
                    bool(g["rank_deficient_evidence"]),
            })
        cells[cell] = {
            "final_acc": float(m["rules"]["R3"]["final_acc"]),
            "avg_inc_acc": float(m["rules"]["R3"]["avg_inc_acc"]),
            "dup_rows": [int(v) for v in m["branches"]["B-R"]["dup_rows"]],
            "first_dup_task": next((i for i, v in
                                    enumerate(m["branches"]["B-R"]["dup_rows"])
                                    if v > 0), None),
            "n_fit": int(m["n_fit"]), "d": 15001, "tasks": tasks,
        }
    out = {"cells": cells,
           "note": "chosen-point diagnostics only; full per-lambda curves need "
                   "the replay (mode replay) -- not stored by the runs"}
    out_json("records_wisdm_o0.json", out)
    for cell, c in cells.items():
        t8 = c["tasks"][-1]
        print(f"[n5b] {cell}: final={c['final_acc']:.2f} "
              f"first_dup_task={c['first_dup_task']} | last task "
              f"idx={t8['lambda_idx']} lam={t8['lambda']:.3g} n={t8['n']} "
              f"rank={t8['rank']} n-df={t8['n_minus_df']:.4g} "
              f"rss={t8['rss']:.4g} ({t8['rel_rss']:.2e} rel) "
              f"gcv={t8['gcv']:.4g} path={t8['rss0_mode']}", flush=True)
    return out


# --------------------------------------------------------------------------- #
# replay: faithful per-task GCV curves + verification against the record
# --------------------------------------------------------------------------- #
def replay_cell(cell: str, m: int, n_kernels: int, recorded_dir: Path,
                tasks_mode: str, tag: str) -> dict:
    """One cell, the exact branch-R code path, full GCV curves, verification.

    ``tasks_mode`` = "all" (eigh at every task) or "last" (eigh only at the
    final task; intermediate fused steps use their own recorded R scores, so
    only the last-task lambda and the final_acc are verified).
    """
    import os

    import torch

    torch.set_num_threads(int(os.environ.get("X26_THREADS", "8")))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    from src import n5_primal as n5p
    from src import x25_feats as xf
    from src import x25_heads as xh
    from src import x26_br as brmod
    from src import x26_rules as rules

    mm = _re.fullmatch(r"([a-z]+)_o(\d+)_s(\d+)", cell)
    assert mm, f"bad --cell {cell!r} (want <dataset>_o<order>_s<seed>)"
    dataset, order, seed = mm.group(1), int(mm.group(2)), int(mm.group(3))
    rec = load_metrics(recorded_dir / "metrics.json")
    assert (rec["dataset"], rec["order"], rec["seed"]) == (dataset, order, seed)
    assert int(rec["m"]) == int(m) and rec["solver"] == "primal"
    rec_diags = rec["gcv_diags"]
    T = int(rec["n_tasks"])
    grid = np.asarray(xh.GCV_GRID, dtype=np.float64)
    assert grid.size == 41

    t_all = time.perf_counter()
    feats = brmod.features(dataset, order, seed, n_kernels, str(xf.CACHE_ROOT),
                           "cpu", batch=64, val_rows=None, verbose=True)
    sp = feats["sp"]
    tasks = sp["tasks"]
    assert len(tasks) == T and [list(map(int, t)) for t in tasks] == rec["tasks"]
    Z_fit, Z_tst = feats["Z_fit"], feats["Z_tst"]
    y_test = np.asarray(feats["y_te"], dtype=np.int64)
    n_test = int(y_test.size)
    d_raw = int(Z_fit.shape[1])
    mem = n5p.PrimalLiftRidge(d_raw, int(sp["n_classes"]), int(m), int(seed),
                              grid=xh.GCV_GRID, device="cpu")

    test_idx = [np.asarray(g, dtype=np.int64) for g in sp["test_idx"]]
    fit_idx = [np.asarray(f, dtype=np.int64) for f in sp["fit_idx"]]
    pos = np.asarray(sp["pos_of_class"], dtype=np.int64)
    labels_fit = brmod._arrival_labels(fit_idx, pos, feats["y_tr"], tasks)
    flat_ids = [int(c) for c in sp["order"]]
    test_phi = [mem.lift(Z_tst[test_idx[t]]) for t in range(T)]
    del Z_tst
    te_idx = [np.flatnonzero(np.isin(y_test, np.asarray(t, dtype=np.int64)))
              for t in tasks]
    assert sum(g.size for g in te_idx) == n_test

    # "last" solves (and eighs) only at the final task: solve() itself owns the
    # eigendecomposition, so an unsolved task runs no eigh at all.  The state
    # (G, C, counts, dup guard) evolves identically either way.
    want_eigh = set(range(T)) if tasks_mode == "all" else {T - 1}
    per_task, scores, seen_steps = [], [None] * T, []
    jsonl = OUT_DIR / f"replay_{tag}_tasks.jsonl"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fh = open(jsonl, "w")
    for t in range(T):
        # same fold-in as run_br_primal; rows are only read here (the recorded
        # run's in-place erase is a memory-hygiene step, not a numerics one)
        mem.add_task(Z_fit[fit_idx[t]], labels_fit[t], int(sp["n_seen"][t]),
                     return_rows=(t == 0))
        n_seen_t = int(sp["n_seen"][t])
        order_ids = np.asarray(flat_ids[:n_seen_t], dtype=np.int64)
        perm = np.argsort(order_ids, kind="stable")
        seen_steps.append(order_ids[perm])
        if t not in want_eigh:
            per_task.append({
                "task": t, "solved": False, "n": int(mem.n_samples),
                "d": int(mem.d), "n_seen": n_seen_t,
                "dup_rows_in_task": int(mem.dup_rows[-1]),
                "recorded_lambda_idx": int(rec_diags[t]["lambda_idx"]),
            })
            fh.write(json.dumps(per_task[-1]) + "\n")
            fh.flush()
            print(f"[n5b] {tag} t{t + 1}/{T}: folded (not solved; tasks_mode="
                  f"{tasks_mode}) n={mem.n_samples} "
                  f"({time.perf_counter() - t_all:.0f}s)", flush=True)
            continue
        lam, W, diag, (S, U, B) = mem.solve(keep_eigh=True)
        Wf = torch.from_numpy(np.ascontiguousarray(W.astype(np.float32)))
        S_arr = np.zeros((n_test, n_seen_t), dtype=np.float64)
        for s in range(t + 1):
            S_arr[test_idx[s], :] = (test_phi[s] @ Wf).double().cpu().numpy()
        scores[t] = np.ascontiguousarray(S_arr[:, perm])
        del Wf, S_arr

        entry = {
            "task": t, "solved": True, "n": int(mem.n_samples), "d": int(mem.d),
            "n_seen": n_seen_t, "lambda": float(lam),
            "lambda_idx": int(diag["lambda_idx"]),
            "gcv_min": float(diag["gcv_min"]), "rss": float(diag["rss"]),
            "df": float(diag["df"]), "n_minus_df": float(diag["n"]) - float(diag["df"]),
            "rank": int(diag["rank"]), "n_minus_rank": int(diag["n"]) - int(diag["rank"]),
            "rss0_mode": diag["rss0_mode"], "rss0_reason": diag["rss0_reason"],
            "dup_rows_in_task": int(diag["dup_rows_in_task"]),
            "rank_deficient_evidence": bool(mem.rank_deficient_evidence),
            "recorded_lambda_idx": int(rec_diags[t]["lambda_idx"]),
            "lambda_idx_match": int(diag["lambda_idx"])
            == int(rec_diags[t]["lambda_idx"]),
            "recorded_gcv_min": float(rec_diags[t]["gcv_min"]),
            "curve": None, "eig": None,
        }
        if S is not None:
            # pure recomputation of the exact curves solve() used (same inputs)
            curves = n5p.gcv_curves_primal(S, B, int(mem.n_samples), grid,
                                           rank_deficient_evidence=bool(
                                               mem.rank_deficient_evidence))
            assert curves["rss0_mode"] == diag["rss0_mode"]
            idx = int(np.argmin(curves["gcv"]))
            assert idx == entry["lambda_idx"]
            smax = float(S.max())
            entry["curve"] = {
                "lambda": grid.tolist(), "gcv": curves["gcv"].tolist(),
                "rss": curves["rss"].tolist(), "df": curves["df"].tolist(),
                "n_minus_df": (float(mem.n_samples) - curves["df"]).tolist(),
            }
            entry["eig"] = {
                "s_min": float(S.min()), "s_max": smax,
                "count_lt_1e-6_max": int((S < 1e-6 * smax).sum()),
                "count_lt_grid0": int((S < grid[0]).sum()),
                "kept_rank": int(n5p.signal_directions(
                    S, int(mem.n_samples)).sum()),
            }
            del S, U, B
        per_task.append(entry)
        fh.write(json.dumps(entry, default=float) + "\n")
        fh.flush()
        print(f"[n5b] {tag} t{t + 1}/{T}: idx={entry['lambda_idx']} "
              f"(rec {entry['recorded_lambda_idx']}, "
              f"match={entry['lambda_idx_match']}) lam={lam:.4g} "
              f"n={mem.n_samples} path={entry['rss0_mode']} "
              f"({time.perf_counter() - t_all:.0f}s)", flush=True)

    # ---- verification: R scores and fused final_acc -------------------- #
    rec_npz = np.load(recorded_dir / "scores.npz")
    r_diffs = []
    for t in range(T):
        if scores[t] is None:                   # tasks_mode == "last"
            scores[t] = np.asarray(rec_npz[f"R_t{t}"], dtype=np.float64)
            continue
        a = np.asarray(rec_npz[f"R_t{t}"], dtype=np.float64)
        assert a.shape == scores[t].shape, (t, a.shape, scores[t].shape)
        r_diffs.append(float(np.max(np.abs(a - scores[t]))))
    g_scores = [np.asarray(rec_npz[f"G_t{t}"], dtype=np.float64)
                for t in range(T)]
    preds = rules.rule_predictions("R3", g_scores, scores, seen_steps, w=W_R3)
    summ = rules.summarize(preds, seen_steps, te_idx, y_test)
    final_acc = float(summ["final_acc"])
    rec_acc = float(rec["rules"]["R3"]["final_acc"])

    out = {
        "cell": cell, "m": int(m), "n_kernels": int(n_kernels),
        "device": "cpu", "tasks_mode": tasks_mode,
        "replay_recorded_device": rec["device"],
        "n_tasks_eigh": len(want_eigh),
        "lambda_idx_matches": [bool(e.get("lambda_idx_match"))
                                for e in per_task if e.get("solved")],
        "n_lambda_idx_mismatches": sum(
            1 for e in per_task
            if e.get("solved") and not e.get("lambda_idx_match")),
        "max_r_score_diff": (None if not r_diffs else max(r_diffs)),
        "final_acc_replay": final_acc, "final_acc_recorded": rec_acc,
        "final_acc_diff": final_acc - rec_acc,
        "avg_inc_acc_replay": float(summ["avg_inc_acc"]),
        "avg_inc_acc_recorded": float(rec["rules"]["R3"]["avg_inc_acc"]),
        "time_sec": float(time.perf_counter() - t_all),
        "per_task": per_task,
    }
    fh.close()
    p = out_json(f"replay_{tag}.json", out)
    print(f"[n5b] {tag}: lambda_idx mismatches "
          f"{out['n_lambda_idx_mismatches']}/{T}, max|R-replay - R-record| = "
          f"{out['max_r_score_diff']}, final_acc {final_acc:.4f} vs rec "
          f"{rec_acc:.4f} (diff {final_acc - rec_acc:+.4f}) -> {p.name}",
          flush=True)
    return out


def mode_replay(cell: str, m: int, n_kernels: int, recorded_dir: Path,
                tasks_mode: str) -> dict:
    tag = f"{cell}_m{m}_{tasks_mode}"
    return replay_cell(cell, m, n_kernels, recorded_dir, tasks_mode, tag)


def mode_dry() -> dict:
    return replay_cell("har_o0_s0", 400, 600, DRY_RECORDED, "all",
                       "dry_har_o0_s0_m400_all")


# --------------------------------------------------------------------------- #
# footprint: record-level footprint of the candidate rule amendments (N5B-FOOT)
# --------------------------------------------------------------------------- #
FLOORS_A = (("6e-7", 10.0 * 2.0 ** -24), ("1e-6", 1.0e-6), ("1e-5", 1.0e-5))
N4_D = 40_001                                    # d = M + 1 at M = 40 000


def _n4_edge_rows(entries: list[dict]) -> dict[tuple[str, int], int]:
    """Cumulative fit rows at every (cell, task) of the N4 edge picks.

    Prefers the validated ``scan_edges.json`` (mode scan: split-cache-derived
    n rows, complete for the finished N4 tree); if it is absent or misses a
    key, every n row is recomputed from the split cache exactly as mode_scan
    does (``split.json``, with the label route for cache dirs that predate
    it).  Read-only either way.  Returns ``{(cell, task): n}``.
    """
    sp = OUT_DIR / "scan_edges.json"
    if sp.is_file():
        have = {(e["cell"], int(e["task"])): int(e["n_rows"])
                for e in json.loads(sp.read_text())["edges"]
                if e.get("exp") == "n4"}
        if all((e["cell"], e["task"]) in have for e in entries):
            return {(e["cell"], e["task"]): have[(e["cell"], e["task"])]
                    for e in entries}
    from src.tscil_data import load_dataset as _load

    by_ds: dict[str, list[dict]] = {}
    for e in entries:
        by_ds.setdefault(e["dataset"], []).append(e)
    out: dict[tuple[str, int], int] = {}
    for ds, items in sorted(by_ds.items()):
        y_cache = None
        for e in items:
            ns = n_rows_per_task(ds, e["order"], e["seed"])
            if ns is None:                       # cache dir predates split.json
                if y_cache is None:
                    X_tr, y_tr, X_te, y_te = _load(ds)
                    y_cache = [y_tr, y_te, X_tr, X_te]
                ns = n_rows_per_task_from_data(ds, e["order"], e["seed"],
                                               y_cache[0], y_cache[1])
            out[(e["cell"], e["task"])] = int(ns[e["task"]])
        y_cache = None
        print(f"[n5b] n4 split rows (recomputed): {ds} done", flush=True)
    return out


def mode_footprint() -> dict:
    """Rule A / rule B inadmissibility of every recorded CHOSEN point.

    Rule A (round-off floor): a grid point is inadmissible if
    ``RSS(lambda)/||Y||_F^2 < floor``, EXCEPT on the zero-identity rss0 path
    where RSS is analytic.  ``||Y||_F^2`` is not stored; it equals ``n``
    exactly (0/1 one-hot targets, asserted in ``src.n5_primal.add_task``), so
    the ratio is the stored ``rss/n``.  All three floors (10*2^-24 ~ 6e-7,
    1e-6, 1e-5) are reported.

    Rule B (band): the low grid edge (idx 0) is inadmissible iff ``n/d`` is in
    [0.8, 1.25] with ``d = M + 1`` (the stored eigensystem size).

    Chosen-point records only -- no curves, no model runs: where a pick is
    inadmissible it would move, and the new pick is unknown without the
    deferred replay.
    """
    n5_runs = n5_skipped = n5_tasks = 0
    runs_by_M: dict[int, int] = {}
    paths: dict[str, int] = {}
    flag_a: dict[str, list] = {name: [] for name, _ in FLOORS_A}
    by_a: dict[str, dict[str, int]] = {name: {} for name, _ in FLOORS_A}
    flag_b: list[dict] = []
    by_b: dict[str, int] = {}
    zi_below = 0            # zero-identity picks below the tightest floor (exempt)
    x9_ratios: list[float] = []

    for mdir in sorted(N5_ROOT.glob("m*")):
        M = int(mdir.name[1:])
        for mp in sorted(mdir.glob("*/metrics.json")):
            m = load_metrics(mp)
            if m.get("status") != "ok" or m.get("solver") != "primal":
                n5_skipped += 1
                continue
            assert int(m["m"]) == M
            cell, ds = mp.parent.name, m["dataset"]
            fa = float(m["rules"]["R3"]["final_acc"])
            T = len(m["gcv_diags"])
            n5_runs += 1
            runs_by_M[M] = runs_by_M.get(M, 0) + 1
            n5_tasks += T
            for t, g in enumerate(m["gcv_diags"]):
                n, d = int(g["n"]), int(g["eigenvalues"])
                assert d == M + 1, (cell, t, d, M)   # "eigenvalues" = eig size
                path = str(g["rss0_mode"])
                idx = int(g["lambda_idx"])
                ratio = float(g["rss"]) / float(n)   # ||Y||_F^2 = n (one-hot)
                paths[path] = paths.get(path, 0) + 1
                base = {
                    "cell": cell, "dataset": ds, "M": M, "task": t,
                    "final_task": t == T - 1, "lambda_idx": idx,
                    "lambda": float(g["lambda"]), "n": n, "d": d,
                    "n_over_d": n / d, "path": path,
                    "rss_over_yty": ratio, "gcv_min": float(g["gcv_min"]),
                    "final_acc": fa,
                }
                if path == "zero-identity":
                    if ratio < FLOORS_A[0][1]:
                        zi_below += 1               # exempt: RSS analytic there
                    continue
                x9_ratios.append(ratio)
                for name, floor in FLOORS_A:
                    if ratio < floor:
                        flag_a[name].append({**base, "floor": floor})
                        k = f"m{M}/{ds}"
                        by_a[name][k] = by_a[name].get(k, 0) + 1
                if idx == 0 and BAND[0] <= n / d <= BAND[1]:
                    flag_b.append({**base})
                    k = f"m{M}/{ds}"
                    by_b[k] = by_b.get(k, 0) + 1

    x9_ratios.sort()
    tight, wide = FLOORS_A[0][1], FLOORS_A[-1][1]
    max_flagged = max((r for r in x9_ratios if r < tight), default=None)
    min_free = min((r for r in x9_ratios if r >= wide), default=None)

    def _m15000_cells(flagged: list[dict]) -> dict:
        cells: dict[str, dict] = {}
        for e in flagged:
            if e["M"] != 15000:
                continue
            c = cells.setdefault(e["cell"], {"tasks": [], "final_task_hit":
                                             False})
            c["tasks"].append(e["task"])
            c["final_task_hit"] = c["final_task_hit"] or e["final_task"]
        return {k: {"tasks": sorted(v["tasks"]),
                    "final_task_hit": v["final_task_hit"]}
                for k, v in sorted(cells.items())}

    m15 = {f"A@{name}": _m15000_cells(flag_a[name]) for name, _ in FLOORS_A}
    m15["B"] = _m15000_cells(flag_b)

    # ---- N4 M=40000: chosen lambdas are stored, chosen-point RSS is not --- #
    n4_runs, n4_edges = 0, []
    for mp in sorted(N4_ROOT.glob("*/metrics.json")):
        m = load_metrics(mp)
        if m.get("status") != "ok":
            continue
        br = m["branches"]["B-R"]
        assert int(br["m"]) == 40000, (mp, br["m"])
        n4_runs += 1
        for t, lam in enumerate(br["lambdas"]):
            lam = float(lam)
            if not (lam <= 1.0001 * EDGE_LO or lam >= 0.9999 * EDGE_HI):
                continue
            n4_edges.append({
                "cell": mp.parent.name, "dataset": m["dataset"],
                "order": m["order"], "seed": m["seed"], "task": t,
                "lambda_idx": (0 if lam <= 1.0001 * EDGE_LO else 40),
            })
    rows = _n4_edge_rows(n4_edges)
    n4_low = [e for e in n4_edges if e["lambda_idx"] == 0]
    n4_by_ds: dict[str, int] = {}
    for e in n4_low:
        n4_by_ds[e["dataset"]] = n4_by_ds.get(e["dataset"], 0) + 1
    n4_b, n4_max_nd = [], 0.0
    for e in n4_low:
        n = rows[(e["cell"], e["task"])]
        nd = n / N4_D
        n4_max_nd = max(n4_max_nd, nd)
        if BAND[0] <= nd <= BAND[1]:
            n4_b.append({**e, "n": n, "d": N4_D, "n_over_d": nd})

    out = {
        "rules": {
            "A": "grid point inadmissible if RSS(lambda)/||Y||_F^2 < floor, "
                 "EXCEPT on the zero-identity rss0 path (RSS analytic there); "
                 "floors 10*2^-24 (~6e-7), 1e-6, 1e-5",
            "B": f"low grid edge (idx 0) inadmissible iff n/d in "
                 f"[{BAND[0]}, {BAND[1]}] (d = M + 1)",
        },
        "yty_note": "||Y||_F^2 is not stored; it equals n exactly (0/1 one-hot "
                    "targets, asserted in src/n5_primal.add_task), so A's "
                    "ratio is the stored rss/n",
        "n5": {
            "runs": n5_runs, "runs_skipped": n5_skipped, "tasks": n5_tasks,
            "runs_by_M": {f"m{k}": v for k, v in sorted(runs_by_M.items())},
            "rss0_paths": paths,
            "zero_identity_below_tightest_floor_exempt": zi_below,
            "A": {name: {
                "floor": floor, "n_tasks": len(flag_a[name]),
                "by_M_dataset": dict(sorted(by_a[name].items())),
                "tasks": flag_a[name],
            } for name, floor in FLOORS_A},
            "A_floor_gap": {
                "max_flagged_x9_ratio": max_flagged,
                "min_unflagged_x9_ratio": min_free,
                "note": "the three floors coincide iff no x9-stable ratio "
                        "lies in [6e-7, 1e-5)",
            },
            "B": {"n_tasks": len(flag_b),
                  "by_M_dataset": dict(sorted(by_b.items())),
                  "tasks": flag_b},
        },
        "n4": {
            "runs": n4_runs, "M": 40000, "d": N4_D,
            "low_edge_picks": {"n": len(n4_low), "by_dataset": n4_by_ds,
                               "high_edge_picks": len(n4_edges) - len(n4_low)},
            "max_n_over_d_at_low_edge": n4_max_nd,
            "A": {
                "evaluable_from_records": False,
                "rss_stored_in_records": False,
                "yty_available": "yes (= n, one-hot invariant; n rows via "
                                  "the split cache)",
                "path_n4_used": "dual difference form at every task "
                                 "(src/x25_heads.gcv_curves_gv: rss0 = "
                                 "max(n - sum Gv^2, 0)); N4's code has no "
                                 "zero-identity path, so A's exemption never "
                                 "applies",
                "at_risk_tasks": len(n4_low), "at_risk_by_dataset": n4_by_ds,
                "verdict": "can bind on N4's path (exemption never applies "
                           "there) but is NOT decidable from records: the "
                           "chosen-point RSS is absent. At-risk set = the "
                           "low-edge picks, where the interpolating residual "
                           "is round-off-dominated; interior picks lie far "
                           "above the floor in every N5 analogue but are "
                           "equally unverifiable. Needs the deferred replay "
                           "or a scoping amendment before PREREG_N5b (spec "
                           "Phase 2: N4 choices must stay unchanged).",
            },
            "B": {"evaluable_from_records": True,
                  "n_tasks_inadmissible": len(n4_b), "tasks": n4_b,
                  "verdict": f"cannot bind: max n/d at the low edge is "
                             f"{n4_max_nd:.4f}; no N4 task in band"},
        },
        "m15000_rerun_cells": m15,
        "note": "if a pick is inadmissible it would move; the new pick is "
                "unknown without per-lambda curves (deferred replay). The "
                "ridge state is lambda-independent, so A_T moves only on "
                "final-task hits; intermediate hits move that step's scores "
                "(avg_inc_acc), not the final head.",
    }
    p = out_json("footprint.json", out)
    print(f"[n5b] footprint: N5 {n5_tasks} tasks in {n5_runs} runs "
          f"({n5_skipped} skipped); N4 {n4_runs} runs, low-edge picks "
          f"{len(n4_low)}", flush=True)
    for name, _ in FLOORS_A:
        print(f"[n5b]   A@{name}: {len(flag_a[name])} tasks "
              f"{dict(sorted(by_a[name].items()))}; m15000 cells "
              f"{len(m15[f'A@{name}'])}", flush=True)
    print(f"[n5b]   B: {len(flag_b)} tasks {dict(sorted(by_b.items()))}; "
          f"m15000 cells {len(m15['B'])}; N4 inadmissible {len(n4_b)} "
          f"(max n/d {n4_max_nd:.4f})", flush=True)
    print(f"[n5b]   floor gap: max flagged {max_flagged:.3g}, min unflagged "
          f"{min_free:.3g}; zero-identity exempt below tightest floor: "
          f"{zi_below}", flush=True)
    print(f"[n5b]   -> {p.name}", flush=True)
    return out


# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", required=True,
                    choices=("scan", "records", "replay", "dry", "footprint"))
    ap.add_argument("--cell", default="wisdm_o0_s1")
    ap.add_argument("--m", type=int, default=15000)
    ap.add_argument("--n-kernels", type=int, default=10000)
    ap.add_argument("--recorded-dir", default=None,
                    help="recorded run dir (default "
                         "results/raw_n5_prereg/m<M>/<cell>)")
    ap.add_argument("--tasks", default="all", choices=("all", "last"))
    args = ap.parse_args(argv)

    if args.mode == "scan":
        mode_scan()
    elif args.mode == "records":
        mode_records()
    elif args.mode == "dry":
        mode_dry()
    elif args.mode == "footprint":
        mode_footprint()
    else:
        recorded = Path(args.recorded_dir) if args.recorded_dir else \
            N5_ROOT / f"m{args.m}" / args.cell
        assert recorded.is_dir(), recorded
        mode_replay(args.cell, args.m, args.n_kernels, recorded, args.tasks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
