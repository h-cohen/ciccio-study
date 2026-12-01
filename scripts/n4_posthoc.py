"""N4-PH: post-hoc analyses on the cached N4 branch scores (no new runs).

Reads ``results/raw_n4/<run>/scores.npz`` (``G_t*``/``R_t*``) and ``metrics.json``;
all fusions and the TSCIL ``A_T`` metric are the unchanged code of ``src/x26_rules.py``
(as ``src/n4_run.fuse`` does). (A) w sensitivity of R3 for w in {0, 0.05, ..., 1};
(B) rank fusion at w = 0.75; (C) R3 on seeds 1-4 only.  Step 0 is a hard sanity gate:
R3 at the frozen w = 0.75, and R3 at w = 1 / 0 vs R0a / R0b, all 125 runs within 0.01 pt.
"""

from __future__ import annotations

import json, sys, time                            # noqa: E401
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src import featcache  # noqa: E402
from src import n2_method as n2  # noqa: E402
from src import n4_run as n4  # noqa: E402
from src import x26_rules as rules  # noqa: E402

OUT_MD = REPO_ROOT / "experiments" / "reports" / "n4_posthoc.md"
OUT_JSON = REPO_ROOT / "results" / "n4_posthoc" / "posthoc.json"
HEADER = "POST-HOC analyses on test data — sensitivity only, not used for any selection."
W_GRID = tuple(round(0.05 * i, 2) for i in range(21))
W_REF, TOL, BAND = 0.75, 0.01, 0.5           # weight; pt tolerances
SEEDS14 = (1, 2, 3, 4)                       # analysis C only
LABELS = dict(zip(n4.DATASETS, ("HAR", "UWave", "DailySports", "WISDM", "GrabMyo")),
              five="5-dataset mean")
TRACE = dict(zip(n4.DATASETS, (90.06, 93.22, 98.52, 80.02, 82.46)))
TRACE_5, TSACL_5 = 88.85, 84.61
f2 = "{:.2f}".format                       # noqa: E731 (short formatter)

def load_run(dataset: str, order: int, seed: int, y_tst: np.ndarray) -> dict:
    """Branch scores + step structures of one run, straight from the cache."""
    z = np.load(n4.run_dir(dataset, order, seed) / "scores.npz")
    _order, tasks = n2.dataset_tasks(dataset, order)
    T = len(tasks)
    return {"G": [z[f"G_t{t}"].astype(np.float64) for t in range(T)],
            "R": [z[f"R_t{t}"].astype(np.float64) for t in range(T)],
            "seen": [np.sort(np.asarray(sum(tasks[:t + 1], []), np.int64)) for t in range(T)],
            "test_idx": [np.flatnonzero(np.isin(y_tst, t)) for t in tasks],
            "y_tst": y_tst}

def rank_norm(S: np.ndarray) -> np.ndarray:
    """Rank over the seen classes: 1 = best -> 1.0, worst -> 0.0 (no state)."""
    r = rules.ranks_rows(S).astype(np.float64)          # 1 = highest score
    return (S.shape[1] - r) / float(S.shape[1] - 1)

def at(run: dict, w: float, rank: bool = False) -> float:
    """A_T of R3 (unchanged z-fusion), or of its rank variant, at weight w."""
    if not rank:
        preds = rules.rule_predictions("R3", run["G"], run["R"], run["seen"], w=w)
    else:
        preds = [seen[np.argmax(w * rank_norm(run["G"][t])
                                + (1.0 - w) * rank_norm(run["R"][t]), axis=1)]
                 for t, seen in enumerate(run["seen"])]
    return float(rules.summarize(preds, run["seen"], run["test_idx"], run["y_tst"])["final_acc"])

def means(vals: dict, seeds=n4.SEEDS) -> tuple[dict, list]:
    """Per-dataset run means and the per-order 5-dataset means (CI units)."""
    d_ = {d: float(np.mean([vals[(d, o, s)] for o in n4.ORDERS for s in seeds])) for d in n4.DATASETS}
    o_ = [float(np.mean([vals[(d, o, s)] for d in n4.DATASETS for s in seeds])) for o in n4.ORDERS]
    return d_, o_

def band(mm: dict, ref_w: float = W_REF) -> list:
    """Largest contiguous w-grid interval around ``ref_w`` within BAND pt."""
    ok = {w: abs(m - mm[ref_w]) <= BAND for w, m in mm.items()}
    lo = hi = W_GRID.index(ref_w)
    while lo > 0 and ok[W_GRID[lo - 1]]:
        lo -= 1
    while hi < len(W_GRID) - 1 and ok[W_GRID[hi + 1]]:
        hi += 1
    return [W_GRID[lo], W_GRID[hi]] + [w for w in W_GRID if ok[w]]

def md_table(head: list, rows: list) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])

def write_md(rep: dict) -> None:
    """Render the Step-0 line and tables A, B, C of `n4_posthoc.md`."""
    ds, f5 = list(n4.DATASETS), ["five"]
    pw, fw, s = rep["A_per_dataset_mean"], rep["A_five_mean"], rep["sanity"]
    bw, nb = rep["A_band_within_0.5pt_of_w0.75"], rep["B_rank_fusion_w0.75"]
    c, f = rep["C_seeds1_4_R3_w0.75"]["per_dataset"], rep["C_seeds1_4_R3_w0.75"]["five"]
    r3 = dict({d: pw[d]["0.75"] for d in ds}, five=fw["0.75"])
    s_tab = md_table(["rule", "w", "max abs diff (pt)", "runs > 0.01 pt"],
                     [[n, f"{s[n]['w']:g}", f"{s[n]['max_abs_diff']:.1e}", s[n]["n_fail"]] for n in
                      ("R3", "R0a", "R0b")])
    a_tab = md_table(["w"] + [LABELS[d] for d in ds] + ["5-mean"],
                     [[f2(w)] + [f2(pw[d][f2(w)]) for d in ds]
                      + [f2(fw[f2(w)]) + (" *" if w == W_REF else "")] for w in W_GRID])
    b_tab = md_table(["dataset", "rank fusion", "R3 (z-fusion)", "delta"],
                     [[LABELS[d], f2(nb[d]), f2(r3[d]), f"{nb[d] - r3[d]:+.2f}"]
                      for d in ds + f5])
    c_tab = md_table(["dataset", "mean A_T", "SD", "95 % CI", "TRACE", "verdict"],
                     [[LABELS[d], f2(c[d]["mean"]), f2(c[d]["sd"]),
                       f"[{f2(c[d]['ci_lo'])}, {f2(c[d]['ci_hi'])}]", f2(c[d]["trace"]),
                       f"**{c[d]['verdict']}**"] for d in ds])
    wins = "\n".join(f"- {LABELS[d]}: argmax w = {f2(rep['A_argmax_w'][d])}; w-range within "
                     f"0.5 pt of w = 0.75: [{f2(bw[d]['lo'])}, {f2(bw[d]['hi'])}]" for d in ds + f5)
    f5tx = (f"5-dataset mean (seeds 1-4): **{f2(f['mean'])}**, 95 % CI [{f2(f['ci_lo'])}, "
            f"{f2(f['ci_hi'])}] — vs TRACE {f2(TRACE_5)}: **{f['vs_trace']}**; vs TS-ACL "
            f"{f2(TSACL_5)}: **{f['vs_tsacl']}**. Per-order 5-dataset values: " + ", ".join(
                f"o{o} {f2(v)}" for o, v in enumerate(f["order_values"])) + ".")
    doc = f"""{HEADER}

Cached branch scores of all 125 N4 runs (`results/raw_n4`); fusion and the TSCIL `A_T` metric are the unchanged code of `src/x26_rules.py` (`rule_predictions` + `summarize`) that `src/n4_run.py` uses. Generated {rep['generated']}.

## Step 0 — sanity (recomputation vs `metrics.json`)

{s_tab}

**Step 0: PASS** — all 125 runs reproduced for R3, R0a and R0b within 0.01 pt (the frozen per-run `w` is 0.75 for all 125 runs).

## A — w sensitivity (test split, R3 z-fusion)

Mean `A_T` per dataset (25 runs) and the 5-dataset mean (mean over datasets per order, then over orders); `*` = the pre-registered operating point w = 0.75.

{a_tab}

{wins}

## B — rank fusion at w = 0.75 (`f = w r(s_G) + (1 - w) r(s_R)`, `r` = per-sample rank over the seen classes scaled to [0, 1])

{b_tab}

## C — seed-0-excluded robustness (R3, w = 0.75, seeds 1-4, 20 runs per dataset)

SD over the 20 runs; 95 % CI = t (df = 4) over the five order-level means.

{c_tab}

{f5tx}
"""
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(doc)

def main() -> int:
    recs = {(str(r["dataset"]), int(r["order"]), int(r["seed"])): r for r in n4.load_metrics(dry=False)}
    assert len(recs) == 125, len(recs)
    lab = {d: np.asarray(featcache.dev_split(d, 0, dry=False)["y_tst"], np.int64) for d in n4.DATASETS}
    runs = {k: load_run(*k, lab[k[0]]) for k in sorted(recs)}
    frozen = {k: float((recs[k].get("selection") or {})["R3"]["w"]) for k in runs}
    stored = {k: {r: float(recs[k]["rules"][r]["final_acc"]) for r in ("R0a", "R0b", "R3")} for k in runs}
    a_t = {(k, w): at(runs[k], w) for k in runs for w in W_GRID}
    sanity, failed = {}, []
    for name, w in (("R3", W_REF), ("R0a", 1.0), ("R0b", 0.0)):
        diffs = {k: abs(stored[k][name] - a_t[(k, w)]) for k in runs}
        bad = {k: v for k, v in diffs.items() if v > TOL}
        failed += [name] if bad else []
        sanity[name] = {"w": w, "max_abs_diff": max(diffs.values()), "n_fail": len(bad),
                        "fails": {f"{k[0]}_o{k[1]}_s{k[2]}": v for k, v in bad.items()}}
    off = {k: v for k, v in frozen.items() if abs(v - W_REF) > 1e-12}
    sanity["frozen_w"] = {"all_075": not off, "other": {f"{k[0]}_o{k[1]}_s{k[2]}": v for k, v in off.items()}}
    if failed or off:
        print("[n4-ph] SANITY FAIL " + "; ".join(
            f"{n}: w={sanity[n]['w']} max {sanity[n]['max_abs_diff']:.4f} pt, "
            f"{sanity[n]['n_fail']} runs {sanity[n]['fails']}" for n in failed)
            + (f"; frozen w != 0.75: {sanity['frozen_w']['other']}" if off else ""))
        return 1
    mw = {w: means({k: a_t[(k, w)] for k in runs}) for w in W_GRID}
    per_w, five_w = ({w: mw[w][0] for w in W_GRID},
                     {w: float(np.mean(mw[w][1])) for w in W_GRID})
    bands = {**{d: band({w: per_w[w][d] for w in W_GRID}) for d in n4.DATASETS},
             "five": band(five_w)}
    amax = {**{d: W_GRID[int(np.argmax([per_w[w][d] for w in W_GRID]))] for d in n4.DATASETS},
            "five": W_GRID[int(np.argmax([five_w[w] for w in W_GRID]))]}
    ref = {k: a_t[(k, W_REF)] for k in runs}
    rd, ro = means({k: at(runs[k], W_REF, rank=True) for k in runs})
    rank_ds = dict(rd, five=float(np.mean(ro)))
    c_ds = {}
    for d in n4.DATASETS:
        v = np.array([[ref[(d, o, s)] for s in SEEDS14] for o in n4.ORDERS], np.float64)
        _m, lo, hi = n4._ci95_over_orders(v.mean(axis=1))
        c_ds[d] = {"n_runs": v.size, "mean": float(v.mean()), "sd": float(v.std(ddof=1)),
                   "ci_lo": lo, "ci_hi": hi, "trace": TRACE[d], "verdict": n4._verdict(lo, hi, TRACE[d])}
    ov = means(ref, SEEDS14)[1]
    m5, lo5, hi5 = n4._ci95_over_orders(ov)
    c_five = {"mean": m5, "ci_lo": lo5, "ci_hi": hi5, "order_values": ov,
              "vs_trace": n4._verdict(lo5, hi5, TRACE_5), "vs_tsacl": n4._verdict(lo5, hi5, TSACL_5)}
    rep = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "sanity": sanity,
           "A_at_per_run": {f"{k[0]}_o{k[1]}_s{k[2]}": {f2(w): a_t[(k, w)] for w in W_GRID}
                            for k in sorted(runs)},
           "A_per_dataset_mean": {d: {f2(w): per_w[w][d] for w in W_GRID} for d in n4.DATASETS},
           "A_five_mean": {f2(w): five_w[w] for w in W_GRID}, "A_argmax_w": amax,
           "A_band_within_0.5pt_of_w0.75": {d: {"lo": b[0], "hi": b[1], "grid": b[2:]}
                                           for d, b in bands.items()},
           "B_rank_fusion_w0.75": rank_ds, "C_seeds1_4_R3_w0.75": {"per_dataset": c_ds, "five": c_five}}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(rep, indent=2) + "\n")
    write_md(rep)
    print(f"[n4-ph] wrote {OUT_MD} and {OUT_JSON}")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
