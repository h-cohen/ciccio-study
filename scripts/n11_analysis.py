"""N11a / N11c: main-width (M = 18,500) re-analysis of the frozen N10 runs.

Reads only ``results/raw_n10/m18500/<run>/scores.npz`` (per-task test scores of
branch G ``G_t*`` and branch R ``R_t*``) and the stored ``metrics.json``.
No run is re-executed and no test label is used for any choice: this is the
descriptive re-analysis of PREREG_N11.md (N11a fusion-weight sensitivity,
N11c per-class head diagnostic).

* N11a: re-fuse the final-task scores with the unchanged R3 rule
  ``f = w z(s_G) + (1 - w) z(s_R)`` for w = 0, 0.05, ..., 1.0; per-dataset
  means (25 runs) and the 5-dataset mean, 95 % CI = t (df = 4) over the five
  order-level means.  Sanity gate: w = 0.75 reproduces the stored N10 A_T of
  every run within 0.01 pt.
* N11c: per-class final accuracy (class = original label) of G-only (w = 1),
  R-only (w = 0) and fused (w = 0.75), averaged over the 25 runs per dataset,
  plus the threshold lists of PREREG_N11 and ``paper/fig_perclass.pdf``.

    uv run python scripts/n11_analysis.py
    uv run python scripts/n11_analysis.py --figure-only

The figure is drawn at 7.2 in wide with 9.5 pt text; included at
``width=0.85\\textwidth`` it is shrunk by ~0.79, so every tick/axis label
prints at ~7.5 pt on the page (>= 7 pt).

Outputs: ``experiments/reports/n11_wsens.md``, ``n11_wsens.csv``,
``n11_wsens_runs.csv``, ``n11_perclass.md`` and ``paper/fig_perclass.pdf``
(``--figure-only`` rewrites only the PDF).
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import featcache  # noqa: E402
from src import n2_method as n2  # noqa: E402
from src import x26_rules as rules  # noqa: E402

DATA = ROOT / "results" / "raw_n10" / "m18500"
REPORTS = ROOT / "experiments" / "reports"
FIG = ROOT / "paper" / "fig_perclass.pdf"

DATASETS = ("har", "uwave", "dailysports", "wisdm", "grabmyo")
ORDERS = SEEDS = tuple(range(5))
W_GRID = tuple(round(0.05 * i, 2) for i in range(21))
W_REF, TOL = 0.75, 0.01
T_CRIT_DF4 = 2.7764451051977987
LABELS = dict(zip(DATASETS, ("HAR", "UWave", "DailySports", "WISDM", "GrabMyo")),
              five="5-dataset mean")
HEADER = ("N11 main-width (M = 18,500) re-analysis of the frozen N10 test "
          "scores — descriptive, test data never used for any choice.")


def rid(dataset: str, order: int, seed: int) -> str:
    return f"{dataset}_o{int(order)}_s{int(seed)}"


def load_run(dataset: str, order: int, seed: int, y_tst: np.ndarray) -> dict:
    """Stored G/R scores, seen-class steps and per-task test rows of one run."""
    d = DATA / rid(dataset, order, seed)
    z = np.load(d / "scores.npz")
    _order, tasks = n2.dataset_tasks(dataset, order)
    T = len(tasks)
    return {
        "G": [z[f"G_t{t}"].astype(np.float64) for t in range(T)],
        "R": [z[f"R_t{t}"].astype(np.float64) for t in range(T)],
        "seen": [np.sort(np.asarray(sum(tasks[:t + 1], []), np.int64))
                 for t in range(T)],
        "test_idx": [np.flatnonzero(np.isin(y_tst, t)) for t in tasks],
        "y": y_tst, "tasks": tasks,
    }


def a_t(run: dict, w: float) -> float:
    """TSCIL A_T of the unchanged R3 fusion at weight ``w``."""
    preds = rules.rule_predictions("R3", run["G"], run["R"], run["seen"],
                                   w=float(w))
    return float(rules.summarize(preds, run["seen"], run["test_idx"],
                                 run["y"])["final_acc"])


def final_pred(run: dict, w: float) -> np.ndarray:
    """Class ids predicted at the final task step (R3 at weight ``w``)."""
    S = rules.fuse("R3", run["G"][-1], run["R"][-1], w=float(w))
    return run["seen"][-1][np.argmax(S, axis=1)]


def ci95(order_means) -> tuple[float, float, float]:
    """Mean and t-based 95 % CI over the five order-level means (df = 4)."""
    om = np.asarray(order_means, dtype=np.float64)
    m = float(om.mean())
    half = T_CRIT_DF4 * float(om.std(ddof=1)) / np.sqrt(om.size)
    return m, m - half, m + half


def order_means(vals: dict, dataset: str) -> list[float]:
    return [float(np.mean([vals[(dataset, o, s)] for s in SEEDS]))
            for o in ORDERS]


def five_order_means(vals: dict) -> list[float]:
    runs = {d: order_means(vals, d) for d in DATASETS}
    return [float(np.mean([runs[d][o] for d in DATASETS])) for o in ORDERS]


def md_table(head: list, rows: list) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(str(c) for c in r) + " |"
                        for r in rows])


def write_wsens(rep: dict) -> None:
    ds = list(DATASETS)
    pw, ciw = rep["A_per_dataset_mean"], rep["A_per_dataset_ci"]
    fw, fci = rep["A_five_mean"], rep["A_five_ci"]
    s = rep["sanity"]
    tab = md_table(
        ["w"] + [LABELS[d] for d in ds] + ["5-mean"],
        [[f"{w:.2f}"] + [f"{pw[d][f'{w:.2f}']:.2f}" for d in ds]
         + [f"{fw[f'{w:.2f}']:.2f}" + (" *" if abs(w - W_REF) < 1e-12 else "")]
         for w in W_GRID])
    cit = md_table(
        ["w"] + [LABELS[d] for d in ds] + ["5-mean"],
        [[f"{w:.2f}"] + ["[" + f"{ciw[d][f'{w:.2f}'][1]:.2f}, "
                         f"{ciw[d][f'{w:.2f}'][2]:.2f}]" for d in ds]
         + ["[" + f"{fci[f'{w:.2f}'][0]:.2f}, {fci[f'{w:.2f}'][1]:.2f}]"]
         for w in W_GRID])
    arg = rep["A_argmax_w"]
    def curve(d):
        return fw if d == "five" else pw[d]

    best = "\n".join(
        f"- {LABELS[d]}: argmax w = {arg[d]:.2f}; mean A_T at w=0.75 = "
        f"{curve(d)['0.75']:.2f}, at the argmax = "
        f"{curve(d)[f'{arg[d]:.2f}']:.2f} "
        f"(delta {curve(d)[f'{arg[d]:.2f}'] - curve(d)['0.75']:+.2f} pt)"
        for d in ds + ["five"])
    s_tab = md_table(["check", "w", "max abs diff (pt)", "runs > 0.01 pt"],
                     [[s["rule"], f"{s['w']:g}", f"{s['max_abs_diff']:.2e}",
                       s["n_fail"]]])
    doc = f"""{HEADER}

Pre-registration: `PREREG_N11.md`. Inputs: all 125 stored N10 runs
(`results/raw_n10/m18500`, M = 18,500, R3, w = 0.75). The fusion and the TSCIL
`A_T` metric are the unchanged code of `src/x26_rules.py`. Generated
{rep['generated']}.

## Sanity — w = 0.75 must reproduce the N10 A_T per run

{s_tab}

**Sanity: {'PASS' if s['n_fail'] == 0 else 'FAIL'}** — 125/125 runs within
0.01 pt of the stored `metrics.json` value.

## N11a — fusion-weight sensitivity (R3 z-fusion, M = 18,500)

Mean `A_T` per dataset (25 runs) and the 5-dataset mean (mean over datasets per
order, then over the five order means); `*` = the frozen operating point
w = 0.75, which the paper keeps whatever the curve shows.

{tab}

95 % CI (t, df = 4, over the five order-level means):

{cit}

{best}

## Notes

- Descriptive analysis of the frozen method; no parameter is selected from
  these curves and the paper's w stays 0.75.
- Per-run values: `n11_wsens_runs.csv`; per-cell means/CIs:
  `n11_wsens.csv`; per-class diagnostic: `n11_perclass.md`.
"""
    (REPORTS / "n11_wsens.md").write_text(doc)


def write_wsens_csv(rep: dict) -> None:
    with open(REPORTS / "n11_wsens.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["dataset", "w", "mean_A_T", "sd_runs", "ci_lo", "ci_hi",
                     "n_runs"])
        for d in list(DATASETS) + ["five"]:
            for w in W_GRID:
                key = f"{w:.2f}"
                if d != "five":
                    vals = [rep["A_at_per_run"][rid(*k)][key]
                            for k in sorted(rep["runs"]) if k[0] == d]
                    sd = float(np.std(vals, ddof=1))
                    m, lo, hi = rep["A_per_dataset_ci"][d][key]
                else:
                    sd = float(np.std(rep["A_five_order"][key], ddof=1))
                    m = rep["A_five_mean"][key]
                    lo, hi = rep["A_five_ci"][key]
                wr.writerow([d, key, f"{m:.6f}", f"{sd:.6f}", f"{lo:.6f}",
                             f"{hi:.6f}", 25 if d != "five" else 5])
    with open(REPORTS / "n11_wsens_runs.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["dataset", "order", "seed"] + [f"{w:.2f}" for w in W_GRID])
        for d, o, s in sorted(rep["runs"]):
            wr.writerow([d, o, s] + [f"{rep['A_at_per_run'][rid(d, o, s)][f'{w:.2f}']:.6f}"
                                     for w in W_GRID])


def per_class_tables(runs: dict, n_classes_of: dict) -> tuple[dict, dict]:
    """Mean per-class final accuracy of G / R / fused over the 25 runs."""
    acc = {}
    for d in DATASETS:
        n_c = n_classes_of[d]
        per = {name: np.full((25, n_c), np.nan) for name in ("G", "R", "F")}
        i = 0
        for o in ORDERS:
            for s in SEEDS:
                run = runs[(d, o, s)]
                y = run["y"]
                pred = {"G": final_pred(run, 1.0), "R": final_pred(run, 0.0),
                        "F": final_pred(run, W_REF)}
                for name, p in pred.items():
                    for c in range(n_c):
                        m = y == c
                        if m.any():
                            per[name][i, c] = float(np.mean(p[m] == c) * 100.0)
                i += 1
        acc[d] = {name: np.nanmean(per[name], axis=0) for name in per}
        # the test split is seed-independent (all official test rows)
        acc[d]["n_rows"] = np.array([int(np.sum(runs[(d, 0, 0)]["y"] == c))
                                     for c in range(n_c)])
    return acc


def write_perclass(acc: dict, generated: str) -> None:
    ds = list(DATASETS)
    lists = []
    for d in ds:
        a = acc[d]
        g, r, f = a["G"], a["R"], a["F"]
        tab = md_table(
            ["class", "test rows", "G-only (w=1)", "R-only (w=0)", "fused (w=0.75)"],
            [[c, a["n_rows"][c], f"{g[c]:.1f}", f"{r[c]:.1f}", f"{f[c]:.1f}"]
             for c in range(g.size)])
        gb = [int(c) for c in np.flatnonzero(g - r >= 5.0)]
        rb = [int(c) for c in np.flatnonzero(r - g >= 5.0)]
        fb = [int(c) for c in np.flatnonzero(np.maximum(g, r) - f >= 2.0)]
        def fmt(x):
            return ", ".join(str(c) for c in x) if x else "—"
        lists.append(
            f"### {LABELS[d]}\n\n"
            f"- G beats R by >= 5 pt: {fmt(gb)}\n"
            f"- R beats G by >= 5 pt: {fmt(rb)}\n"
            f"- fused below the better head by >= 2 pt: {fmt(fb)}\n\n" + tab)
    doc = f"""{HEADER}

N11c per-class head diagnostic from the stored final-task scores of the 125
N10 runs (M = 18,500), averaged over the 25 runs of each dataset. Class
identity is the original label; accuracy is on the official test rows of that
class at the final task step. G-only = R3 at w = 1, R-only = R3 at w = 0,
fused = R3 at w = 0.75. Descriptive, no decision rule. Generated {generated}.
Figure: `paper/fig_perclass.pdf` (one panel per dataset).

""" + "\n\n".join(lists) + "\n"
    (REPORTS / "n11_perclass.md").write_text(doc)


def make_figure(acc: dict, font_scale: float = 1.0) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ``font_scale`` only resizes text/labels (layout unchanged).  The figure is
    # included as ``width=0.85\textwidth`` (414.6 pt), while the PDF's natural
    # width is ~7.2 in, so LaTeX shrinks it by ~0.78: every size below is set
    # so that the on-page size stays >= 7 pt after that shrink (9.5 pt -> ~7.4 pt).
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "DejaVu Sans", "font.size": 9.5 * font_scale,
        "axes.titlesize": 9.5 * font_scale, "axes.labelsize": 9.5 * font_scale,
        "xtick.labelsize": 9.5 * font_scale, "ytick.labelsize": 9.5 * font_scale,
        "legend.fontsize": 9.5 * font_scale,
    })
    # 3 x 2 grid: class labels are rotated 90 deg at >= 7 pt on the page, so the
    # 18 class labels of DailySports/WISDM still fit without thinning.
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 5.6))
    axes = axes.ravel()
    width = 0.27
    for ax, d in zip(axes, DATASETS):
        a = acc[d]
        n = a["G"].size
        x = np.arange(n)
        ax.bar(x - width, a["G"], width, label="G-only", color="#1f77b4")
        ax.bar(x, a["R"], width, label="R-only", color="#ff7f0e")
        ax.bar(x + width, a["F"], width, label="fused", color="#2ca02c")
        ax.set_title(LABELS[d])
        ax.set_xlabel("class label")
        ax.set_ylim(0, 100)
        ax.set_xticks(x)
        ax.set_xticklabels([str(c) for c in range(n)], rotation=90)
        ax.grid(axis="y", lw=0.3, alpha=0.4)
    for i in (0, 2, 4):
        axes[i].set_ylabel("per-class accuracy (%)")
    for ax in axes[len(DATASETS):]:
        ax.axis("off")
    h, lab = axes[0].get_legend_handles_labels()
    axes[len(DATASETS)].legend(h, lab, loc="center", frameon=False)
    fig.tight_layout(pad=0.4, w_pad=0.6, h_pad=0.6)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, format="pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--figure-only", action="store_true",
                    help="redraw paper/fig_perclass.pdf only (no reports/CSV)")
    ap.add_argument("--fig-font-scale", type=float, default=1.0,
                    help="uniform font scale of the per-class figure (default 1.0)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    recs = {}
    for d in DATASETS:
        for o in ORDERS:
            for s in SEEDS:
                p = DATA / rid(d, o, s) / "metrics.json"
                recs[(d, o, s)] = json.loads(p.read_text())
    assert len(recs) == 125, len(recs)

    # the official test split is the same for every seed (all test rows)
    y_tst = {d: np.asarray(featcache.dev_split(d, 0, dry=False)["y_tst"],
                          dtype=np.int64) for d in DATASETS}
    runs = {k: load_run(*k, y_tst[k[0]]) for k in sorted(recs)}

    if args.figure_only:
        n_classes = {d: int(recs[(d, 0, 0)]["n_classes"]) for d in DATASETS}
        acc = per_class_tables(runs, n_classes)
        make_figure(acc, args.fig_font_scale)
        print(f"[n11c] wrote {FIG.relative_to(ROOT)} only, "
              f"font scale {args.fig_font_scale} ({time.perf_counter() - t0:.1f}s)",
              flush=True)
        return 0

    a_run = {(k, w): a_t(runs[k], w) for k in runs for w in W_GRID}
    stored = {k: float(recs[k]["rules"]["R3"]["final_acc"]) for k in runs}
    diffs = {k: abs(stored[k] - a_run[(k, W_REF)]) for k in runs}
    bad = {k: v for k, v in diffs.items() if v > TOL}
    sanity = {"rule": "R3", "w": W_REF,
              "max_abs_diff": float(max(diffs.values())), "n_fail": len(bad),
              "fails": {rid(*k): v for k, v in bad.items()}}
    if bad:
        print(f"[n11a] SANITY FAIL {len(bad)} runs > {TOL} pt: "
              + ", ".join(f"{rid(*k)}={v:.4f}" for k, v in bad.items()),
              flush=True)
        return 1
    print(f"[n11a] sanity PASS: max |diff| = {sanity['max_abs_diff']:.2e} pt "
          f"over 125 runs", flush=True)

    per_ds, per_ds_ci = {}, {}
    for d in DATASETS:
        per_ds[d], per_ds_ci[d] = {}, {}
        for w in W_GRID:
            key = f"{w:.2f}"
            vals = {(d, o, s): a_run[((d, o, s), w)] for o in ORDERS for s in SEEDS}
            per_ds[d][key] = float(np.mean(list(vals.values())))
            per_ds_ci[d][key] = ci95(order_means(vals, d))
    five_order, five_ci, five_mean = {}, {}, {}
    for w in W_GRID:
        key = f"{w:.2f}"
        vals = {k: a_run[(k, w)] for k in runs}
        om = five_order_means(vals)
        m, lo, hi = ci95(om)
        five_order[key] = om
        five_mean[key], five_ci[key] = m, (lo, hi)
    argmax = {}
    for d in DATASETS:
        argmax[d] = W_GRID[int(np.argmax([per_ds[d][f'{w:.2f}'] for w in W_GRID]))]
    argmax["five"] = W_GRID[int(np.argmax([five_mean[f'{w:.2f}'] for w in W_GRID]))]

    rep = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "sanity": sanity,
           "A_at_per_run": {rid(*k): {f"{w:.2f}": a_run[(k, w)] for w in W_GRID}
                            for k in sorted(runs)},
           "A_per_dataset_mean": per_ds, "A_per_dataset_ci": per_ds_ci,
           "A_five_mean": five_mean, "A_five_ci": {k: list(v) for k, v in five_ci.items()},
           "A_five_order": five_order, "A_argmax_w": argmax, "runs": sorted(runs)}
    write_wsens(rep)
    write_wsens_csv(rep)

    n_classes = {d: int(recs[(d, 0, 0)]["n_classes"]) for d in DATASETS}
    acc = per_class_tables(runs, n_classes)
    write_perclass(acc, rep["generated"])
    make_figure(acc)
    print(f"[n11ac] wrote n11_wsens.md/.csv, n11_perclass.md, "
          f"paper/fig_perclass.pdf ({time.perf_counter() - t0:.1f}s)",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
