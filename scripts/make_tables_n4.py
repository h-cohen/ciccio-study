"""Build ``paper/tab_n4.tex`` from the N4 confirmatory run records.

Reads only ``results/raw_n4/*/metrics.json`` (skipping ``dry`` runs) and writes one
LaTeX table with rows = the five TSCIL datasets plus the 5-dataset mean and
columns = R3 ``A_T`` mean +- SD, 95 % CI, TRACE [reported], verdict, R0a
(branch G only), R0b (branch R only) and retained MiB.

Definitions follow ``experiments/reports/n4_report.md``
(the pre-registered evaluation in ``PREREG_N4.md``):

* primary metric is ``rules.R3.final_acc`` (TSCIL ``A_T``, official test split);
* SD is the SD over the 25 runs per dataset (ddof = 1);
* 95 % CI = t (df = 4) over the 5 **order-level** means (each = mean of its 5 seeds);
* verdict is WIN if the CI lower bound > TRACE, TIE if the CI contains TRACE,
  LOSS otherwise;
* the 5-dataset mean is the mean over the five per-dataset order-level means for
  each order, with SD/CI taken over those five order-level values;
* R0a / R0b are the branch-only rules ``rules.R0a`` / ``rules.R0b`` (means over the
  same 25 runs); retained MiB is ``rules.R3.retained_mib`` (branch G + branch R).

TRACE reference numbers are the reported literature values, imported from
``scripts/reference_numbers.py``; nothing in this table is estimated.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import reference_numbers as ref  # noqa: E402

RAW_DIR = REPO_ROOT / "results" / "raw_n4"
OUT_PATH = REPO_ROOT / "paper" / "tab_n4.tex"
MEAN_ROW = "5-dataset mean"
R3, R0A, R0B = "R3", "R0a", "R0b"

LABELS = {
    "har": "HAR",
    "uwave": "UWave",
    "dailysports": "DailySports",
    "wisdm": "WISDM",
    "grabmyo": "GrabMyo",
}


def load_runs(raw_dir: Path) -> list[dict]:
    """One record per accepted, non-dry run, keyed on the fields the table uses."""
    rows = []
    for path in sorted(raw_dir.glob("*/metrics.json")):
        try:
            m = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if m.get("dry"):
            continue
        if m.get("status") != "ok":
            continue
        rows.append({
            "run_id": m["run_id"],
            "dataset": m["dataset"],
            "order": int(m["order"]),
            "seed": int(m["seed"]),
            "r3": float(m["rules"][R3]["final_acc"]),
            "r0a": float(m["rules"][R0A]["final_acc"]),
            "r0b": float(m["rules"][R0B]["final_acc"]),
            "mib": float(m["rules"][R3]["retained_mib"]),
        })
    return rows


def ci95(values) -> tuple[float, float]:
    """Two-sided 95 % CI, t with df = n - 1 (df = 4 for the five orders)."""
    vals = np.asarray(list(values), dtype=np.float64)
    if vals.size < 2:
        point = float(vals.mean()) if vals.size else float("nan")
        return point, point
    half = stats.t.ppf(0.975, vals.size - 1) * vals.std(ddof=1) / np.sqrt(vals.size)
    return float(vals.mean() - half), float(vals.mean() + half)


def verdict(lo: float, hi: float, target: float) -> str:
    if np.isnan(lo) or np.isnan(hi):
        return "--"
    if lo > target:
        return "WIN"
    if hi < target:
        return "LOSS"
    return "TIE"


def summarize_dataset(rows: list[dict]) -> dict:
    """Order-level means from the run records, then mean/SD/CI over those orders."""
    def order_means(key: str) -> np.ndarray:
        by_order = {}
        for r in rows:
            by_order.setdefault(r["order"], []).append(r[key])
        return np.array([np.mean(v) for _, v in sorted(by_order.items())])

    om_r3 = order_means("r3")
    lo, hi = ci95(om_r3)
    all_r3 = np.array([r["r3"] for r in rows])
    return {
        "n_runs": len(rows),
        "n_orders": int(om_r3.size),
        "mean": float(all_r3.mean()),
        "sd": float(all_r3.std(ddof=1)) if all_r3.size > 1 else float("nan"),
        "sd_orders": float(om_r3.std(ddof=1)) if om_r3.size > 1 else float("nan"),
        "ci_lo": lo,
        "ci_hi": hi,
        "r0a": float(np.mean([r["r0a"] for r in rows])),
        "r0b": float(np.mean([r["r0b"] for r in rows])),
        "mib": float(np.mean([r["mib"] for r in rows])),
        "_order_r3": om_r3,
        "_order_r0a": order_means("r0a"),
        "_order_r0b": order_means("r0b"),
    }


def summarize(rows: list[dict]) -> dict:
    """Per-dataset summaries plus the 5-dataset mean, in ``ref.DATASETS`` order."""
    by_ds: dict[str, list[dict]] = {}
    for r in rows:
        by_ds.setdefault(r["dataset"], []).append(r)

    out = {ds: summarize_dataset(by_ds[ds])
           for ds in ref.DATASETS if ds in by_ds}

    present = [d for d in ref.DATASETS if d in out]
    mean_row = {"n_runs": sum(out[d]["n_runs"] for d in present),
                "n_orders": len(present) and out[present[0]]["n_orders"] or 0}
    # For each order, average the per-dataset order-level means; the CI and SD are
    # then taken over those five 5-dataset order values.
    mean_row["_order_r3"] = np.mean([out[d]["_order_r3"] for d in present], axis=0)
    mean_row["_order_r0a"] = np.mean([out[d]["_order_r0a"] for d in present], axis=0)
    mean_row["_order_r0b"] = np.mean([out[d]["_order_r0b"] for d in present], axis=0)
    lo, hi = ci95(mean_row["_order_r3"])
    mean_row.update({
        "mean": float(mean_row["_order_r3"].mean()),
        "sd": float(mean_row["_order_r3"].std(ddof=1)),
        "sd_orders": float(mean_row["_order_r3"].std(ddof=1)),
        "ci_lo": lo,
        "ci_hi": hi,
        "r0a": float(np.mean([out[d]["r0a"] for d in present])),
        "r0b": float(np.mean([out[d]["r0b"] for d in present])),
        "mib": float(np.mean([out[d]["mib"] for d in present])),
    })
    out[MEAN_ROW] = mean_row
    return out


def write_table(summary: dict, out_path: Path) -> None:
    order = [d for d in ref.DATASETS if d in summary] + \
            ([MEAN_ROW] if MEAN_ROW in summary else [])

    lines = [
        "% generated by scripts/make_tables_n4.py from results/raw_n4/*/metrics.json",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Dataset & R3 $A_T$ & 95\\,\\% CI & TRACE [reported] & verdict & R0a (G only) & "
        "R0b (R only) & retained MiB \\\\",
        "\\midrule",
    ]
    for ds in order:
        s = summary[ds]
        trace = ref.TRACE_FINAL[ds] if ds != MEAN_ROW else ref.TRACE_MEAN
        cells = [
            f"{s['mean']:.2f} $\\pm$ {s['sd']:.2f}",
            f"[{s['ci_lo']:.2f}, {s['ci_hi']:.2f}]",
            f"{trace:.2f}",
            verdict(s["ci_lo"], s["ci_hi"], trace),
            f"{s['r0a']:.2f}",
            f"{s['r0b']:.2f}",
            f"{s['mib']:.1f}",
        ]
        label = LABELS.get(ds, ds)
        if ds == MEAN_ROW:
            lines.append("\\midrule")
        lines.append(" & ".join([label] + cells) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "% Final TSCIL \\%$A_T$ on the official test split; rules R3 (fused), R0a (branch G only),"
        " R0b (branch R only).",
        "% R3 mean $\\pm$ SD over the 25 runs per dataset; 95\\,\\% CI = t (df = 4) over the five"
        " order-level means.",
        "% 5-dataset mean: mean over the five per-dataset order-level means; SD/CI over the five"
        " order-level 5-dataset values.",
        "% verdict: WIN if CI low $>$ TRACE, TIE if the CI contains TRACE, LOSS otherwise.",
        "% TRACE column: reported in [TRACE], not measured here; retained MiB:"
        " rules.R3.retained_mib (branch G + branch R).",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    rows = load_runs(RAW_DIR)
    if not rows:
        OUT_PATH.write_text(
            "% generated by scripts/make_tables_n4.py: no non-dry-run N4 results yet\n")
        print(f"[make_tables_n4] no non-dry-run runs in {RAW_DIR}")
        return
    summary = summarize(rows)
    write_table(summary, OUT_PATH)
    mean_row = summary.get(MEAN_ROW, {})
    print(f"[make_tables_n4] {len(rows)} runs from {RAW_DIR.name} -> {OUT_PATH} "
          f"({len(summary)} rows); 5-dataset mean {mean_row.get('mean', float('nan')):.2f} "
          f"[{mean_row.get('ci_lo', float('nan')):.2f}, "
          f"{mean_row.get('ci_hi', float('nan')):.2f}]")


if __name__ == "__main__":
    main()
