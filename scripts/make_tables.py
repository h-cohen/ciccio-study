"""Aggregate N1 runs into results/agg/main.csv and paper tables.

Reads ``results/raw/*/metrics.json`` (skipping ``--dry-run`` runs), writes
``results/agg/main.csv``, then builds ``paper/tab_main.tex``,
``paper/tab_memory.tex`` and ``paper/tab_drift.tex`` from that CSV only.

Statistics per dataset x condition: mean and SD over the 25 runs (final accuracy)
and a 95% CI from the 5 order-level means (t distribution, df = 4).  The
5-dataset mean is the mean of the five dataset means; its CI comes from the five
order-level 5-dataset means.  Reference numbers come from
``scripts/reference_numbers.py`` (reported in [TRACE]).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import reference_numbers as ref  # noqa: E402

CONDS = ["C1", "C2", "C3"]
TEX_COLS = ["final_acc_mean", "final_acc_sd", "ci95_lo", "ci95_hi",
            "avg_inc_acc_mean", "avg_forgetting_mean", "oracle_final_acc_mean",
            "memory_f32_mib", "memory_f64_mib"]


def load_runs(raw_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(raw_dir.glob("*/metrics.json")):
        try:
            m = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if m.get("dry_run"):
            continue
        rows.append({
            "run_id": m["run_id"],
            "dataset": m["dataset"],
            "cond": m["cond"],
            "order_idx": int(m["order_idx"]),
            "seed": int(m["seed"]),
            "final_acc": float(m["final_acc"]),
            "avg_inc_acc": float(m["avg_inc_acc"]),
            "avg_forgetting": float(m["avg_forgetting"]),
            "oracle_final_acc": float(m["oracle_final_acc"]),
            "memory_f32_mib": float(m["memory_mib"]["float32"]),
            "memory_f64_mib": float(m["memory_mib"]["float64"]),
        })
    return pd.DataFrame(rows)


def ci95(values) -> tuple[float, float]:
    vals = np.asarray(list(values), dtype=np.float64)
    if vals.size < 2:
        return (float(vals.mean()), float(vals.mean())) if vals.size else (np.nan, np.nan)
    half = stats.t.ppf(0.975, vals.size - 1) * vals.std(ddof=1) / np.sqrt(vals.size)
    return float(vals.mean() - half), float(vals.mean() + half)


def summarize_cell(g: pd.DataFrame) -> dict:
    order_means = g.groupby("order_idx")["final_acc"].mean()
    lo, hi = ci95(order_means.values)
    return {
        "n_runs": int(len(g)),
        "n_orders": int(order_means.size),
        "final_acc_mean": float(g["final_acc"].mean()),
        "final_acc_sd": float(g["final_acc"].std(ddof=1)) if len(g) > 1 else np.nan,
        "ci95_lo": lo,
        "ci95_hi": hi,
        "avg_inc_acc_mean": float(g["avg_inc_acc"].mean()),
        "avg_forgetting_mean": float(g["avg_forgetting"].mean()),
        "oracle_final_acc_mean": float(g["oracle_final_acc"].mean()),
        "memory_f32_mib": float(g["memory_f32_mib"].mean()),
        "memory_f64_mib": float(g["memory_f64_mib"].mean()),
    }


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    datasets = [d for d in ref.DATASETS if not df.empty and d in set(df["dataset"])]
    for dataset in datasets:
        for cond in CONDS:
            g = df[(df["dataset"] == dataset) & (df["cond"] == cond)]
            if g.empty:
                continue
            row = {"dataset": dataset, "cond": cond, **summarize_cell(g)}
            row["trace_reported"] = ref.TRACE_FINAL[dataset]
            row["trace_memory_reported"] = ref.TRACE_MEMORY_MIB[dataset]
            row["ts_acl_reported"] = ref.TS_ACL_FINAL[dataset]
            rows.append(row)

    # 5-dataset mean per condition (mean of dataset means; order-level CI)
    for cond in CONDS:
        sub = df[df["cond"] == cond]
        if sub.empty:
            continue
        per_order = sub.groupby(["order_idx", "dataset"])["final_acc"].mean()
        order_level = per_order.groupby(level="order_idx").mean()
        if order_level.empty:
            continue
        lo, hi = ci95(order_level.values)
        base = sub.groupby("dataset").mean(numeric_only=True)
        rows.append({
            "dataset": "5-dataset mean",
            "cond": cond,
            "n_runs": int(len(sub)),
            "n_orders": int(order_level.size),
            "final_acc_mean": float(order_level.mean()),
            "final_acc_sd": float(order_level.std(ddof=1)) if len(order_level) > 1 else np.nan,
            "ci95_lo": lo,
            "ci95_hi": hi,
            "avg_inc_acc_mean": float(base["avg_inc_acc"].mean()),
            "avg_forgetting_mean": float(base["avg_forgetting"].mean()),
            "oracle_final_acc_mean": float(base["oracle_final_acc"].mean()),
            "memory_f32_mib": float(base["memory_f32_mib"].mean()),
            "memory_f64_mib": float(base["memory_f64_mib"].mean()),
            "trace_reported": ref.TRACE_MEAN,
            "trace_memory_reported": ref.TRACE_MEMORY_MEAN,
            "ts_acl_reported": ref.TS_ACL_MEAN,
        })

    cols = ["dataset", "cond", "n_runs", "n_orders"] + TEX_COLS + [
        "trace_reported", "trace_memory_reported", "ts_acl_reported"]
    return pd.DataFrame(rows, columns=cols)


def _cell(row, col: str) -> str:
    val = row.get(col, np.nan)
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "--"
    return f"{float(val):.2f}"


def _mean_sd(row, mean_col="final_acc_mean", sd_col="final_acc_sd") -> str:
    sd = row.get(sd_col, np.nan)
    if sd is None or (isinstance(sd, float) and np.isnan(sd)):
        return _cell(row, mean_col)
    return f"{float(row[mean_col]):.2f} $\\pm$ {float(sd):.2f}"


def write_tables(main: pd.DataFrame, paper_dir: Path) -> None:
    paper_dir.mkdir(parents=True, exist_ok=True)
    if main.empty:
        for name in ("tab_main", "tab_memory", "tab_drift"):
            (paper_dir / f"{name}.tex").write_text(
                "% generated by scripts/make_tables.py: no non-dry-run results yet\n"
            )
        return

    index = {(r["dataset"], r["cond"]): r for _, r in main.iterrows()}

    # tab_main.tex
    lines = [
        "% generated by scripts/make_tables.py from results/agg/main.csv",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Dataset & C1 MR-task0 & C2 MR-all (oracle) & C3 ROCKET-random & TRACE [reported] \\\\",
        "\\midrule",
    ]
    for dataset in ref.DATASETS + ["5-dataset mean"]:
        cells = [_mean_sd(index[(dataset, c)]) if (dataset, c) in index else "--"
                 for c in CONDS]
        trace = _cell(index[(dataset, CONDS[0])], "trace_reported") \
            if (dataset, CONDS[0]) in index else "--"
        label = dataset.replace("dailysports", "DailySports").replace("grabmyo", "GrabMyo")
        label = label.replace("uwave", "UWave").replace("har", "HAR").replace("wisdm", "WISDM")
        lines.append(" & ".join([label] + cells + [trace]) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "% Final test accuracy after all tasks (%), mean $\\pm$ SD over 25 runs;",
        "% 95% CIs (t, df=4) over order-level means are in results/agg/main.csv.",
        "% TRACE column: reported in [TRACE], not measured here.",
    ]
    (paper_dir / "tab_main.tex").write_text("\n".join(lines) + "\n")

    # tab_memory.tex
    lines = [
        "% generated by scripts/make_tables.py from results/agg/main.csv",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Dataset & C1 f32 & C1 f64 & C2 f32 & C2 f64 & C3 f32 & C3 f64 & TRACE [reported] \\\\",
        "\\midrule",
    ]
    for dataset in ref.DATASETS + ["5-dataset mean"]:
        cells = []
        for cond in CONDS:
            row = index.get((dataset, cond))
            cells += [_cell(row, "memory_f32_mib") if row is not None else "--",
                      _cell(row, "memory_f64_mib") if row is not None else "--"]
        trace = _cell(index[(dataset, CONDS[0])], "trace_memory_reported") \
            if (dataset, CONDS[0]) in index else "--"
        lines.append(" & ".join([dataset] + cells + [trace]) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "% Retained memory in MiB (G, C, mean/std, transform parameters);",
        "% TRACE column: reported in [TRACE].",
    ]
    (paper_dir / "tab_memory.tex").write_text("\n".join(lines) + "\n")

    # tab_drift.tex
    lines = [
        "% generated by scripts/make_tables.py from results/agg/main.csv",
        "\\begin{tabular}{lcrr}",
        "\\toprule",
        "Dataset & C2 $-$ C1 & $|$C2$-$C1$|>2$ & C3 $-$ C1 \\\\",
        "\\midrule",
    ]
    for dataset in ref.DATASETS + ["5-dataset mean"]:
        c1, c2, c3 = (index.get((dataset, c)) for c in CONDS)
        if c1 is None or c2 is None:
            lines.append(f"{dataset} & -- & -- & -- \\\\")
            continue
        drift = c2["final_acc_mean"] - c1["final_acc_mean"]
        flag = "yes" if abs(drift) > 2.0 else "no"
        c3diff = (c3["final_acc_mean"] - c1["final_acc_mean"]) if c3 is not None else np.nan
        c3txt = "--" if np.isnan(c3diff) else f"{c3diff:+.2f}"
        lines.append(f"{dataset} & {drift:+.2f} & {flag} & {c3txt} \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "% C2 $-$ C1 per dataset (calibration drift); flagged when > 2 points.",
    ]
    (paper_dir / "tab_drift.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    raw_dir = REPO_ROOT / "results" / "raw"
    agg_dir = REPO_ROOT / "results" / "agg"
    agg_dir.mkdir(parents=True, exist_ok=True)
    df = load_runs(raw_dir)
    main_df = summarize(df)
    main_df.to_csv(agg_dir / "main.csv", index=False, float_format="%.6f")
    write_tables(pd.read_csv(agg_dir / "main.csv"), REPO_ROOT / "paper")
    print(f"[make_tables] {len(df)} non-dry-run runs -> {agg_dir / 'main.csv'} "
          f"({len(main_df)} rows)")


if __name__ == "__main__":
    main()
