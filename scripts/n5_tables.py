"""Build ``results/n5_tables.{json,md}`` and the compact N5 report.

Read-only sources (never written by this script):
  * confirmatory arm M = 15 000: ``results/raw_n5_prereg/m15000/<ds>_o<o>_s<s>/metrics.json``
    (5 datasets x orders 0-4 x seeds 0-4 = 125 runs, PREREG_N5.md);
  * exploratory seed-0 curve cells M in {2 500, 5 000, 10 000, 15 000, 20 000}:
    ``results/raw_n5_prereg/m<M>/<ds>_o<o>_s0/metrics.json`` (25 cells per M;
    M = 20 000 is partial while the N5 sweep is still running);
  * M = 40 000 reference: the N4 R3 records loaded with ``make_tables_n4.load_runs``
    (``results/raw_n4/*/metrics.json``, ``rules.R3.final_acc``), seed 0 only.

Pre-registered rules (``PREREG_N5.md``): primary metric ``rules.R3.final_acc``
(TSCIL ``A_T``, official test split, fused w = 0.75 fixed, g-input n4, primal
packed-Gram solver).  Per dataset: mean +- SD over the 25 runs; order-level
means (mean over seeds per order); 95 % CI = t (df = 4) over the five
order-level means.  5-dataset mean: per order, mean over datasets; SD/CI over
those five order-level values.
H1 (primary): 5-dataset mean vs TS-ACL 84.61 plus mean retained state
(``rules.R3.retained_mib`` = branch R + branch G; data-free lift weights
excluded) <= 525 MiB -> WIN if the CI lower bound > 84.61 (and the memory
bound holds), TIE if the CI contains 84.61, LOSS otherwise.
H2 (secondary): per dataset vs TRACE and 5-dataset mean vs TRACE 88.85, same
WIN/TIE/LOSS rule (reuse of ``make_tables_n4.verdict``).
The exploratory curve carries no verdicts.  TRACE / TS-ACL numbers come from
``scripts/reference_numbers.py``; nothing here is estimated.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import reference_numbers as ref   # noqa: E402
import make_tables_n4 as n4tab   # noqa: E402  (ci95 / verdict / LABELS / load_runs)

RAW_N5 = REPO_ROOT / "results" / "raw_n5_prereg"
OUT_JSON = REPO_ROOT / "results" / "n5_tables.json"
OUT_MD = REPO_ROOT / "results" / "n5_tables.md"
REPORT_MD = REPO_ROOT / "experiments" / "reports" / "n5_report.md"

CONF_M = 15000
CURVE_MS = [2500, 5000, 10000, 15000, 20000]
N4_REF_M = 40000
MIB_BUDGET_H1 = 525.0            # TS-ACL-matched memory bound (PREREG_N5 H1)
ORDERS = list(range(5))
SEEDS = list(range(5))
DATASETS = list(ref.DATASETS)
LABELS = dict(n4tab.LABELS)
MEAN_ROW = "5-dataset mean"
EXPECTED_M_DIRS = {f"m{m}" for m in CURVE_MS}


def cell_name(ds: str, o: int, s: int) -> str:
    return f"{ds}_o{o}_s{s}"


def _finite(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def load_n5_cell(m_value: int, ds: str, o: int, s: int):
    """(row | None, gap_reason | None, anomalies) for one N5 grid cell."""
    anomalies: list[str] = []
    path = RAW_N5 / f"m{m_value}" / cell_name(ds, o, s) / "metrics.json"
    if not path.exists():
        return None, "missing", anomalies
    try:
        rec = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"unreadable metrics.json ({type(exc).__name__})", anomalies
    cell = cell_name(ds, o, s)
    if rec.get("dry"):
        return None, "dry run (excluded per PREREG)", anomalies
    if rec.get("status") != "ok":
        return None, f"status={rec.get('status')!r}", anomalies
    if rec.get("m") != m_value:
        return None, f"m={rec.get('m')!r} != {m_value}", anomalies
    rules = (rec.get("rules") or {}).get("R3") or {}
    acc = _finite(rules.get("final_acc"))
    if acc is None:
        return None, "rules.R3.final_acc missing or not finite", anomalies
    if (rec.get("dataset"), rec.get("order"), rec.get("seed")) != (ds, o, s):
        anomalies.append(f"{cell}: record ds/o/s="
                         f"{rec.get('dataset')}/{rec.get('order')}/{rec.get('seed')}")
    if rec.get("exp_id") not in (None, "n5"):
        anomalies.append(f"{cell}: exp_id={rec.get('exp_id')!r}")
    if rec.get("g_input") != "n4":
        anomalies.append(f"{cell}: g_input={rec.get('g_input')!r} (PREREG: n4)")
    solver = (rec.get("branches") or {}).get("B-R", {}).get("solver", rec.get("solver"))
    if solver != "primal":
        anomalies.append(f"{cell}: solver={solver!r} (PREREG: primal)")
    if rec.get("w") != 0.75:
        anomalies.append(f"{cell}: w={rec.get('w')!r} (PREREG: 0.75 fixed)")
    mem = rec.get("memory") or {}
    br = rec.get("branches") or {}
    row = {
        "run_id": rec.get("run_id", cell),
        "dataset": ds, "order": o, "seed": s,
        "final_acc": acc,
        "avg_inc_acc": _finite(rules.get("avg_inc_acc")),
        "forgetting": _finite(rules.get("forgetting")),
        "retained_mib": _finite(rules.get("retained_mib")),
        "mib_state_R": _finite(mem.get("mib_state_R",
                                       (br.get("B-R") or {}).get("retained_mib"))),
        "mib_branch_G": _finite(mem.get("mib_G_branch",
                                        (br.get("B-G") or {}).get("retained_mib"))),
        "mib_lift_weights": _finite(mem.get("mib_lift_weights")),
        "wall_sec": _finite((rec.get("time_sec") or {}).get("total")),
    }
    return row, None, anomalies


def collect(m_value: int, cells):
    rows, gaps, anomalies = [], [], []
    for ds, o, s in cells:
        row, gap, anoms = load_n5_cell(m_value, ds, o, s)
        if anoms:
            anomalies.extend(anoms)
        if gap is not None:
            gaps.append(f"m{m_value}/{cell_name(ds, o, s)}: {gap}")
        if row is not None:
            rows.append(row)
    return rows, gaps, anomalies


def unexpected_cells(m_value: int, expected: set[str]) -> list[str]:
    d = RAW_N5 / f"m{m_value}"
    if not d.is_dir():
        return ["<directory missing>"]
    return sorted(p.name for p in d.iterdir() if p.name not in expected)


def mean_or_none(values):
    vals = [v for v in values if v is not None]
    return float(np.mean(vals)) if vals else None


def summarize_dataset(rows: list[dict]) -> dict:
    """Order-level means from the run records, then mean/SD/CI over those orders."""
    acc = np.array([r["final_acc"] for r in rows], dtype=np.float64)
    om = {o: float(np.mean([r["final_acc"] for r in rows if r["order"] == o]))
          for o in sorted({r["order"] for r in rows})}
    om_arr = np.array([om[o] for o in sorted(om)])
    lo, hi = n4tab.ci95(om_arr)
    return {
        "n_runs": len(rows), "n_orders": len(om),
        "mean": float(acc.mean()),
        "sd": float(acc.std(ddof=1)) if acc.size > 1 else float("nan"),
        "order_means": {str(o): om[o] for o in sorted(om)},
        "ci_lo": lo, "ci_hi": hi,
        "avg_inc_acc_mean": mean_or_none([r["avg_inc_acc"] for r in rows]),
        "forgetting_mean": mean_or_none([r["forgetting"] for r in rows]),
        "wall_sec_mean": mean_or_none([r["wall_sec"] for r in rows]),
        "mib_total_mean": mean_or_none([r["retained_mib"] for r in rows]),
        "mib_state_R_mean": mean_or_none([r["mib_state_R"] for r in rows]),
        "mib_branch_G_mean": mean_or_none([r["mib_branch_G"] for r in rows]),
        "mib_lift_weights_mean": mean_or_none([r["mib_lift_weights"] for r in rows]),
    }


def five_dataset_summary(ds_summs: list[dict]) -> dict:
    """Per order, mean over datasets; SD/CI over those five order values."""
    per_order = []
    for o in ORDERS:
        vals = [s["order_means"][str(o)] for s in ds_summs if str(o) in s["order_means"]]
        per_order.append(float(np.mean(vals)) if vals else float("nan"))
    arr = np.array(per_order, dtype=np.float64)
    lo, hi = n4tab.ci95(arr)

    def agg(key):
        return mean_or_none([s[key] for s in ds_summs])

    return {
        "n_datasets": len(ds_summs),
        "n_runs": sum(s["n_runs"] for s in ds_summs),
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if arr.size > 1 else float("nan"),
        "order_means": {str(o): per_order[o] for o in ORDERS},
        "ci_lo": lo, "ci_hi": hi,
        "avg_inc_acc_mean": agg("avg_inc_acc_mean"),
        "forgetting_mean": agg("forgetting_mean"),
        "wall_sec_mean": agg("wall_sec_mean"),
        "mib_total_mean": agg("mib_total_mean"),
        "mib_state_R_mean": agg("mib_state_R_mean"),
        "mib_branch_G_mean": agg("mib_branch_G_mean"),
        "mib_lift_weights_mean": agg("mib_lift_weights_mean"),
    }


def h1_verdict(lo: float, hi: float, mean_mib) -> str:
    """PREREG_N5 H1: WIN needs CI low > 84.61 AND mean retained state <= 525 MiB."""
    if lo > ref.TS_ACL_MEAN and mean_mib is not None and mean_mib <= MIB_BUDGET_H1:
        return "WIN"
    if lo <= ref.TS_ACL_MEAN <= hi:
        return "TIE"
    return "LOSS"


def curve_from_rows(m_value: int, rows: list[dict], gaps: list[str],
                    anomalies: list[str], unexpected: list[str],
                    extra: dict | None = None) -> dict:
    """Seed-0 curve point: per-dataset means over orders 0-4, no verdicts."""
    per_ds = {}
    for ds in DATASETS:
        rs = [r for r in rows if r["dataset"] == ds]
        per_ds[ds] = {
            "n": len(rs),
            "mean": float(np.mean([r["final_acc"] for r in rs])) if rs else None,
            "order_means": {str(r["order"]): r["final_acc"] for r in rs},
        }
    n_present = sum(per_ds[ds]["n"] for ds in DATASETS)
    complete = n_present == 25
    ds_present = [ds for ds in DATASETS if per_ds[ds]["n"] > 0]
    per_order = []
    for o in ORDERS:
        vals = [per_ds[ds]["order_means"][str(o)] for ds in ds_present
                if str(o) in per_ds[ds]["order_means"]]
        per_order.append(float(np.mean(vals)) if vals else None)
    if complete:
        arr = np.array(per_order, dtype=np.float64)
        c5 = {"mean": float(arr.mean()), "sd": float(arr.std(ddof=1)),
              "ci_lo": n4tab.ci95(arr)[0], "ci_hi": n4tab.ci95(arr)[1]}
    else:
        vals = [v for v in per_order if v is not None]
        c5 = {"mean": float(np.mean(vals)) if vals else None,
              "sd": None, "ci_lo": None, "ci_hi": None}
    out = {
        "m": m_value, "seed": 0, "orders": ORDERS,
        "n_cells_expected": 25, "n_cells_present": n_present,
        "complete": complete, "partial": not complete,
        "per_dataset": per_ds,
        "five_dataset_mean": {"n_datasets_present": len(ds_present), **c5,
                              "order_means": {str(o): per_order[o] for o in ORDERS}},
        "gaps": gaps, "anomalies": anomalies, "unexpected_cells": unexpected,
    }
    if not complete:
        out["partial_note"] = ("sweep still running at analysis time; "
                               "more cells can land afterwards")
    if extra:
        out.update(extra)
    return out


def curve_n4() -> dict:
    """M = 40000 curve point from the N4 R3 records (seed 0, orders 0-4)."""
    all_rows = n4tab.load_runs(n4tab.RAW_DIR)
    rows = [{"dataset": r["dataset"], "order": r["order"], "seed": 0,
             "final_acc": float(r["r3"])} for r in all_rows if r["seed"] == 0]
    gaps = [f"n4/{cell_name(ds, o, 0)}: missing from results/raw_n4"
            for ds in DATASETS for o in ORDERS
            if not any(r["dataset"] == ds and r["order"] == o for r in rows)]
    return curve_from_rows(
        N4_REF_M, rows, gaps, [], [],
        extra={"source": ("N4 R3 records: results/raw_n4/*/metrics.json, "
                          "rules.R3.final_acc (M = 40000 per PREREG_N4.md)"),
               "n_n4_runs_total": len(all_rows)})


def fmt(x, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return f"{x:.{nd}f}"


def build_md(conf: dict, curve: dict, extra_mdirs: list[str]) -> str:
    ds_summ, five = conf["per_dataset"], conf["five_dataset_mean"]
    h2, h2_mean = conf["h2_per_dataset"], conf["h2_mean"]
    lines = [
        "# N5 tables: M = 15000 confirmatory + seed-0 memory curve",
        "",
        "Generated by `scripts/n5_tables.py` from "
        "`results/raw_n5_prereg/m<M>/<cell>/metrics.json` (read-only); the M = 40000",
        "curve row uses the N4 R3 records (`results/raw_n4/*/metrics.json`). "
        "Rules: `PREREG_N5.md` (R3 fused,",
        "w = 0.75 fixed, g-input n4, primal packed-Gram solver). TRACE / TS-ACL "
        "references from",
        "`scripts/reference_numbers.py`; nothing here is estimated.",
        "",
        f"## Confirmatory arm M = {CONF_M} - {conf['valid_runs']}/{conf['expected_runs']} "
        f"valid runs, {len(conf['gaps'])} gaps, {len(conf['anomalies'])} anomalies",
        "",
        "A_T (%) mean +- SD over the 25 runs per dataset; 95% CI = t(df = 4) over the "
        "five order-level",
        "means; 5-dataset mean = per-order mean over the five datasets, SD/CI over "
        "those five values.",
        "",
        "| dataset | A_T mean +- SD | 95% CI | TRACE | H2 verdict | avg inc | "
        "forgetting | wall h | retained MiB |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for ds in DATASETS:
        if ds not in ds_summ:
            continue
        s = ds_summ[ds]
        lines.append(
            f"| {LABELS.get(ds, ds)} | {fmt(s['mean'])} +- {fmt(s['sd'])} | "
            f"[{fmt(s['ci_lo'])}, {fmt(s['ci_hi'])}] | {ref.TRACE_FINAL[ds]:.2f} | "
            f"{h2[ds]['verdict']} | {fmt(s['avg_inc_acc_mean'])} | "
            f"{fmt(s['forgetting_mean'])} | "
            f"{fmt((s['wall_sec_mean'] or 0.0) / 3600.0, 1)} | "
            f"{fmt(s['mib_total_mean'], 1)} |")
    lines.append(
        f"| {MEAN_ROW} | {fmt(five['mean'])} +- {fmt(five['sd'])} | "
        f"[{fmt(five['ci_lo'])}, {fmt(five['ci_hi'])}] | {ref.TRACE_MEAN:.2f} | "
        f"{h2_mean['verdict']} | {fmt(five['avg_inc_acc_mean'])} | "
        f"{fmt(five['forgetting_mean'])} | "
        f"{fmt((five['wall_sec_mean'] or 0.0) / 3600.0, 1)} | "
        f"{fmt(five['mib_total_mean'], 1)} |")
    lines += [
        "",
        "### Retained state (mean MiB per dataset)",
        "",
        "branch R = packed upper-triangle fp32 Gram + C + counts + standardizer + "
        "MiniRocket params;",
        "lift weights are the fixed data-free draw and are excluded from the "
        "retained state.",
        "",
        "| dataset | branch R MiB | branch G MiB | total retained MiB | "
        "lift weights MiB (data-free) |",
        "|---|---|---|---|---|",
    ]
    for ds in DATASETS:
        if ds not in ds_summ:
            continue
        s = ds_summ[ds]
        lines.append(
            f"| {LABELS.get(ds, ds)} | {fmt(s['mib_state_R_mean'], 1)} | "
            f"{fmt(s['mib_branch_G_mean'], 1)} | {fmt(s['mib_total_mean'], 1)} | "
            f"{fmt(s['mib_lift_weights_mean'], 1)} |")
    lines.append(
        f"| {MEAN_ROW} | {fmt(five['mib_state_R_mean'], 1)} | "
        f"{fmt(five['mib_branch_G_mean'], 1)} | {fmt(five['mib_total_mean'], 1)} | "
        f"{fmt(five['mib_lift_weights_mean'], 1)} |")
    h1 = conf["h1"]
    lines += [
        "",
        f"**H1 (primary):** 5-dataset mean {fmt(h1['mean'])} "
        f"[{fmt(h1['ci_lo'])}, {fmt(h1['ci_hi'])}] vs TS-ACL {ref.TS_ACL_MEAN:.2f} "
        f"(~525 MiB); mean retained state",
        f"{fmt(h1['mean_retained_mib'], 1)} MiB (budget {MIB_BUDGET_H1:.0f}) -> "
        f"**{h1['verdict']}**.",
        "",
        "## Exploratory memory curve - seed 0 only, orders 0-4 (disclosed, no verdicts)",
        "",
        "| M | n | " + " | ".join(LABELS.get(ds, ds) for ds in DATASETS) +
        " | 5-dataset mean |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    def curve_row(name: str, c: dict) -> str:
        def one(ds: str) -> str:
            e = c["per_dataset"][ds]
            if e["n"] == 0:
                return "--"
            v = fmt(e["mean"])
            return v if e["n"] == 5 else f"{v} (n={e['n']})"

        n_txt = (f"{c['n_cells_present']}/{c['n_cells_expected']}"
                 if c["partial"] else f"{c['n_cells_present']}")
        m5 = c["five_dataset_mean"]
        m5_txt = fmt(m5["mean"])
        if m5["n_datasets_present"] < 5:
            m5_txt += f" ({m5['n_datasets_present']}/5 ds)"
        return (f"| {name} | {n_txt} | " +
                " | ".join(one(ds) for ds in DATASETS) + f" | {m5_txt} |")

    for m_value in CURVE_MS:
        name = f"{m_value}"
        if m_value == CONF_M:
            name += " (seed-0-only row; confirmatory = 125-run table)"
        if m_value == 20000 and curve[f"m{m_value}"]["partial"]:
            name += " (partial, sweep running)"
        lines.append(curve_row(name, curve[f"m{m_value}"]))
    lines.append(curve_row(
        f"{N4_REF_M} (N4 R3 records, results/raw_n4)", curve[f"m{N4_REF_M}"]))
    notes = []
    if conf["gaps"]:
        notes.append("confirmatory gaps: " + "; ".join(conf["gaps"]))
    if conf["anomalies"]:
        notes.append("confirmatory anomalies: " + "; ".join(conf["anomalies"]))
    if conf["unexpected_cells"]:
        notes.append("unexpected cells in m15000: " + ", ".join(conf["unexpected_cells"]))
    if extra_mdirs:
        notes.append("unexpected M dirs in results/raw_n5_prereg: " + ", ".join(extra_mdirs))
    for ds in DATASETS:
        if ds in ds_summ and h2[ds]["verdict"] != "WIN":
            s = ds_summ[ds]
            om = " / ".join(fmt(s["order_means"][str(o)]) for o in ORDERS
                            if str(o) in s["order_means"])
            notes.append(f"{LABELS.get(ds, ds)} H2 {h2[ds]['verdict']}: "
                         f"order-level means (o0-o4) {om}")
    margin = five["ci_lo"] - ref.TRACE_MEAN
    notes.append(f"H2 mean margin: CI low {fmt(five['ci_lo'])} vs TRACE "
                 f"{ref.TRACE_MEAN:.2f} ({margin:+.2f})")
    lines += ["", "Notes: " + (": ".join(notes) if notes else "none")]
    return "\n".join(lines) + "\n"


def build_report(conf: dict, curve: dict) -> str:
    """Compact (<= 40 lines) verdict report; numbers only from the records."""
    ds_summ, five = conf["per_dataset"], conf["five_dataset_mean"]
    h2, h2_mean, h1 = conf["h2_per_dataset"], conf["h2_mean"], conf["h1"]
    lines = [
        "# N5 report: M = 15000 confirmatory verdicts (+ partial memory curve)",
        "",
        (f"Source: results/raw_n5_prereg/m15000/*/metrics.json, "
         f"{conf['valid_runs']}/{conf['expected_runs']} runs, "
         f"{len(conf['gaps'])} gaps, {len(conf['anomalies'])} anomalies; "
         "M = 40000 curve row = N4 R3 records."),
        ("Rules: PREREG_N5.md. A_T %, mean over 25 runs/dataset "
         "(5 orders x 5 seeds); 95% CI = t(df=4) over order means."),
        "",
        "| dataset | A_T mean | 95% CI | TRACE | verdict | retained MiB |",
        "|---|---|---|---|---|---|",
    ]
    for ds in DATASETS:
        if ds not in ds_summ:
            continue
        s = ds_summ[ds]
        lines.append(
            f"| {LABELS.get(ds, ds)} | {fmt(s['mean'])} | "
            f"[{fmt(s['ci_lo'])}, {fmt(s['ci_hi'])}] | {ref.TRACE_FINAL[ds]:.2f} | "
            f"{h2[ds]['verdict']} | {fmt(s['mib_total_mean'], 1)} |")
    lines.append(
        f"| {MEAN_ROW} | {fmt(five['mean'])} | "
        f"[{fmt(five['ci_lo'])}, {fmt(five['ci_hi'])}] | {ref.TRACE_MEAN:.2f} | "
        f"{h2_mean['verdict']} | {fmt(five['mib_total_mean'], 1)} |")
    lines += [
        "",
        (f"H1 (primary): 5-dataset mean {fmt(h1['mean'])} "
         f"[{fmt(h1['ci_lo'])}, {fmt(h1['ci_hi'])}] vs TS-ACL {ref.TS_ACL_MEAN:.2f}, "
         f"mean retained state {fmt(h1['mean_retained_mib'], 1)} MiB "
         f"(<= {MIB_BUDGET_H1:.0f}) -> {h1['verdict']}."),
        ("Avg inc / forgetting / wall-h per dataset (means over 25 runs): " +
         "; ".join(f"{LABELS.get(ds, ds)} {fmt(ds_summ[ds]['avg_inc_acc_mean'])} / "
                   f"{fmt(ds_summ[ds]['forgetting_mean'])} / "
                   f"{fmt((ds_summ[ds]['wall_sec_mean'] or 0.0) / 3600.0, 1)}"
                   for ds in DATASETS if ds in ds_summ) + "."),
        "",
        "Memory curve (seed 0, orders 0-4; exploratory, no verdicts):",
        "",
        "| M | n | " + " | ".join(LABELS.get(ds, ds) for ds in DATASETS) +
        " | 5-ds mean |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    def curve_row(name: str, c: dict) -> str:
        def one(ds: str) -> str:
            e = c["per_dataset"][ds]
            if e["n"] == 0:
                return "--"
            v = fmt(e["mean"])
            return v if e["n"] == 5 else f"{v} (n={e['n']})"

        n_txt = (f"{c['n_cells_present']}/{c['n_cells_expected']}"
                 if c["partial"] else f"{c['n_cells_present']}")
        m5 = c["five_dataset_mean"]
        m5_txt = fmt(m5["mean"])
        if m5["n_datasets_present"] < 5:
            m5_txt += f" ({m5['n_datasets_present']}/5 ds)"
        return (f"| {name} | {n_txt} | " +
                " | ".join(one(ds) for ds in DATASETS) + f" | {m5_txt} |")

    for m_value in CURVE_MS:
        name = f"{m_value}"
        if m_value == CONF_M:
            name += " (seed 0)"
        if m_value == 20000 and curve[f"m{m_value}"]["partial"]:
            name += " (partial)"
        lines.append(curve_row(name, curve[f"m{m_value}"]))
    lines.append(curve_row(f"{N4_REF_M} (N4 R3)", curve[f"m{N4_REF_M}"]))
    notes = [f"m{N4_REF_M} row = N4 R3 records (M = 40000 per PREREG_N4.md)."]
    if conf["gaps"]:
        notes.append("confirmatory gaps: " + "; ".join(conf["gaps"]))
    else:
        notes.append(f"confirmatory gaps/anomalies: none "
                     f"({conf['valid_runs']}/{conf['expected_runs']} runs valid).")
    if conf["anomalies"]:
        notes.append("confirmatory anomalies: " + "; ".join(conf["anomalies"]))
    for ds in DATASETS:
        if ds in ds_summ and h2[ds]["verdict"] != "WIN":
            s = ds_summ[ds]
            om = " / ".join(fmt(s["order_means"][str(o)]) for o in ORDERS
                            if str(o) in s["order_means"])
            notes.append(f"{LABELS.get(ds, ds)} H2 {h2[ds]['verdict']}: order-level "
                         f"means (o0-o4) {om}.")
    margin = five["ci_lo"] - ref.TRACE_MEAN
    notes.append(f"H2 mean margin: CI low {fmt(five['ci_lo'])} vs TRACE "
                 f"{ref.TRACE_MEAN:.2f} ({margin:+.2f}).")
    c20 = curve["m20000"]
    if c20["partial"]:
        cells = ", ".join(f"{ds} {c20['per_dataset'][ds]['n']}/5" for ds in DATASETS)
        notes.append(f"m20000 partial ({c20['n_cells_present']}/25 cells: {cells}; "
                     "sweep running at analysis time).")
    lines += ["", "Notes:"] + [f"- {n}" for n in notes]
    return "\n".join(lines) + "\n"


def main() -> None:
    # 1. Confirmatory arm M = 15000.
    conf_cells = [(ds, o, s) for ds in DATASETS for o in ORDERS for s in SEEDS]
    rows, gaps, anomalies = collect(CONF_M, conf_cells)
    unexpected = unexpected_cells(CONF_M, {cell_name(*c) for c in conf_cells})
    by_ds = {ds: [r for r in rows if r["dataset"] == ds] for ds in DATASETS}
    ds_summ = {ds: summarize_dataset(by_ds[ds]) for ds in DATASETS if by_ds[ds]}
    ordered = [ds_summ[ds] for ds in DATASETS if ds in ds_summ]
    five = five_dataset_summary(ordered)
    h2 = {ds: {"trace_final": ref.TRACE_FINAL[ds],
               "verdict": n4tab.verdict(ds_summ[ds]["ci_lo"], ds_summ[ds]["ci_hi"],
                                        ref.TRACE_FINAL[ds])}
          for ds in ds_summ}
    h2_mean = {"trace_final": ref.TRACE_MEAN,
               "verdict": n4tab.verdict(five["ci_lo"], five["ci_hi"], ref.TRACE_MEAN)}
    h1 = {"target_ts_acl_mean": ref.TS_ACL_MEAN,
          "target_note": "TS-ACL 5-dataset mean, ~525 MiB",
          "mib_budget": MIB_BUDGET_H1,
          "mean": five["mean"], "ci_lo": five["ci_lo"], "ci_hi": five["ci_hi"],
          "mean_retained_mib": five["mib_total_mean"],
          "verdict": h1_verdict(five["ci_lo"], five["ci_hi"], five["mib_total_mean"])}
    conf = {"m": CONF_M, "expected_runs": len(conf_cells), "valid_runs": len(rows),
            "gaps": gaps, "anomalies": anomalies, "unexpected_cells": unexpected,
            "per_dataset": ds_summ, "five_dataset_mean": five,
            "h1": h1, "h2_per_dataset": h2, "h2_mean": h2_mean}

    # 2. Exploratory seed-0 curve (M = 20000 is partial; sweep still running).
    curve = {}
    for m_value in CURVE_MS:
        cells = [(ds, o, 0) for ds in DATASETS for o in ORDERS]
        crows, cgaps, canom = collect(m_value, cells)
        cunexp = unexpected_cells(m_value, {cell_name(*c) for c in cells})
        extra = None
        if m_value == CONF_M:
            extra = {"note": ("seed-0-only row so the curve is like-for-like; the "
                              "confirmatory verdicts use the 125-run table")}
        curve[f"m{m_value}"] = curve_from_rows(m_value, crows, cgaps, canom,
                                               cunexp, extra)
    curve[f"m{N4_REF_M}"] = curve_n4()

    extra_mdirs = sorted(p.name for p in RAW_N5.iterdir()
                         if p.is_dir() and p.name not in EXPECTED_M_DIRS)

    out = {
        "generated_by": "scripts/n5_tables.py",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "prereg": "PREREG_N5.md",
        "metric": ("rules.R3.final_acc (TSCIL A_T, official test split, w = 0.75 "
                   "fixed, g_input n4, primal packed-Gram solver)"),
        "ci_rule": ("95% CI = t(df=4) over the 5 order-level means; 5-dataset mean "
                    "= per-order mean over datasets, CI over those 5 values"),
        "h1_rule": ("WIN if CI low > TS-ACL 84.61 and mean retained state <= 525 MiB; "
                    "TIE if the CI contains 84.61; LOSS otherwise"),
        "h2_rule": "WIN if CI low > TRACE, TIE if the CI contains TRACE, LOSS otherwise",
        "retained_state_rule": ("branch R (packed upper-triangle fp32 Gram + C + "
                                "counts + standardizer + MiniRocket params) + branch G; "
                                "data-free lift weights excluded and listed separately"),
        "unexpected_m_dirs": extra_mdirs,
        "references": ref.as_dict(),
        "confirmatory_m15000": conf,
        "curve_seed0": curve,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2, allow_nan=True) + "\n")
    OUT_MD.write_text(build_md(conf, curve, extra_mdirs))
    report = build_report(conf, curve)
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text(report)

    n_report_lines = len(report.rstrip("\n").splitlines())
    print(f"[n5_tables] m{CONF_M}: {conf['valid_runs']}/{conf['expected_runs']} valid, "
          f"{len(gaps)} gaps, {len(anomalies)} anomalies, "
          f"unexpected cells: {unexpected or 'none'}")
    for ds in DATASETS:
        if ds in ds_summ:
            s = ds_summ[ds]
            print(f"[n5_tables]   {LABELS.get(ds, ds)}: {fmt(s['mean'])} "
                  f"[{fmt(s['ci_lo'])}, {fmt(s['ci_hi'])}] "
                  f"vs TRACE {ref.TRACE_FINAL[ds]:.2f} -> {h2[ds]['verdict']} "
                  f"(retained {fmt(s['mib_total_mean'], 1)} MiB)")
    print(f"[n5_tables] H1: 5-ds mean {fmt(h1['mean'])} "
          f"[{fmt(h1['ci_lo'])}, {fmt(h1['ci_hi'])}] vs TS-ACL "
          f"{ref.TS_ACL_MEAN:.2f}, retained {fmt(h1['mean_retained_mib'], 1)} MiB "
          f"-> {h1['verdict']}")
    print(f"[n5_tables] H2 mean vs TRACE {ref.TRACE_MEAN:.2f} -> "
          f"{h2_mean['verdict']}")
    parts = []
    for m_value in CURVE_MS + [N4_REF_M]:
        c = curve[f"m{m_value}"]
        parts.append(f"m{m_value} {c['n_cells_present']}/25"
                     f"{' partial' if c['partial'] else ''} "
                     f"{fmt(c['five_dataset_mean']['mean'])}")
    print("[n5_tables] curve (seed 0, 5-ds mean): " + " | ".join(parts))
    print(f"[n5_tables] wrote {OUT_JSON.relative_to(REPO_ROOT)}, "
          f"{OUT_MD.relative_to(REPO_ROOT)}, "
          f"{REPORT_MD.relative_to(REPO_ROOT)} ({n_report_lines} lines)")


if __name__ == "__main__":
    main()
