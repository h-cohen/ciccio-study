"""make_tables: pooled column, SD labels, decision block, missing-condition tolerance.

Uses a synthetic raw-run fixture because load_runs intentionally skips --dry-run
outputs, so the existing dry results cannot exercise the aggregation paths.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from scripts.make_tables import build_decision, load_runs, summarize, write_tables


def _metrics(run_id, dataset, cond, order_idx, acc, pooled):
    return {
        "run_id": run_id,
        "dataset": dataset,
        "cond": cond,
        "order_idx": order_idx,
        "seed": 0,
        "dry_run": False,
        "final_acc": acc,
        "acc_per_task": [acc - 1.0, pooled],
        "avg_inc_acc": acc,
        "avg_forgetting": 1.0,
        "oracle_final_acc": acc + 0.5,
        "memory_mib": {"float32": 1.0, "float64": 2.0},
    }


@pytest.fixture()
def raw_fixture(tmp_path):
    """HAR with C1/C2/C3, UWave with C1 only: one missing condition/dataset."""
    raw = tmp_path / "raw"
    runs = []
    har_acc = [90.0, 91.0, 92.0, 93.0, 94.0]
    for o, acc in enumerate(har_acc):
        runs.append(_metrics(f"har_C1_o{o}_s0", "har", "C1", o, acc, acc + 0.5))
        runs.append(_metrics(f"har_C2_o{o}_s0", "har", "C2", o, 95.0, 95.5))
        runs.append(_metrics(f"har_C3_o{o}_s0", "har", "C3", o, 91.0, 91.5))
    for o in range(5):
        runs.append(_metrics(f"uwave_C1_o{o}_s0", "uwave", "C1", o, 80.0, 79.5))
    for m in runs:
        path = raw / m["run_id"] / "metrics.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(m))
    return raw, tmp_path


def test_pooled_and_sd_columns(raw_fixture):
    raw, _ = raw_fixture
    main = summarize(load_runs(raw))
    assert {"final_acc_sd_runs", "final_acc_sd_orders",
            "pooled_final_acc_mean"}.issubset(main.columns)
    har = main[(main["dataset"] == "har") & (main["cond"] == "C1")].iloc[0]
    assert har["final_acc_mean"] == pytest.approx(92.0)
    assert har["pooled_final_acc_mean"] == pytest.approx(92.5)
    assert har["final_acc_sd_runs"] == pytest.approx(np.std([90, 91, 92, 93, 94], ddof=1))
    assert har["final_acc_sd_orders"] == pytest.approx(np.std([90, 91, 92, 93, 94], ddof=1))
    mean_row = main[(main["dataset"] == "5-dataset mean") & (main["cond"] == "C1")].iloc[0]
    assert np.isnan(mean_row["final_acc_sd_runs"])
    assert mean_row["final_acc_sd_orders"] > 0
    assert mean_row["pooled_final_acc_mean"] == pytest.approx(86.0)


def test_decision_and_tables(raw_fixture):
    raw, tmp_path = raw_fixture
    main = summarize(load_runs(raw))
    agg_dir = tmp_path / "agg"
    agg_dir.mkdir()
    main.to_csv(agg_dir / "main.csv", index=False, float_format="%.6f")
    paper = tmp_path / "paper"
    write_tables(pd.read_csv(agg_dir / "main.csv"), paper)

    decision = build_decision(main)
    overall = decision[decision["row_type"] == "overall"].iloc[0]
    assert overall["decision"] == "GO"  # 86.0 is between 84.61 and 88.85
    assert overall["borderline"] == "no"  # CI [85.02, 86.98] excludes both thresholds
    assert overall["thr_strong_go"] == 88.85 and overall["thr_go"] == 84.61

    by_ds = decision[decision["row_type"] == "per_dataset"].set_index("dataset")
    assert by_ds.loc["har", "c2_minus_c1"] == pytest.approx(3.0)
    assert by_ds.loc["har", "c2_flag_gt2"] == "yes"
    assert by_ds.loc["har", "c3_minus_c1"] == pytest.approx(-1.0)
    assert by_ds.loc["har", "c1_minus_n0"] == pytest.approx(92.0 - 89.55)
    # UWave has no C2/C3 and must not crash or fabricate gaps.
    assert np.isnan(by_ds.loc["uwave", "c2_minus_c1"])
    assert by_ds.loc["uwave", "c2_flag_gt2"] == ""
    assert by_ds.loc["uwave", "c1_minus_n0"] == pytest.approx(80.0 - 92.79)

    tex = (paper / "tab_main.tex").read_text()
    assert "C1 pooled" in tex and "TRACE N=0" in tex
    assert "89.55" in tex and "92.79" in tex
    assert "sd_runs" in tex and "sd_orders" in tex


def test_trace_n0_reference_numbers():
    from scripts import reference_numbers as ref
    assert ref.TRACE_N0_FINAL == {
        "har": 89.55, "uwave": 92.79, "dailysports": 98.69, "grabmyo": 73.82,
    }
    assert ref.TRACE_N0_MEAN == 88.71
    assert "wisdm" not in ref.TRACE_N0_FINAL


@pytest.mark.parametrize(("point", "lo", "hi", "expected", "borderline"), [
    (89.0, 87.0, 88.0, "STRONG_GO", "no"),
    (88.85, 87.0, 88.0, "STRONG_GO", "no"),
    (86.0, 84.0, 88.0, "GO", "yes"),
    (86.0, 87.0, 89.0, "GO", "yes"),
    (84.61, 83.0, 84.0, "GO", "no"),
    (80.0, 79.0, 81.0, "STOP", "no"),
])
def test_decision_thresholds(point, lo, hi, expected, borderline):
    main = pd.DataFrame([{
        "dataset": "5-dataset mean", "cond": "C1",
        "final_acc_mean": point, "ci95_lo": lo, "ci95_hi": hi,
    }])
    row = build_decision(main).iloc[0]
    assert row["decision"] == expected
    assert row["borderline"] == borderline


def test_missing_everything_is_tolerated(tmp_path):
    empty = pd.DataFrame()
    assert build_decision(empty).empty
    paper = tmp_path / "paper"
    write_tables(empty, paper)
    assert "no non-dry-run results" in (paper / "tab_main.tex").read_text()

    # One dataset, one run, no C2/C3: summary and decision must still build.
    raw = tmp_path / "raw"
    path = raw / "solo_C1_o0_s0" / "metrics.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(_metrics("solo_C1_o0_s0", "har", "C1", 0, 90.0, 90.5)))
    main = summarize(load_runs(raw))
    assert set(main["cond"]) == {"C1"}
    decision = build_decision(main)
    assert decision.iloc[0]["decision"] == "STRONG_GO"
    assert decision.iloc[0]["borderline"] == "no"  # degenerate CI at the point
