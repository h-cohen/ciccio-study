"""Summarize TRACE validation runs: accuracy vs published, memory, wall time.

    python -m trace_cil.summarize --runs runs/trace_val

Reads ``metrics.json`` from every ``<dataset>_o<O>_s<S>`` directory plus the
ledger, and prints one line per run.  Read-only: no training, no writes.
Datasets without a published TRACE number (``speech_logmel``) are printed
without the "published/diff" columns.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .benchmark_metrics import benchmark_metrics, pooled_steps_from_stages

# paper Table 2 (arXiv:2610.35727v1): final test accuracy %, retained MiB
PUBLISHED = {
    "har": (90.06, 4.94),
    "uwave": (93.22, 6.10),
    "dailysports": (98.52, 12.01),
    "wisdm": (80.02, 11.96),
    "grabmyo": (82.46, 10.82),
}
PUBLISHED_MACRO = (88.85, 9.17)


def _benchmark(report: dict) -> dict:
    """Main-repo metrics; recomputed for reports written before they existed."""
    evaluation = report["evaluation"]
    if "benchmark_metrics" in evaluation:
        return evaluation["benchmark_metrics"]
    return benchmark_metrics(evaluation["accuracy_matrix"],
                             pooled_steps_from_stages(report["stages"]))


def summarize(root: Path) -> list[dict]:
    rows = []
    for run_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        path = run_dir / "metrics.json"
        if not path.is_file():
            continue
        report = json.loads(path.read_text())
        protocol = report["protocol"]
        dataset = protocol["dataset"]
        metrics = _benchmark(report)
        published = PUBLISHED.get(dataset)
        acc, mem = published if published else (None, None)
        rows.append({
            "run_id": f"{dataset}_o{protocol['order']}_s{protocol['seed']}",
            "dataset": dataset,
            "acc": metrics["final_acc"],
            "pooled": report["evaluation"]["pooled_final_accuracy"],
            "published": acc,
            "diff": None if acc is None else metrics["final_acc"] - acc,
            "mib": report["retained_state"]["total_mib"],
            "published_mib": mem,
            "seconds": report["duration_sec"],
        })
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/trace_val"))
    args = parser.parse_args(argv)
    rows = summarize(args.runs)
    if not rows:
        print("no completed runs")
        return 1
    for row in rows:
        if row["published"] is None:
            print(f"{row['run_id']:<22} final_acc={row['acc']:6.2f} "
                  f"pooled={row['pooled']:6.2f} "
                  f"MiB={row['mib']:5.2f} {row['seconds']/60:5.1f} min")
            continue
        print(f"{row['run_id']:<22} final_acc={row['acc']:6.2f} "
              f"(pub {row['published']:6.2f}, d={row['diff']:+5.2f}) "
              f"pooled={row['pooled']:6.2f} "
              f"MiB={row['mib']:5.2f} (pub {row['published_mib']:5.2f}) "
              f"{row['seconds']/60:5.1f} min")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

