"""Regenerate ``paper/fig_memory_curve.png``: final accuracy $A_T$ vs retained state.

Read-only over the raw run records:

* accuracy per dataset = mean of ``rules.R3.final_acc`` over class orders 0-4, seed 0;
* retained state = **max** over the five datasets of ``rules.R3.retained_mib``
  (branch R + branch G; the data-free lift weights are excluded), i.e. the
  worst-case dataset, which is the MiB column of ``paper/tab_curve.tex``.

M = 18500 is the main configuration and is highlighted.  The plotted numbers
are exactly those of ``paper/tab_curve.tex`` (seed 0, five class orders); this
script only redraws the figure and changes no data.

Usage::

    uv run python scripts/make_fig_memory_curve.py            # writes the paper PNG
    uv run python scripts/make_fig_memory_curve.py --check    # print the numbers only
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import reference_numbers as ref  # noqa: E402

DATASETS = ref.DATASETS
DATASET_LABEL = {
    "har": "HAR",
    "uwave": "UWave",
    "dailysports": "DailySports",
    "wisdm": "WISDM",
    "grabmyo": "GrabMyo",
}
# lift width -> directory holding the seed-0 cell records
CURVE_RUNS = {
    2500: "results/raw_n5_prereg/m2500",
    5000: "results/raw_n5_prereg/m5000",
    10000: "results/raw_n5_prereg/m10000",
    15000: "results/raw_n5_prereg/m15000",
    18500: "results/raw_n10/m18500",
    20000: "results/raw_n5_prereg/m20000",
}
MAIN_M = 18500
N_ORDERS = 5

PANELS = [("mean", "5-dataset mean")] + [
    (ds, DATASET_LABEL[ds]) for ds in DATASETS
]

LINE = "#1155cc"
HILITE = "#e8770a"
TRACE_GREY = "#6b6b6b"
GRID = "#e2e2e2"


def _cell(path: Path) -> tuple[float, float]:
    with open(path / "metrics.json") as fh:
        rec = json.load(fh)
    return float(rec["rules"]["R3"]["final_acc"]), float(
        rec["rules"]["R3"]["retained_mib"]
    )


def collect() -> dict:
    """Return {'M': ..., 'mib': ..., 'acc': {dataset: [per-order accs]}}."""
    out: dict[int, dict] = {}
    for m, rel in sorted(CURVE_RUNS.items()):
        root = ROOT / rel
        acc: dict[str, list[float]] = {ds: [] for ds in DATASETS}
        mem: list[float] = []
        for ds in DATASETS:
            for order in range(N_ORDERS):
                cell = root / f"{ds}_o{order}_s0"
                if not cell.is_dir():
                    continue
                a, r = _cell(cell)
                acc[ds].append(a)
                mem.append(r)
        missing = [ds for ds, v in acc.items() if len(v) != N_ORDERS]
        if missing or not mem:
            raise SystemExit(f"M={m}: incomplete seed-0 cells ({missing}) under {root}")
        out[m] = {
            "mib": max(mem),  # worst-case dataset, matches tab_curve.tex
            "acc": {ds: statistics.mean(v) for ds, v in acc.items()},
        }
    return out


def figure(data: dict, png: Path) -> None:
    ms = sorted(data)
    mib = [data[m]["mib"] for m in ms]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#cccccc",
            "axes.linewidth": 0.9,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(12.9, 7.3), dpi=120)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.80, bottom=0.10,
                        hspace=0.42, wspace=0.22)

    for ax, (key, title) in zip(axes.ravel(), PANELS):
        if key == "mean":
            ys = [
                statistics.mean(data[m]["acc"].values()) for m in ms
            ]
            trace = ref.TRACE_MEAN
        else:
            ys = [data[m]["acc"][key] for m in ms]
            trace = ref.TRACE_FINAL[key]

        ax.set_xscale("log")
        ax.plot(mib, ys, color=LINE, lw=2.0, marker="o", ms=4.2, zorder=3)
        i_main = ms.index(MAIN_M)
        ax.plot(
            mib[i_main], ys[i_main], marker="o", ms=9.5, color=HILITE,
            markeredgecolor="white", markeredgewidth=1.2, zorder=4,
        )
        ax.axhline(trace, color=TRACE_GREY, ls="--", lw=1.1, zorder=1)
        ax.text(
            mib[0] * 0.62, trace + (max(ys) - min(min(ys), trace)) * 0.012,
            f"TRACE {trace:.2f}", color=TRACE_GREY, fontsize=8.6, va="bottom",
        )

        # value annotations: smallest M and the main configuration
        ax.annotate(
            f"{ys[0]:.2f}", (mib[0], ys[0]), textcoords="offset points",
            xytext=(4, -14), ha="left", fontsize=9.2, color=LINE,
        )
        ax.annotate(
            f"{ys[i_main]:.2f}", (mib[i_main], ys[i_main]),
            textcoords="offset points", xytext=(0, 9), ha="right",
            fontsize=9.2, color="#111111", fontweight="bold",
        )

        lo = min(min(ys), trace)
        hi = max(ys)
        pad = (hi - lo) * 0.10
        ax.set_ylim(lo - pad * 1.6, hi + pad * 0.9)
        ax.set_xlim(13, 1150)

        ax.xaxis.set_major_locator(FixedLocator([10, 30, 100, 300, 1000]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="both", labelsize=9, colors="#333333",
                       length=3, color="#bbbbbb")
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

        ax.set_title(title, fontsize=13.5, fontweight="bold", color="#111111",
                     pad=8)
        ax.set_xlabel("retained state (MiB)", fontsize=10, color="#333333")

    fig.suptitle(
        r"CICCIO: final $A_T$ vs retained state (lift width M = 2.5k to 20k)",
        fontsize=16, fontweight="bold", x=0.055, y=0.965, ha="left",
        color="#111111",
    )
    fig.text(
        0.055, 0.905,
        "Seed 0, mean over class orders 0-4. Orange = main configuration "
        "M=18.5k (665 MiB). Dashed = TRACE (9.17 MiB). x log scale, own y range "
        "per panel.",
        fontsize=10.2, color="#555555", ha="left",
    )

    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=120, facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "paper" / "fig_memory_curve.png"))
    ap.add_argument("--check", action="store_true",
                    help="print the plotted numbers, do not write the PNG")
    args = ap.parse_args()

    data = collect()
    for m in sorted(data):
        acc = data[m]["acc"]
        print(
            f"M={m:6d}  MiB={data[m]['mib']:6.1f}  "
            + "  ".join(f"{DATASET_LABEL[ds]}={acc[ds]:.2f}" for ds in DATASETS)
            + f"  mean={statistics.mean(acc.values()):.2f}"
        )
    if not args.check:
        figure(data, Path(args.out))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
