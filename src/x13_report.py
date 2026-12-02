"""Spec x13_novel report writer (<= 40 lines, one row per run).

Reads ``results/raw_x13/*/metrics.json`` and rewrites
``experiments/reports/x13_report.md`` under a file lock, so it can be called at
the end of every run without racing other probe processes.
"""

from __future__ import annotations

import fcntl
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT = REPO_ROOT / "experiments" / "reports" / "x13_report.md"
LOCK = REPO_ROOT / "experiments" / "reports" / ".x13_report.lock"

PROBE_ORDER = {f"N{i}": i for i in range(1, 7)}
FINDINGS = (
    "Findings (GrabMyo, val-selected; N2/N3/N5 use the first-pass ppv+max winner): "
    "amplitude poolings help every head (ridge ppv 62.56 -> all-four 64.56; lift ppv "
    "70.51 -> ppv+mpv 71.97); N2 spectral and N3 spatial channels HURT (-10.2 / -2.0 "
    "val at 20k) and the N6 descriptor combination is below base (76.13); K-lift "
    "ensembles never beat one lift of the same K*20k width (73.40 vs 73.57, 74.56 vs "
    "75.41, 76.07 vs 78.30 val); N5 peaks at LDA-1024 (61.18). Best: base ppv+mpv "
    "with a single 160k lift (79.27 val / 78.70 test), WISDM 85.37 val / 86.29 test "
    "vs the 81.59 bar; the exact arc-cos kernel (82.86 GrabMyo) is still unreached."
)
ACCEPTANCE = (
    "Infra: x12 arc-cos acceptance PASS (82.87 vs 82.86 +-0.3); N1 PPV block == aeon "
    "MiniRocket with max|diff| = 0.0 (bit-exact, univariate and 28-channel, real and "
    "synthetic data); N5 class statistics == batch statistics and order-invariant; "
    "lift/width heads match a float64 normal-equation reference; tests/test_x13.py "
    "16/16 pass. Ridge uses float32 Cholesky for d > n/2 (lambda < ~1e-3 is "
    "jitter-floored, recorded in checks.chol_jitter_abs)."
)


def load_rows(results_dir: str | Path) -> list[dict]:
    root = Path(results_dir) / "raw_x13"
    rows = []
    if not root.is_dir():
        return rows
    for f in sorted(root.glob("*/metrics.json")):
        try:
            m = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if m.get("dry_run"):
            continue
        rows.append(m)
    return rows


def _sort_key(m: dict):
    return (PROBE_ORDER.get(str(m.get("probe")), 9), m.get("dataset", ""),
            m.get("run_id", ""))


def _fmt_feat(m: dict) -> str:
    feats = m["variant"]
    if m.get("extras"):
        feats += "+" + "+".join(m["extras"])
    return feats


def render(rows: list[dict]) -> str:
    head = [
        "# x13_novel — training-free analytic recipes (GrabMyo first, then WISDM; "
        "seed 0, 80/10/10 split, lambda on val logspace(-6,7,27), test reporting only).",
        "| probe | dataset | features | pooling | head | d | val | test | lambda | "
        "mem MiB | time |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    body = []
    for m in sorted(rows, key=_sort_key):
        lam = m.get("lambda")
        lam_s = "n/a" if lam is None or lam != lam else f"{lam:.3g}"
        if m.get("edge"):
            lam_s += "*"
        secs = m.get("time_sec", {}).get("total", float("nan"))
        body.append(
            f"| {m.get('probe')} | {m.get('dataset')} | {_fmt_feat(m)} | "
            f"{m.get('pooling')} | {m.get('head_tag') or m.get('head')} | "
            f"{m.get('d')} | {m.get('val_acc'):.2f} | {m.get('test_acc'):.2f} | "
            f"{lam_s} | {m.get('retained_mib', 0):.0f} | {secs:.0f}s |")
    foot = [
        "",
        "mem MiB = fp32 retained state for an incremental deployment (ridge: "
        "(d+1)^2; lift: (M+1)^2; ensemble: K(M+1)^2; width: n_fit^2; "
        "qda/lda: d*p + C(p^2+p)); peak VRAM is in metrics.json. `*` = lambda at "
        "grid edge.",
        "Features: base = [x,|x|,env] conv channels; spec = +log rFFT mag channels "
        "+8-band log powers; spat = +bipolar 0-15/16-27 channels +4-band "
        "filter-bank cov (406/band); desc = base conv + descriptor blocks only. "
        "Bars: GrabMyo 73.11 (TRACE 82.46), WISDM 81.59 (TRACE 80.02).",
        FINDINGS,
        ACCEPTANCE,
    ]
    return "\n".join(head + body + foot) + "\n"


def write_report(results_dir: str | Path = str(REPO_ROOT / "results")) -> Path:
    rows = load_rows(results_dir)
    text = render(rows)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            tmp = REPORT.with_suffix(".md.tmp")
            tmp.write_text(text)
            tmp.replace(REPORT)
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)
    print(f"[x13] report {REPORT} ({len(rows)} runs)", flush=True)
    return REPORT


if __name__ == "__main__":
    write_report()
