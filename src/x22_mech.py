"""Spec x22_freerocket Part M: PPV saturation mechanism diagnostic.

GrabMyo, order 0, seed 0.  MiniRocket (aeon parameters, PPV pooling) on the
[x, |x|, env(8)] input, with the quantile biases fitted from

    (a) the task-0 fit rows only          (the legitimate, leak-free choice)
    (b) the fit rows of all classes       (the leaky x17-style choice)

For the TEST samples, split into task-0 classes and unseen classes and report

    * the fraction of PPV feature values below 0.02 or above 0.98,
    * the mean (over features) per-feature variance of PPV across the samples,

for (a) and (b).  The hypothesis is supported only if (a) saturates clearly
more than (b) on the unseen classes.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "raw_x22" / "mech"
SAT_LO = 0.02
SAT_HI = 0.98


def _stats(Z: np.ndarray) -> dict:
    Z = np.asarray(Z, dtype=np.float64)
    assert Z.ndim == 2 and Z.shape[0] > 1
    assert Z.min() >= 0.0 and Z.max() <= 1.0
    lo = float(np.mean(Z < SAT_LO))
    hi = float(np.mean(Z > SAT_HI))
    per_feature_var = Z.var(axis=0)
    return {
        "n_samples": int(Z.shape[0]),
        "n_features": int(Z.shape[1]),
        "frac_lt_002": lo,
        "frac_gt_098": hi,
        "frac_saturated": lo + hi,
        "frac_features_half_saturated": float(
            np.mean(np.mean((Z < SAT_LO) | (Z > SAT_HI), axis=0) > 0.5)),
        "mean_ppv": float(Z.mean()),
        "mean_feature_var": float(per_feature_var.mean()),
        "median_feature_var": float(np.median(per_feature_var)),
    }


def run(dataset: str = "grabmyo", order_idx: int = 0, seed: int = 0,
        n_kernels: int = 10_000, device: str = "cuda:0",
        batch: int = 64, verbose: bool = True) -> dict:
    from src import x13_minirocket as mr
    from src import x22_features as xf
    from src.tscil_data import class_order, task_classes

    t0 = time.perf_counter()
    b = xf.splits(dataset, seed)
    y_fit, y_tst = b["y_fit"], b["y_tst"]
    tasks = task_classes(dataset, class_order(dataset, order_idx), "all")
    rows0 = np.flatnonzero(np.isin(y_fit, tasks[0]))
    assert rows0.size > 100

    A_fit = xf.channels(b["X_fit"], dataset)
    A_tst = xf.channels(b["X_tst"], dataset)
    if verbose:
        print(f"[x22 M] inputs {A_fit.shape} {A_tst.shape}", flush=True)

    params = {}
    ppv = {}
    for tag, rows in (("a", rows0), ("b", np.arange(y_fit.size))):
        t1 = time.perf_counter()
        params[tag] = mr.fit_params(A_fit[rows], n_kernels=int(n_kernels),
                                    seed=int(seed))
        got = mr.transform_poolings(A_tst, params[tag], poolings=("ppv",),
                                    device=device, batch=int(batch))
        ppv[tag] = got["ppv"]
        if verbose:
            print(f"[x22 M] biases ({tag}) rows={rows.size} "
                  f"F={ppv[tag].shape[1]} {time.perf_counter() - t1:.1f}s",
                  flush=True)
    assert ppv["a"].shape == ppv["b"].shape

    seen_mask = np.isin(y_tst, tasks[0])
    groups = {"task0": np.flatnonzero(seen_mask),
              "unseen": np.flatnonzero(~seen_mask)}
    assert groups["task0"].size > 0 and groups["unseen"].size > 0

    rows = []
    for tag in ("a", "b"):
        for gname, idx in groups.items():
            st = _stats(ppv[tag][idx])
            st.update({"biases": tag, "group": gname})
            rows.append(st)

    out = {
        "dataset": dataset, "order": int(order_idx), "seed": int(seed),
        "n_kernels": int(n_kernels), "task0_classes": [int(c) for c in tasks[0]],
        "n_task0_test": int(groups["task0"].size),
        "n_unseen_test": int(groups["unseen"].size),
        "rows": rows,
        "sec": float(time.perf_counter() - t0),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    a_u = next(r for r in rows if r["biases"] == "a" and r["group"] == "unseen")
    b_u = next(r for r in rows if r["biases"] == "b" and r["group"] == "unseen")
    out["unseen_delta_sat"] = a_u["frac_saturated"] - b_u["frac_saturated"]
    out["supported"] = bool(
        a_u["frac_saturated"] > b_u["frac_saturated"]
        and a_u["frac_saturated"] >= 1.25 * max(b_u["frac_saturated"], 1e-9))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "mech.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def table_md(mech: dict) -> list[str]:
    lines = [
        "| biases fitted on | test group | n | PPV < 0.02 | PPV > 0.98 | "
        "saturated | features >50% saturated | mean per-feature var |",
        "|---|---|---|---|---|---|---|---|",
    ]
    label = {"a": "(a) task-0 fit rows", "b": "(b) all-class fit rows"}
    for r in mech["rows"]:
        lines.append(
            f"| {label[r['biases']]} | {r['group']} | {r['n_samples']} | "
            f"{100 * r['frac_lt_002']:.2f}% | {100 * r['frac_gt_098']:.2f}% | "
            f"{100 * r['frac_saturated']:.2f}% | "
            f"{100 * r['frac_features_half_saturated']:.2f}% | "
            f"{r['mean_feature_var']:.3e} |")
    return lines


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="x22 Part M diagnostic")
    ap.add_argument("--dataset", default="grabmyo")
    ap.add_argument("--order", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kernels", type=int, default=10_000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args(argv)
    out = run(args.dataset, args.order, args.seed, args.kernels,
              device=args.device, batch=args.batch)
    print("\n".join(table_md(out)))
    print(f"unseen saturated delta (a)-(b): "
          f"{100 * out['unseen_delta_sat']:.2f} pt; "
          f"supported={out['supported']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
