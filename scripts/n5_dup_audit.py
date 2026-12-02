"""N5-RANK duplicate audit: pre-lift F2 fit rows over the full N5 grid.

Offline diagnostic, no model fitting: for every dataset x order 0-4 x seed 0-4
(the N5 grid) the run's own feature path (``src.x26_br.features``: F2 with
MiniRocket parameters + standardiser fitted on the task-0 fit rows only, cache
when present, otherwise built in memory with the same code) is read, and the
**full fit set** (all tasks together) is scanned for

* exact duplicate rows (bitwise equal float32 pre-lift rows),
* positive-proportional rows (each row normalised to unit norm, rounded to
  1e-6 and hashed -- the N5-RANK guard's key; a hit is an exact duplicate or a
  positive multiple of an earlier row), and
* all-zero rows,

counting the rows beyond the first occurrence of each group and how many of
those groups carry conflicting class labels.  The per-task counts of the
production guard (``n5_primal.duplicate_row_count``) are recorded as well: they
are what actually trips ``rank_deficient_evidence`` at run time (the guard is
within-task; the full-fit-set numbers above are the stronger, cross-task view).

Nothing is written except one small JSON per cell under
``results/raw_n5_rank/dup_audit/`` and the markdown report
``experiments/reports/n5_dup_audit.md``.

    uv run python scripts/n5_dup_audit.py --datasets har uwave
    uv run python scripts/n5_dup_audit.py            # full grid (slow: GrabMyo)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

DATASETS = ("har", "uwave", "dailysports", "wisdm", "grabmyo")
ORDERS = tuple(range(5))
SEEDS = tuple(range(5))
JSON_DIR = REPO_ROOT / "results" / "raw_n5_rank" / "dup_audit"
REPORT = REPO_ROOT / "experiments" / "reports" / "n5_dup_audit.md"
ROUND = 6                       # decimals of the unit-norm row hash (guard)
CHUNK = 4096


def _digest(row: bytes) -> bytes:
    return hashlib.blake2b(row, digest_size=16).digest()


def _scan(rows: np.ndarray, y: np.ndarray) -> dict:
    """Group the rows by (bitwise identity, unit-norm key) and count."""
    rows = np.asarray(rows)
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    n = int(rows.shape[0])
    assert rows.ndim == 2 and n == y.size and n > 0
    assert np.isfinite(rows).all(), "non-finite feature row"
    width = int(rows.nbytes // n)

    exact: dict[bytes, list] = {}          # key -> [count, set(labels)]
    prop: dict[bytes, list] = {}
    n_zero = 0
    for i0 in range(0, n, CHUNK):
        i1 = min(i0 + CHUNK, n)
        blk = np.ascontiguousarray(rows[i0:i1])
        buf = memoryview(blk).cast("B")
        for j in range(int(blk.shape[0])):
            raw = bytes(buf[j * width:(j + 1) * width])
            lab = int(y[i0 + j])
            key = _digest(raw)
            g = exact.setdefault(key, [0, set()])
            g[0] += 1
            g[1].add(lab)
        f64 = blk.astype(np.float64)
        nrm = np.sqrt(np.einsum("ij,ij->i", f64, f64))
        zero = ~(nrm > 0.0)
        n_zero += int(zero.sum())
        sel = np.flatnonzero(~zero)
        if sel.size:
            u = np.round(f64[sel] / nrm[sel][:, None], ROUND) + 0.0
            for j, row in zip(sel, u):
                key = _digest(np.ascontiguousarray(row).tobytes())
                g = prop.setdefault(key, [0, set()])
                g[0] += 1
                g[1].add(int(y[i0 + int(j)]))

    def _summ(groups: dict) -> tuple[int, int, int]:
        dup = sum(c - 1 for c, _ in groups.values())
        conflict = sum(1 for c, labs in groups.values() if c > 1
                       and len(labs) > 1)
        n_groups = sum(1 for c, _ in groups.values() if c > 1)
        return int(dup), int(conflict), int(n_groups)

    exact_dup, exact_conflict, exact_groups = _summ(exact)
    prop_dup, prop_conflict, prop_groups = _summ(prop)
    assert exact_dup <= prop_dup
    return {
        "n_rows": n, "d_raw": int(rows.shape[1]),
        "exact_dup_rows": exact_dup, "exact_dup_groups": exact_groups,
        "exact_conflict_groups": exact_conflict,
        "prop_dup_rows": prop_dup, "prop_dup_groups": prop_groups,
        "prop_conflict_groups": prop_conflict,
        "zero_rows": n_zero,
        "n_distinct_rows": n - exact_dup,
    }


def _worker(args: dict) -> dict:
    """One grid cell: features (cache or build) + the full-fit-set scan."""
    if args.get("uuid"):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args["uuid"])
        device = "cuda:0"
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        device = "cpu"
    # few BLAS threads per worker: OpenBLAS spins, and several 8-thread
    # workers on one host collapse (measured 25x on dailysports)
    n_thr = str(int(os.environ.get("N5_AUDIT_THREADS", "4")))
    for var in ("X26_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = n_thr

    import torch

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(int(n_thr))

    from src import n5_primal as n5p
    from src import x25_feats as xf
    from src import x26_br as brmod

    dataset, order, seed = args["dataset"], int(args["order"]), int(args["seed"])
    t0 = time.perf_counter()
    feats = brmod.features(dataset, order, seed, int(xf.MINI_KERNELS),
                           str(xf.CACHE_ROOT), device, 64, None, verbose=False)
    t_feat = time.perf_counter() - t0
    Z = feats["Z_fit"]
    y = np.asarray(feats["y_tr"], dtype=np.int64)
    fit_idx = [np.asarray(i, dtype=np.int64) for i in feats["sp"]["fit_idx"]]
    tasks = feats["sp"]["tasks"]
    assert Z.shape[0] == int(y.size)
    # the FULL fit set = the union of the per-task fit rows (80 % of train);
    # the early-stop/val rows of the TSCIL split are never folded in
    rows = np.concatenate(fit_idx)
    assert np.unique(rows).size == rows.size
    Zf, yf = Z[rows], y[rows]

    t0 = time.perf_counter()
    rec = _scan(Zf, yf)
    # production guard, task by task (what actually trips the sticky flag)
    guard = [int(n5p.duplicate_row_count(Z[idx])) for idx in fit_idx]
    rec.update({
        "dataset": dataset, "order": order, "seed": seed,
        "cache_hit": bool(feats["cache_hit"]), "device": device,
        "n_tasks": len(tasks), "guard_dup_rows_per_task": guard,
        "guard_fires": bool(any(g > 0 for g in guard)),
        "guard_dup_rows_total": int(sum(guard)),
        "sec_feat": round(float(t_feat), 1),
        "sec_scan": round(float(time.perf_counter() - t0), 1),
    })
    del Z, y, Zf, yf, feats
    out = JSON_DIR / f"{dataset}_o{order}_s{seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2) + "\n")
    return rec


def _free_uuids() -> list[str]:
    try:
        from src.n4_run import free_gpus_n4

        return [u for _i, u in free_gpus_n4(500)]
    except Exception as exc:                        # pragma: no cover
        print(f"[dup-audit] gpu probe failed ({exc!r}); using CPU", flush=True)
        return []


def _run_dataset(dataset: str, max_parallel: int, use_gpu: bool,
                 force: bool, orders=ORDERS, seeds=SEEDS) -> list[dict]:
    cells = [{"dataset": dataset, "order": o, "seed": s}
             for o in orders for s in seeds]
    todo = [c for c in cells if force or not (
        JSON_DIR / f"{dataset}_o{c['order']}_s{c['seed']}.json").is_file()]
    if not todo:
        print(f"[dup-audit] {dataset}: all {len(cells)} cells cached", flush=True)
        return [json.loads((JSON_DIR / f"{dataset}_o{c['order']}_s{c['seed']}.json")
                           .read_text()) for c in cells]
    uuids = _free_uuids() if use_gpu else []
    for i, cell in enumerate(todo):
        cell["uuid"] = uuids[i % len(uuids)] if uuids else None
    print(f"[dup-audit] {dataset}: {len(todo)} cells, "
          f"{max_parallel} worker(s), {len(uuids)} gpu(s)", flush=True)
    out: list[dict] = []
    t0 = time.perf_counter()
    if max_parallel <= 1:
        for cell in todo:
            rec = _worker(cell)
            out.append(rec)
            print(f"[dup-audit] {dataset} o{rec['order']} s{rec['seed']}: "
                  f"n={rec['n_rows']} exact={rec['exact_dup_rows']} "
                  f"prop={rec['prop_dup_rows']} zero={rec['zero_rows']} "
                  f"guard={rec['guard_dup_rows_total']} "
                  f"({rec['sec_feat']:.0f}+{rec['sec_scan']:.0f}s, "
                  f"{time.perf_counter() - t0:.0f}s)", flush=True)
    else:
        import multiprocessing as mp

        ctx = mp.get_context("spawn")       # fresh interpreter: CUDA env per worker
        with ProcessPoolExecutor(max_workers=int(max_parallel),
                                 mp_context=ctx) as pool:
            futs = {pool.submit(_worker, cell): cell for cell in todo}
            for fut in as_completed(futs):
                rec = fut.result()
                out.append(rec)
                print(f"[dup-audit] {dataset} o{rec['order']} s{rec['seed']}: "
                      f"n={rec['n_rows']} exact={rec['exact_dup_rows']} "
                      f"prop={rec['prop_dup_rows']} zero={rec['zero_rows']} "
                      f"guard={rec['guard_dup_rows_total']} "
                      f"({rec['sec_feat']:.0f}+{rec['sec_scan']:.0f}s, "
                      f"{time.perf_counter() - t0:.0f}s)", flush=True)
    for c in cells:                     # cached cells of an earlier pass
        p = JSON_DIR / f"{dataset}_o{c['order']}_s{c['seed']}.json"
        if p.is_file() and not any(r["order"] == c["order"]
                                   and r["seed"] == c["seed"] for r in out):
            out.append(json.loads(p.read_text()))
    assert len(out) == len(cells), (dataset, len(out))
    return out


def _table(records: dict[str, list[dict]]) -> str:
    lines = [
        "| dataset | runs | fit rows | exact dup rows | proportional rows "
        "| zero rows | conflict groups (exact / prop) | runs w/ any dup "
        "| runs w/ guard hit | guard dup rows |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    tot_conflict = 0
    for dataset in DATASETS:
        recs = records.get(dataset) or []
        if not recs:
            lines.append(f"| {dataset} | not run | | | | | | | | |")
            continue
        n_rows = sum(r["n_rows"] for r in recs)
        ex = sum(r["exact_dup_rows"] for r in recs)
        pr = sum(r["prop_dup_rows"] for r in recs)
        zr = sum(r["zero_rows"] for r in recs)
        ec = sum(r["exact_conflict_groups"] for r in recs)
        pc = sum(r["prop_conflict_groups"] for r in recs)
        tot_conflict += pc
        any_dup = sum(1 for r in recs
                      if r["exact_dup_rows"] or r["prop_dup_rows"]
                      or r["zero_rows"])
        fires = sum(1 for r in recs if r["guard_fires"])
        gdup = sum(r["guard_dup_rows_total"] for r in recs)
        lines.append(
            f"| {dataset} | {len(recs)} | {n_rows} | {ex} | {pr} | {zr} "
            f"| {ec} / {pc} | {any_dup} | {fires} | {gdup} |")
    lines.append("")
    lines.append(f"Total conflicting groups (full fit set, proportional "
                 f"key): **{tot_conflict}**.")
    return "\n".join(lines)


def _details(records: dict[str, list[dict]]) -> str:
    hot = [r for recs in records.values() for r in recs
           if r["exact_dup_rows"] or r["prop_dup_rows"] or r["zero_rows"]
           or r["guard_fires"]]
    if not hot:
        return "No cell of the grid has a duplicate, proportional or zero row."
    lines = ["| cell | n rows | exact dup | proportional | zero | conflict "
             "groups (exact / prop) | guard rows per task |",
             "|---|---|---|---|---|---|---|"]
    for r in sorted(hot, key=lambda r: (r["dataset"], r["order"], r["seed"])):
        lines.append(
            f"| {r['dataset']} o{r['order']} s{r['seed']} | {r['n_rows']} "
            f"| {r['exact_dup_rows']} | {r['prop_dup_rows']} "
            f"| {r['zero_rows']} | {r['exact_conflict_groups']} / "
            f"{r['prop_conflict_groups']} | {r['guard_dup_rows_per_task']} |")
    return "\n".join(lines)


def load_records() -> dict[str, list[dict]]:
    """Every cell JSON written so far, grouped by dataset."""
    records: dict[str, list[dict]] = {}
    for ds in DATASETS:
        recs = []
        for order in ORDERS:
            for seed in SEEDS:
                p = JSON_DIR / f"{ds}_o{order}_s{seed}.json"
                if p.is_file():
                    recs.append(json.loads(p.read_text()))
        if recs:
            records[ds] = recs
    return records


def write_report(records: dict[str, list[dict]], path: Path = REPORT) -> Path:
    n_cells = sum(len(v) for v in records.values())
    n_rows = sum(r["n_rows"] for v in records.values() for r in v)
    n_hit = sum(1 for v in records.values() for r in v if r["guard_fires"])
    n_dup = sum(1 for v in records.values() for r in v
                if r["exact_dup_rows"] or r["prop_dup_rows"] or r["zero_rows"])
    n_missed = sum(1 for v in records.values() for r in v
                   if (r["exact_dup_rows"] or r["prop_dup_rows"]
                       or r["zero_rows"]) and not r["guard_fires"])
    lines = [
        "# N5 duplicate audit (pre-lift F2 fit rows, full N5 grid)",
        "",
        f"Generated {time.strftime('%Y-%m-%d %H:%M')} by "
        "`scripts/n5_dup_audit.py`. Read-only diagnostic, no model fitting:",
        "the run's own feature path (`src.x26_br.features`, F2, MiniRocket",
        "parameters and standardiser fitted on the task-0 fit rows only) is",
        "read from the x25 cache when present, otherwise built in memory with",
        "the same code. Scan space: the **full fit set** of a cell (all tasks",
        "together, i.e. cross-task duplicates included).",
        "",
        f"- cells: {n_cells} (dataset x order 0-4 x seed 0-4), fit rows scanned: "
        f"{n_rows}",
        "- *exact dup rows*: rows bitwise equal to an earlier row.",
        "- *proportional rows*: rows whose unit-norm vector, rounded to 1e-6,",
        "  equals an earlier row's (the N5-RANK guard key: exact duplicates and",
        "  positive multiples; a superset of the exact duplicates).",
        "- *conflict groups*: groups with >1 row whose labels differ.",
        "- *guard rows*: per-task count of `n5_primal.duplicate_row_count`,",
        "  i.e. what actually sets the sticky `rank_deficient_evidence` (the",
        "  guard is within-task; the columns to its left are cross-task too).",
        "",
        _table(records),
        "",
        "## Cells with duplicates / proportional / zero rows",
        "",
        _details(records),
        "",
        "## Reading",
        "",
        f"{n_dup} of {n_cells} cells contain duplicate/proportional rows; "
        f"{n_hit} of them",
        "trip the N5-RANK data guard, which is *within-task*: a cell whose",
        "duplicates are always in different tasks keeps the interpolating",
        f"identity ({n_missed} cell(s) here). A cell that trips the guard uses",
        "the x9 stable GCV form (`rss0` from the difference) from that task on,",
        "i.e. the pre-N5-FIX lambda path for the rest of the run.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS),
                    choices=list(DATASETS))
    ap.add_argument("--max-parallel", type=int, default=None,
                    help="workers per dataset (default 5, GrabMyo 3: ~40 GiB "
                         "peak RAM each)")
    ap.add_argument("--cpu", action="store_true", help="no GPU")
    ap.add_argument("--force", action="store_true", help="redo cached cells")
    ap.add_argument("--orders", nargs="+", type=int, default=list(ORDERS),
                    help="orders to scan (default 0-4; split a long dataset "
                         "over two processes)")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--report", default=str(REPORT))
    ap.add_argument("--report-only", action="store_true",
                    help="regenerate the report from the cached cell JSONs")
    args = ap.parse_args(argv)

    JSON_DIR.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        write_report(load_records(), Path(args.report))
        print(f"[dup-audit] report -> {args.report}", flush=True)
        return 0
    records: dict[str, list[dict]] = {}
    for dataset in args.datasets:
        par = args.max_parallel
        if par is None:
            par = 3 if dataset == "grabmyo" else 5
        _run_dataset(dataset, int(par), not args.cpu, bool(args.force),
                     tuple(args.orders), tuple(args.seeds))
        write_report(load_records(), Path(args.report))
        print(f"[dup-audit] report -> {args.report}", flush=True)
    print("[dup-audit] done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
