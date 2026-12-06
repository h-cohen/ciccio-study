"""N5 driver: lift-width sweep of the N4 method (rule R3) with a state-only
branch-R solver.

Method = ``PREREG_N4.md`` exactly (branch G unchanged; branch R = F2 features +
ReLU lift + exact-recursive ridge with per-task GCV lambda; rule
``R3``: ``f(c) = w z(s_G)(c) + (1 - w) z(s_R)(c)``) with two changes required by
``PREREG_N5.md``:

* the lift width ``M`` is a run parameter (``--m``), and
* branch R solves from the retained sufficient statistics only (primal route,
  ``src/n5_primal.py``): no lifted rows of past tasks are kept in memory or on
  disk.  ``--solver dual`` delegates to the untouched N4 code
  (``src/x26_br.run_br``) for the equivalence check.

Branch G uses the input arm adopted by ``PREREG_N7`` (``--g-input AB``, the
default): MiniRocket sees the C input-normalised channels ``[x]`` only -- no
task-0 ZCA whitening, no ``|x|``, no ``MA(|x|, 8)``.  ``--g-input n4`` keeps
the untouched N4 channel block ``[x_w, |x|, MA(|x|, 8)]`` for the check.
``src/n5_ginput.py`` holds both arms (no monkeypatching); ``g_input`` is
recorded in every ``metrics.json``.

``--lambda-guard {none,n5b}`` (default ``none``, ``PREREG_N5b.md``) amends
the branch-R GCV lambda choice near ``n ~ d`` -- grid points whose
``RSS(lambda)/||Y||_F^2 < 1e-5`` are inadmissible when ``0.8 <= n/(M+1) <=
1.25`` -- and is primal-route only.  The default keeps the pre-registered
N5 rule bit for bit (the guard fields and the ``lambda_guard`` record key
appear only when ``n5b`` is passed), so the running/queued sweep jobs are
unaffected.

``--blocks B`` (default 1) splits branch R into B independent lifts of width
``m`` each (N9, ``experiments/specs/n9_block_ensemble.md``; the ``--m``
value is the *per-block* width, total lift width ``B x m``): distinct seeds
from :func:`src.n5_primal.block_seeds`, one packed ridge state and one GCV
lambda per block and task (the n5b guard applies per block), ``s_R`` = the
float64 mean of the B block scores, fusion unchanged.  ``blocks == 1``
keeps the single-lift path bit for bit and the ``blocks`` / ``m_total`` /
``block_*`` record keys appear only when B > 1; the ensemble is
primal-route only.  ``--gen-n9-grid`` writes the 20-job N9 pilot queue
(WISDM + GrabMyo, orders 0-4, seed 0, B=4 m=7500 and B=8 m=5000, pinned
``--g-input n4 --lambda-guard n5b``) that ``scripts/n9_launch.sh`` runs.

``w`` is **fixed at 0.75** (``W_R3``) for every dataset and every ``M``: there
is no task-0 VAL selection step in N5.  The per-run branch score matrices are
still saved (``scores.npz``, float32 ``G_t*``/``R_t*``, as in N4) so every rule
can be re-fused offline.

    uv run python -m src.n5_run --dry-run
    uv run python -m src.n5_run --m 10000 --solver primal \
        --out-dir results/raw_n5/m10000
    uv run python -m src.n5_run --job-file job.json
    uv run python -m src.n5_run --job-list jobs.txt --m 10000 \
        --out-dir results/raw_n5/m10000 --max-parallel 5

A job list is a text file of ``dataset order seed [solver] [out_dir]`` lines
(``#`` comments allowed) or a JSON list / ``{"jobs": [...]}``.  ``--job-list``
mode is a small supervisor: skip-existing, one worker per free GPU (mapped by
UUID, per-device ``nvidia-smi -i`` probe, as ``src/n4_run.free_gpus_n4``), a
host-RAM guard before every spawn, one retry (on CPU) after a failure, per-run
pid files in ``experiments/pids/`` and logs in ``experiments/logs/``.  Nothing
is ever killed.  ``scripts/n5_launch.sh`` wraps this in ``nohup``.

Runs are written to ``<out-dir>/<dataset>_o<order>_s<seed>/metrics.json`` and
``scores.npz``; ``experiments/results.jsonl`` is deliberately not touched (the
orchestrator appends paper runs after review).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_ID = "n5"
RESULTS_DIR = REPO_ROOT / "results" / "raw_n5"
DRY_RESULTS_DIR = REPO_ROOT / "results" / "raw_n5_dry"
LOG_DIR = REPO_ROOT / "experiments" / "logs"
PID_DIR = REPO_ROOT / "experiments" / "pids"
GPU_PYTHON = REPO_ROOT / "gpu" / ".venv" / "bin" / "python"

DATASETS = ("har", "uwave", "dailysports", "wisdm", "grabmyo")
# slowest first: the supervisor queues in this order when a job list carries
# no explicit priority (and the pre-registered grid uses it inside its groups)
DATASET_PRIO = ("grabmyo", "wisdm", "dailysports", "uwave", "har")
RULES = ("R3",)
RULE = "R3"
W_R3 = 0.75                      # fixed, no VAL selection in N5 (PREREG_N5)
SOLVERS = ("primal", "dual")
G_INPUTS = ("n4", "AB")          # PREREG_N7 adopted AB: MiniRocket sees [x]
G_INPUT = "AB"                   # default branch-G input arm
LAMBDA_GUARDS = ("none", "n5b")  # PREREG_N5b GCV lambda guard (default OFF)
LAMBDA_GUARD = "none"            # default: the PREREG_N5 rule, unchanged
BLOCKS = 1                       # N9 block ensemble (default: single lift)
# N9 pilot arms (experiments/specs/n9_block_ensemble.md): (B, per-block m).
# B=4 m=7500 ~ 430 MiB packed Gram, B=8 m=5000 ~ 382 MiB, both memory-matched
# to the single M=15000 arm (~429 MiB) whose seed-0 cells are the baseline.
N9_ARMS = ((4, 7_500), (8, 5_000))
N9_PILOT_DATASETS = ("grabmyo", "wisdm")   # the M-sensitive cells, N5 priority
N9_PILOT_JOBS = 20               # 2 arms x 2 datasets x orders 0-4, seed 0
N9_RESULTS_DIR = REPO_ROOT / "results" / "raw_n9"
DEFAULT_M = 10_000               # PREREG_N5 confirmatory arm
PREREG_M_CONFIRMATORY = 15_000   # PREREG_N5 confirmatory arm (125 runs)
PREREG_M_CURVE = (2_500, 5_000, 10_000, 20_000)   # exploratory curve points
PREREG_GRID_JOBS = 225           # 125 confirmatory + 100 curve (disclosed)
DRY_M = 400                      # as x26_run.DRY_M
DRY_KERNELS = 600                # as x26_run.DRY_KERNELS
DRY_P = 32                       # as x26_run.DRY_P
THREADS = 8
ATTEMPTS = 2
GPU_MAX_USED_MIB = 500
RAM_MIN_GIB = 24                 # host RAM guard for a normal run
GRABMYO_RAM_GIB = 40             # GrabMyo's F2 block + 10k-wide lift
DISPATCH_POLL_S = 10.0
DISPATCH_IDLE_S = 20.0
EXIT_LOCK_HELD = 75


# --------------------------------------------------------------------------- #
# paths / records
# --------------------------------------------------------------------------- #
def run_id(dataset: str, order: int, seed: int, dry: bool = False) -> str:
    return f"{dataset}_o{int(order)}_s{int(seed)}" + ("_dry" if dry else "")


def out_dir_for(base: str | Path, m: int) -> Path:
    """Default output tree of a lift width: ``<base>/m<M>``."""
    return Path(base) / f"m{int(m)}"


def resolve_out_dir(base: str | Path | None, m: int,
                    default_root: str | Path = RESULTS_DIR) -> Path:
    """Output tree of a run: an explicit ``--out-dir`` verbatim, else the default.

    Every mode (single, ``--dry-run``, ``--job-file``, ``--job-list``) resolves
    its tree here, so an explicit ``--out-dir`` is honored exactly -- the
    launcher passes ``results/raw_n5/m<M>`` and the runs land directly in
    ``<out-dir>/<dataset>_o<o>_s<s>/`` -- while the default appends the
    ``m<M>`` level exactly once (``<default_root>/m<M>``).
    """
    if base not in (None, ""):
        return Path(base)
    return out_dir_for(default_root, int(m))


def run_dir(out_dir: str | Path, dataset: str, order: int, seed: int,
            dry: bool = False) -> Path:
    return Path(out_dir) / run_id(dataset, order, seed, dry)


def _git_hash() -> tuple[str, bool]:
    try:
        sha = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                             check=True, capture_output=True,
                             text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status",
                                "--porcelain"], check=True, capture_output=True,
                               text=True).stdout.strip() != ""
        return sha, dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True


def peak_rss_mib() -> float:
    import resource

    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


# --------------------------------------------------------------------------- #
# branch G (input arm n4 | AB)
# --------------------------------------------------------------------------- #
def run_branch_g(dataset: str, order: int, seed: int,
                 g_input: str = G_INPUT, device: str | None = None,
                 n_kernels: int | None = None, p: int | None = None,
                 verbose: bool = True) -> dict:
    """Branch G of one run with ``g_input`` (``AB`` default, ``n4`` for N4).

    ``AB`` is the arm adopted by ``PREREG_N7`` (``[x]`` only, no whitening);
    ``n4`` is the untouched N4 front end.  ``src/n5_ginput`` holds both.
    """
    from src import n2_method as n2
    from src import n5_ginput

    g_input = str(g_input)
    assert g_input in G_INPUTS, g_input
    return n5_ginput.run_bg(
        dataset, order, seed, g_input=g_input,
        device=str(device or os.environ.get("X26_DEVICE", "cpu")),
        n_kernels=int(n_kernels if n_kernels is not None else n2.N_KERNELS),
        p=int(p if p is not None else n2.P_PCA), verbose=verbose)


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #
def _save_scores(path: Path, bg: dict, br: dict) -> None:
    arrs = {}
    for t, S in enumerate(bg["scores"]):
        arrs[f"G_t{t}"] = np.asarray(S, dtype=np.float32)
    for t, S in enumerate(br["scores"]):
        arrs[f"R_t{t}"] = np.asarray(S, dtype=np.float32)
    np.savez_compressed(path, **arrs)


def run_job(job: dict, verbose: bool = True) -> dict:
    """One (dataset, order, seed, M, solver) run; writes metrics + scores."""
    import torch

    prev_grad = torch.is_grad_enabled()
    torch.set_grad_enabled(False)
    try:
        return _run_job_impl(job, verbose=verbose)
    finally:
        torch.set_grad_enabled(prev_grad)


def _run_job_impl(job: dict, verbose: bool = True) -> dict:
    import torch

    from src import n2_method as n2
    from src import n5_primal as n5p
    from src import x25_feats as xf
    from src import x26_br as brmod
    from src import x26_rules as rules

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(int(os.environ.get("X26_THREADS", THREADS)))

    dataset = str(job["dataset"])
    order, seed = int(job["order"]), int(job["seed"])
    m = int(job["m"])
    solver = str(job.get("solver") or "primal")
    g_input = str(job.get("g_input") or G_INPUT)
    lambda_guard = str(job.get("lambda_guard") or LAMBDA_GUARD)
    blocks = int(job.get("blocks") or BLOCKS)
    dry = bool(job.get("dry"))
    assert dataset in DATASETS, dataset
    assert solver in SOLVERS, solver
    assert g_input in G_INPUTS, g_input
    assert lambda_guard in LAMBDA_GUARDS, lambda_guard
    assert solver == "primal" or lambda_guard == "none", (
        "the n5b lambda guard is implemented on the primal route only "
        f"(got solver={solver}, lambda_guard={lambda_guard})")
    assert blocks >= 1, blocks
    assert blocks == 1 or solver == "primal", (
        "the N9 block ensemble is implemented on the primal route only "
        f"(got solver={solver}, blocks={blocks})")
    assert m > 0
    want = tuple(job.get("rules") or RULES)
    assert want == RULES, (
        f"N5 fixes rule R3 with w = {W_R3} (got {want}); "
        f"other rules/weights are not part of this pre-registration")
    device = os.environ.get("X26_DEVICE", "cpu")
    requested_device = str(device)
    cpu_fallback = bool(job.get("cpu_fallback", False))
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        # A GPU-requested attempt that cannot see a card (broken worker
        # interpreter / allocation) continues on the host CPU and says so in
        # metrics.json instead of dying silently.
        cpu_fallback = True
        device = "cpu"
    if cpu_fallback:
        assert not str(device).startswith("cuda"), (device, cpu_fallback)
    out_dir = resolve_out_dir(job.get("out_dir"), m)
    rdir = run_dir(out_dir, dataset, order, seed, dry)
    n_kernels = DRY_KERNELS if dry else xf.MINI_KERNELS
    p_bg = DRY_P if dry else n2.P_PCA
    git_hash, git_dirty = _git_hash()
    t_all = time.perf_counter()
    if verbose:
        guard_note = (f" lambda_guard={lambda_guard}"
                      if lambda_guard != "none" else "")
        blocks_note = f" blocks={blocks}" if blocks > 1 else ""
        print(f"[n5] start {run_id(dataset, order, seed, dry)} m={m} "
              f"solver={solver} g_input={g_input}{blocks_note} device={device}"
              f"{' (cpu_fallback)' if cpu_fallback else ''}{guard_note} "
              f"-> {rdir}",
              flush=True)

    # ---- branch G (N4 variant A, or the PREREG_N7 arm AB) --------------- #
    t0 = time.perf_counter()
    bg = run_branch_g(dataset, order, seed, g_input=g_input, device=device,
                      n_kernels=n_kernels, p=p_bg, verbose=verbose)
    t_bg = time.perf_counter() - t0

    # ---- branch R ------------------------------------------------------- #
    t0 = time.perf_counter()
    if solver == "dual":
        if dataset == "grabmyo" and str(device).startswith("cuda"):
            # the unchanged x25 solve needs ~13 GiB of VRAM at GrabMyo sizes;
            # the N4 memory-safe solve returns the identical quantities
            from src import n4_gpu
            n4_gpu.install_memory_safe_solve()
            print(f"[n5] GrabMyo B-R dual: memory-safe solve installed "
                  f"({device})", flush=True)
        br = brmod.run_br(dataset, order, seed, device=device, m=m,
                          n_kernels=n_kernels, val_rows=None, verbose=verbose)
        memory = n5p.memory_accounting(
            m=m, n_classes=int(br["n_classes"]), d_raw=int(br["d_raw"]),
            mib_g_branch=float(bg["retained_mib"]),
            rows_retained=int(br["n_fit"]), solver="dual")
        gcv_diags = None
    else:
        feats = brmod.features(dataset, order, seed, n_kernels,
                               str(xf.CACHE_ROOT), device, batch=64,
                               val_rows=None, verbose=verbose)
        if blocks > 1:
            # N9 block-diagonal ensemble: B independent lifts of width m,
            # per-block state / GCV lambda, s_R = mean of the block scores
            br = n5p.run_br_blocks(feats, dataset, order, seed, m=m,
                                   blocks=blocks, device=device,
                                   verbose=verbose,
                                   lambda_guard=lambda_guard)
        else:
            br = n5p.run_br_primal(feats, dataset, order, seed, m=m, device=device,
                                   verbose=verbose, lambda_guard=lambda_guard)
        memory = dict(br["memory"])
        memory["mib_G_branch"] = float(bg["retained_mib"])
        memory["mib_total_state"] = float(
            memory["mib_state_R"] + memory["mib_G_branch"])
        memory["mib_total_deployment"] = float(
            memory["mib_total_state"] + memory["mib_lift_weights"])
        assert memory["mib_state_R_complete"]
        gcv_diags = br["gcv_diags"]
    t_br = time.perf_counter() - t0

    # ---- rule R3 with the fixed weight ---------------------------------- #
    tasks = br["tasks"]
    y_test = np.asarray(br["y_test"], dtype=np.int64)
    assert np.array_equal(y_test, np.asarray(bg["y_test"], dtype=np.int64))
    seen_steps = [np.asarray(s, dtype=np.int64) for s in br["seen_steps"]]
    T = len(tasks)
    assert len(seen_steps) == T
    for a, b in zip(seen_steps, bg["seen_steps"]):
        assert np.array_equal(a, np.asarray(b, dtype=np.int64)), "seen order"
    test_idx = [np.flatnonzero(np.isin(y_test, np.asarray(t, dtype=np.int64)))
                for t in tasks]
    assert len(test_idx) == T
    assert np.unique(np.concatenate(test_idx)).size == y_test.size
    t0 = time.perf_counter()
    preds = rules.rule_predictions(RULE, bg["scores"], br["scores"], seen_steps,
                                   w=W_R3)
    summ = rules.summarize(preds, seen_steps, test_idx, y_test)
    t_fuse = time.perf_counter() - t0

    # branch-R lambda / rss0 / dup fields: flat per task for the single lift
    # (blocks == 1, the pre-N9 shape), block-aware for the N9 ensemble (B >= 2:
    # one lambda per block per task; the rss0 mode / dup evidence are shared)
    if blocks == 1:
        lambdas_out = [float(v) for v in br["lambdas"]]
        rss0_out = (None if gcv_diags is None else
                    [str(d["rss0_mode"]) for d in gcv_diags])
        dup_out = (None if gcv_diags is None else
                   [int(d["dup_rows_in_task"]) for d in gcv_diags])
    else:
        lambdas_out = [[float(v) for v in per_task]
                       for per_task in br["lambdas"]]
        rss0_out = [str(v) for v in br["rss0_modes"]]
        dup_out = [int(v) for v in br["dup_rows"]]

    record = {
        "run_id": run_id(dataset, order, seed, dry), "exp_id": EXP_ID,
        "dataset": dataset, "order": order, "seed": seed, "dry": dry,
        "status": "ok", "device": str(device),
        "device_requested": requested_device,
        "cpu_fallback": bool(cpu_fallback),
        "m": int(m), "solver": solver, "rule": RULE, "w": float(W_R3),
        "g_input": g_input,
        "git_hash": git_hash, "git_dirty": bool(git_dirty),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_kernels": int(n_kernels), "p_bg": int(p_bg),
        "feature": "F2", "d_raw": int(br["d_raw"]),
        "n_classes": int(br["n_classes"]), "n_tasks": T,
        "class_order": [int(c) for c in np.asarray(tasks).ravel()],
        "tasks": [[int(c) for c in t] for t in tasks],
        "n_test": int(y_test.size),
        "n_fit": int(br["n_fit"]), "n_task0_fit": int(br["n_task0_fit"]),
        "tau": br["tau"], "lambdas": lambdas_out,
        "gcv_diags": gcv_diags,
        "rules": {RULE: {
            "final_acc": float(summ["final_acc"]),
            "avg_inc_acc": float(summ["avg_inc_acc"]),
            "forgetting": float(summ["forgetting"]),
            "per_task_final": [float(v) for v in summ["per_task_final"]],
            "acc_matrix": summ["acc_matrix"],
            "pooled_steps": summ["pooled_steps"],
            "retained_mib": memory["mib_total_state"],
            "note": f"w = {W_R3:g} fixed (no VAL selection)",
        }},
        "branches": {
            "B-G": {
                "branch": "B-G", "g_input": g_input,
                "retained_mib": float(bg["retained_mib"]),
                "d_raw": int(bg["d_raw"]), "n_kernels": int(bg["n_kernels"]),
                "n_ch": (None if bg.get("n_ch") is None else int(bg["n_ch"])),
                "K_mean": bg["K_mean"], "n_fit": int(bg["n_fit"]),
                "n_tst": int(bg["n_tst"]),
                "time_feat_sec": float(bg["time_feat_sec"]),
                "time_head_sec": float(bg["time_head_sec"]),
                "time_sec": float(bg["time_sec"]),
            },
            "B-R": {
                "branch": "B-R", "solver": solver, "m": int(m),
                "retained_mib": float(br["retained_mib"]),
                "state_bytes": int(br["state_bytes"]),
                "gram_storage": str(br.get("gram_storage")
                                    or memory["gram_storage"]),
                "d_raw": int(br["d_raw"]), "tau": br["tau"],
                "lambdas": lambdas_out,
                # N5-RANK: path of the rss0 term per task + the data guard
                # (B >= 2: shared per task, asserted equal across blocks)
                "rss0_modes": rss0_out,
                "dup_rows": dup_out,
                "rank_deficient_evidence": (None if gcv_diags is None else
                                            bool(br.get(
                                                "rank_deficient_evidence"))),
                "n_fit": int(br["n_fit"]), "n_tst": int(br["n_tst"]),
                "cache_hit": bool(br["cache_hit"]),
                "g_accumulated": bool(br["g_accumulated"]),
                "time_feat_sec": float(br["time_feat_sec"]),
                "time_head_sec": float(br["time_head_sec"]),
                "time_sec": float(br["time_sec"]),
            },
        },
        "memory": memory,
        "state_mib": memory["state_mib"],
        "state_mib_dense": memory["state_mib_dense"],
        "peak_rss_mib": peak_rss_mib(),
        "time_sec": {
            "branch_G": float(t_bg), "branch_R": float(t_br),
            "fuse": float(t_fuse),
            "total": float(time.perf_counter() - t_all),
        },
    }
    if lambda_guard != "none":
        # provenance of the PREREG_N5b amendment; absence means the N5 rule
        # (every pre-amendment record and every default-flag run)
        record["lambda_guard"] = lambda_guard
    if blocks > 1:
        # provenance of the N9 ensemble; absence means the single lift (as
        # before).  Per block: lambda_idx per task and retained MiB; the
        # full per-block GCV records are record["gcv_diags"] (B x T).
        record["blocks"] = int(blocks)
        record["m_total"] = int(m * blocks)
        record["branches"]["B-R"].update({
            "blocks": int(blocks), "m_total": int(m * blocks),
            "block_seeds": [int(s) for s in br["block_seeds"]],
            "block_lambdas": [[float(v) for v in per_block]
                              for per_block in br["block_lambdas"]],
            "block_lambda_idx": [[int(v) for v in per_block]
                                 for per_block in br["block_lambda_idx"]],
            "block_mib": [float(v) for v in br["block_mib"]],
        })
    rdir.mkdir(parents=True, exist_ok=True)
    # scores first (atomic), then metrics.json (atomic): a crash in between
    # leaves the run not-done, so is_done() never sees metrics without scores
    tmp_scores = rdir / "scores.tmp.npz"
    _save_scores(tmp_scores, bg, br)
    tmp_scores.replace(rdir / "scores.npz")
    tmp = rdir / "metrics.json.tmp"
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(rdir / "metrics.json")
    if verbose:
        r3 = record["rules"][RULE]
        print(f"[n5] done {record['run_id']} m={m}{blocks_note} {solver}: "
              f"A_T={r3['final_acc']:.2f} inc={r3['avg_inc_acc']:.2f} "
              f"forget={r3['forgetting']:.2f} "
              f"state={memory['mib_state_R']:.1f}+"
              f"{memory['mib_G_branch']:.1f} MiB "
              f"peak_rss={record['peak_rss_mib']:.0f} MiB "
              f"({record['time_sec']['total']:.0f}s)", flush=True)
    return record


# --------------------------------------------------------------------------- #
# job lists / skip-existing
# --------------------------------------------------------------------------- #
def read_job_list(path: str | Path) -> list[dict]:
    """Parse a job list (text lines or JSON) into job dicts."""
    p = Path(path)
    jobs: list[dict] = []
    if p.suffix == ".json":
        obj = json.loads(p.read_text())
        raw = obj.get("jobs") if isinstance(obj, dict) else obj
        assert isinstance(raw, list) and raw, f"empty job list {p}"
        for item in raw:
            assert isinstance(item, dict) and "dataset" in item, item
            jobs.append(dict(item))
    else:
        for ln, line in enumerate(p.read_text().splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.replace(",", " ").split()
            assert len(parts) >= 3, f"{p}:{ln}: expected 'dataset order seed'"
            job = {"dataset": parts[0], "order": int(parts[1]),
                   "seed": int(parts[2])}
            if len(parts) > 3:
                job["solver"] = parts[3]
            if len(parts) > 4:
                job["out_dir"] = parts[4]
            jobs.append(job)
    for job in jobs:
        assert str(job["dataset"]) in DATASETS, job
        job["order"], job["seed"] = int(job["order"]), int(job["seed"])
        job.setdefault("rules", list(RULES))
        assert tuple(job["rules"]) == RULES, job
        if "g_input" in job:
            assert str(job["g_input"]) in G_INPUTS, job
        if "solver" in job:
            assert job["solver"] in SOLVERS, job
        if "lambda_guard" in job:
            assert str(job["lambda_guard"]) in LAMBDA_GUARDS, job
            assert str(job["lambda_guard"]) == "none" \
                or str(job.get("solver", "primal")) == "primal", job
        if "blocks" in job:
            # N9 block ensemble: B >= 2 is implemented on the primal route
            assert int(job["blocks"]) >= 1, job
            assert int(job["blocks"]) == 1 \
                or str(job.get("solver", "primal")) == "primal", job
    return jobs


def prereg_grid(base_out_dir: str | Path | None = None,
                g_input: str = "n4") -> list[dict]:
    """The pre-registered N5 grid (``PREREG_N5.md``), in queue order.

    225 jobs, all ``--solver primal`` on branch G = ``g_input``:

    * confirmatory ``M = 15 000``: 5 datasets x orders 0-4 x seeds 0-4 (125);
    * exploratory curve points ``M`` in {2500, 5000, 10000, 20000}: 5 datasets
      x orders 0-4 x seed 0 (100, disclosed as exploration).

    Queue order (priority, one launcher call):
      1. the M = 10 000 wisdm + grabmyo curve cells (orders 0-4, seed 0),
      2. the M = 15 000 confirmatory cells,
      3. the remaining curve cells.

    Every job carries an explicit ``m`` and ``out_dir = <base>/m<M>`` so two
    jobs that differ only in ``M`` never share a run directory, log or pidfile;
    ``prio`` pins the queue position (``dispatch`` honors it).
    """
    jobs: list[dict] = []
    assert str(g_input) in G_INPUTS, g_input

    def add(dataset: str, m: int, order: int, seed: int) -> None:
        job = {"dataset": dataset, "order": int(order), "seed": int(seed),
               "m": int(m), "solver": "primal", "g_input": str(g_input),
               "rules": list(RULES), "prio": len(jobs)}
        if base_out_dir is not None:
            job["out_dir"] = str(Path(base_out_dir) / f"m{int(m)}")
        jobs.append(job)

    first_curve = ("wisdm", "grabmyo")          # group 1: run these first
    first_m = 10_000
    for dataset in first_curve:                 # group 1 (10)
        for order in range(5):
            add(dataset, first_m, order, 0)
    for dataset in DATASET_PRIO:                # group 2 (125)
        for order in range(5):
            for seed in range(5):
                add(dataset, PREREG_M_CONFIRMATORY, order, seed)
    for m in PREREG_M_CURVE:                    # group 3 (90)
        for dataset in DATASET_PRIO:
            for order in range(5):
                if m == first_m and dataset in first_curve:
                    continue                    # already queued in group 1
                add(dataset, m, order, 0)
    assert len(jobs) == PREREG_GRID_JOBS, len(jobs)
    keys = {(j["dataset"], j["order"], j["seed"], j["m"]) for j in jobs}
    assert len(keys) == len(jobs), "duplicate grid cell"
    return jobs


def pilot_grid_n9(base_out_dir: str | Path | None = None) -> list[dict]:
    """The 20 N9 pilot jobs (``experiments/specs/n9_block_ensemble.md``).

    WISDM + GrabMyo (the M-sensitive datasets), orders 0-4, seed 0, arms
    ``E-4x7500`` (B=4, per-block m=7500) and ``E-8x5000`` (B=8, per-block
    m=5000).  The arms and the pilot provenance are pinned here -- every
    job is ``--solver primal --g-input n4 --lambda-guard n5b``, rule R3 --
    so a bare ``--gen-n9-grid`` can never silently produce another arm
    (the same protection ``scripts/n5_launch.sh`` gets from refusing to
    start without ``--g-input``).  The single M=15000 seed-0 baseline comes
    from the N5 records (no rerun, spec N9).

    Queue order: arm-major (B=4 first), GrabMyo before WISDM (the N5
    slowest-first priority), orders 0-4.  Every job carries an explicit
    per-block ``m``, ``blocks`` and ``out_dir = <base>/b<B>_m<m>`` so the
    arms never share a run directory, log or pid file; ``prio`` pins the
    queue position (``dispatch`` honors it).
    """
    base = (N9_RESULTS_DIR if base_out_dir in (None, "")
            else Path(base_out_dir))
    jobs: list[dict] = []
    for blocks, m in N9_ARMS:
        for dataset in N9_PILOT_DATASETS:
            for order in range(5):
                jobs.append({
                    "dataset": dataset, "order": int(order), "seed": 0,
                    "m": int(m), "blocks": int(blocks), "solver": "primal",
                    "g_input": "n4", "lambda_guard": "n5b",
                    "rules": list(RULES), "prio": len(jobs),
                    "out_dir": str(base / f"b{int(blocks)}_m{int(m)}"),
                })
    assert len(jobs) == N9_PILOT_JOBS, len(jobs)
    keys = {(j["dataset"], j["order"], j["seed"], j["m"], j["blocks"])
            for j in jobs}
    assert len(keys) == len(jobs), "duplicate pilot cell"
    return jobs


def job_summary(job: dict) -> str:
    """One line describing a queued job (dry-run / grid previews)."""
    out = (f"{job['dataset']} o{int(job['order'])} s{int(job['seed'])} "
           f"m={int(job['m'])} {job.get('solver', 'primal')} "
           f"g={job.get('g_input') or G_INPUT}")
    if str(job.get("lambda_guard") or "none") != "none":
        out += f" lg={job['lambda_guard']}"
    if int(job.get("blocks") or 1) > 1:
        out += f" b={int(job['blocks'])}"
    return out


def _queue_order(jobs: list[dict]) -> list[dict]:
    """Queue order: an explicit per-job ``prio`` wins, else the N4 priority."""
    prio = {d: i for i, d in enumerate(DATASET_PRIO)}
    return sorted(jobs, key=lambda j: (int(j.get("prio", 10 ** 9)),
                                       prio.get(j["dataset"], 9),
                                       int(j["order"]), int(j["seed"]),
                                       SOLVERS.index(j["solver"])))


def is_done(job: dict) -> bool:
    p = run_dir(job["out_dir"], job["dataset"], job["order"], job["seed"],
                bool(job.get("dry"))) / "metrics.json"
    if not p.is_file():
        return False
    try:
        r = json.loads(p.read_text())
    except (OSError, ValueError):
        return False
    return (r.get("status") == "ok"
            and int(r.get("m", -1)) == int(job["m"])
            and int(r.get("blocks") or 1) == int(job.get("blocks") or 1)
            and str(r.get("solver")) == str(job["solver"])
            and str(r.get("g_input") or "n4")
            == str(job.get("g_input") or G_INPUT)
            and str(r.get("lambda_guard") or "none")
            == str(job.get("lambda_guard") or "none")
            and np.isfinite(float(r.get("rules", {}).get(RULE, {}).get(
                "final_acc", float("nan")))))


# --------------------------------------------------------------------------- #
# supervisor (skip-existing, GPU by UUID, RAM guard, nohup workers)
# --------------------------------------------------------------------------- #
def mem_available_gib() -> float:
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / 2 ** 20
    except OSError:                                      # pragma: no cover
        pass
    return float("inf")


def ram_needed_gib(job: dict) -> float:
    return GRABMYO_RAM_GIB if str(job["dataset"]) == "grabmyo" else RAM_MIN_GIB


def _spawn(job: dict, gpu_uuid: str | None, verbose: bool = True) -> dict:
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as fh:
        json.dump(job, fh)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["X26_THREADS"] = str(THREADS)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        env[v] = str(THREADS)
    python = sys.executable
    if gpu_uuid:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_uuid)
        env["X26_DEVICE"] = "cuda:0"
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        if GPU_PYTHON.is_file():
            python = str(GPU_PYTHON)
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["X26_DEVICE"] = "cpu"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    key = run_id(job["dataset"], job["order"], job["seed"],
                 bool(job.get("dry")))
    g_input = str(job.get("g_input") or G_INPUT)
    # the log/pid tag names every dimension of the job: two jobs differing only
    # in g_input (or M, or the PREREG_N5b lambda guard) must not share a log
    # or overwrite each other's pidfile
    tag = f"n5_{key}_m{job['m']}_{job['solver']}_g{g_input}"
    if str(job.get("lambda_guard") or "none") != "none":
        tag += f"_lg{job['lambda_guard']}"
    if int(job.get("blocks") or 1) > 1:
        # two jobs differing only in the N9 block count must not share a
        # log or overwrite each other's pidfile either
        tag += f"_b{int(job['blocks'])}"
    log = LOG_DIR / f"{tag}.log"
    pidfile = PID_DIR / f"{tag}.pid"
    logfh = open(log, "a")
    try:
        proc = subprocess.Popen([python, "-m", "src.n5_run", "--job-file",
                                 path], cwd=str(REPO_ROOT), env=env,
                                stdout=logfh, stderr=subprocess.STDOUT)
    except BaseException:
        logfh.close()
        raise
    pidfile.write_text(f"{proc.pid}\n")
    if verbose:
        tag = str(gpu_uuid)[:18] if gpu_uuid else "cpu"
        print(f"[n5] launch {key} m={job['m']} {job['solver']} on {tag} "
              f"pid={proc.pid} (log {log.name})", flush=True)
    return {"proc": proc, "uuid": gpu_uuid, "payload": job, "key": key,
            "logfh": logfh, "tmp": path, "pidfile": pidfile,
            "log": log}


def _close(rec: dict) -> None:
    try:
        rec["logfh"].close()
    finally:
        for p in (Path(rec["tmp"]), rec["pidfile"]):
            try:
                p.unlink()
            except OSError:
                pass


def _install_signal_handlers(verbose: bool = True) -> None:
    """Keep the supervisor alive on SIGHUP/SIGTERM so workers finish."""
    import signal

    def _note(signum, _frame):
        if verbose:
            print(f"[n5] WARNING supervisor got signal {signum}; ignoring "
                  f"(workers unaffected)", flush=True)

    for name in ("SIGHUP", "SIGTERM"):
        sig = getattr(signal, name, None)
        if sig is not None:
            signal.signal(sig, _note)


def free_gpus(max_used_mib: int = GPU_MAX_USED_MIB) -> list[tuple[int, str]]:
    """Free GPUs by UUID (per-device probe; the global query is broken here)."""
    from src.n4_run import free_gpus_n4

    return free_gpus_n4(max_used_mib)


def dispatch(jobs: list[dict], verbose: bool = True,
             max_parallel: int | None = None, use_gpu: bool = True) -> int:
    """Run every job, skipping finished ones; one worker per free GPU."""
    jobs = _queue_order(jobs)
    pending = [j for j in jobs if not is_done(j)]
    if verbose:
        print(f"[n5] {len(jobs)} jobs, {len(jobs) - len(pending)} done, "
              f"{len(pending)} queued", flush=True)
    running: list[dict] = []
    tries: dict[str, int] = {}
    fallbacks: set[str] = set()
    idle = 0
    cap = (10 ** 6 if max_parallel is None else max(0, int(max_parallel)))
    while pending or running:
        try:
            # ---- launch: CPU-first retries, then one job per free GPU ---- #
            for job in [j for j in pending if j.get("_cpu_only")]:
                if mem_available_gib() < ram_needed_gib(job):
                    continue
                pending.remove(job)
                running.append(_spawn(job, gpu_uuid=None, verbose=verbose))
            if use_gpu:
                try:
                    gpus = free_gpus()
                except Exception as exc:                 # never fatal
                    print(f"[n5] WARNING gpu probe failed: {exc!r}",
                          flush=True)
                    gpus = []
            else:
                gpus = []
            busy = {r["uuid"] for r in running if r["uuid"]}
            free = [g[1] for g in gpus if g[1] not in busy]
            while free and pending and len(running) < cap:
                job = pending[0]
                if mem_available_gib() < ram_needed_gib(job):
                    break
                pending.pop(0)
                running.append(_spawn(job, gpu_uuid=free.pop(0),
                                      verbose=verbose))
            if not running and pending:
                # nothing on a GPU: one CPU worker at a time, RAM permitting
                job = pending[0]
                if mem_available_gib() >= ram_needed_gib(job):
                    pending.pop(0)
                    running.append(_spawn(job, gpu_uuid=None, verbose=verbose))
            if not running and pending:
                idle += 1
                if verbose and (idle == 1 or idle % 15 == 0):
                    print(f"[n5] waiting: RAM "
                          f"{mem_available_gib():.0f} GiB available, "
                          f"{len(pending)} pending", flush=True)
                time.sleep(DISPATCH_IDLE_S)
                continue
            idle = 0
            time.sleep(DISPATCH_POLL_S)
            still = []
            for rec in running:
                code = rec["proc"].poll()
                if code is None:
                    still.append(rec)
                    continue
                _close(rec)
                key = rec["key"]
                tries[key] = tries.get(key, 0) + 1
                if code == 0:
                    print(f"[n5] done {key}", flush=True)
                elif tries[key] < ATTEMPTS:
                    job = dict(rec["payload"])
                    if rec["uuid"]:
                        job["_cpu_only"] = True
                        job["cpu_fallback"] = True
                        fallbacks.add(key)
                    print(f"[n5] WARNING {key} exited {code}; one retry "
                          f"(on CPU if it was on a GPU)", flush=True)
                    pending.insert(0, job)
                else:
                    print(f"[n5] ERROR {key} failed {code} "
                          f"({tries[key]} attempts)", flush=True)
            running = still
        except Exception as exc:
            print(f"[n5] WARNING supervisor loop error {exc!r}; continuing",
                  flush=True)
            time.sleep(DISPATCH_POLL_S)
    if verbose:
        done = sum(1 for j in jobs if is_done(j))
        print(f"[n5] finished: {done}/{len(jobs)} jobs complete", flush=True)
        if fallbacks:
            print(f"[n5] WARNING {len(fallbacks)} run(s) were CPU fallbacks "
                  f"(numeric route differs from the GPU cells): "
                  f"{', '.join(sorted(fallbacks))}", flush=True)
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="N5: lift-width sweep of the N4 method (R3, w = 0.75)")
    p.add_argument("--m", type=int, default=None,
                   help=f"lift width M (default {DEFAULT_M}; --dry-run caps it "
                        f"at {DRY_M})")
    p.add_argument("--solver", default="primal", choices=list(SOLVERS))
    p.add_argument("--g-input", default=G_INPUT, choices=list(G_INPUTS),
                   help="branch-G input channels: AB = [x] only (PREREG_N7 "
                        f"default), n4 = N4's [x_w, |x|, MA(|x|,8)]")
    p.add_argument("--lambda-guard", default=LAMBDA_GUARD,
                   choices=list(LAMBDA_GUARDS),
                   help="PREREG_N5b GCV guard near n ~ d: n5b marks grid "
                        "points with RSS/||Y||_F^2 < 1e-5 inadmissible "
                        "when 0.8 <= n/(M+1) <= 1.25 (primal solver only); "
                        "none (the default) keeps the pre-registered N5 "
                        "rule unchanged")
    p.add_argument("--blocks", type=int, default=BLOCKS,
                   help="N9 block-diagonal ensemble: B independent lifts of "
                        "width m (the --m value is the PER-BLOCK width, "
                        "total lift width B*m), each with its own packed "
                        "ridge state and GCV lambda per task; s_R = mean of "
                        "the B block scores, fusion unchanged (default 1 = "
                        "the single-lift N5 path, bit-identical; primal "
                        "solver only)")
    p.add_argument("--gen-n9-grid", default="",
                   help="write the 20-job N9 pilot queue (WISDM+GrabMyo, "
                        "orders 0-4, seed 0, B=4 m=7500 + B=8 m=5000, "
                        "pinned --g-input n4 --lambda-guard n5b) to this "
                        "JSON path, print it and exit")
    p.add_argument("--out-dir", default=None,
                   help="output tree, honored exactly in every mode; each run "
                        "goes to <out-dir>/<dataset>_o<order>_s<seed> "
                        "(default results/raw_n5/m<M>)")
    p.add_argument("--rules", default="R3",
                   help="only R3 is pre-registered (w = 0.75 fixed)")
    p.add_argument("--job-file", default="", help="one job, JSON")
    p.add_argument("--job-list", default="", help="many jobs (text or JSON)")
    p.add_argument("--gen-grid", default="",
                   help="write the pre-registered PREREG_N5 grid (225 jobs, "
                        "queue-ordered) to this JSON path, print it and exit")
    p.add_argument("--print-jobs", default="",
                   help="parse a job list and print the job count + the first "
                        "12 queued jobs, then exit (no run)")
    p.add_argument("--dataset", default="har")
    p.add_argument("--order", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-parallel", type=int, default=None,
                   help="max workers in --job-list mode (default: free GPUs)")
    p.add_argument("--ram-min-gib", type=float, default=None,
                   help="host RAM guard (default %d, GrabMyo %d)"
                        % (RAM_MIN_GIB, GRABMYO_RAM_GIB))
    p.add_argument("--no-gpu", action="store_true")
    p.add_argument("--dry-run", action="store_true",
                   help="tiny-data plumbing check (har o0 s0, 600 kernels, "
                        f"M <= {DRY_M})")
    p.add_argument("--verbose", action="store_true")
    return p


def _check_rules(spec: str) -> tuple[str, ...]:
    rules = tuple(r.strip() for r in str(spec).split(",") if r.strip())
    if rules != RULES:
        raise SystemExit(f"N5 pre-registers rule R3 with w = {W_R3} fixed "
                         f"(got --rules {spec!r})")
    return rules


def _preview(jobs: list[dict], label: str, n: int = 12) -> None:
    print(f"[n5] {label}: {len(jobs)} jobs", flush=True)
    for i, job in enumerate(_queue_order(jobs)[:n], 1):
        print(f"[n5]   {i:3d}. {job_summary(job)}", flush=True)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    rules = _check_rules(args.rules)
    if args.ram_min_gib is not None:
        global RAM_MIN_GIB
        RAM_MIN_GIB = float(args.ram_min_gib)

    if args.gen_n9_grid:                    # N9 pilot grid (launcher mode)
        jobs = pilot_grid_n9(base_out_dir=args.out_dir)
        path = Path(args.gen_n9_grid)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"jobs": jobs}, indent=1) + "\n")
        _preview(jobs, f"N9 pilot grid {path}")
        return 0

    if args.gen_grid:                       # grid generator (launcher mode)
        jobs = prereg_grid(base_out_dir=(args.out_dir or RESULTS_DIR),
                           g_input=args.g_input)
        path = Path(args.gen_grid)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"jobs": jobs}, indent=1))
        _preview(jobs, f"grid {path}")
        return 0

    if args.print_jobs:                     # launcher --dry-run preview
        jobs = read_job_list(args.print_jobs)
        m = int(args.m if args.m is not None else DEFAULT_M)
        for job in jobs:
            job["m"] = int(job.get("m", m))
            job.setdefault("solver", args.solver)
            job.setdefault("g_input", args.g_input)
            job.setdefault("lambda_guard", args.lambda_guard)
            job.setdefault("blocks", int(args.blocks))
            job.setdefault("rules", list(rules))
            job.setdefault("out_dir", str(
                resolve_out_dir(args.out_dir, job["m"])))
            job.setdefault("dry", False)
        _preview(jobs, f"job list {args.print_jobs}")
        return 0

    if args.job_file:                       # worker mode
        job = json.loads(Path(args.job_file).read_text())
        job.setdefault("rules", list(RULES))
        job.setdefault("m", args.m if args.m is not None else DEFAULT_M)
        job.setdefault("solver", args.solver)
        job.setdefault("g_input", args.g_input)
        job.setdefault("lambda_guard", args.lambda_guard)
        job.setdefault("blocks", int(args.blocks))
        job.setdefault("out_dir", str(resolve_out_dir(args.out_dir, job["m"])))
        assert tuple(job["rules"]) == rules, job
        run_job(job, verbose=True)
        return 0

    if args.dry_run:
        m = DRY_M if args.m is None else min(int(args.m), DRY_M)
        if args.m is not None and int(args.m) > DRY_M:
            print(f"[n5] --dry-run caps the lift width at {DRY_M} "
                  f"(requested {args.m})", flush=True)
        out_dir = resolve_out_dir(args.out_dir, m, DRY_RESULTS_DIR)
        job = {"dataset": "har", "order": 0, "seed": 0, "m": int(m),
               "solver": args.solver, "g_input": args.g_input,
               "lambda_guard": args.lambda_guard,
               "blocks": int(args.blocks),
               "rules": list(rules), "dry": True,
               "out_dir": str(out_dir)}
        out = run_job(job, verbose=True)
        print(f"[n5] dry-run ok -> "
              f"{run_dir(out_dir, 'har', 0, 0, True) / 'metrics.json'}",
              flush=True)
        assert out["status"] == "ok" and out["m"] == int(m)
        return 0

    m = int(args.m if args.m is not None else DEFAULT_M)
    base = resolve_out_dir(args.out_dir, m)
    if args.job_list:
        jobs = read_job_list(args.job_list)
        for job in jobs:
            job["m"] = int(job.get("m", m))
            job.setdefault("solver", args.solver)
            job.setdefault("g_input", args.g_input)
            job.setdefault("lambda_guard", args.lambda_guard)
            job.setdefault("blocks", int(args.blocks))
            job.setdefault("rules", list(rules))
            # --out-dir is honored verbatim (no second m<M> level); the default
            # tree carries exactly one m<M> for the job's own width
            job.setdefault("out_dir", str(
                base if args.out_dir else resolve_out_dir(None, job["m"])))
            job.setdefault("dry", False)
        PID_DIR.mkdir(parents=True, exist_ok=True)
        pidfile = PID_DIR / f"n5_dispatch_m{m}.pid"
        pidfile.write_text(f"{os.getpid()}\n")
        _install_signal_handlers(verbose=True)
        try:
            return dispatch(jobs, verbose=True,
                            max_parallel=args.max_parallel,
                            use_gpu=not args.no_gpu)
        finally:
            try:
                pidfile.unlink()
            except OSError:
                pass

    job = {"dataset": args.dataset, "order": int(args.order),
           "seed": int(args.seed), "m": m, "solver": args.solver,
           "g_input": args.g_input, "lambda_guard": args.lambda_guard,
           "blocks": int(args.blocks), "rules": list(rules), "dry": False,
           "out_dir": str(base)}
    run_job(job, verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
