# Sub-agent task: N5-IMPL — state-only (primal) branch-R solver + configurable lift width M

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. Always `cd` there first.
Implementation task, user-authorized. No research decisions. Read `experiments/reports/g0_audit.md` first
(it maps the code with file:line). Follow `WORKFLOWS/code-standards.md`.

## Problem
Branch R (`src/x25_heads.py`, `src/x26_br.py`, `src/n4_gpu.py`) keeps `mem.phi` = lifted rows of ALL past tasks and
solves via the dual route (`K = Phi Phi^T`, `x25_heads.py:211-227`). The method must be exemplar-free in code:
between tasks, branch R may retain ONLY sufficient statistics: Gram `G = Phi^T Phi` ((M+1)^2), `C = Phi^T Y`
((M+1) x n_classes_seen), sample count n, per-class counts / `Y^T Y` (tiny), lambdas. No feature rows of past tasks
in memory or on disk; pre-lift feature cache may be read only for the CURRENT task's rows (and task-0 rows for the
task-0 standardizer/MiniRocket fit, as today).

## Implement
1. A primal state-only solver: at task t lift only task-t fit rows, update G and C (careful: if targets are not
   plain 0/1 one-hot, new-class columns of C for old rows must be derived from retained statistics, e.g. the bias
   column of G; verify), free the task-t rows, then `eigh(G)` (fp64, scipy `driver='evr'` on CPU as in
   `src/n4_gpu.py`, or GPU when it fits), `B = U^T C`, GCV over the SAME lambda grid and formula as the dual route
   (primal identities exist in `src/x9_gcv.py:5-18`, `src/x25_heads.py:79-84`), `W = U diag(1/(s+lam)) B`.
   Same scoring and `tau` as today. Do not change branch G, fusion, MiniRocket, standardization, lift draw.
2. New entry point `src/n5_run.py` (reusing n4/x26 functions) with CLI: `--m INT` (lift width), `--solver
   {primal,dual}` (default primal), `--out-dir PATH` (default `results/raw_n5/m<M>`), `--job-file`, `--dry-run`,
   `--rules R3` with `w = 0.75` FIXED (no VAL selection step; still save `scores.npz` like N4).
   Write `metrics.json` + `scores.npz` per run like N4, and record `m`, `solver`, `git_hash`, device.
3. Memory accounting in `metrics.json`: `mib_state_R` = G + C + standardizer + MiniRocket params + labels/counts;
   `mib_lift_weights` (data-free, regenerable from seed; reported separately); `mib_G_branch`; `mib_total_state`
   = state_R + G_branch. Keep the old `state_mib` field too.
4. Tests `tests/test_n5.py` (fast, tiny synthetic data): (a) primal vs dual weights/predictions/lambda equal to
   1e-6 relative on a small problem across >= 3 incremental tasks incl. new classes; (b) after each task the
   primal branch-R object holds no array whose leading dimension equals the cumulative number of past fit rows
   (assert on attributes); (c) `--m` and `--out-dir` honored; (d) w fixed at 0.75.
5. Launcher `scripts/n5_launch.sh` modeled on `scripts/n4_launch.sh` (skip-existing, GPU by UUID, RAM guard,
   `nohup`, pid files in `experiments/pids/`), taking M and a job list (datasets x orders x seeds). Do not launch.

## Acceptance (run these, report results)
- `uv run pytest -m 'not slow' -q` all pass (existing 288 + new).
- `uv run python -m src.n5_run --dry-run` passes.
- Slow equivalence check E1 (run it, nohup, log `experiments/logs/n5_e1_*.log`): M=10000, order 0 seed 0, all 5
  datasets, BOTH `--solver dual` and `--solver primal` -> report per dataset A_T(R3) both routes, |diff|,
  chosen lambdas per task both routes, wall time, peak RAM. GrabMyo may take long; run datasets in parallel
  respecting RAM (GrabMyo ~37 GB at 40k, less at 10k) and GPU free memory.
Do NOT run M=40000 yet (separate task). Do NOT append to `experiments/results.jsonl` for E1 (dev check).

## Report (<= 20 lines) and status
Files created/changed; test counts; E1 table; any lambda flips; peak RAM/time per dataset at M=10000.
Append to `experiments/AGENT_STATUS.md`: `<YYYY-MM-DD HH:MM> | N5-IMPL | STATUS ok|failed | <one line> | NEXT review`.

## Allowed
Create/edit: `src/n5_run.py`, new helper module(s) `src/n5_*.py`, `tests/test_n5.py`, `scripts/n5_launch.sh`;
minimal ADDITIVE changes in `src/x25_heads.py` / `src/x26_br.py` only if unavoidable (must not change N4 behavior:
`uv run pytest tests/test_n4.py -m 'not slow'` must still pass). Write `results/raw_n5*/`, `experiments/logs/n5_*`.

## Forbidden
Changing N4 results or behavior; editing `PREREG*.md`, `experiments/results.jsonl`; writing under `results/raw_n4/`;
`rm` of anything not created by you; `pkill`; killing PIDs you did not start; git commit/push/reset/clean;
package changes.
