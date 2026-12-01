# Sub-agent task: N5-FIX — primal GCV ill-conditioning in the n < d regime

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. Always `cd` there first.
Debugging task inside an authorized experiment. No research decisions. Read `experiments/reports/g0_audit.md`,
`experiments/agent_logs/n5_impl.log` (tail), `experiments/logs/n5_e1_gcv_curves.txt`, `src/n5_primal.py`.

## Problem
State-only primal branch R (`src/n5_primal.py`) matches the dual route on A_T (E1, M=10000, o0s0: max |diff| 0.07)
but its GCV lambda differs from the dual route in 17/33 tasks, all with n < d (d = M+1). Cause reported:
`rss0 = ||Y||^2 - sum B^2/s` is ill-conditioned with an fp32 Gram (cond ~1e14); WISDM task 6 (n=9740, d=10001)
picked the grid edge 0.001 vs dual 562.3 (avg-inc -4.4 at that step). N4 at M=40000 is n < d for ALL datasets,
so this must be fixed before any primal run at M=40000 or the N5 sweep.

## Constraints
- Retained state must stay: G stored fp32 ((M+1)^2), C, counts. Do NOT store G in fp64 (memory claim). Temporary
  fp64 copies during a solve are fine. No feature rows of past tasks, ever.
- Same lambda grid and GCV formula family as the dual route; the estimator must stay exact ridge.
- Use only information in (G, C, counts, n). Principled options to evaluate (pick by evidence, justify):
  numerical rank truncation of the spectrum (eigenvalues below a relative threshold, e.g. s_max * c * eps_fp32 * d,
  are treated as null space and excluded from both rank and the B^2/s sum), clamping rss0 >= 0, using the exact
  identity rss0 = 0 when the retained spectrum has rank n (full row rank), or computing rss(lam) directly as
  sum_i lam^2 B_i^2 / (s_i (s_i+lam)^2) + rss0 with rss0 from the truncated spectrum.

## Acceptance (run and report)
1. `uv run pytest -m 'not slow' -q` all pass; add a fast test reproducing the n < d ill-conditioning on synthetic
   fp32 data (n < d, near-rank-deficient) where the fixed primal lambda equals the dual lambda.
2. Re-run E1 primal only (M=10000, o0s0, all 5 datasets, output `results/raw_n5_e1b/`) against the existing dual
   E1 outputs: report per dataset A_T, avg-inc, per-task lambda agreement count. Target: A_T |diff| <= 0.05 and
   lambda equal (same grid point) on >= 90% of tasks; any remaining flip must be between adjacent grid points or
   have |GCV value diff| < 1e-3 relative (report the GCV values for each flip).
3. E2: primal at M=40000 for WISDM o0s0 and HAR o0s0 (output `results/raw_n5_e2/`), compare with N4 records
   `results/raw_n4/{wisdm,har}_o0_s0/metrics.json` (R3 A_T, per-task lambdas). Target |A_T diff| <= 0.10.
   RAM: 40001^2 fp32 = 6.1 GiB state + fp64 eigh temporaries (~25 GiB); check `free -g` first; CPU if needed.
Use `nohup`, logs `experiments/logs/n5_fix_*.log`, pid files in `experiments/pids/`.

## Report (<= 20 lines) + status line
Root cause confirmed?; fix chosen and why; test added; E1b table; E2 table; wall time; peak RAM.
Append to `experiments/AGENT_STATUS.md`: `<YYYY-MM-DD HH:MM> | N5-FIX | STATUS ok|failed | <one line> | NEXT review`.

## Allowed
Edit `src/n5_primal.py`, `src/n5_run.py`, `tests/test_n5.py`; write `results/raw_n5_e1b/`, `results/raw_n5_e2/`,
`experiments/logs/n5_fix_*`, `experiments/pids/n5_fix_*`.
## Forbidden
Any change to N4 code paths/behavior (`tests/test_n4.py` must still pass), `src/x25_*`, `src/x26_*`, `PREREG*.md`,
`experiments/results.jsonl`, `results/raw_n4/`; `rm` of anything you did not create; `pkill`; git
commit/push/reset/clean; package changes.
