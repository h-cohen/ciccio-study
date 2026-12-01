# Sub-agent task: N5-RANK — final rss0 rule (dimension key + duplicate guard + duplicate audit)

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. Always `cd` there first.
Do it YOURSELF: no spawning/relaunching agents, no automations, no HANDOFF/research-file edits.
Read `experiments/reviews/n5_code_review.md` and the tail of `experiments/agent_logs/n5_rfix.log`.

## Orchestrator decision (implement exactly)
Numerical rank of the fp32 Gram is unreliable both ways (WISDM t6 loses 29/9740 directions to fp32 noise; for d >> n
noise can mask a true deficiency). Rule:
- `rss0 := 0` (interpolating identity) iff `n <= d` AND no rank-deficiency evidence from the data guard below;
  otherwise `_curves_from_spectrum` (x9 stable form). n > d unchanged.
- Data guard, stateless, at fold-in of task t: on the current task's pre-lift standardized rows, detect exact
  duplicate rows and rows that are positive multiples of another row (normalize each row to unit norm, round to
  1e-6, hash; also flag all-zero rows). If any found within task t, set a retained boolean flag
  `rank_deficient_evidence = True` (sticky for the rest of the run) -> fallback path. Store only the boolean and a
  count, never rows or hashes across tasks.
- Record per task in metrics: `rss0_mode`, `dup_rows_in_task` (count).
Justification (put it as a docstring): random Gaussian ReLU features of pairwise distinct, non-proportional inputs
have full row rank almost surely when n <= d; duplicates/proportional rows are the only data-driven failure.

## Duplicate audit (offline diagnostic, reads cached pre-lift fit features; no fitting)
For every dataset x order 0-4 x seed 0-4 (the N5 grid), over the FULL fit set (all tasks together): count exact
duplicate rows and positive-proportional rows after the task-0 standardization the run uses, and how many of those
groups have conflicting labels. If cached features are not available for a run, build them with the same code path
(feature extraction only). Write `experiments/reports/n5_dup_audit.md` (table dataset x counts; total conflicting
groups).

## Tests / checks
- Revert the strict `Sp.size == n` key test to the new rule; keep the duplicate-rows test (now caught by the guard
  -> fallback -> lambda equals dual). Add a test that a proportional row triggers the guard.
- `uv run pytest -m 'not slow' -q` all pass; `--dry-run` ok.
- Re-run primal M=10000 WISDM o0s0 `--g-input n4` into `results/raw_n5_rank/`: report per-task rss0_mode, lambdas,
  A_T and avg-inc vs `results/raw_n5_e1b/wisdm_o0_s0` (expect t6 back to zero-identity, avg-inc ~83.0).

## Report (<= 15 lines) + status line
`<YYYY-MM-DD HH:MM> | N5-RANK | STATUS ok|failed | <one line> | NEXT review r2` in `experiments/AGENT_STATUS.md`.
## Allowed
Edit `src/n5_primal.py`, `src/n5_run.py`, `tests/test_n5.py`; create a small audit script `scripts/n5_dup_audit.py`;
write `results/raw_n5_rank/`, `experiments/reports/n5_dup_audit.md`, `experiments/logs/n5_rank*`.
## Forbidden
Everything else; `rm` of files you did not create; `pkill`; git commit/push/reset/clean; package changes.
