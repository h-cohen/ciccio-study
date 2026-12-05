# Sub-agent task: N5B-DIAG — GCV lambda-rule diagnostic near n ~ M (diagnostic only)

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. `cd` there first.
Do it YOURSELF: no delegation, no automations. Bounded commands with timeouts; never wait idle. Target <= 3 h.
Spec: `experiments/specs/n5b_lambda_rule.md` (Phase 1 only). Code: `src/n5_primal.py`, `src/n5_run.py`.
The N5 sweep (M=20000 cells) and a separate M=40000 run are on this node: do not touch them; CPU only, use
`nice -n 10`; check free RAM first.

## Do
1. Inspect what `results/raw_n5_prereg/m15000/wisdm_o0_s*/metrics.json` stores per task (`gcv_diags`, `eigenvalues`,
   `rss`, `df`, `lambdas`...). If it allows rebuilding the full GCV curve offline, do that. Otherwise write
   `scripts/n5b_diag.py`, which replays WISDM o0 s0-s4 at M=15000 from cached features (same code path, same seeds,
   `--g-input n4`) and dumps, per task: the full GCV curve over the lambda grid (GCV, RSS, df, n-df), n rows, d, the
   path taken (rss0 identity / stable form), and eigenvalue summary (min, max, count < 1e-6*max). Confirm the replay
   reproduces the recorded lambda_idx per task and final_acc (diff).
   Do NOT compute accuracy per lambda (forbidden: it must not inform the rule).
2. Scan all runs in `results/raw_n5_prereg/m*/` and the N4 M=40000 records: list every task whose lambda_idx is 0 or
   the top grid index, with dataset/order/seed/M/task, n_rows at that task, n_rows/M, final_acc.
3. Report `experiments/reports/n5b_diag.md` (<= 40 lines): replay check; for each of the 5 WISDM o0 cells the
   last-task GCV curve near its minimum (lambda, GCV, df, n-df for idx 0-5 and around the chosen idx); whether GCV
   at idx 0 is a genuine minimum or a numerical artefact (n-df tiny, RSS ~ fp32 noise); the edge-scan table.
   One line: hypothesis CONFIRMED / NOT CONFIRMED.

## Status line in `experiments/AGENT_STATUS.md`
`<time> | N5B-DIAG | STATUS ok|failed | <CONFIRMED/NOT + one-line mechanism; edge cells count by M> | NEXT orchestrator`
## Allowed
Create `scripts/n5b_diag.py`, `results/raw_n5b_diag/`, `experiments/logs/n5b_*`, `experiments/reports/n5b_diag.md`.
## Forbidden
Editing existing code; touching running jobs or their outputs; `rm`; `pkill`; git; package changes.
