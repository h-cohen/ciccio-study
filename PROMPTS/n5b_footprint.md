# Sub-agent task: N5B-FOOT — record-level footprint of two candidate lambda-rule amendments

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. `cd` there first.
Do it YOURSELF: no delegation, no automations. Records only (metrics.json), no model runs. Target <= 40 min.
Context: `experiments/reports/n5b_diag.md`, `experiments/specs/n5b_lambda_rule.md`. Reuse `scripts/n5b_diag.py`.

## Candidate rules (evaluate only; change no method code)
- **A (round-off floor):** on any path, a grid point is inadmissible if RSS(lambda) / ||Y||_F^2 < 10 * u32
  (u32 = 2^-24 ~ 6e-8, i.e. floor 6e-7), EXCEPT on the zero-identity rss0 path where RSS is analytic.
  Also report the result for floors 1e-6 and 1e-5.
- **B (band):** if n/d in [0.8, 1.25], the low grid edge (idx 0) is inadmissible.
Using the stored chosen-point diagnostics (rss, n, d, path, lambda_idx) for every task of every run in
`results/raw_n5_prereg/m*/` and the N4 M=40000 records, decide for each task: is the CHOSEN point inadmissible
under A (each floor) / under B? (If inadmissible, the pick would move; the new pick itself is unknown without curves.)
Also state for each rule whether it can bind on a path that N4 used (is ||Y||^2 and RSS available there?).

## Report `experiments/reports/n5b_footprint.md` (<= 25 lines)
Table: rule | #tasks whose pick becomes inadmissible, by M and dataset | any N4 M=40000 task affected (yes/no, list)
| which M=15000 cells would need rerun. Note any record field you had to assume.
Status line in `experiments/AGENT_STATUS.md`:
`<time> | N5B-FOOT | STATUS ok|failed | A(6e-7): <counts, N4 hit y/n>; B: <counts, N4 hit y/n> | NEXT orchestrator`
## Allowed
Extend `scripts/n5b_diag.py` (new subcommand) ; write `results/raw_n5b_diag/footprint.json`, the report, status line.
## Forbidden
Editing other code; running models; touching running jobs; `rm`; `pkill`; git.
