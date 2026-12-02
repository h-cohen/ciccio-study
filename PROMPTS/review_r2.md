# Sub-agent task: REVIEW-R2 — independent code review of N5 (round 2, final) + N8 (round 1)

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. Read-only except the output file.
Do it YOURSELF: no delegation, no automations. Be efficient: review only what is listed.

## Scope
- N5: `src/n5_primal.py`, `src/n5_run.py`, `src/n5_ginput.py`, `tests/test_n5.py`, `scripts/n5_launch.sh`.
  Round-1 issues are in `experiments/reviews/n5_code_review.md`: check that each is fixed. Also check the newer changes:
  the rss0 rule (dimension key n <= d + stateless duplicate/proportional-row guard) and packed upper-triangle Gram storage
  (retained state = packed array only; reconstruction bit-identical).
- N8: `src/n8_sketch.py`, `scripts/n8_run.py`, `scripts/n8_launch.sh`, `tests/test_n8.py` against
  `experiments/specs/n8_sketch.md` and `PROMPTS/n8_impl.md`.

## Check (blockers only matter)
1. Leakage: every shared statistic is fitted on task-0 data only or is data-free; test data is never used for a choice.
2. Exemplar-free: nothing per-sample from past tasks is retained between tasks (N5: packed G, C, counts; N8: B, C,
   counts, Delta).
3. Correctness: FD shrink and Delta accounting; RFD = B^T B + Delta/2 I; GCV on the low-rank eigen system (incl. the
   complement component of C); certified-margin formula; memory accounting (`mib_state_R`).
4. Launchers: job grid (N5: M=15000 x 125 + M in {2500, 5000, 10000, 20000} x orders 0-4 seed 0, `--g-input n4`;
   N8: wisdm + grabmyo x orders 0-4 seed 0, M=40000, `--no-exact`), skip-existing, GrabMyo on CPU, pid files, no `pkill`.
5. Run `uv run pytest -m 'not slow' -q` and both `--dry-run`s; report the counts.

## Output
`experiments/reviews/review_r2.md`: verdict per package (APPROVE / CHANGES REQUIRED), blockers with file:line,
minors (max 5 per package). Status line in `experiments/AGENT_STATUS.md`:
`<YYYY-MM-DD HH:MM> | REVIEW-R2 | STATUS ok | N5 <verdict>; N8 <verdict> | NEXT orchestrator`.
## Forbidden
Editing code; running experiments; git operations; `rm`; `pkill`.
