# Sub-agent task: REVIEW-N9 — independent code review of the N9 block ensemble + PREREG_N5b guard

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. Read-only except the output file.
Do it YOURSELF: no delegation, no automations. Be efficient: review only what is listed. Target <= 1.5 h.

## Scope
- Spec `experiments/specs/n9_block_ensemble.md`, `PREREG_N5b.md`.
- `src/n5_primal.py`, `src/n5_run.py` (the `--blocks` and `--lambda-guard` additions only; use
  `git diff HEAD -- src/n5_primal.py src/n5_run.py`), `tests/test_n9.py`, the guard tests in `tests/test_n5.py`,
  `scripts/n9_launch.sh`.

## Check (blockers only matter)
1. Default behaviour unchanged (`--blocks 1`, `--lambda-guard none`) — the running N5 jobs import this code.
2. Block seeds: distinct, deterministic, data-free; blocks share nothing except the input features.
3. Each block: own packed Gram, C, counts, own GCV lambda with the guard; s_R = mean of block scores; fusion unchanged.
4. Guard: band 0.8 <= n/(M_b+1) <= 1.25 uses the BLOCK width; floor RSS/||Y||^2 < 1e-5; tie rule; fallback.
5. Exemplar-free / leakage: no past rows retained; shared statistics from task 0 only; test never used for a choice.
6. Memory accounting: mib_state_R = sum over blocks; matches spec (~430 / ~382 MiB).
7. Launcher: 20 jobs exactly as spec, `--g-input n4`, guard on, device policy same as N5, skip-existing, pid file.
8. Run `uv run pytest -m 'not slow' -q` and `scripts/n9_launch.sh --dry-run`; report counts.

## Output
`experiments/reviews/review_n9.md`: verdict (APPROVE / CHANGES REQUIRED), blockers with file:line, minors (max 5).
Status line in `experiments/AGENT_STATUS.md`: `<time> | REVIEW-N9 | STATUS ok | <verdict> | NEXT orchestrator`.
## Forbidden
Editing code; running experiments; git writes; `rm`; `pkill`.
