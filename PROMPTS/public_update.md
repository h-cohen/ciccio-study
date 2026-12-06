# Sub-agent task: PUBLIC-UPDATE — lambda guard + lift regeneration in the public repo

Public repo: `/mnt5/home/hadar/projects/ciccio`. Work only there (plus the status line). Do it YOURSELF: no
delegation, no automations. Bounded commands. Target <= 2 h. A long M=40000 check run (pid in
`/mnt5/home/hadar/projects/minirocket-incremental-learning/experiments/pids/public_e2e40k.pid`) uses this repo's
venv: do not touch it, do not change dependencies.

## Do
1. Lambda guard (always on in the public method): in GCV selection, if 0.8 <= n/d <= 1.25 (n = rows seen,
   d = M + 1), grid points with RSS(lambda)/||Y||_F^2 < 1e-5 are inadmissible; argmin over admissible points, same
   tie rule (smallest lambda); if none admissible, use the unguarded choice. Test: out of band no effect; synthetic
   in-band round-off edge minimum moves to the interior.
2. Lift regeneration: the random ReLU lift matrix is not kept between tasks. Regenerate it from its seed (same
   generator, same call, so the matrix is bit-identical) when a task's features are lifted, free it afterwards.
   Test: lifted features bit-identical to the old resident-matrix path. `scripts/memory.py`: report the lift as
   "regenerated, not retained" (0 MiB retained; transient peak reported separately).
3. README: Method -> one sentence on the guard; Memory -> lift regenerated from seed, not retained. No other edits.
4. `uv run pytest -q` passes; `make_tables.py --check` passes; acceptance grep
   `grep -rniE "claude|opencode|deepseek|/home/|/mnt5|hadar|N4|N5|N9|x26|PREREG|DECISIONS|rkf"` (excluding .venv,
   uv.lock) is empty. Quick e2e: UWave o0 s0 at M=10000 on CPU before/after the change gives identical A_T (the guard
   is inactive there; report both).

## Report (<= 10 lines) + status line in
`/mnt5/home/hadar/projects/minirocket-incremental-learning/experiments/AGENT_STATUS.md`:
`<time> | PUBLIC-UPDATE | STATUS ok|failed | tests, tables, grep, e2e before/after | NEXT orchestrator commit+push`
## Forbidden
git operations; numerics changes other than the guard; dependency changes; `rm` outside the repo; `pkill`.
