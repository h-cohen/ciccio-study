# Sub-agent task: R2-FIX — fix review-r2 blockers (N5 launcher; N8 lambda rule + launcher)

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. Always `cd` there first.
Do it YOURSELF: no delegation, no automations. Be efficient: bounded commands (timeouts), never wait idle.
Review: `experiments/reviews/review_r2.md` (read the BLOCKER sections only).

## Part A — N5 (do first, then write its status line immediately)
1. `scripts/n5_launch.sh`: forward `--g-input` (arg or env `N5_G_INPUT`). The launcher must REFUSE to start unless
   g_input is given explicitly.
2. Add a job-list generator mode or a documented command so ONE launcher call runs the pre-registered grid:
   M=15000 x (5 datasets x orders 0-4 x seeds 0-4) + M in {2500, 5000, 10000, 20000} x (5 datasets x orders 0-4 x
   seed 0), all `--g-input n4`, primal. Order the queue so that M=10000 wisdm/grabmyo orders 0-4 seed 0 run FIRST,
   then the M=15000 confirmatory cells, then the remaining curve cells.
3. `--dry-run` of the launcher shows the job count (225) and the first 12 jobs; no run started. Fast tests pass.
4. Status line: `<time> | N5-LFIX | STATUS ok|failed | <launch command to use, verbatim> | NEXT orchestrator commit+launch`.
   Do NOT launch N5.

## Part B — N8
1. BLOCKER-2: `scripts/n8_launch.sh` forwards `--no-exact` (arg or env `N8_NO_EXACT=1`).
2. BLOCKER-1, lambda rule (orchestrator decision): GCV on the sketched problem must model the full space, with
   n = number of samples seen:
   - Track exactly, as a scalar in the retained state, T = sum ||phi_i||^2 (= trace(G)). Complement trace
     T_perp = T - ||B||_F^2 (>= 0).
   - The complement (dimension d - r) is modelled IN GCV ONLY as k_perp = max(1, min(d - r, n - r)) directions with
     equal eigenvalue a_perp = T_perp / k_perp, plus alpha for RFD (a_perp + Delta/2).
   - RSS(lambda) = ||Y||^2 - sum_span q^2 (s + 2 lambda)/(s + lambda)^2 - ||C_perp||^2 (a + 2 lambda)/(a + lambda)^2
     with C_perp = C - V V^T C; df(lambda) = sum_span s/(s + lambda) + k_perp a/(a + lambda); GCV = n RSS/(n - df)^2.
     Same lambda grid and tie rule as N5.
   - The SOLVE is unchanged: FD uses G_hat = B^T B, RFD uses B^T B + Delta/2 I, at the GCV lambda.
   - Tests: with rows <= l (lossless) the new GCV equals N5's exact GCV curve (allclose); a synthetic lossy case where
     the lambda is not at a grid edge.
3. Fast tests and dry-run pass. Then re-smoke WISDM o0 s0, M=40000, `--no-exact`, l in {256, 512, 1024, 2048},
   writing into the PILOT out-dir (it is a pilot cell; reuse it). Report per arm: lambdas per task, R-only and fused
   A_T, mib_state_R, certified rate. Do NOT launch the rest of the pilot.
4. Status line: `<time> | N8-FIX | STATUS ok|failed | <one line with fd1024/rfd1024 A_T and lambda range> | NEXT orchestrator`.

## Allowed
Edit `scripts/n5_launch.sh`, `src/n5_run.py` (launcher plumbing only), `src/n8_sketch.py`, `scripts/n8_run.py`,
`scripts/n8_launch.sh`, `tests/test_n5.py`, `tests/test_n8.py`; write `results/raw_n8*`, `experiments/logs/n8_*`,
`experiments/logs/n5_*`.
## Forbidden
Changing N5 science (GCV, rss0 guard, packing, features); launching N5 or the N8 pilot; `rm` of files you did not
create; `pkill`; git commit/push/reset/clean; package changes.
