# Spec N5b — lambda-rule defect near n ~ M (D29; user authorized option 2, 2026-12-05)

## Decision it informs
Whether the pre-registered GCV lambda rule has a defect when the number of rows seen n is close to the lift width M,
and if so, which amended rule (fixed BEFORE any rerun, chosen without test data) is pre-registered for a rerun of the
M=15000 confirmatory arm. The original pre-registered N5 verdicts are reported in any case.

## Observation
WISDM o0 s1/s2/s4 at M=15000 collapse (43/38/38) because the last task's GCV picks lambda_idx 0 (1e-3, grid edge).
WISDM fit rows ~14.5k ~ M. Hypothesis: GCV = n RSS/(n-df)^2 is degenerate as lambda -> 0 when n <= d (df -> n,
RSS -> 0); with n ~ d and fp32 Gram noise the minimiser falls on the grid edge.

## Phase 1 — diagnostic (this step; no reruns of the arm, no test accuracy per lambda)
1. For WISDM o0 s0-s4 at M=15000 (healthy s0, s3 as controls): the full last-task GCV curve per lambda (GCV, RSS,
   df, n - df), n, d, eigenvalue spectrum summary (min/max, count < 1e-6 * max), and which path (rss0 / stable) ran.
   Test accuracy per lambda is NOT computed (it must not inform the rule).
2. Scan every N5 run (all M) and N4 M=40000 run: any task with lambda_idx at a grid edge (0 or 40), and the ratio
   n_rows / M at that task. Flag cells with n/M in [0.8, 1.25].
3. If the records already hold enough to rebuild GCV curves offline (eigenvalues + projections), use them; otherwise
   recompute only the flagged cells' heads from cached features.

## Phase 2 — rule (orchestrator proposes, user approves, then PREREG_N5b is committed before any rerun)
Candidate rules, judged on theory and GCV curves only: restrict the grid to lambda with n - df(lambda) >= tau * n;
or exclude the GCV minimum when it sits on the low grid edge and n/d is in a degenerate band. The rule must leave
every M=40000 (N4) lambda choice unchanged or the main result is rerun too.

## Stop rule / budget
Phase 1: one agent, <= 3 h, CPU only, no impact on the running sweep. If the hypothesis is not confirmed, stop and
report; no rule change.
