# Pre-registration N10: smallest-memory configuration that wins on all five datasets (main paper result)

User direction 2026-12-06 (D37): the main result is the smallest-retained-memory CICCIO configuration whose 95% CI
clears TRACE on every dataset. Method = N4 rule R3 (`PREREG_N4.md`) with lift width M as the only change, primal
solver, `--g-input n4`, `--lambda-guard n5b`, device policy as N5. Committed before any N10 run.

## Constraint on M (a priori, D35)
Every dataset's final-task fit rows / M outside the interpolation band [0.8, 1.25] (fit rows: HAR ~5.3k, UWave
~0.65k, DailySports ~5.2k, WISDM ~14.5k, GrabMyo ~28.9k). WISDM excludes 11.6k-18.2k; below that, M=10000 loses on
WISDM (seed-0 78.83). Candidates: M=18500 (n/M WISDM 0.786; packed Gram ~653 MiB) and M=20000 (0.727; ~763 MiB).

## Step 1: selection pilot (exploratory, disclosed)
WISDM orders 0-4, seed 0, M=18500 (5 runs). Choose M* = 18500 if its seed-0 5-order mean's t(df=4) CI lower bound
>= 80.52 (TRACE 80.02 + 0.5 margin); otherwise M* = 20000 (seed-0 evidence in N5: WISDM [81.72, 82.73]).
Only WISDM is piloted: at both candidates every other dataset clears TRACE by >= 0.9 pt at seed 0 (N5 curve).

## Step 2: confirmatory arm at M*
5 datasets x orders 0-4 (`RandomState(1234+o)`) x seeds 0-4 = 125 runs. Seed-0 runs already produced with the
identical code path (N5 M=20000 curve, or the Step-1 pilot) are reused, since the code is deterministic on the same
device; this reuse is stated here in advance. Everything else is fresh.

## Evaluation and decision rules
Final TSCIL A_T, official test split; per dataset mean, 95% CI = t(df=4) over the 5 order-level means; 5-dataset
mean CI over per-order means; retained-state MiB (lift regenerated, not retained).
- **H1 (primary):** every dataset WIN vs TRACE (HAR 90.06, UWave 93.22, DailySports 98.52, WISDM 80.02,
  GrabMyo 82.46): WIN if CI lower bound > reference; TIE if CI contains it; LOSS otherwise.
- **H2:** 5-dataset mean vs TRACE 88.85 and vs TS-ACL 84.61, same rule.
Results are reported whatever the outcome; a failure does not trigger a new search without user authorization.

## Stop rule / budget
Pilot 5 runs (~0.5 day); confirmatory <= 125 runs (~2-3 days on 5 GPUs). Stop and report if a run fails twice.
