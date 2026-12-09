# Pre-registration N12: low-memory confirmatory run at M=5,000 (about 58 MiB)

Written 2026-12-09 before any N12 run. User-authorized (reviewer critique: include a low-memory variant as a secondary result).

## Method
N10 method (N4 rule R3, primal solver, `--g-input n4`, `--lambda-guard n5b`, w=0.75, device policy as N10) with lift width
M=5,000 as the only change. Retained state about 58 MiB (below TS-ACL 525 MiB and TRACE-comparable only in order of magnitude).

## Known risk, stated in advance
Final-task fit rows / M for HAR (~5.3k/5k = 1.06) and DailySports (~5.2k/5k = 1.04) fall inside the interpolation band
[0.8, 1.25] used in D35, where GCV selection of lambda can be fragile. The seed-0 curve at M=5,000 (HAR 95.28, DailySports 99.23)
shows no collapse. Results are reported as they come; no per-dataset exception is made.

## Evaluation
5 datasets x orders 0-4 (`RandomState(1234+o)`) x seeds 0-4 = 125 runs. Seed-0 runs of the N5 curve at M=5,000 produced with the
identical code path may be reused (deterministic on the same device); stated in advance. Final TSCIL A_T on the official test
split; per dataset mean, 95% CI = t (df=4) over the 5 order-level means; 5-dataset mean CI over per-order means; retained MiB.

## Decision rules (descriptive; nothing is adopted or tuned from this)
- H1: 5-dataset mean vs TS-ACL 84.61 and vs TRACE 88.85: WIN if CI lower bound > reference, TIE if the CI contains it, LOSS otherwise.
- H2: per dataset vs TRACE (HAR 90.06, UWave 93.22, DailySports 98.52, WISDM 80.02, GrabMyo 82.46), same rule.
- Expectation stated in advance: WISDM is the dataset most likely to LOSS (seed-0 curve 75.21 at M=5,000).
Reported whatever the outcome; a disappointing result does not trigger a new search without user authorization.

## Stop rule / budget
<= 125 runs; M=5,000 is far cheaper than M=18,500 (GrabMyo R branch memory also lower). Stop and report if a run fails twice.
