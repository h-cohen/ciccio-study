# Pre-registration N7: simplified branch-G input (no whitening / raw x only)

Written 2026-12-01 before any N7 run. User-authorized simplification ablation (minimal-method principle; see N6).

## Question / decision
Can parts of branch G's input pipeline be removed without losing the N4 verdicts? Branch G input in N4 =
task-0 ZCA-whitened channels stacked as `[x_w, |x|, MA(|x|,8)]` before MiniRocket (bias-free MPV0), then task-0
standardization + PCA-64 + per-class GMM K=32.

## Arms (everything else identical to N4: K=32, PCA-64, same GMM, branch R scores reused from N4, w = 0.75 fixed)
- **A — no whitening:** `[x, |x|, MA(|x|,8)]` (input normalization as in N4: TSCIL per-sample norm, GrabMyo identity).
- **B — raw channel only:** `[x_w]` (whitened, no `|x|`, no `MA(|x|,8)`).
- **AB — both removed:** `[x]` only.
Branch R per-task test scores reused from `results/raw_n4/*/scores.npz` (independent of branch G). Alignment
sanity as in N6: the N4 configuration must reproduce N4 `G_t*` and R3 A_T on one run per dataset (|diff| <= 0.01 pt).

## Evaluation
Per arm: 5 datasets x orders 0-4 x seeds 0-4 = 125 runs; final TSCIL `A_T` for R3 and G-only; 95 % CI = t (df = 4)
over the 5 order-level means; branch-G MiB and time.

## Decision rules
- Per arm, per dataset vs TRACE (HAR 90.06, UWave 93.22, DailySports 98.52, WISDM 80.02, GrabMyo 82.46) and 5-dataset
  mean vs TRACE 88.85 / TS-ACL 84.61: WIN if CI lower bound > reference, TIE if CI contains it, LOSS otherwise.
- An arm **qualifies** if all five datasets and the 5-dataset mean are WIN vs TRACE and its 5-dataset mean is
  >= 92.90 (N4 93.40 - 0.5 pt).
- **ADOPT** the simplest qualifying arm: AB if it qualifies; else whichever of A / B qualifies (both -> higher
  5-dataset mean). None qualifies -> keep N4 branch G; arms reported as ablations. Reported whatever the outcome.
