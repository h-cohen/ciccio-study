# Pre-registration N6: simplified branch G (single Gaussian per class, K = 1)

Written 2026-12-01 before any K = 1 run under the N4 protocol. User-authorized simplification ablation
(minimal-method principle).

## Question / decision
Can branch G's per-class GMM (K = 32) be replaced by one full-covariance Gaussian per class (K = 1, i.e. QDA in the
PCA-64 space) without losing the N4 verdicts? If yes, K = 1 becomes the paper's main method (simpler; N4 reported
alongside) and N5 uses K = 1.

## Method (identical to N4 except K)
- N4 rule R3 (`PREREG_N4.md`) with branch G mixture size **K = 1** (no cap needed); all other parts unchanged:
  same features, task-0 whitening/standardization/PCA-64, same covariance regularization, same branch R.
- Fusion hyperparameter **w = 0.75 fixed** (not re-tuned).
- Branch R is not recomputed: its per-task test scores are reused from the N4 runs (`results/raw_n4/*/scores.npz`,
  `R_t*`) — branch R is independent of branch G, so this is the identical computation. Alignment sanity: recomputing
  branch G with K = 32 on one run per dataset must reproduce the N4 `G_t*` scores and R3 A_T (|diff| <= 0.01 pt).

## Evaluation
Same as N4: 5 datasets x orders 0-4 x seeds 0-4 = 125 runs; final TSCIL `A_T`; 95 % CI = t (df = 4) over the 5
order-level means; G-only (K = 1) A_T reported alongside; retained MiB of branch G.

## Decision rules
- Per dataset vs TRACE (HAR 90.06, UWave 93.22, DailySports 98.52, WISDM 80.02, GrabMyo 82.46) and the 5-dataset
  mean vs TRACE 88.85 / TS-ACL 84.61: WIN if CI lower bound > reference, TIE if the CI contains it, LOSS otherwise.
- **ADOPT K = 1** as the main method if all five datasets and the 5-dataset mean are WIN vs TRACE **and** the K = 1
  5-dataset mean is >= 92.90 (N4 93.40 - 0.5 pt). Otherwise keep K = 32 and report K = 1 as an ablation.
- Reported whatever the outcome.
