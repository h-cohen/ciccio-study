# N2 (confirmatory) - whitened bias-free MiniRocket MPV0 + per-class GMM (no SGD)

Pre-registration: `PREREG_N2.md` (commit f9e07b7). Method: TSCIL input preprocessing; channels `[x_w, |x|, MA(|x|, 8)]` with `x_w = W x`, `W = (Sigma_0 + s I)^(-1/2)` from the task-0 **fit** rows only (Ledoit-Wolf shrinkage, the x24 `wx` setting); MiniRocket 84 fixed kernels (length 9, weights {-1, 2}, aeon dilations, padding as MiniRocket), threshold 0, MPV0; per-feature standardiser + PCA to p = 64 fitted on the task-0 fit rows only and frozen; head = per class one full-covariance GMM with Ledoit-Wolf-shrunk EM (seeded, max_iter 10), fitted once when the class arrives on that class's fit rows and never updated; prediction = argmax over seen classes of the mixture log-likelihood (equal class priors). Variant A: K = 32, capped at `floor(n_c/10)`. Variant B: K per class by BIC over {4, 8, 16, 32, 64}, same cap. No gradient, no optimiser, no stored exemplars.

Protocol: TSCIL classes, 2 classes per task, class order `RandomState(1234+o).permutation`, seeds 0-4 control the 80/10/10 split, the PCA and the GMM.-means init. 25 runs per dataset (orders 0-4 x seeds 0-4). Amendment 1 (fixed in the pre-registration before any confirmatory result): GrabMyo (order 0, seed 0), which was seen during exploration, is a regular run of the fixed configuration and is included in the primary means; the 24-run mean excluding it is reported alongside as a robustness check. A_T = mean final per-task test accuracy; avg inc = mean pooled seen-class test accuracy over steps; forgetting = mean (best post-arrival - final); MiB = fp32 retained state (per-class mixtures + PCA + standardiser).

Decision rule (fixed in the pre-registration): WIN if the 95 % CI lower bound > reference, TIE if the CI contains the reference, LOSS otherwise; CI from the 5 order-level means (t, df = 4).

## Per dataset and variant

| dataset | variant | n_runs | mean A_T | SD | 95 % CI | TRACE | gap | verdict |
|---|---|---|---|---|---|---|---|---|
| har | A | 25 | 82.39 | 2.35 | [79.59, 85.19] | 90.06 | -7.67 | LOSS |
| har | B | 25 | 88.34 | 1.49 | [86.71, 89.97] | 90.06 | -1.72 | LOSS |
| uwave | A | 25 | 94.09 | 0.57 | [93.71, 94.47] | 93.22 | +0.87 | WIN |
| uwave | B | 25 | 95.59 | 0.28 | [95.50, 95.68] | 93.22 | +2.37 | WIN |
| dailysports | A | 25 | 96.09 | 0.37 | [95.72, 96.47] | 98.52 | -2.43 | LOSS |
| dailysports | B | 25 | 97.78 | 0.36 | [97.38, 98.18] | 98.52 | -0.74 | LOSS |
| wisdm | A | 25 | 59.49 | 2.85 | [55.91, 63.06] | 80.02 | -20.53 | LOSS |
| wisdm | B | 25 | 46.33 | 2.56 | [43.00, 49.65] | 80.02 | -33.69 | LOSS |
| grabmyo | A | 25 | 90.17 | 0.94 | [88.95, 91.38] | 82.46 | +7.71 | WIN |
| grabmyo | B | 25 | 72.56 | 1.10 | [71.14, 73.97] | 82.46 | -9.90 | LOSS |

## Five-dataset mean

Cross-dataset mean of the per-order dataset means, CI over the 5 order-level values (t, df = 4).

| variant | 5-dataset mean | SD | 95 % CI | vs TRACE 88.85 | vs TS-ACL 84.61 |
|---|---|---|---|---|---|
| A | 84.45 | 14.90 | [83.56, 85.33] | -4.40 (LOSS) | -0.16 |
| B | 80.12 | 21.32 | [79.45, 80.79] | -8.73 (LOSS) | -4.49 |

## Secondary metrics (mean over runs; SD)

| dataset | variant | avg inc | forgetting | MiB | time s | mean K |
|---|---|---|---|---|---|---|
| har | A | 87.29 +- 3.16 | 5.02 +- 4.28 | 3.4 +- 0.0 | 497 +- 650 | 32.0 |
| har | B | 93.20 +- 1.50 | 3.74 +- 3.33 | 0.7 +- 0.0 | 659 +- 662 | 4.0 |
| uwave | A | 96.62 +- 0.52 | 1.82 +- 0.54 | 1.4 +- 0.0 | 279 +- 573 | 7.5 |
| uwave | B | 97.56 +- 0.35 | 1.44 +- 0.48 | 1.0 +- 0.0 | 285 +- 572 | 4.0 |
| dailysports | A | 97.06 +- 0.31 | 1.36 +- 0.58 | 8.3 +- 0.0 | 167 +- 187 | 28.0 |
| dailysports | B | 98.47 +- 0.27 | 0.64 +- 0.18 | 1.5 +- 0.0 | 212 +- 184 | 4.1 |
| wisdm | A | 71.67 +- 1.91 | 12.02 +- 1.64 | 9.5 +- 0.0 | 809 +- 1116 | 32.0 |
| wisdm | B | 60.82 +- 2.25 | 12.21 +- 2.41 | 1.5 +- 0.0 | 989 +- 1065 | 4.0 |
| grabmyo | A | 93.82 +- 0.61 | 3.38 +- 0.48 | 8.4 +- 0.0 | 749 +- 946 | 32.0 |
| grabmyo | B | 82.11 +- 0.94 | 8.89 +- 0.77 | 1.3 +- 0.0 | 987 +- 934 | 4.0 |

## Per-order means (A_T)

| dataset | variant | o0 | o1 | o2 | o3 | o4 |
|---|---|---|---|---|---|---|
| har | A | 82.54 (n=5) | 81.29 (n=5) | 80.47 (n=5) | 86.21 (n=5) | 81.46 (n=5) |
| har | B | 87.81 (n=5) | 87.26 (n=5) | 88.30 (n=5) | 90.59 (n=5) | 87.73 (n=5) |
| uwave | A | 93.57 (n=5) | 94.26 (n=5) | 94.08 (n=5) | 94.30 (n=5) | 94.25 (n=5) |
| uwave | B | 95.48 (n=5) | 95.63 (n=5) | 95.55 (n=5) | 95.66 (n=5) | 95.64 (n=5) |
| dailysports | A | 96.20 (n=5) | 96.46 (n=5) | 96.06 (n=5) | 95.63 (n=5) | 96.11 (n=5) |
| dailysports | B | 97.35 (n=5) | 97.88 (n=5) | 98.24 (n=5) | 97.73 (n=5) | 97.70 (n=5) |
| wisdm | A | 61.91 (n=5) | 55.16 (n=5) | 58.66 (n=5) | 59.41 (n=5) | 62.30 (n=5) |
| wisdm | B | 48.79 (n=5) | 43.12 (n=5) | 44.40 (n=5) | 46.08 (n=5) | 49.25 (n=5) |
| grabmyo | A | 88.58 (n=5) | 90.15 (n=5) | 90.77 (n=5) | 90.19 (n=5) | 91.14 (n=5) |
| grabmyo | B | 70.54 (n=5) | 73.14 (n=5) | 72.96 (n=5) | 72.88 (n=5) | 73.28 (n=5) |

## GrabMyo robustness (Amendment 1: 24-run mean excluding order 0, seed 0)

The excluded run is the one seen during exploration; the primary means above keep it in (25 runs).

| variant | n_runs | mean A_T | SD |
|---|---|---|---|
| A | 24 | 90.24 | 0.88 |
| B | 24 | 72.63 | 1.06 |

## Exploration-seen run (included in the means; Amendment 1)

| dataset | variant | order | seed | A_T | avg inc | forget | MiB |
|---|---|---|---|---|---|---|---|
| grabmyo | A | 0 | 0 | 88.31 | 93.14 | 4.18 | 8.4 |
| grabmyo | B | 0 | 0 | 70.81 | 81.44 | 10.11 | 1.3 |

## Notes and deviations recorded

- The per-class mixture head and the PCA basis run in float64 NumPy on the CPU for every run, so a run's numbers do not depend on whether its feature pass happened to land on a GPU or a CPU slot; only the kernel conv may run on either (recorded per run in `metrics.json`).
- Standardiser, PCA and every whitening statistic are refitted per (dataset, order, seed) on that run's task-0 fit rows only; their guards assert the task-0 labels.
- Amendment 1: GrabMyo (order 0, seed 0), the exploration run of x24, is a regular run of the fixed configuration and is included in the primary means; the 24-run mean excluding it is reported as a robustness check (decision rules unchanged).
- PCA deviation: the 200 runs of the first sweep (HAR, UWave, DailySports, WISDM) fitted the PCA basis with torch's CPU float32 eigh (`x22_features.fit_pca`); all 50 GrabMyo runs crashed there (oneMKL `SSYEVD` rejects the LWORK torch 2.5.1 passes for symmetric matrices with n >= 2895; GrabMyo task-0 Grams have n ~ 3210-3611). Every run after the fix, including all 50 GrabMyo runs, fits the same basis through the N2-owned float64 CPU twin `src/n2_pca.fit_pca_cpu64` (identical route: Gram of the standardised task-0 rows, top-p eigenpairs, p = 64, plus NaN/Inf guards), which reproduces the float32 torch basis to <= 4e-06 on small matrices (`tests/test_n2.py`, GPU and CPU references). No hyperparameter of `PREREG_N2.md` changed.
- Realised memory is the fp32 size of the fitted per-class mixtures plus the PCA basis and standardiser, as in x24.

_Report regenerated 2026-11-27T07:49:05; 250 confirmatory run records._
