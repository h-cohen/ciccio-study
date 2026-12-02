# x18_clean — leak-free task-incremental per-class GMM

Protocol: GrabMyo (16 classes, 8 tasks) and WISDM (18 classes, 9 tasks); 2 classes/task, class order `RandomState(1234+o)`, o=0..4; seed 0; per-class full-covariance GMM (K=16, max_iter=10, x14 Ledoit-Wolf EM) fitted when the class arrives and never updated; argmax class log-likelihood over seen classes with equal priors; PCA p=128/256 with p=256 dropped when it exceeds the task-0 row count.

Leak-free contract: the standardiser (mean/std per feature) and PCA are fitted on task-0 fit rows only and frozen; there is no all-class z-score. V1 ROCKET (n_kernels=10000, normalise=False, random_state=0, PPV columns) is data free and built once per dataset. V2 MiniRocket (10k) is fitted only on task-0 fit rows of each order and recomputed per order. Both share the data-free [x, |x|, env(8)] channels (identity norm for GrabMyo, TSCIL LayerNorm for WISDM) plus raw per-channel EMG and channel-covariance log-map features.

| dataset | variant | p | order | A_T | pooled | avg inc | forgetting | d | mem MiB |
|---|---|---|---|---|---|---|---|---|---|
| grabmyo | V1 | 128 | 0 | 67.10 | 67.10 | 79.81 | 10.12 | 10630 | 21.4 |
| grabmyo | V1 | 128 | 1 | 68.24 | 68.24 | 79.28 | 10.80 | 10630 | 21.4 |
| grabmyo | V1 | 128 | 2 | 67.73 | 67.73 | 80.12 | 10.96 | 10630 | 21.4 |
| grabmyo | V1 | 128 | 3 | 67.45 | 67.45 | 77.03 | 11.41 | 10630 | 21.4 |
| grabmyo | V1 | 128 | 4 | 68.31 | 68.31 | 79.05 | 11.23 | 10630 | 21.4 |
| grabmyo | V1 | 256 | 0 | 66.47 | 66.47 | 79.14 | 11.49 | 10630 | 74.7 |
| grabmyo | V1 | 256 | 1 | 66.63 | 66.63 | 77.10 | 13.04 | 10630 | 74.7 |
| grabmyo | V1 | 256 | 2 | 67.18 | 67.18 | 79.36 | 12.06 | 10630 | 74.7 |
| grabmyo | V1 | 256 | 3 | 64.64 | 64.64 | 75.04 | 14.47 | 10630 | 74.7 |
| grabmyo | V1 | 256 | 4 | 66.81 | 66.81 | 77.24 | 13.78 | 10630 | 74.7 |
| grabmyo | V2 | 128 | 0 | 73.95 | 73.95 | 84.42 | 8.30 | 10626 | 21.4 |
| grabmyo | V2 | 128 | 1 | 75.32 | 75.32 | 84.31 | 8.02 | 10626 | 21.4 |
| grabmyo | V2 | 128 | 2 | 74.75 | 74.75 | 84.58 | 8.80 | 10626 | 21.4 |
| grabmyo | V2 | 128 | 3 | 73.89 | 73.89 | 81.31 | 9.17 | 10626 | 21.4 |
| grabmyo | V2 | 128 | 4 | 74.70 | 74.70 | 83.49 | 9.43 | 10626 | 21.4 |
| grabmyo | V2 | 256 | 0 | 72.33 | 72.33 | 83.33 | 8.73 | 10626 | 74.7 |
| grabmyo | V2 | 256 | 1 | 72.63 | 72.63 | 82.58 | 9.28 | 10626 | 74.7 |
| grabmyo | V2 | 256 | 2 | 71.77 | 71.77 | 82.43 | 9.93 | 10626 | 74.7 |
| grabmyo | V2 | 256 | 3 | 72.66 | 72.66 | 80.35 | 9.33 | 10626 | 74.7 |
| grabmyo | V2 | 256 | 4 | 72.58 | 72.57 | 81.55 | 10.24 | 10626 | 74.7 |
| wisdm | V1 | 128 | 0 | 62.44 | 62.41 | 70.14 | 10.69 | 10030 | 23.1 |
| wisdm | V1 | 128 | 1 | 55.45 | 55.46 | 72.28 | 11.23 | 10030 | 23.1 |
| wisdm | V1 | 128 | 2 | 61.96 | 62.19 | 78.12 | 11.62 | 10030 | 23.1 |
| wisdm | V1 | 128 | 3 | 63.94 | 63.82 | 75.31 | 11.72 | 10030 | 23.1 |
| wisdm | V1 | 128 | 4 | 62.86 | 62.83 | 73.71 | 11.91 | 10030 | 23.1 |
| wisdm | V1 | 256 | 0 | 65.71 | 65.70 | 73.02 | 9.18 | 10030 | 82.2 |
| wisdm | V1 | 256 | 1 | 58.01 | 58.03 | 73.03 | 11.45 | 10030 | 82.2 |
| wisdm | V1 | 256 | 2 | 63.57 | 63.74 | 78.25 | 13.11 | 10030 | 82.2 |
| wisdm | V1 | 256 | 3 | 65.40 | 65.34 | 76.57 | 11.02 | 10030 | 82.2 |
| wisdm | V1 | 256 | 4 | 65.45 | 65.41 | 75.32 | 10.05 | 10030 | 82.2 |
| wisdm | V2 | 128 | 0 | 68.60 | 68.54 | 75.92 | 9.43 | 10026 | 23.1 |
| wisdm | V2 | 128 | 1 | 64.26 | 64.29 | 78.94 | 10.61 | 10026 | 23.1 |
| wisdm | V2 | 128 | 2 | 65.50 | 65.69 | 80.41 | 11.83 | 10026 | 23.1 |
| wisdm | V2 | 128 | 3 | 68.59 | 68.48 | 78.58 | 10.35 | 10026 | 23.1 |
| wisdm | V2 | 128 | 4 | 68.34 | 68.31 | 77.88 | 11.23 | 10026 | 23.1 |
| wisdm | V2 | 256 | 0 | 72.93 | 72.88 | 79.12 | 9.39 | 10026 | 82.1 |
| wisdm | V2 | 256 | 1 | 67.78 | 67.78 | 80.42 | 9.01 | 10026 | 82.1 |
| wisdm | V2 | 256 | 2 | 68.02 | 68.16 | 81.55 | 11.89 | 10026 | 82.1 |
| wisdm | V2 | 256 | 3 | 70.65 | 70.55 | 80.54 | 9.91 | 10026 | 82.1 |
| wisdm | V2 | 256 | 4 | 70.87 | 70.83 | 80.37 | 10.19 | 10026 | 82.1 |

## Per (dataset, variant, p) summary over the 5 orders

Mean ± SD over orders; 95% CI = t(0.975, 4) · SD / √5 on the mean. Δ columns are A_T − reference with the 95% CI half-width; `sig` = the CI excludes 0. TRACE: GrabMyo 82.46, WISDM 80.02. x17 reference is GrabMyo p=128 = 82.21 (x17 has no WISDM target in the task statement).

| dataset | variant | p | A_T (mean ± SD) | 95% CI | Δ TRACE | Δ CI | sig | Δ x17 | Δ CI | sig | pooled | avg inc | forget | mem MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| grabmyo | V1 | 128 | 67.77 ± 0.52 | [67.13, 68.41] | -14.69 | ±0.64 | yes | -14.44 | ±0.64 | yes | 67.77 ± 0.52 | 79.06 ± 1.21 | 10.90 ± 0.50 | 21.4 ± 0.0 |
| grabmyo | V1 | 256 | 66.35 ± 0.99 | [65.12, 67.57] | -16.11 | ±1.23 | yes | -15.86 | ±1.23 | yes | 66.35 ± 0.99 | 77.58 ± 1.76 | 12.97 ± 1.22 | 74.7 ± 0.0 |
| grabmyo | V2 | 128 | 74.52 ± 0.60 | [73.78, 75.27] | -7.94 | ±0.75 | yes | -7.69 | ±0.75 | yes | 74.52 ± 0.60 | 83.62 ± 1.36 | 8.74 ± 0.59 | 21.4 ± 0.0 |
| grabmyo | V2 | 256 | 72.39 ± 0.37 | [71.93, 72.86] | -10.07 | ±0.46 | yes | -9.82 | ±0.46 | yes | 72.39 ± 0.37 | 82.05 ± 1.14 | 9.50 ± 0.59 | 74.7 ± 0.0 |
| wisdm | V1 | 128 | 61.33 ± 3.37 | [57.15, 65.51] | -18.69 | ±4.18 | yes | n/a | n/a | n/a | 61.34 ± 3.35 | 73.91 ± 3.03 | 11.43 ± 0.48 | 23.1 ± 0.0 |
| wisdm | V1 | 256 | 63.63 ± 3.26 | [59.59, 67.67] | -16.39 | ±4.04 | yes | n/a | n/a | n/a | 63.65 ± 3.23 | 75.24 ± 2.27 | 10.97 ± 1.49 | 82.2 ± 0.0 |
| wisdm | V2 | 128 | 67.06 ± 2.04 | [64.53, 69.59] | -12.96 | ±2.53 | yes | n/a | n/a | n/a | 67.06 ± 1.96 | 78.35 ± 1.64 | 10.69 ± 0.91 | 23.1 ± 0.0 |
| wisdm | V2 | 256 | 70.05 ± 2.16 | [67.37, 72.73] | -9.97 | ±2.68 | yes | n/a | n/a | n/a | 70.04 ± 2.10 | 80.40 ± 0.86 | 10.08 ± 1.11 | 82.1 ± 0.0 |

A_T = mean over tasks of task-test accuracy after the final task; pooled = accuracy over all test samples at the end; avg inc = mean over steps of seen-class pooled accuracy; forgetting = mean over tasks of (best post-arrival accuracy − final accuracy); mem = fp32 standardiser mean/std + PCA mean/basis + GMM weights/means/Cholesky factors.
Every fitted statistic (standardiser, PCA, GMM components) reads only task-0 fit rows or the arriving class's own fit rows; test data is used for reporting only.
