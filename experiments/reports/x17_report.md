# x17_gmm_incr — task-incremental per-class full-covariance GMM (x4q3, seed 0)

Protocol: 2 classes/task, class order `RandomState(1234+o)` (o=0..4); task-0 fit rows only for feature standardisation + PCA, frozen; one full-cov GMM (K=16, LW shrinkage as x14 H3-full) per class, fitted when the class arrives, never updated; argmax class log-likelihood over seen classes (equal priors).

| dataset | p | order | A_T | pooled | avg inc | forgetting | mem MiB |
|---|---|---|---|---|---|---|---|
| grabmyo | 128 | 0 | 81.95 | 81.95 | 89.29 | 6.13 | 21.4 |
| grabmyo | 128 | 1 | 81.59 | 81.59 | 88.29 | 5.58 | 21.4 |
| grabmyo | 128 | 2 | 82.55 | 82.55 | 89.76 | 5.77 | 21.4 |
| grabmyo | 128 | 3 | 82.49 | 82.49 | 87.88 | 5.91 | 21.4 |
| grabmyo | 128 | 4 | 82.44 | 82.44 | 89.13 | 6.60 | 21.4 |
| grabmyo | 256 | 0 | 80.07 | 80.07 | 87.74 | 5.77 | 74.7 |
| grabmyo | 256 | 1 | 80.21 | 80.21 | 87.60 | 5.05 | 74.7 |
| grabmyo | 256 | 2 | 80.66 | 80.66 | 88.24 | 5.80 | 74.7 |
| grabmyo | 256 | 3 | 80.39 | 80.39 | 86.63 | 6.13 | 74.7 |
| grabmyo | 256 | 4 | 80.92 | 80.92 | 88.04 | 6.62 | 74.7 |
| wisdm | 128 | 0 | 67.39 | 67.34 | 75.12 | 11.92 | 23.2 |
| wisdm | 128 | 1 | 60.80 | 60.82 | 75.57 | 10.29 | 23.2 |
| wisdm | 128 | 2 | 67.06 | 67.24 | 81.28 | 11.85 | 23.2 |
| wisdm | 128 | 3 | 68.15 | 68.05 | 78.62 | 9.80 | 23.2 |
| wisdm | 128 | 4 | 66.03 | 65.97 | 77.29 | 12.30 | 23.2 |
| wisdm | 256 | 0 | 72.09 | 72.02 | 78.89 | 10.05 | 82.2 |
| wisdm | 256 | 1 | 64.26 | 64.27 | 77.56 | 10.18 | 82.2 |
| wisdm | 256 | 2 | 68.41 | 68.57 | 82.09 | 11.06 | 82.2 |
| wisdm | 256 | 3 | 70.74 | 70.65 | 79.97 | 10.55 | 82.2 |
| wisdm | 256 | 4 | 71.54 | 71.49 | 80.84 | 8.33 | 82.2 |

## Per-dataset summary (mean ± SD over the 5 orders)

| dataset | p | A_T | pooled | avg inc | forgetting | mem MiB | TRACE | A_T − TRACE |
|---|---|---|---|---|---|---|---|---|
| grabmyo | 128 | 82.21 ± 0.42 | 82.21 ± 0.42 | 88.87 ± 0.77 | 6.00 ± 0.39 | 21.4 ± 0.0 | 82.46 | -0.25 |
| grabmyo | 256 | 80.45 ± 0.35 | 80.45 ± 0.35 | 87.65 ± 0.62 | 5.87 ± 0.57 | 74.7 ± 0.0 | 82.46 | -2.01 |
| wisdm | 128 | 65.88 ± 2.95 | 65.88 ± 2.93 | 77.58 ± 2.50 | 11.23 ± 1.11 | 23.2 ± 0.0 | 80.02 | -14.14 |
| wisdm | 256 | 69.41 ± 3.20 | 69.40 ± 3.16 | 79.87 ± 1.75 | 10.03 ± 1.03 | 82.2 ± 0.0 | 80.02 | -10.61 |

A_T = mean over tasks of task-test accuracy after the final task; pooled = accuracy over all test samples; avg inc = mean over steps of seen-class pooled accuracy; forgetting = mean over tasks of (best post-arrival accuracy − final accuracy).
mem = fp32 standardiser mean/std + PCA mean/basis + GMM weights/means/Cholesky factors. Features are the cached x4q3 blocks; their upstream per-block z-score was fitted on all fit classes before x14/x17 (documented in the x14 audit).
Reference: x14 offline H3-full on the same features (all classes fitted before evaluation) scored GrabMyo 82.74 (pca128) and WISDM 65.98 (pca512), so the WISDM gap to TRACE is a head/feature limit, not the incremental schedule; forgetting is only added-class argmax competition because no head is updated.
