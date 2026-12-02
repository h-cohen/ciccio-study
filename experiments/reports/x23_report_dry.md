# x23_l2_incr — exact (no-SGD) incremental heads on the leak-free L2 features

GrabMyo, 2 classes/task, real task-incremental stream (A_T), seed 0. Features: x19 `L2` = x16 F-R ROCKET PPV (10k data-free kernels on `[x, |x|, env]`) + channel-covariance log-map extras, data-free scaling `b` (PPV centred at 0.5 then / 0.5, covariance entries / sqrt(406)); no task-0 z-score of the L2 block. Every fitted statistic that is not the classifier itself (PCA basis, lift standardiser) uses the task-0 fit rows of the order under test only; test is reporting only; the GCV lambda sees fit statistics only.

| head | order | A_T | avg inc | forgetting | mem MiB | time s |
|---|---|---|---|---|---|---|
| H1 | 0 | 10.75 | 7.69 | 4.50 | 1.6 | 4 |
| H2-256 | 0 | 12.00 | 8.67 | 2.75 | 3.7 | 2 |
| H2-K8 | 0 | 10.50 | 7.14 | 3.25 | 1.5 | 1 |
| H3 | 0 | 10.25 | 6.69 | 3.00 | 1.0 | 1 |
| H4 | 0 | 10.25 | 6.69 | 3.00 | 1.0 | 3 |
| H5 | 0 | 10.25 | 7.37 | 3.75 | 2.1 | 6 |
| H6 | 0 | 8.00 | 3.60 | 1.75 | 2.7 | 0 |

### Diagnostic (not part of H1-H6): the same heads with the **task-0 z-score** of the L2 block (x16 variant "a", fitted on task-0 fit rows only)

| head | order | A_T | avg inc | forgetting | mem MiB | time s |
|---|---|---|---|---|---|---|
| H1z | 0 | 10.00 | 6.24 | 2.50 | 1.7 | 4 |
| H3z | 0 | 10.25 | 7.45 | 3.50 | 1.0 | 1 |
| H5z | 0 | 9.50 | 6.96 | 4.50 | 2.1 | 2 |

A_T = mean over tasks of that task's test accuracy after the final task; avg inc = mean over steps of the seen-class pooled accuracy; forgetting = mean over tasks of (best post-arrival accuracy − final accuracy); mem = fp32 retained state (ridge: primal `(M+1)^2` + `(M+1)`×classes + 2(M+1); GMM: PCA mean/basis + weights/means/Cholesky factors). The Gaussian `R` lift of H3/H4/H5 is regenerable from its seed; its fp32 size is recorded in `results/raw_x23`.

## Gate (> 78.0 at order 0): orders 0-4, mean ± SD, 95% CI vs TRACE 82.46

No head cleared the gate at order 0 so far.

