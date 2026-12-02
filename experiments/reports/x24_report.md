# x24_combo — x21 ZCA whitening + x22 bias-free pooling + GMM (EXPLORATORY, training free, no SGD)

Combines two training-free gains on GrabMyo: (a) x21 probe-A spatial ZCA whitening (channel covariance with Ledoit-Wolf shrinkage, fitted on the task-0 **fit** rows only, frozen) applied to the input before the transform, and (b) x22 bias-free pooling on MiniRocket fixed kernels (K1) or ROCKET-style random zero-sum kernels (K2), threshold 0, MPV0 = mean(C*1[C>0]) (+ MAX for V2). Head: per-class full-covariance GMM (K=16, PCA-128 unless stated), fitted when the class arrives, never updated. Input `[x_w, |x_w|, env(8)]` (`wall`) or `[x_w, |x|, env(|x|)]` (`wx`, only x whitened). Standardiser and PCA are fitted on the task-0 fit rows only; nothing is fitted on val or test rows.

Protocol: GrabMyo dev split (per-class 80/10/10, `default_rng(seed)`), class order `RandomState(1234+order)`, 2 classes/task, 8 tasks, seed 0. A_T = mean final per-task test accuracy; avg inc = mean pooled seen-class test accuracy over steps; forgetting = mean (best post-arrival - final); MiB = fp32 retained state (GMM + PCA + standardiser). References: x22 K1/MPV0 raw-input GMM **80.04**, x18 leak-free MiniRocket V2 GMM 73.95, TRACE GrabMyo **82.46**.

## Order 0, seed 0 — every configuration (selection on task-0 VAL only)

| variant | input | kernel | pooling | K | PCA | d | task-0 val | A_T | avg inc | forget | MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| V3 | wall | K2 | p1 | 16 | 128 | 10000 | 98.68 | 83.48 | 90.26 | 5.38 | 21.1 |
| V4 | wall | K1 | p1 | 32 | 256 | 1260 | 98.46 | 82.01 | 89.35 | 5.80 | 129.7 |
| V4 | wall | K1 | p1 | 32 | 64 | 1260 | 98.24 | 86.95 | 92.39 | 4.63 | 8.4 |
| V4 | wx | K1 | p1 | 32 | 64 | 1260 | 98.24 | 88.31 | 93.15 | 4.18 | 8.4 |
| V2 | wx | K1 | p1+p2 | 16 | 128 | 2520 | 97.58 | 81.65 | 89.10 | 5.81 | 17.4 |
| V3 | wx | K2 | p1 | 16 | 128 | 10000 | 97.58 | 80.81 | 89.07 | 6.88 | 21.1 |
| V4 | wx | K1 | p1 | 32 | 256 | 1260 | 97.58 | 80.87 | 88.59 | 5.79 | 129.7 |
| V1 | wx | K1 | p1 | 16 | 128 | 1260 | 97.36 | 82.37 | 89.62 | 5.62 | 16.8 |
| V2 | wall | K1 | p1+p2 | 16 | 128 | 2520 | 97.14 | 81.74 | 89.13 | 5.83 | 17.4 |
| V1 | wall | K1 | p1 | 16 | 128 | 1260 | 96.92 | 81.60 | 88.75 | 5.74 | 16.8 |
| V4 | wall | K1 | p1 | 8 | 64 | 1260 | 96.92 | 77.24 | 86.34 | 7.24 | 2.3 |
| V4 | wx | K1 | p1 | 8 | 256 | 1260 | 96.92 | 74.49 | 84.42 | 8.62 | 33.4 |
| V4 | wx | K1 | p1 | 8 | 64 | 1260 | 96.92 | 79.65 | 87.75 | 6.92 | 2.3 |
| V4 | wall | K1 | p1 | 8 | 256 | 1260 | 96.70 | 72.67 | 83.12 | 8.41 | 33.4 |

VAL-selected configuration: **`V3_wall_K16_p128`** (task-0 val 98.68).
Selection note (the rule is task-0 VAL only and is not changed): the highest order-0 A_T in this table is `V4_wx_K32_p64` at **88.31** (task-0 val 98.24); the val-selected configuration leads it by +0.44 pt on task-0 val.

## Gate

Gate: selected order-0 A_T > 80 -> orders 0-4 seed 0; mean A_T > 81 -> seeds 1-4 (25 runs).

- Selected order-0 A_T = **83.48** -> orders 0-4: **YES**
- Orders 0-4, seed 0: mean **83.98**, SD 0.33, 95% CI [83.57, 84.39] (t, df=4); vs TRACE 82.46: t=+10.19, p=0.0005 -> seeds 1-4: **YES**
- Seeds 1-4 (orders 0-4), 20/20 runs: mean **83.68**, SD 0.58, 95% CI [83.41, 83.96] (t, df=19); vs TRACE 82.46: t=+9.44, p=0.0000.

## Selected configuration — per-run results

| order | seed | A_T | avg inc | forget | MiB | time s |
|---|---|---|---|---|---|---|
| 0 | 0 | 83.48 | 90.26 | 5.38 | 21.1 | 127 |
| 0 | 1 | 83.17 | 89.86 | 5.76 | 21.1 | 150 |
| 0 | 2 | 82.53 | 89.58 | 5.97 | 21.1 | 142 |
| 0 | 3 | 82.53 | 89.67 | 5.85 | 21.1 | 118 |
| 0 | 4 | 83.36 | 90.24 | 5.63 | 21.1 | 312 |
| 1 | 0 | 83.86 | 89.59 | 4.95 | 21.1 | 159 |
| 1 | 1 | 83.54 | 89.50 | 5.04 | 21.1 | 105 |
| 1 | 2 | 84.06 | 89.46 | 4.57 | 21.1 | 260 |
| 1 | 3 | 84.04 | 89.37 | 4.74 | 21.1 | 177 |
| 1 | 4 | 83.89 | 89.68 | 5.08 | 21.1 | 167 |
| 2 | 0 | 84.34 | 90.40 | 5.36 | 21.1 | 222 |
| 2 | 1 | 84.38 | 90.50 | 5.19 | 21.1 | 202 |
| 2 | 2 | 84.07 | 90.04 | 5.17 | 21.1 | 215 |
| 2 | 3 | 83.75 | 89.97 | 5.51 | 21.1 | 132 |
| 2 | 4 | 84.56 | 90.50 | 5.09 | 21.1 | 178 |
| 3 | 0 | 84.00 | 88.76 | 6.12 | 21.1 | 273 |
| 3 | 1 | 83.39 | 88.37 | 6.12 | 21.1 | 158 |
| 3 | 2 | 82.99 | 88.14 | 6.32 | 21.1 | 211 |
| 3 | 3 | 83.33 | 88.18 | 5.97 | 21.1 | 261 |
| 3 | 4 | 83.56 | 88.70 | 6.37 | 21.1 | 128 |
| 4 | 0 | 84.21 | 89.37 | 6.22 | 21.1 | 205 |
| 4 | 1 | 84.19 | 89.15 | 5.92 | 21.1 | 106 |
| 4 | 2 | 83.94 | 89.22 | 6.13 | 21.1 | 244 |
| 4 | 3 | 84.00 | 89.29 | 6.05 | 21.1 | 145 |
| 4 | 4 | 84.40 | 89.50 | 5.82 | 21.1 | 141 |

Per-seed mean over orders 0-4:

| seed | mean A_T |
|---|---|
| 0 | 83.98 |
| 1 | 83.73 |
| 2 | 83.52 |
| 3 | 83.53 |
| 4 | 83.95 |

All 25 runs: mean **83.74**, SD 0.55, 95% CI [83.52, 83.97] (t, df=24).

## Deviations recorded

- ZCA is refitted per class order on that order's task-0 fit rows (the first task differs across orders); the standardiser/PCA are likewise refitted per order on that order's task-0 fit rows.
- V3 (K2) uses the 10k ROCKET-style random kernels of x22, which are data free; K1's MiniRocket dilations/channel combinations are the x22 K1 parameters fitted on the task-0 fit rows (biases unused).
- Realised memory of the GMM state is reported as the analytic fp32 size of weights + means + full-covariance Cholesky factors.

_Report regenerated 2026-11-27T03:23:26._
