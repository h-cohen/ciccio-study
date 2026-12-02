# x21_trainfree_adapt — training-free closed-form adaptation (GrabMyo)

Stage 1: GrabMyo, class order 0 (`RandomState(1234)`), seed 0, 2 classes/task, incremental (A_T). Dev split: per-class 80/10/10 (`np.random.default_rng(0)`); test reporting only. Every fitted statistic (ZCA whitening, Frechet mean, PCANet PCA filters, pooling quantiles, layer-1 map ranking, standardisation, PCA, GMM) reads task-0 fit rows only. No SGD / backprop anywhere.

Baselines on the same order: MiniRocket-task0 GMM 73.95 (x18 V2), ROCKET GMM 67.10 (x18 V1), ridge-lift ~73.4. Gate: order-0 final > 76 -> Stage 2.

| probe | features | d | head | order | final A_T | avg inc | forgetting | MiB | time s |
|---|---|---|---|---|---|---|---|---|---|
| A | A2_minirocket | 84 | H-G | 0 | 20.38 | 35.72 | 14.06 | 0.1 | 0 |
| A | A2_minirocket | 84 | H-R | 0 | 32.17 | 47.91 | 15.99 | 0.0 | 5 |
| A | A_minirocket | 84 | H-G | 0 | 28.51 | 42.74 | 13.71 | 0.1 | 0 |
| A | A_minirocket | 84 | H-R | 0 | 35.45 | 51.09 | 14.08 | 0.0 | 2 |
| A | A_rocket | 64 | H-G | 0 | 21.11 | 35.02 | 14.35 | 0.1 | 1 |
| A | A_rocket | 64 | H-R | 0 | 25.53 | 44.46 | 16.58 | 0.0 | 3 |
| B | B_frechet | 2030 | H-G | 0 | 12.50 | 27.15 | 20.43 | 0.2 | 0 |
| B | B_frechet | 2030 | H-R | 0 | 18.50 | 32.50 | 16.79 | 0.1 | 4 |
| B | B_identity | 2030 | H-G | 0 | 15.17 | 25.89 | 17.77 | 0.2 | 0 |
| B | B_identity | 2030 | H-R | 0 | 18.00 | 32.41 | 16.52 | 0.1 | 3 |
| C | C9 | 32 | H-G | 0 | 13.74 | 26.64 | 14.73 | 0.1 | 0 |
| C | C9 | 32 | H-R | 0 | 13.58 | 27.31 | 13.25 | 0.0 | 3 |
| D | D_abs | 504 | H-G | 0 | 27.10 | 39.72 | 13.38 | 0.1 | 1 |
| D | D_abs | 504 | H-R | 0 | 30.65 | 47.54 | 16.13 | 0.1 | 2 |
| D | D_both | 1008 | H-G | 0 | 29.58 | 42.46 | 14.12 | 0.1 | 0 |
| D | D_both | 1008 | H-R | 0 | 28.98 | 48.48 | 18.29 | 0.1 | 4 |
| D | D_raw | 504 | H-G | 0 | 25.22 | 37.18 | 15.48 | 0.1 | 1 |
| D | D_raw | 504 | H-R | 0 | 29.76 | 49.06 | 16.83 | 0.1 | 2 |
| E | E | 64 | H-G | 0 | 18.20 | 36.74 | 17.00 | 0.1 | 0 |
| E | E | 64 | H-R | 0 | 23.23 | 37.74 | 12.44 | 0.0 | 3 |
| F | F | 588 | H-G | 0 | 27.89 | 40.47 | 12.91 | 0.1 | 0 |
| F | F | 588 | H-R | 0 | 34.38 | 52.29 | 15.73 | 0.1 | 1 |

## Task-0 validation selection scores

| variant | d | task-0 val acc | note |
|---|---|---|---|
| A2_minirocket | 84 | 48.57 |  |
| A_minirocket | 84 | 77.14 |  |
| A_rocket | 64 | 74.29 |  |
| B_frechet | 2030 | 71.43 |  |
| B_identity | 2030 | 51.43 |  |
| C9 | 32 | 57.14 |  |
| D_abs | 504 | 80.00 | {"scores": {"raw_J3Q2": 74.28571428571429, "abs_J3Q2": 80.0}, "chosen": {"D_raw": {"J": 3, "Q": 2, "task0_val_acc": 74.28571428571429}, "D_abs": {"J": 3, "Q": 2, "task0_val_acc": 80.0}}} |
| D_both | 1008 | 80.00 | {"scores": {"raw_J3Q2": 74.28571428571429, "abs_J3Q2": 80.0}, "chosen": {"D_raw": {"J": 3, "Q": 2, "task0_val_acc": 74.28571428571429}, "D_abs": {"J": 3, "Q": 2, "task0_val_acc": 80.0}}} |
| D_raw | 504 | 74.29 | {"scores": {"raw_J3Q2": 74.28571428571429, "abs_J3Q2": 80.0}, "chosen": {"D_raw": {"J": 3, "Q": 2, "task0_val_acc": 74.28571428571429}, "D_abs": {"J": 3, "Q": 2, "task0_val_acc": 80.0}}} |
| E | 64 | 68.57 | {"kept_map_var": 5.75871887068339} |
| F | 588 | 78.57 | D_abs + A_minirocket |

## Best per probe and head

| probe | head | features | d | final A_T |
|---|---|---|---|---|
| A | H-G | A_minirocket | 84 | 28.51 |
| A | H-R | A_minirocket | 84 | 35.45 |
| B | H-G | B_identity | 2030 | 15.17 |
| B | H-R | B_frechet | 2030 | 18.50 |
| C | H-G | C9 | 32 | 13.74 |
| C | H-R | C9 | 32 | 13.58 |
| D | H-G | D_both | 1008 | 29.58 |
| D | H-R | D_abs | 504 | 30.65 |
| E | H-G | E | 64 | 18.20 |
| E | H-R | E | 64 | 23.23 |
| F | H-G | F | 588 | 27.89 |
| F | H-R | F | 588 | 34.38 |

## Gate

Best order-0 final A_T = 35.45 (gate > 76): **FAIL -> stay training-free Stage 1**.

A_T = mean over tasks of task-test accuracy after the final task; avg inc = mean over steps of seen-class pooled test accuracy; forgetting = mean over tasks of (best post-arrival accuracy - final); MiB = fp32 retained head state (GMM: standardiser + PCA + GMM; ridge: (M+1) x K weights + standardiser; the lift matrix is regenerated from its seed and not counted).
