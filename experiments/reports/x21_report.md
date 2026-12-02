# x21_trainfree_adapt — training-free closed-form adaptation (GrabMyo)

Stage 1: GrabMyo, class order 0 (`RandomState(1234)`), seed 0, 2 classes/task, incremental (A_T). Dev split: per-class 80/10/10 (`np.random.default_rng(0)`); test reporting only. Every fitted statistic (ZCA whitening, Frechet mean, PCANet PCA filters, pooling quantiles, layer-1 map ranking, standardisation, PCA, GMM) reads task-0 fit rows only. No SGD / backprop anywhere.

Baselines on the same order: MiniRocket-task0 GMM 73.95 (x18 V2), ROCKET GMM 67.10 (x18 V1), ridge-lift ~73.4. Gate: order-0 final > 76 -> Stage 2.

H-G runs on every feature variant; H-R runs on the per-probe variant with the best task-0 val score (selection on task-0 val only). H-R lambda is the x9 GCV identity computed on the seen fit rows (exact when <=4000 rows) and on a seeded 4000-row subsample of them above that; the ridge weights are solved on all seen fit rows in float64. The full M=20000 primal eigensystem does not fit the shared GPUs.

| probe | features | d | head | order | final A_T | avg inc | forgetting | MiB | time s |
|---|---|---|---|---|---|---|---|---|---|
| A | A_minirocket | 9996 | H-G | 0 | 78.01 | 86.54 | 7.12 | 21.1 | 139 |
| A | A_minirocket | 9996 | H-R | 0 | 70.07 | 83.48 | 10.25 | 1.3 | 1556 |
| A | A_rocket | 10000 | H-G | 0 | 74.66 | 83.99 | 7.62 | 21.1 | 796 |
| B | B_frechet | 2030 | H-G | 0 | 31.78 | 50.16 | 15.91 | 17.1 | 305 |
| B | B_frechet | 2030 | H-R | 0 | 51.96 | 69.77 | 14.27 | 1.2 | 2058 |
| B | B_identity | 2030 | H-G | 0 | 29.38 | 47.91 | 16.40 | 17.1 | 587 |
| C | C15 | 9312 | H-G | 0 | 69.44 | 79.88 | 9.31 | 20.7 | 677 |
| C | C15 | 9312 | H-R | 0 | 59.29 | 76.22 | 13.49 | 1.3 | 1356 |
| C | C9 | 9312 | H-G | 0 | 73.28 | 83.46 | 8.54 | 20.7 | 496 |
| C | C_both | 18624 | H-G | 0 | 75.47 | 84.78 | 7.52 | 25.4 | 5810 |
| D | D_abs | 252 | H-G | 0 | 55.44 | 70.40 | 12.57 | 16.3 | 146 |
| D | D_both | 420 | H-G | 0 | 68.96 | 80.23 | 8.94 | 16.3 | 152 |
| D | D_both | 420 | H-R | 0 | 68.45 | 83.00 | 11.77 | 1.2 | 854 |
| D | D_raw | 168 | H-G | 0 | 51.85 | 67.12 | 11.76 | 16.2 | 140 |
| E | E | 1024 | H-G | 0 | 56.09 | 71.51 | 13.52 | 16.6 | 251 |
| E | E | 1024 | H-R | 0 | 70.71 | 85.84 | 12.01 | 1.2 | 1559 |
| F | F | 10416 | H-G | 0 | 78.88 | 86.36 | 6.03 | 21.3 | 657 |
| F | F | 10416 | H-R | 0 | 70.21 | 83.66 | 10.22 | 1.3 | 773 |

## Task-0 validation selection scores

| variant | d | task-0 val acc | note |
|---|---|---|---|
| A_minirocket | 9996 | 96.04 |  |
| A_rocket | 10000 | 95.15 |  |
| B_frechet | 2030 | 86.56 |  |
| B_identity | 2030 | 85.90 |  |
| C15 | 9312 | 94.71 |  |
| C9 | 9312 | 94.05 |  |
| C_both | 18624 | 94.27 |  |
| D_abs | 252 | 94.27 | D_raw: J3Q1 (val 94.7); D_abs: J4Q1 (val 94.3) |
| D_both | 420 | 95.59 | D_raw: J3Q1 (val 94.7); D_abs: J4Q1 (val 94.3) |
| D_raw | 168 | 94.71 | D_raw: J3Q1 (val 94.7); D_abs: J4Q1 (val 94.3) |
| E | 1024 | 92.07 | kept-map var 3.05 |
| F | 10416 | 95.81 | A_minirocket + D_both |

## Best per probe and head

| probe | head | features | d | final A_T |
|---|---|---|---|---|
| A | H-G | A_minirocket | 9996 | 78.01 |
| A | H-R | A_minirocket | 9996 | 70.07 |
| B | H-G | B_frechet | 2030 | 31.78 |
| B | H-R | B_frechet | 2030 | 51.96 |
| C | H-G | C_both | 18624 | 75.47 |
| C | H-R | C15 | 9312 | 59.29 |
| D | H-G | D_both | 420 | 68.96 |
| D | H-R | D_both | 420 | 68.45 |
| E | H-G | E | 1024 | 56.09 |
| E | H-R | E | 1024 | 70.71 |
| F | H-G | F | 10416 | 78.88 |
| F | H-R | F | 10416 | 70.21 |

## Gate

Best order-0 final A_T = 78.88 (gate > 76): **PASS -> Stage 2 warranted**.

Stage 2 (orders 0-4, seed 0; all five datasets if the GrabMyo mean exceeds 79) was **not launched** in this session: the shared machine had no free GPU and the remaining CPU budget did not cover 5 orders. Each order needs the task-0-fitted features rebuilt, so Stage 2 costs about 5x the Stage-1 feature time.

A_T = mean over tasks of task-test accuracy after the final task; avg inc = mean over steps of seen-class pooled test accuracy; forgetting = mean over tasks of (best post-arrival accuracy - final); MiB = fp32 retained head state (GMM: standardiser + PCA + GMM; ridge: (M+1) x K weights + standardiser; the lift matrix is regenerated from its seed and not counted).
