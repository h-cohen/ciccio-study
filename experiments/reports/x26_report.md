# x26_dualhead — one training-free rule for all five datasets (exploratory)

Spec: `experiments/specs/x26_dualhead.md`. Two fixed, training-free branches are computed once per run and every combination rule is evaluated from their per-sample scores; no SGD, no backprop, no stored exemplars.

- **B-G** = PREREG_N2 variant A: whitened channels `[x_w, |x|, MA(|x|, 8)]` (task-0 fit rows only), aeon MiniRocket 10k fixed kernels, bias-free MPV0, task-0 standardiser + PCA-64, per-class full-covariance GMM (K = 32, cap `floor(n_c/10)`), `s_G(c)` = mixture log-likelihood.
- **B-R** = PREREG_N3_WISDM: MiniRocket 10k PPV+MPV at the task-0 biases + classic EMG + covariance tangent features, task-0 standardisation, ReLU lift M = 40 000, exact recursive ridge with per-task GCV lambda, `s_R(c)` = ridge output.
- Input normalisation per dataset: TSCIL norm, GrabMyo identity (as in both pre-registrations).

Rules: R0a B-G only; R0b B-R only; R1 task-0 VAL head selection (tie -> B-R); R2 `0.5 z(s_G) + 0.5 z(s_R)`; R3 R2 with `w` in {0, .25, .5, .75, 1} chosen on task-0 VAL and frozen; R4 `-(rank_G + rank_R)` with ties broken by `s_R`; R5 `log softmax(s_G) + log softmax(s_R / tau)` with `tau` = SD of `s_R` over the task-0 fit rows (frozen). `z` standardises each sample's score vector across the seen classes (no fitted state).

Protocol: all five datasets, class order 0, seed 0, 2 classes per task, `A_T` = mean final per-task test accuracy; avg inc = mean pooled seen-class accuracy; forgetting = mean (best post-arrival - final) (the x17 definition, applied identically to every rule and branch). MiB: B-G = fp32 mixtures + PCA + standardiser; B-R = the `(M+1)^2` fp32 Gram state; a fusion rule reports both. Class order 0, seed 0 for every dataset.

## Per dataset and rule (order 0, seed 0)

Branch computations run on: har `cuda:0`, uwave `cuda:0`, dailysports `cuda:0`, wisdm `cuda:0`, grabmyo `cpu` (GrabMyo's 40k lift needs ~16 GiB of VRAM, more than the 11 GiB cards here, so it runs on CPU).

| dataset | rule | A_T | avg inc | forgetting | MiB | note |
|---|---|---|---|---|---|---|
| har | R0a | 83.38 | 86.41 | 0.19 | 3.4 | B-G only |
| har | R0b | 96.87 | 98.74 | 0.27 | 6103.8 | B-R only |
| har | R1 | 83.38 | 86.41 | 0.19 | 3.4 | selected G |
| har | R2 | 96.36 | 97.93 | 0.00 | 6107.2 | w = 0.5 |
| har | R3 | 95.64 | 95.60 | 0.00 | 6107.2 | w = 0.75 |
| har | R4 | 95.04 | 97.19 | 0.38 | 6107.2 | rank sum |
| har | R5 | 84.37 | 87.25 | 0.15 | 6107.2 | tau = 0.5 |
| har | *(B-G branch)* | 83.38 | - | - | - | - |
| har | *(B-R branch)* | 96.87 | - | - | - | - |
| uwave | R0a | 94.31 | 97.26 | 1.59 | 1.4 | B-G only |
| uwave | R0b | 97.84 | 98.79 | 0.39 | 6103.8 | B-R only |
| uwave | R1 | 94.31 | 97.26 | 1.59 | 1.4 | selected G |
| uwave | R2 | 97.98 | 98.96 | 0.33 | 6105.2 | w = 0.5 |
| uwave | R3 | 97.96 | 98.91 | 0.39 | 6105.2 | w = 0.75 |
| uwave | R4 | 97.65 | 98.69 | 0.42 | 6105.2 | rank sum |
| uwave | R5 | 95.01 | 97.60 | 1.31 | 6105.2 | tau = 0.5 |
| uwave | *(B-G branch)* | 94.31 | - | - | - | - |
| uwave | *(B-R branch)* | 97.84 | - | - | - | - |
| dailysports | R0a | 95.83 | 96.73 | 0.46 | 8.3 | B-G only |
| dailysports | R0b | 99.63 | 99.96 | 0.23 | 6103.8 | B-R only |
| dailysports | R1 | 95.83 | 96.73 | 0.46 | 8.3 | selected G |
| dailysports | R2 | 99.63 | 99.67 | 0.23 | 6112.1 | w = 0.5 |
| dailysports | R3 | 99.54 | 99.30 | 0.23 | 6112.1 | w = 0.75 |
| dailysports | R4 | 97.78 | 98.29 | 0.88 | 6112.1 | rank sum |
| dailysports | R5 | 95.97 | 96.82 | 0.37 | 6112.1 | tau = 0.4999 |
| dailysports | *(B-G branch)* | 95.83 | - | - | - | - |
| dailysports | *(B-R branch)* | 99.63 | - | - | - | - |
| wisdm | R0a | 60.05 | 69.01 | 11.05 | 9.5 | B-G only |
| wisdm | R0b | 82.57 | 86.76 | 5.59 | 6103.8 | B-R only |
| wisdm | R1 | 60.05 | 69.01 | 11.05 | 9.5 | selected G |
| wisdm | R2 | 83.39 | 86.48 | 4.40 | 6113.3 | w = 0.5 |
| wisdm | R3 | 83.13 | 85.35 | 4.07 | 6113.3 | w = 0.75 |
| wisdm | R4 | 76.26 | 83.06 | 8.03 | 6113.3 | rank sum |
| wisdm | R5 | 61.16 | 69.95 | 10.88 | 6113.3 | tau = 0.5002 |
| wisdm | *(B-G branch)* | 60.05 | - | - | - | - |
| wisdm | *(B-R branch)* | 82.57 | - | - | - | - |
| grabmyo | R0a | 88.31 | 93.14 | 4.18 | 8.4 | B-G only |
| grabmyo | R0b | 75.75 | 87.55 | 9.08 | 6103.8 | B-R only |
| grabmyo | R1 | 88.31 | 93.14 | 4.18 | 8.4 | selected G |
| grabmyo | R2 | 85.50 | 92.88 | 5.39 | 6112.3 | w = 0.5 |
| grabmyo | R3 | 89.63 | 94.40 | 3.79 | 6112.3 | w = 0.75 |
| grabmyo | R4 | 81.52 | 90.40 | 6.59 | 6112.3 | rank sum |
| grabmyo | R5 | 88.72 | 93.46 | 4.09 | 6112.3 | tau = 0.4901 |
| grabmyo | *(B-G branch)* | 88.31 | - | - | - | - |
| grabmyo | *(B-R branch)* | 75.75 | - | - | - | - |

## Branch reproduction check (spec requirement, +-0.05)

| branch | dataset | order | seed | A_T this run | reference | delta |
|---|---|---|---|---|---|---|
| BG | grabmyo | 0 | 0 | 88.31 | 88.31 | -0.00 |
| BR | wisdm | 0 | 0 | 82.57 | 82.57 | -0.00 |

## Device sensitivity (order 0, CPU counterparts)

The same code on CPU (`torch 2.15.0+cpu`, kept in `results/raw_x26_cpu_o0/`) vs the GPU runs used in the tables above. The scores are the same up to float32 rounding, but the fp32 eigensolver picks different GCV lambdas when the GCV curve is near-tied, so the B-R branch and the fusion rules move by up to ~0.7 on WISDM. The x25 reference implementation reproduces the CPU numbers on CPU (same lambdas), so this is the device, not the code.

| dataset | rule | CPU A_T | GPU A_T | delta |
|---|---|---|---|---|
| har | R0a | 83.38 | 83.38 | +0.00 |
| har | R0b | 96.90 | 96.87 | -0.03 |
| har | R1 | 83.38 | 83.38 | +0.00 |
| har | R2 | 96.36 | 96.36 | +0.00 |
| har | R3 | 95.64 | 95.64 | +0.00 |
| har | R4 | 95.04 | 95.04 | -0.00 |
| har | R5 | 84.37 | 84.37 | +0.00 |
| uwave | R0a | 94.31 | 94.31 | +0.00 |
| uwave | R0b | 97.90 | 97.84 | -0.06 |
| uwave | R1 | 94.31 | 94.31 | +0.00 |
| uwave | R2 | 97.90 | 97.98 | +0.08 |
| uwave | R3 | 97.93 | 97.96 | +0.03 |
| uwave | R4 | 97.62 | 97.65 | +0.03 |
| uwave | R5 | 95.04 | 95.01 | -0.03 |
| dailysports | R0a | 95.83 | 95.83 | +0.00 |
| dailysports | R0b | 99.63 | 99.63 | +0.00 |
| dailysports | R1 | 95.83 | 95.83 | +0.00 |
| dailysports | R2 | 99.63 | 99.63 | +0.00 |
| dailysports | R3 | 99.54 | 99.54 | +0.00 |
| dailysports | R4 | 97.78 | 97.78 | +0.00 |
| dailysports | R5 | 95.97 | 95.97 | +0.00 |
| wisdm | R0a | 60.05 | 60.05 | +0.00 |
| wisdm | R0b | 83.26 | 82.57 | -0.70 |
| wisdm | R1 | 60.05 | 60.05 | +0.00 |
| wisdm | R2 | 84.22 | 83.39 | -0.82 |
| wisdm | R3 | 83.91 | 83.13 | -0.77 |
| wisdm | R4 | 76.65 | 76.26 | -0.39 |
| wisdm | R5 | 61.28 | 61.16 | -0.11 |

## Five-dataset mean per rule (order 0, seed 0)

Mean of the five per-dataset A_T values (all 5 datasets of the spec).

| rule | 5-dataset mean A_T | mean avg inc | mean forgetting | MiB (both branches) | per dataset A_T |
|---|---|---|---|---|---|
| R0a | 84.38 | 88.51 | 3.49 | 6.2 | har 83.38, uwa 94.31, dai 95.83, wis 60.05, gra 88.31 |
| R0b | 90.53 | 94.36 | 3.11 | 6103.8 | har 96.87, uwa 97.84, dai 99.63, wis 82.57, gra 75.75 |
| R1 | 84.38 | 88.51 | 3.49 | 6.2 | har 83.38, uwa 94.31, dai 95.83, wis 60.05, gra 88.31 |
| R2 | 92.57 | 95.18 | 2.07 | 6110.0 | har 96.36, uwa 97.98, dai 99.63, wis 83.39, gra 85.50 |
| R3 | 93.18 | 94.71 | 1.70 | 6110.0 | har 95.64, uwa 97.96, dai 99.54, wis 83.13, gra 89.63 |
| R4 | 89.65 | 93.53 | 3.26 | 6110.0 | har 95.04, uwa 97.65, dai 97.78, wis 76.26, gra 81.52 |
| R5 | 85.05 | 89.02 | 3.36 | 6110.0 | har 84.37, uwa 95.01, dai 95.97, wis 61.16, gra 88.72 |

## Tie condition (spec: two rules within 0.5 of the best)

Best order-0 mean: **R3** at 93.18. Rules within 0.5: **R3** (93.18).
Tie condition NOT triggered: no second rule lies within 0.5, so no orders 1-4 are run and order 0 alone decides.

## Branch details

| dataset | branch | device | d_raw | state MiB | time s | detail |
|---|---|---|---|---|---|---|
| har | B-G | cuda:0 | 1260 | 3.4 | 15 | K_mean=32.0, 15 dilations |
| har | B-R | cuda:0 | 20109 | 6104 | 68 | lambda=0.001, 31.6228, 3162.28, G accum=yes |
| uwave | B-G | cuda:0 | 1764 | 1.4 | 7 | K_mean=7.5, 21 dilations |
| uwave | B-R | cuda:0 | 20022 | 6104 | 67 | lambda=0.001, 0.001, 0.001, 0.001, G accum=yes |
| dailysports | B-G | cuda:0 | 1176 | 8.3 | 32 | K_mean=28.0, 14 dilations |
| dailysports | B-R | cuda:0 | 21387 | 6104 | 137 | lambda=316.228, 100, 0.001, 56.2341, 31.6228, 0.001, 31.6228, 0.001, 0.001, G accum=yes |
| wisdm | B-G | cuda:0 | 1512 | 9.5 | 86 | K_mean=32.0, 18 dilations |
| wisdm | B-R | cuda:0 | 20022 | 6104 | 153 | lambda=0.001, 17.7828, 56.2341, 562.341, 562.341, 1000, 1000, 1000, 1000, G accum=yes |
| grabmyo | B-G | cpu | 1260 | 8.4 | 326 | K_mean=32.0, 15 dilations |
| grabmyo | B-R | cpu | 20622 | 6104 | 4803 | lambda=316.228, 1778.28, 1778.28, 3162.28, 3162.28, 3162.28, 5623.41, 5623.41, G accum=yes |

## Notes and deviations recorded

- Both branches are imported unchanged from `src/n2_method` and `src/x25_*`; only the score extraction and the combination rules are new (`src/x26_*.py`).
- The MiniRocket convolution is computed by `src/x26_rocket.py` with one `conv1d` per dilation (weights `-1` everywhere, `+2` at the kernel's three alpha positions, i.e. aeon's `-sum_all + 3 sum_alpha`, zero padding `4d`). It is mathematically the same convolution as `x22_rocket.k1_conv_biasfree` / `x13_minirocket.transform_poolings` and matches them to ~1e-6 (poolings compared in `tests/test_x26.py`); only the float32 addition order differs. This was needed because the reference index_select path is memory-bound on CPU (no GPU was free).
- R1 and R3 are selected on a single shared task-0 VAL set (the N2 dev-split val rows of the task-0 classes), on which both branches are scored; the rule is therefore identical for every dataset. Ties in the R3 weight grid go to the smaller `w`.
- B-R's exact-recursive Gram `G` is materialised in fp32 per task (`add_task`) unless a run is flagged otherwise; the reported MiB is `K (M+1)^2 * 4` as in the N3 report.
- Report regenerated 2026-11-27T16:06:23; 21 run records.

