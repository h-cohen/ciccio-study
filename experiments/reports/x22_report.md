# x22_freerocket — calibration-free bias-free pooling (EXPLORATORY, training free, no SGD)

Spec: `experiments/specs/x22_freerocket.md`. Protocol: 2 classes per task, class order `RandomState(1234+o)`, seed 0, fit split = per-class 80% of the official train split (`src.featcache.dev_split`), test = official test split. Input `[x, |x|, env(8)]` with identity normalisation for GrabMyo and the TSCIL normalisation for WISDM (which is the identity in TSCIL). The standardiser and the PCA-128 are fitted on the task-0 fit rows only and frozen; no bias, no threshold other than 0, no autograd, no optimiser anywhere.

Gemini/C1 references on the same protocol: x18 leak-free MiniRocket V2 + GMM (GrabMyo order 0) = **73.95**; x9 GCV-ridge WISDM order 0 = 79.53; TRACE GrabMyo 82.46, WISDM 80.02.

**Headline.** GrabMyo order 0: best `K1/p2l/H-G` A_T **87.14** vs the task-0-bias MiniRocket reference (`p0`, A_T 80.14)
WISDM order 0: best of the carried configs `K1/p2l/H-G` A_T **65.83** (x9 GCV-ridge 79.53, x18 GMM 65.88).
Part M: the PPV-saturation mechanism is **NOT supported** (unseen-class saturated share 15.72% with task-0 biases vs 16.91% with all-class biases).

## Part M — PPV saturation mechanism (GrabMyo, order 0)

MiniRocket (10k features, aeon layout) on `[x, |x|, env]`, PPV pooling, biases fitted on (a) task-0 fit rows or (b) all-class fit rows. Test samples split into the task-0 classes (13, 11) and the 14 unseen classes.

| biases fitted on | test group | n | PPV < 0.02 | PPV > 0.98 | saturated | features >50% saturated | mean per-feature var |
|---|---|---|---|---|---|---|---|
| (a) task-0 fit rows | task0 | 1505 | 7.42% | 7.75% | 15.18% | 11.29% | 8.834e-03 |
| (a) task-0 fit rows | unseen | 10535 | 7.69% | 8.03% | 15.72% | 11.46% | 1.005e-02 |
| (b) all-class fit rows | task0 | 1505 | 8.21% | 8.46% | 16.67% | 13.14% | 8.746e-03 |
| (b) all-class fit rows | unseen | 10535 | 8.32% | 8.59% | 16.91% | 12.93% | 9.979e-03 |

Unseen-class saturated share: (a) - (b) = **-1.19 pt**; hypothesis supported (a saturates >= 1.25x b): **no**.

## N1 — kernel x pooling x head (GrabMyo, order 0, seed 0)

`d` = raw pooled width before the frozen PCA-128. K1 = MiniRocket fixed kernels, one column per distinct (kernel, dilation) pair (bias-free); K2 = 10k ROCKET-style random kernels (length 7/9/11, mean-centred, log-uniform dilation, symmetric padding); K1b/p0 = the reference: MiniRocket PPV with the task-0 quantile biases. H-G = per-class full-covariance GMM (K=16) on PCA-128; H-R = ridge on a 20k ReLU lift of the same PCA-128 block with per-task exact GCV lambda. `MiB` = fp32 retained state (head + PCA basis + standardiser).

| kernel | pooling | d | head | order | A_T | avg inc | forget | MiB | time s |
|---|---|---|---|---|---|---|---|---|---|
| K1 | p1 | 1260 | H-G | 0 | 80.04 | 88.10 | 6.56 | 16.7 | 14 |
| K1 | p1 | 1260 | H-R | 0 | 71.95 | 84.39 | 9.44 | 1537.6 | 140 |
| K1 | p1l | 1260 | H-G | 0 | 84.01 | 90.73 | 5.37 | 16.7 | 18 |
| K1 | p1l | 1260 | H-R | 0 | 73.21 | 85.63 | 9.51 | 1537.6 | 178 |
| K1 | p2 | 1260 | H-G | 0 | 77.48 | 86.60 | 6.84 | 16.7 | 12 |
| K1 | p2 | 1260 | H-R | 0 | 66.85 | 81.56 | 11.46 | 1537.6 | 140 |
| K1 | p2l | 1260 | H-G | 0 | 87.14 | 92.78 | 4.46 | 16.7 | 21 |
| K1 | p2l | 1260 | H-R | 0 | 71.56 | 84.62 | 10.12 | 1537.6 | 169 |
| K1 | p3 | 1260 | H-G | 0 | 28.24 | 47.58 | 18.49 | 16.7 | 424 |
| K1 | p3 | 1260 | H-R | 0 | 39.97 | 59.64 | 14.02 | 1537.6 | 141 |
| K1 | p4 | 11340 | H-G | 0 | 54.17 | 70.62 | 13.98 | 21.7 | 31 |
| K1 | p4 | 11340 | H-R | 0 | 58.13 | 75.13 | 12.82 | 1542.6 | 140 |
| K1 | p4l | 11340 | H-G | 0 | 57.68 | 73.19 | 12.82 | 21.7 | 19 |
| K1 | p4l | 11340 | H-R | 0 | 59.79 | 76.88 | 12.90 | 1542.6 | 165 |
| K1 | p5 | 15120 | H-G | 0 | 62.05 | 75.68 | 10.60 | 23.5 | 26 |
| K1 | p5 | 15120 | H-R | 0 | 62.72 | 78.32 | 11.88 | 1544.4 | 187 |
| K1b | p0 | 9996 | H-G | 0 | 80.14 | 87.69 | 5.91 | 21.0 | 31 |
| K1b | p0 | 9996 | H-R | 0 | 72.52 | 85.19 | 9.55 | 1541.9 | 158 |
| K2 | p1 | 10000 | H-G | 0 | 79.29 | 87.93 | 6.62 | 21.0 | 23 |
| K2 | p1 | 10000 | H-R | 0 | 75.96 | 85.18 | 8.32 | 1541.9 | 147 |
| K2 | p1l | 10000 | H-G | 0 | 84.07 | 90.70 | 5.41 | 21.0 | 62 |
| K2 | p1l | 10000 | H-R | 0 | 75.68 | 87.78 | 8.97 | 1541.9 | 183 |
| K2 | p2 | 10000 | H-G | 0 | 74.49 | 84.78 | 8.53 | 21.0 | 60 |
| K2 | p2 | 10000 | H-R | 0 | 70.64 | 81.71 | 9.65 | 1541.9 | 188 |
| K2 | p2l | 10000 | H-G | 0 | 84.16 | 91.08 | 5.49 | 21.0 | 47 |
| K2 | p2l | 10000 | H-R | 0 | 74.03 | 85.94 | 9.09 | 1541.9 | 206 |
| K2 | p3 | 10000 | H-G | 0 | 28.20 | 47.20 | 19.79 | 21.0 | 48 |
| K2 | p3 | 10000 | H-R | 0 | 41.70 | 61.46 | 13.17 | 1541.9 | 188 |
| K2 | p4 | 90000 | H-G | 0 | 46.17 | 64.60 | 15.19 | 60.1 | 60 |
| K2 | p4 | 90000 | H-R | 0 | 58.61 | 75.66 | 12.94 | 1581.0 | 174 |
| K2 | p4l | 90000 | H-G | 0 | 49.52 | 66.81 | 14.18 | 60.1 | 51 |
| K2 | p4l | 90000 | H-R | 0 | 60.68 | 77.45 | 12.56 | 1581.0 | 150 |
| K2 | p5 | 120000 | H-G | 0 | 53.65 | 70.58 | 13.51 | 74.7 | 50 |
| K2 | p5 | 120000 | H-R | 0 | 61.83 | 78.13 | 12.18 | 1595.6 | 176 |

Best three GrabMyo order-0 configurations by A_T (carried to WISDM order 0):

1. `K1/p2l/H-G` — A_T 87.14
2. `K2/p2l/H-G` — A_T 84.16
3. `K2/p1l/H-G` — A_T 84.07

## N1 — WISDM, order 0 (best three GrabMyo configs)

| kernel | pooling | d | head | order | A_T | avg inc | forget | MiB | time s |
|---|---|---|---|---|---|---|---|---|---|
| K1 | p2l | 1512 | H-G | 0 | 65.83 | 74.67 | 10.61 | 18.9 | 16 |
| K2 | p1l | 10000 | H-G | 0 | 62.32 | 72.40 | 9.83 | 23.0 | 15 |
| K2 | p2l | 10000 | H-G | 0 | 61.55 | 71.64 | 11.82 | 23.0 | 18 |
| K1 | p2l | 1512 | H-G | 1 | 65.17 | 78.88 | 10.25 | 18.9 | 12 |
| K1 | p2l | 1512 | H-G | 2 | 65.44 | 78.82 | 11.57 | 18.9 | 11 |
| K1 | p2l | 1512 | H-G | 3 | 65.11 | 75.71 | 11.95 | 18.9 | 13 |
| K1 | p2l | 1512 | H-G | 4 | 61.69 | 72.10 | 14.03 | 18.9 | 11 |

Extra WISDM rows run for the kernel comparison (not in the GrabMyo top three): `K1/p1l/H-G` A_T 64.22.

## Gate

Spec gate: GrabMyo order-0 A_T > 76 -> orders 0-4 seed 0; > 80 -> all datasets.

- Best GrabMyo order 0: `K1/p2l/H-G` = **87.14** (x18 leak-free GMM reference 73.95, TRACE 82.46).
- > 76 → orders 0-4: **YES**
- > 80 → all datasets: **YES**

| dataset | kernel | pooling | head | order | A_T | avg inc | forget | MiB | time s |
|---|---|---|---|---|---|---|---|---|---|
| dailysports | K1 | p2l | H-G | 0 | 92.92 | 92.33 | 0.79 | 18.7 | 11 |
| dailysports | K1 | p2l | H-G | 1 | 93.24 | 96.41 | 0.97 | 18.7 | 8 |
| dailysports | K1 | p2l | H-G | 2 | 92.92 | 93.11 | 0.69 | 18.7 | 10 |
| dailysports | K1 | p2l | H-G | 3 | 93.52 | 93.71 | 1.53 | 18.7 | 10 |
| dailysports | K1 | p2l | H-G | 4 | 94.07 | 95.83 | 0.79 | 18.7 | 8 |
| grabmyo | K1 | p2l | H-G | 1 | 87.96 | 92.58 | 4.03 | 16.7 | 21 |
| grabmyo | K1 | p2l | H-G | 2 | 87.88 | 92.94 | 4.68 | 16.7 | 23 |
| grabmyo | K1 | p2l | H-G | 3 | 88.17 | 91.50 | 4.48 | 16.7 | 20 |
| grabmyo | K1 | p2l | H-G | 4 | 87.71 | 92.06 | 5.18 | 16.7 | 18 |
| har | K1 | p2l | H-G | 0 | 85.91 | 87.10 | 0.03 | 6.7 | 7 |
| har | K1 | p2l | H-G | 1 | 86.86 | 90.35 | 6.59 | 6.7 | 6 |
| har | K1 | p2l | H-G | 2 | 86.27 | 91.10 | 4.06 | 6.7 | 6 |
| har | K1 | p2l | H-G | 3 | 80.47 | 88.98 | 3.76 | 6.7 | 6 |
| har | K1 | p2l | H-G | 4 | 86.96 | 89.95 | 7.04 | 6.7 | 4 |
| uwave | K1 | p2l | H-G | 0 | 84.55 | 91.12 | 2.59 | 8.9 | 5 |
| uwave | K1 | p2l | H-G | 1 | 83.05 | 89.44 | 1.32 | 8.9 | 6 |
| uwave | K1 | p2l | H-G | 2 | 85.76 | 91.04 | 2.31 | 8.9 | 6 |
| uwave | K1 | p2l | H-G | 3 | 83.85 | 86.56 | 1.66 | 8.9 | 6 |
| uwave | K1 | p2l | H-G | 4 | 83.04 | 89.12 | 4.09 | 8.9 | 4 |
| wisdm | K1 | p2l | H-G | 0 | 65.83 | 74.67 | 10.61 | 18.9 | 16 |
| wisdm | K1 | p2l | H-G | 1 | 65.17 | 78.88 | 10.25 | 18.9 | 12 |
| wisdm | K1 | p2l | H-G | 2 | 65.44 | 78.82 | 11.57 | 18.9 | 11 |
| wisdm | K1 | p2l | H-G | 3 | 65.11 | 75.71 | 11.95 | 18.9 | 13 |
| wisdm | K1 | p2l | H-G | 4 | 61.69 | 72.10 | 14.03 | 18.9 | 11 |

Per-dataset mean ± SD over orders 0-4 (this config):

- dailysports: 93.33 ± 0.48 (n=5)
- grabmyo: 87.77 ± 0.39 (n=5)
- har: 85.29 ± 2.73 (n=5)
- uwave: 84.05 ± 1.14 (n=5)
- wisdm: 64.65 ± 1.67 (n=5)

Against the pre-registered C1 reference (MiniRocket + ridge, task-0 lambda; 25 runs per dataset, seed 0 here):

| dataset | x22 | C1 | delta |
|---|---|---|---|
| grabmyo | 87.77 | 56.17 | +31.60 |
| wisdm | 64.65 | 65.77 | -1.12 |
| har | 85.29 | 95.89 | -10.60 |
| uwave | 84.05 | 94.93 | -10.88 |
| dailysports | 93.33 | 98.58 | -5.25 |
| 5-dataset mean | 83.02 | 82.27 | +0.75 |

The gain is concentrated on GrabMyo (+31.6 vs C1, +4.7 vs TRACE 82.46); HAR, UWave and DailySports are far below C1 (their ridge head with a wide MiniRocket bank is much stronger than a PCA-128 GMM) and WISDM is flat, so this recipe is a GrabMyo-specific result, not a global one.

## Deviations recorded

- K1 keeps one column per distinct (kernel, dilation) pair: aeon repeats the same convolution once per quantile bias, which biases the bias-free column set towards duplicates.
- H-R's 20k ReLU lift acts on the frozen task-0 PCA-128 block (both heads share it). The raw pooled block reaches 120 000 columns for K2/p5, where a 20k lift would need a 2.4e9-entry matrix.
- H-R uses x9's algebraically identical *stable* GCV form and a Jacobi-equilibrated penalty (`d = sqrt(diag G)`, `W = W_scaled / d`): the 20k-lift Gram has condition number ~1e6 on GrabMyo, so the naive float32 RSS expression returns round-off and collapses every lambda to the grid edge; the equilibrated penalty is ridge on unit-RMS features, and lambda is therefore not on x9's raw scale.
- The ridge column of a class is its position in the full class order (fixed for the whole run); using the position among the classes seen so far permutes earlier columns when a task arrives.
- `p2l` uses a signed log1p because MAX of a sum-to-zero convolution can be negative; `p4l` logs only the raw spread column.
- K2 padding is symmetric with a fixed output length L (aeon's ROCKET lets the output length vary by one sample).
- Resource deviation (not scientific): the node was fully allocated for most of the run with idle processes holding 0.6-1.2 GiB at 0% utilisation, so after the first pass jobs were additionally allowed onto a GPU whose processes are idle when at least 6.5 GiB stay free (`--min-free-mib`). No process of another run is ever touched, and a GPU at >0% utilisation is never used.
- Part M measures saturation of the *aeon-layout* PPV columns (one column per bias) because that is what the task-0-bias anchor acts on; K1's bias-free columns are deduplicated per (kernel, dilation).

Tests: `uv run pytest tests/test_x22.py` (12 tests: pooling purity / single-vs-batch equality, task-0-only fitting, no autograd or optimiser, GCV vs x9's fp64 reference, ridge batch-vs-incremental equality, GMM batch-vs-incremental equality, fixed ridge columns).

_Report regenerated 2026-11-27T04:07:05._
