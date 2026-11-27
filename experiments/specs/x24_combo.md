# Spec x24_combo — whitening x bias-free pooling combo (EXPLORATORY)

Training free; no SGD, no gradients. Not part of the pre-registered decision.

## Hypothesis
x21 probe A (ZCA spatial whitening, task-0 covariance with Ledoit-Wolf shrinkage) gave 78.01 on GrabMyo order 0
with aeon MiniRocket + task-0 PPV biases; x22 bias-free MPV0 pooling gave 80.04 on the raw input. The two gains are
mechanistically different (input geometry vs pooling calibration), so they may add.

## Pipeline (per class order, seed)
1. Fit ZCA `W = Sigma^-1/2`, `mu` on the task-0 **fit** rows only (x21 `fit_zca_task0`); apply to every split.
2. Input channels: `wall` = `[x_w, |x_w|, env_8(|x_w|)]`; `wx` = `[x_w, |x|, env_8(|x|)]` (amplitude from raw x).
3. Bias-free convolution (x22): K1 = 84 MiniRocket fixed kernels at the x22 dilations/channel combinations;
   K2 = 10k ROCKET-style random zero-sum kernels (length 7/9/11, log-uniform dilation). No bias, threshold 0.
4. Pooling (x22): p1 MPV0 = mean(C*1[C>0]); p2 MAX. V2 concatenates p1 and p2.
5. Frozen standardiser + PCA on the pooled block of the task-0 fit rows only (x22 `fit_standardizer`/`fit_pca`).
6. Head: per-class full-covariance GMM (x14, K=16, PCA-128) fitted when a class arrives, never updated.

## Variants (selected on task-0 VAL only; all reported)
V1 K1+MPV0; V2 K1+MPV0+MAX; V3 K2+MPV0; V4 = V1 with GMM K in {8,32} and PCA in {64,256}. Each variant in both input
modes.

## Protocol
GrabMyo dev split (per-class 80/10/10, `default_rng(seed)`), order `RandomState(1234+order)`, 2 classes/task, 8 tasks,
seed 0. Report A_T, avg inc, forgetting, MiB.

Gate: VAL-selected variant order-0 A_T > 80 -> orders 0-4 seed 0 (mean +- SD, 95% CI with t, df=4 vs TRACE 82.46);
mean > 81 -> seeds 1-4 x orders 0-4 (25 runs).

## Tests (tests/test_x24.py)
Whitening/standardiser/PCA see only task-0 fit rows (perturbation + label guard); pooling is a pure per-sample
function (single == batch); no autograd/optimiser in `src/x24_combo.py`; incremental GMM == batch GMM.

## Output
`experiments/reports/x24_report.md`, `results/raw_x24/<run_id>/metrics.json`, `experiments/results.jsonl`.
