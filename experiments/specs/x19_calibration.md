# Spec x19_calibration — leak-free feature calibration + strong per-class head for GrabMyo (EXPLORATORY)

Context. Every offline GrabMyo ceiling so far (x7 arc-cos 82.86, x14 GMM 82.74, x15 XGB ~81) used the x4q3 cache
whose MiniRocket biases were fitted on ALL fit classes (audit experiments/reviews/x14_gmm_audit.md). Leak-free
x18: GMM PCA128 with MiniRocket fitted on task-0 only = 73.95 (order 0); data-free ROCKET = 67.10. The all-class
bias calibration is worth ~8 pt. TRACE: CNN trained by SGD on task-0 (2 classes), frozen; random-CNN ablation 73.82.
Rule for every legitimate variant: no statistic may use labels or data of classes outside task 0, nor val/test data.
Unlabeled data from OTHER benchmark datasets (not GrabMyo) is allowed only in C4 and must be stated.

## Part 1 — diagnostic ceilings on legitimate features (offline, seed 0, order 0 task-0 definition)
Features: L1 MiniRocket 10k fitted on task-0 fit rows of order 0 on [x,|x|,env] + EMG + cov extras (as x18 V2);
L2 data-free ROCKET PPV + extras with data-free scaling (x16 F-R/b) — NOT task-0 z-score on near-constant columns.
Heads: exact arc-cos kernel ridge (dual, lambda on VAL, as x7); per-class GMM full K=16 PCA128 (offline).
Report vs the leaky references (82.86 / 82.74).

## Part 2 — leak-free calibration variants of MiniRocket (bias = quantile of conv outputs)
Base: MiniRocket kernels/dilations as usual; only the bias-generation data/scheme changes. All use task-0 fit rows only.
C1 augmented calibration: biases from quantiles of conv outputs on task-0 rows augmented label-free:
   amplitude scaling (log-uniform 0.25-4 per channel), time warping (+-20%), random channel permutation within the
   forearm block and within the wrist block, and convex mixing of two random task-0 samples. 10x augmentation.
C2 range-uniform: per (kernel, dilation) bias drawn uniformly between the 0.5th and 99.5th percentile of task-0 conv
   outputs (seeded), instead of the low-discrepancy quantiles.
C3 dense: 4x more biases per (kernel, dilation) (quantiles of task-0), ~40k features, then PCA.
C4 external: biases from quantiles of conv outputs on unlabeled windows from the OTHER TSCIL datasets (HAR,
   DailySports, WISDM, UWave), resampled/channel-tiled to GrabMyo's 28 x 128 shape; no GrabMyo data. State clearly.
C5 combination of the best two (by VAL).
Head for Part 2: per-class GMM (full, K=16, PCA128 from task-0) incremental, order 0, seed 0; plus ridge+lift20k
(GCV lambda) for reference.

## Part 3 — per-class neural head (TRACE-like, novel features): on the best leak-free features, each class gets a
small MLP autoencoder (d->256->32->256->d, as TRACE but on rocket features), trained by Adam on that class's fit data
only when it arrives (seeded, early stop on that class's own held-out fit split), never updated; predict argmin
normalized reconstruction error. Also a per-class normalizing-flow-free variant: per-class GMM in the AE latent.

## Gate and Stage 2
Any config with order-0 incremental final accuracy > 76 runs orders 0-4, seed 0 (and the x18 leak test asserting
calibration/fit data rows carry only task-0 labels). Report mean +- SD, 95% CI vs TRACE 82.46.

## Output
experiments/reports/x19_report.md (one row per run: part | features | calibration | head | order | val | test/final |
MiB | time). New code src/x19_*.py only; GPUs by UUID with < 500 MiB used; never modify existing files.
