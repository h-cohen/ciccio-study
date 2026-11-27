# Pre-registration N4: one training-free, exemplar-free method for all five TSCIL datasets (dual-head fusion)

Written 2026-11-27 before the confirmatory runs below. Exploration (experiments/reports/x26_report.md, all datasets,
order 0, seed 0) compared head-selection and fusion rules; rule R3 had the best 5-dataset mean (93.17; R2 92.56;
ridge-only 90.55; TRACE 88.85). Exploration runs (order 0, seed 0) are regular runs of the fixed method and are
INCLUDED in the means; the 24-run mean excluding them is reported alongside.

## Method (fixed; src/x26_* rule R3, branches unchanged from PREREG_N2 variant A and PREREG_N3_WISDM)
- Branch G (PREREG_N2 variant A): whitened [x_w, |x|, MA(|x|,8)] (W from task-0 fit channel covariance), MiniRocket
  fixed kernels, bias-free MPV0, task-0 standardization + PCA-64, per-class full-covariance GMM K=32
  (cap floor(n_c/10)), fitted once per class; score s_G = log-likelihood.
- Branch R (PREREG_N3_WISDM): MiniRocket fitted on task-0 fit rows, PPV + MPV at task-0 biases on [x, |x|, MA(|x|,8)]
  + per-channel EMG + channel-covariance features, task-0 standardization, ReLU lift M = 40,000, exact recursive
  ridge, lambda re-chosen per task by GCV from sufficient statistics; score s_R = ridge output.
- Input normalization: TSCIL per-sample norm, except GrabMyo: identity.
- Fusion R3: f(c) = w * z(s_G)(c) + (1 - w) * z(s_R)(c), z = per-sample standardization over currently seen classes;
  w chosen once per run from {0, 0.25, 0.5, 0.75, 1} by accuracy on task-0 VAL rows, then frozen.
No SGD, no backprop, no stored exemplars; every shared statistic from task-0 data only.

## Evaluation
HAR, UWave, DailySports, WISDM, GrabMyo; orders 0-4 (RandomState(1234+o)) x seeds 0-4 = 25 runs per dataset;
2 classes per task. Final TSCIL A_T, avg inc, forgetting, retained MiB (both branches), time.
Mean +- SD; 95% CI over 5 order-level means (t, df=4). 5-dataset mean: mean over datasets per order, CI over the
5 order-level values.

## Decision rules
Per dataset vs TRACE (HAR 90.06, UWave 93.22, DailySports 98.52, WISDM 80.02, GrabMyo 82.46): WIN if CI lower
bound > reference, TIE if CI contains it, LOSS otherwise. 5-dataset mean vs TRACE 88.85 and TS-ACL 84.61, same rule.
