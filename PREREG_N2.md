# Pre-registration N2: training-free whitened bias-free random-kernel features + per-class mixture head

Written 2026-11-27, BEFORE any of the evaluation runs listed below. Exploratory phase results that motivated this
design were seen on GrabMyo class order 0, seed 0 only (experiments/reports/x24_report.md). Those runs are
disclosed and are EXCLUDED from the confirmatory evaluation.

## Method (fixed; no further tuning)
1. Input: official TSCIL preprocessing. GrabMyo: identity input norm (no per-sample LayerNorm). Other datasets: the
   TSCIL per-sample norm. Channels: [x_w, |x|, MA(|x|, 8)], where x_w = W x with W = (Sigma_0 + s I)^(-1/2),
   Sigma_0 the channel covariance of the task-0 fit windows (shrinkage s as in src/x21_*/x24_combo.py, the "wx" setting).
   For datasets with < 4 channels (UWave, WISDM) W is still computed the same way.
2. Transform: MiniRocket fixed kernels (84 kernels, length 9, weights {-1,2}, standard dilations, padding as
   MiniRocket), threshold 0, pooling MPV0 = mean(C * [C > 0]) (no biases, no fitted state).
3. Projection: per-feature standardization and PCA to p = 64, both fitted on task-0 fit rows only, then frozen.
4. Head: per class, a Gaussian mixture with full covariance, K = 32 components, EM with Ledoit-Wolf shrinkage
   (x14/x24 implementation, seeded, max_iter 10), fitted once when the class arrives on that class's fit rows only,
   never updated. Predict argmax over seen classes of the log-likelihood (equal priors).
   K is capped at floor(n_c / 10) for small classes.
5. Variant B (co-primary check of the K choice): identical, except K per class chosen by BIC on that class's own
   fit rows from {4, 8, 16, 32, 64}.
No SGD, no backprop, no stored exemplars, no data or labels outside task 0 for any shared statistic.

## Evaluation (confirmatory)
- Datasets: HAR, UWave, DailySports, WISDM, GrabMyo (TSCIL data, TRACE protocol, 2 classes per task).
- Runs: class orders 0-4 (np.random.RandomState(1234+o).permutation) x seeds 0-4 = 25 per dataset, EXCLUDING
  GrabMyo (order 0, seed 0), which was seen during exploration; it is reported separately and not in the means.
- Metric: final TSCIL A_T; also average incremental accuracy, forgetting, retained memory (fp32 MiB), time.
- Statistics: mean +- SD over runs; 95% CI from the order-level means (t, df=4).

## Decision rules (fixed now)
- GrabMyo WIN if the 95% CI lower bound > 82.46 (TRACE); TIE if the CI contains 82.46; LOSS otherwise.
- Same rule per dataset against TRACE's per-dataset numbers (HAR 90.06, UWave 93.22, DailySports 98.52,
  WISDM 80.02).
- 5-dataset mean compared with TRACE 88.85 and TS-ACL 84.61.
- Variant A is the primary method. Variant B is reported alongside. If they disagree in verdict, both are reported.

## Amendment 1 (2026-11-27, before any confirmatory result)
GrabMyo (order 0, seed 0) is a regular run of the fixed configuration and is INCLUDED in the primary means
(25 runs per dataset). The 24-run mean excluding it is reported alongside as a robustness check. Decision rules unchanged.
