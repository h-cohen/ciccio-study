# Pre-registration N3-WISDM: training-free MiniRocket PPV+MPV + 40k ReLU lift + exact recursive ridge with per-task GCV

Written 2026-11-27 before the confirmatory runs below. Exploration (experiments/reports/x25_report.md, seed 0,
orders 0-4) selected this configuration: 83.58 +- 1.27 over 5 orders. Those seed-0 runs are regular runs of the
same fixed configuration and are INCLUDED in the confirmatory means (as in PREREG_N2 Amendment 1); the mean over
seeds 1-4 only is reported alongside as a robustness check.

## Method (fixed; src/x25_* "F2 + H3")
1. Input: TSCIL preprocessing (WISDM: identity norm); channels [x, |x|, MA(|x|, 8)].
2. Features F2: MiniRocket 10k fitted on task-0 FIT rows only (biases = task-0 quantiles), pooling PPV and MPV at
   those biases; plus the per-channel EMG and channel-covariance log-map features (x9 recipe).
   Standardization from task-0 fit rows, frozen.
3. Head H3: fixed Gaussian ReLU lift, M = 40,000 (seeded), exact recursive ridge on the lift (G, C sufficient
   statistics, label expansion), lambda re-chosen after every task by GCV from the sufficient statistics over
   logspace(-3, 7, 21) as in x9/x25.
No SGD, no stored exemplars, no data/labels outside task 0 for any shared statistic. Retained state ~6.1 GiB fp32.

## Evaluation
WISDM, class orders 0-4 (RandomState(1234+o)) x seeds 0-4 = 25 runs (2 classes/task). Final TSCIL A_T, avg inc,
forgetting, memory, time. Mean +- SD; 95% CI over the 5 order-level means (t, df=4).

## Decision rule
WIN if the 95% CI lower bound > 80.02 (TRACE WISDM); TIE if it contains 80.02; LOSS otherwise.
