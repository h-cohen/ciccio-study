# Spec x6_incremental — incremental protocol for the best exploratory recipe (EXPLORATORY)

Not part of the pre-registered decision (that stays C1 = STOP). Tests whether the offline gains of
x2-x4 survive the real class-incremental protocol of n1_main.

## Method "EnvCov-Lift" (all parts data-free or fitted on task 0 only)
1. Input: [x, |x|, env] channels (env = moving average of |x|, window 8). Input normalization:
   choose between TSCIL per-sample norm and identity by task-0 VAL accuracy (legitimate, per run).
2. Features: multivariate MiniRocket 10k fitted on task-0 fit data only (as C1) + per-channel classic
   EMG features + channel-covariance log-map features (x4 Q2+Q3; data-free).
3. Standardize with task-0 fit statistics (frozen).
4. Fixed random Gaussian lift R (N(0, 1/d), seeded) + ReLU, M = 20000.
5. Exact recursive ridge on lifted features (primal G = M x M, float64) with label expansion, as n1_main.
   Lambda chosen on task-0 VAL from logspace(-3, 7, 21), then frozen. Also report ORACLE lambda.

## Protocol
Identical to n1_main: TSCIL data, class order RandomState(1234+o), 2 classes/task, 80/10/10 split,
TSCIL A_T final accuracy, avg_inc_acc, forgetting, memory (fp32/fp64), time.
Stage A (fast signal): WISDM and GrabMyo, orders 0-4, seed 0 (10 runs).
Stage B (only if the PI later asks): all 5 datasets, 5 orders x 5 seeds.

## Code
New file src/x6_incremental.py reusing src/head.py (RecursiveRidge), src/features.py, src/x4_grabmyo.py,
src/x3_wide_lift.py by import; do not modify existing files. Test: recursive == joint ridge on lifted
features for one tiny run. --dry-run. Max 8 threads, 1 run at a time (memory: G 20k^2 fp64 = 3.2 GB).

## Output
results/raw_x6/<dataset>_o<o>_s<s>/metrics.json; experiments/reports/x6_report.md (<= 20 lines), updated
after each run: per-run final acc, chosen input norm and lambda; per-dataset mean over orders vs C1
(results/agg/main.csv) and TRACE (WISDM 80.02, GrabMyo 82.46).
