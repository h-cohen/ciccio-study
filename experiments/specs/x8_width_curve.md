# Spec x8_width_curve — random ReLU lift width curve up to the kernel limit (EXPLORATORY, offline)

Evidence (GrabMyo, offline s0, x4 Q3 feature set): ReLU lift M=20k -> 73.11; exact arc-cosine kernel ridge
(M -> infinity) -> 82.86 (lambda at the lower grid edge 1e-3). n_fit ~ 28.9k, so M = 20k-40k sits near the
interpolation threshold M ~ n where random-feature ridge has a double-descent dip. Map the curve.

## Protocol
Offline, seed 0, GrabMyo, x4 Q3 feature set (standardized), lift R ~ N(0, 1/d), ReLU, ridge solved in the
DUAL (n x n Gram of lifted features), lambda grid logspace(-6, 7, 27) chosen on val. float64, max 16 threads.
Same R seed across widths where possible (prefix of a larger matrix, generated in chunks to save RAM).

## Runs
M in {10k, 20k, 40k, 80k, 160k, 320k}. Also rerun the exact arc-cosine kernel with the wider lambda grid
logspace(-6, 7, 27) (lower edge was hit).
Also: one orthogonal-random-features variant at M=40k (blocks of d x d orthogonal matrices scaled to match
N(0,1/d) row norms).

## Output
experiments/reports/x8_report.md (<= 15 lines), updated after each run: M | variant | lambda (edge) |
val acc | test acc | time.
