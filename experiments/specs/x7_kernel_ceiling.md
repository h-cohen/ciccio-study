# Spec x7_kernel_ceiling — exact kernel ridge ceilings (EXPLORATORY, offline)

Evidence: GrabMyo ReLU-lift width scaling (raw input, MiniRocket features, offline s0): 20k 69.18, 40k 71.31;
x4 best 73.11 (env+EMG+cov + lift 20k). The ReLU lift is a random-feature approximation of the
arc-cosine (order 1) kernel; its M -> infinity limit is exact kernel ridge with that kernel. Measure that
ceiling and an RBF ceiling to decide whether more width / a different random-feature map can reach
TRACE (GrabMyo 82.46).

## Protocol
Offline joint fit, seed 0, 80/10/10 split as before, test only for reporting. Dual kernel ridge:
alpha = (K + lambda I)^-1 Y (one eigendecomposition of K on fit data, all lambdas from logspace(-3, 7, 21)),
lambda chosen on val. float64. Max 16 threads.

## Feature inputs (standardized with fit statistics)
- GrabMyo: the x4 Q3 feature set (MiniRocket on [x,|x|,env] raw input + per-channel EMG + covariance).
- WISDM: the x2 P4 feature set (MiniRocket on [x,|x|,env]).

## Kernels
- K1 arc-cosine order 1 (the exact infinite-width limit of the x3/x4 ReLU lift with N(0,1/d) weights;
  use the closed form k(a,b) = (|a||b|/(2 pi d)) (sin t + (pi - t) cos t), t = angle(a,b); scale is
  absorbed by lambda).
- K2 RBF: k = exp(-gamma |a-b|^2), gamma = g / median(|a-b|^2) on a 2,000-sample subset,
  g in {0.25, 0.5, 1, 2, 4}; choose g and lambda jointly on val.
Sanity: K1 test acc must be >= the 40k ReLU-lift result on the same features (approx. ordering).

## Output
results/raw_x7/...; experiments/reports/x7_report.md (<= 15 lines): dataset | kernel | g | lambda |
val acc | test acc | time. Run GrabMyo first.
