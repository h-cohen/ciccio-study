# Spec x25_wisdm — win WISDM with a training-free high-capacity exact ridge (EXPLORATORY stage, then pre-registration)

Status: GrabMyo won (N2 A, 90.17 [88.95, 91.38]). WISDM best legit = GCV-ridge 20k lift 80.76 [79.71, 81.81] vs TRACE
80.02 (tie). Offline evidence: 8x20k lift ensemble 84.15; single 160k lift with PPV+MPV pooling 86.29 (x13; features
possibly fitted on all classes -> must be redone leak-free). User accepts large memory for now.

## Features (all task-0-only or data-free)
F1: MiniRocket 10k fitted on task-0 fit rows only, PPV (as x9 recipe), on [x, |x|, env(8)] + per-channel EMG + cov
    features (x9 recipe features, TSCIL norm = identity for WISDM).
F2: F1 plus MPV pooled at the same task-0 biases (x13 N1 GPU MiniRocket with biases from task-0 rows) -> ~20k.
F3: bias-free MPV0 (x22 K1/K2) concatenated to F1.
Standardization: task-0 fit statistics (as x9).

## Head: exact recursive ridge on ReLU lifts, per-task GCV lambda (x9 formulas), exemplar-free
H1 single lift M=20k (x9 reference); H2 ensemble K x 20k independent lifts (K in {4, 8}), each its own exact
recursive ridge and GCV lambda, logits averaged; H3 single lift M=40k.
Memory: report K (M+1)^2 fp32 MiB (8x20k ~ 12 GiB; user-accepted).

## Stage 1 (exploration): WISDM order 0, seed 0, all F x H combos; also orders 0-4 seed 0 for the best two by
mean task-0 VAL... note task-0 VAL is a poor selector; choose the config by mean over orders 0-4 seed 0 final A_T
(exploration), then FREEZE it in PREREG_N3_WISDM.md before Stage 2.
## Stage 2 (confirmatory, separate pre-registration): orders 0-4 x seeds 0-4; WIN if 95% CI lower bound > 80.02.

## Tests
tests/test_x25.py: every fitted statistic uses task-0 rows only; recursive == joint ridge per ensemble member; no
optimizer/autograd.

## Output
experiments/reports/x25_report.md (feature | head | order | A_T | avg inc | forget | MiB | time).
New code src/x25_*.py; GPU or CPU; memory: G for 20k in fp64 = 3.2 GB per member — run members sequentially or
use fp32 accumulation with fp64 solve, checking recursive==joint to 1e-6 relative.
