# Spec x26_dualhead — one training-free method for all five datasets (EXPLORATORY; precedes PREREG_N4)

Confirmed: GrabMyo N2-A per-class GMM 90.17 [88.95, 91.38]; WISDM N3 ridge 83.48 [81.72, 85.24]. Each head fails on the
other's dataset (GMM WISDM 59.5; ridge GrabMyo ~74). Task-0 VAL (2 classes) is a weak selector (scores 97-99).
Goal: a single rule, identical for all datasets, combining both heads.

## Branches (exactly the pre-registered recipes)
B-G: PREREG_N2 variant A (whitened [x_w,|x|,env], MiniRocket fixed kernels, bias-free MPV0, task-0 standardization +
     PCA-64, per-class full-cov GMM K=32 capped floor(n_c/10)). Score s_G(c) = log-likelihood.
B-R: PREREG_N3_WISDM (MiniRocket fitted on task-0, PPV+MPV at task-0 biases, [x,|x|,env] + EMG + cov, task-0
     standardization, ReLU lift M=40k, exact recursive ridge, per-task GCV lambda). Score s_R(c) = ridge output.
Input normalization per dataset: TSCIL norm except GrabMyo identity (as in the pre-registrations).

## Combination rules (all evaluated)
R0a B-G only; R0b B-R only.
R1 head selection on task-0 VAL accuracy (tie -> B-R).
R2 fixed fusion: f(c) = 0.5 z(s_G)(c) + 0.5 z(s_R)(c), z = per-sample standardization of each score vector across
   the currently seen classes (mean/SD over classes; no fitted state).
R3 R2 with weight w in {0, .25, .5, .75, 1} chosen on task-0 VAL, then frozen.
R4 rank fusion: f(c) = -(rank_G(c) + rank_R(c)), ties broken by s_R.
R5 log-posterior fusion: p_G = softmax(s_G), p_R = softmax(s_R / tau) with tau = std of s_R over task-0 fit rows
   (frozen); f = log p_G + log p_R.

## Protocol
All five datasets, class order 0, seed 0, incremental (2 classes/task, A_T). Report per dataset per rule:
final A_T, avg inc, forgetting, MiB. Then the 5-dataset mean per rule. If two rules are within 0.5 of the best
5-dataset mean, ALSO run orders 1-4 seed 0 for those to choose (exploration). The chosen rule is then frozen in
PREREG_N4.md (not part of this spec).

## Code / tests
New src/x26_*.py reusing src/n2_* and src/x25_* by import (no edits). Tests: z-scoring and rank fusion have no
fitted state; branches reproduce the N2 / N3 per-run numbers for GrabMyo o0 s0 and WISDM o0 s0 (88.31 and 82.57)
to +-0.05. Report: experiments/reports/x26_report.md.
