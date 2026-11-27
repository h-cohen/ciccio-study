# Spec x14_nonlinear_heads — exemplar-free nonlinear per-class heads on rocket features (EXPLORATORY, GPU)

Motivation: TRACE's random-CNN ablation (N=0) gets GrabMyo 73.82, same as our ridge recipes (~73-75); its
82.46 needs task-0 CNN training + per-class nonlinear AEs. Exact kernel ridge on our training-free features
reaches 82.86 offline, so the features suffice and the linear-in-random-features head is the bottleneck.
User wants nonlinear heads that are NOT TRACE's autoencoder. Requirements for every head: no stored samples,
per-class statistics computed once when the class arrives and never updated afterwards (forgetting-free by
construction), task identity not used at test time.

## Features (cached, GPU path x12/x13)
F-best: x4 Q3 set (MiniRocket 10k on raw [x,|x|,env] + per-channel EMG + covariance log-map), plus the
x13 N1 best-VAL pooling variant and ROCKET PPV (x11) as alternatives. Standardize with task-0 fit stats.
Optional shared projection P: (a) PCA fitted on task-0 fit features; (b) data-free Gaussian random projection.
p in {128, 256, 512}. Report both (b) avoids task-0 dependence.

## Heads
H1 Class subspace residual ("analytic autoencoder"): per class, mean mu_c and top-r PCA basis U_c of its
   centred projected features (closed form, r in {8, 16, 32, 64}); score = ||(I - U_c U_c^T)(z - mu_c)||^2,
   predict argmin. Variant H1k: same on a ReLU random-feature lift (M=4096) of z.
H2 Per-class prototypes (sub-class centroids): k-means (k in {8, 32, 64}, k-means++ seeded) per class in
   projected space; score = min distance to the class's centroids (Euclidean on standardized, and cosine).
   Variant with a shared pooled covariance (Mahalanobis).
H3 Per-class Gaussian mixture: diagonal or Ledoit-Wolf-shrunk full covariance, K in {4, 16} components,
   EM fitted per class; predict argmax log-likelihood (+ log prior = 0).
H4 QDA/LDA with shrinkage (as x13 N5) for reference.
H5 Score fusion: z-scored H-best score + ridge-lift-20k logits (weights chosen on VAL) — informational.

## Protocol
Offline, seed 0, GrabMyo first then WISDM; hyperparameters (p, r, k, K, shrinkage) chosen on VAL accuracy
only; test for reporting. For the best GrabMyo and WISDM head, ALSO run the real incremental protocol (classes
arrive 2 per task, orders 0-4, seed 0; per-class models fitted when their task arrives; projection P fitted on
task 0 or data-free). Since per-class models never change, final accuracy should match offline up to P.

## Output
experiments/reports/x14_report.md (<= 40 lines), one row per config: head | dataset | features | P | hyper |
val | test | memory MiB (retained, fp32) | time. Bars: GrabMyo 73.11 (TRACE 82.46), WISDM 81.59 offline /
80.76 incremental (TRACE 80.02). New code only (src/x14_heads.py); one GPU per process from {0,1,2,4,6,7}
with < 500 MiB used; do not modify existing src files.
