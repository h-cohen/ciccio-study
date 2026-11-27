# Spec x16_rosa — ROSA: Rocket Subspace Atlas (EXPLORATORY)

Not part of the pre-registered decision (C1 = STOP stands). Proposed by the user 2026-11-26.

## Goal
A training-free, exemplar-free, forgetting-free-by-construction, closed-form (no SGD) class-incremental
classifier on rocket features, at TRACE-level retained memory (MiB), that beats TRACE on GrabMyo (82.46)
and WISDM (80.02).

## Rationale
Exact arc-cosine kernel ridge on our training-free features reaches GrabMyo 82.86 offline (x7/x8), so the
features carry the signal; a single global linear head on finite random features is the bottleneck
(width curve 20k 73.3 -> 160k 77.4). Single Gaussians per class fail (LDA/QDA 54-62, x13 N5) because
classes are multi-modal (subjects). TRACE's 82.46 needs task-0 CNN training + per-class nonlinear AEs;
its random-CNN ablation scores 73.82. Honesty note: GrabMyo in TSCIL has subject overlap between train and
test; TRACE and ROSA both benefit from it; state this in any write-up.

## Method
1. Features (cached; GPU path x12):
   - F-R: ROCKET PPV-only columns (x11: beat MiniRocket by ~3 pt on raw x), aeon Rocket(normalise=False,
     n_kernels=10000, random_state=seed), on input channels [x, |x|, env] (env = moving average of |x|,
     window 8), identity input norm on GrabMyo (TSCIL norm on others unless VAL prefers identity), plus the
     channel-covariance log-map features (x4 Q3). Fully data-free transform.
   - F-M: MiniRocket alternative (biases fitted on task-0 fit data only).
   - Scaling: (a) standardize with task-0 fit statistics (frozen); (b) data-free: PPV columns are in [0,1],
     centre at 0.5 and scale by 0.5; covariance log-map entries scaled by a fixed constant 1/sqrt(dim).
2. Shared projection: data-free Gaussian random projection R in R^{p x d}, entries N(0, 1/p), seeded;
   p in {256, 512, 1024}. z = R phi.
   AMENDMENT (2026-11-26, from x14): also PCA fitted on task-0 fit features only (frozen), p in {128, 256, 512}.
   x14 on GrabMyo: PCA-512 subspace head on a 4k ReLU lift 72.59 vs random-512 63.10; Mahalanobis
   sub-class prototypes PCA-128 71.63 at 6 MiB vs random-512 62.80. Run PCA first. Also add:
   - patch Mahalanobis variant: score by the pooled (shared across all classes seen at task 0) inverse
     covariance in the projected space (task-0 fit data), i.e. score_cj = (z-mu)^T Sigma0^-1 (z-mu) with the
     subspace residual computed in the whitened space;
   - optional 4k ReLU lift of the projected features before the atlas (as x14 H1k).
3. Per-class atlas, fitted ONCE when class c arrives, on class c's fit samples only, never updated:
   - k-means (k-means++ init, seeded, max 100 iters) into k patches, k in {4, 8, 16, 32}
     (cap k at n_c / 20).
   - per patch j: centroid mu_cj, top-r right singular vectors U_cj of the centred patch members
     (r in {4, 8, 16, 32}, cap r at patch size - 1), residual scale s_cj = mean over the patch's own
     fit members of ||(I - U U^T)(z - mu)||^2 (floor 1e-8).
4. Score: S_c(z) = min_j ||(I - U_cj U_cj^T)(z - mu_cj)||^2 / s_cj; predict argmin_c S_c over seen classes.
5. Variant ROSA+R: fuse -log-normalised ROSA scores with GCV-ridge logits (x9 head on the same features,
   lift optional): score = a * zscore(-S) + (1-a) * zscore(ridge logits), a chosen on VAL over
   {0, 0.25, 0.5, 0.75, 1}. Note memory includes the ridge state if used.
6. Fallbacks (run only if 4. underperforms the x14 best on VAL):
   - FB1 patch-gated local ridge: route z to its nearest patch (over all classes' patches); within the
     patch, a closed-form ridge over all classes trained only from... NOT allowed if it needs other classes'
     data after they are gone -> implement instead as per-patch local linear reconstruction (same as 4.),
     so FB1 = soft assignment: S_c = -logsumexp_j(-S_cj / T), T on VAL.
   - FB2 Parzen over centroids: S_c = -logsumexp_j(-||z - mu_cj||^2 / (2 h^2)), h on VAL.
Retained memory per class: k (p + p r + 1) floats; plus R (p x d) can be regenerated from its seed (report
both with and without R), plus the transform parameters. Report fp32 MiB.

## Protocol
Stage 0: report x14 H1 (class subspace residual) and H2 (sub-class prototypes) results — ROSA's ingredients.
Stage 1 (offline, seed 0, GrabMyo then WISDM, 80/10/10 split, GPU fast path, cached features): grid over
features {F-R, F-M} x scaling {a, b} x p x k x r (prune: start with p=512, F-R, scaling a; then vary one
factor at a time), hyperparameters chosen on VAL only; report val, test, retained memory MiB, time.
Stage 2 (only if Stage 1 GrabMyo test > 76 or WISDM test > 81.6 at the VAL-selected config): real
incremental protocol on all 5 datasets (HAR, UWave, DailySports, WISDM, GrabMyo), 5 class orders
(RandomState(1234+o)) x 5 seeds, 2 classes/task, transform data-free (F-R) or task-0-fitted (F-M),
scaling from task 0, per-class atlases fitted when their task arrives; hyperparameters frozen from Stage 1
(GrabMyo / WISDM) or chosen on task-0 VAL for the other datasets. Report final accuracy (TSCIL A_T),
average incremental accuracy, forgetting, memory MiB, wall time; mean +- SD over 25 runs, 95% CI over
5 order-level means (t, df=4); 5-dataset mean vs TS-ACL 84.61 and TRACE 88.85; per-dataset vs TRACE,
TS-ACL, C1.

## Tests (pytest, fast)
1. Equivalence: per-class atlases (centroids, bases, scales) and all predictions are identical whether all
   classes are fitted in one batch or class-by-class across tasks (same seeds) — exact equality.
2. Residual is 0 (< 1e-6) for a point in the span of a patch's basis around its centroid.
3. Determinism with fixed seed; shapes; memory accounting formula.

## Code / output
New files only: src/rosa.py (method), src/x16_rosa.py (runner). Reuse src/featcache.py, src/gpu_ridge.py,
src/x9_gcv.py by import. One GPU per process from {0,1,2,4,6,7} with < 500 MiB used (note: CUDA device
indices may differ from nvidia-smi indices; map by UUID). Reports:
experiments/reports/x16_stage1.md (one row per config: features | scaling | p | k | r | variant | val |
test | MiB | time) and experiments/reports/x16_stage2.md (per-dataset table + 5-dataset mean).
