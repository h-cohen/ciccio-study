# Spec x18_clean — leak-free incremental per-class GMM

Status: implemented in `src/x18_clean.py`, tests in `tests/test_x18.py`.
This spec is retrospective (the task statement arrived as a direct instruction);
it records the contract the code and reviewer must satisfy.

## Hypothesis / goal

x17's per-class GMM result (GrabMyo A_T 82.21 at p=128) was obtained on the
cached `x4q3` features, whose upstream blocks were z-scored with statistics
over **all fit classes**. That is a leak for a task-incremental protocol.
Goal: measure the same head with nothing but task-0 fit data informing any
fitted statistic, and with two kernel banks (ROCKET, MiniRocket).

## Protocol

* Datasets: GrabMyo (16 classes, 8 tasks), WISDM (18 classes, 9 tasks).
* Class orders o=0..4: `np.random.RandomState(1234+o).permutation(C)`
  (equals `tscil_data.class_order(dataset, o)`).
* 2 classes per task (TSCIL grouping), seed 0.
* Input channels: `[x, |x|, env(window 8)]` (`x4.emg_channels`) applied after
  the dataset input normalisation (`features.normalize_input`: identity for
  GrabMyo, TSCIL LayerNorm for WISDM; non-fitted).
* Extras (data free, per sample, on the normalised `x`): `x4.classic_emg_features`
  (8 per channel) concatenated with `x4.cov_tangent_features` (upper triangle
  of the matrix log of `x x^T / L + 1e-6 I`). No per-block z-score.
* V1: aeon `Rocket(n_kernels=10000, normalise=False, random_state=0)`,
  PPV columns only (even columns). Kernel draw is data free; the transform is
  built once per dataset.
* V2: aeon `MiniRocket(n_kernels=10000, random_state=0)`, fitted **only** on
  the task-0 fit rows of that order; features recomputed per order.
* Frozen statistics: mean/std per feature and PCA (p=128 or 256) fitted on
  task-0 fit rows only, applied to fit/val/test unchanged.
* Head: x14 `GMMHead(n_classes, "full", K=16, seed=0, max_iter=10)`; one GMM
  per class fitted when the class arrives, never updated; argmax class
  log-likelihood over seen classes, equal priors.

## Metrics

A_T (mean over tasks of task-test accuracy at the end), pooled final
accuracy, average incremental accuracy, forgetting, retained MiB (fp32
standardiser + PCA + GMM state). Five orders per cell; report mean ± SD and
the 95% t CI (df=4).

## Acceptance criteria

* `tests/test_x18.py` passes: MiniRocket fit receives only task-0 rows; frozen
  standardiser/PCA are unchanged when non-task-0 rows are perturbed; GMM is
  identical under batch vs task-by-task fitting; class order matches the
  protocol.
* `--dry-run` completes end to end on both variants.
* Report `experiments/reports/x18_report.md` has per-run rows, per
  (dataset, variant, p) mean ± SD and 95% CI vs TRACE (GrabMyo 82.46,
  WISDM 80.02) and vs x17 (GrabMyo 82.21).
