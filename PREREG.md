# Pre-registration: MiniRocket + exact recursive ridge for TSCIL (fast-signal check N1)

Written 2026-11-25, before any experiment was run. Thresholds below are fixed and will not be changed.

## Protocol
TSCIL benchmark (Qiao et al., KDD 2024) official preprocessing, splits, class orders, normalization.
TRACE protocol: 2 new classes per task (HAR 3 tasks, UWave 4, DailySports 9, WISDM 9, GrabMyo 8);
5 class orders x 5 seeds = 25 runs per dataset/condition; development data split 80/10/10
(fit / early-stop / validation); official test sets used only for evaluation, never for any choice.

## 3. Conditions
Head (all conditions): ridge regression on one-hot targets (equivalently RidgeClassifier), implemented
as an exact recursive update: maintain G = sum phi phi^T (+ lambda I) and C = sum phi y^T across tasks;
after each task solve W = G^-1 C (expand the label dimension as new classes arrive). Feature
standardization statistics are computed on TASK-0 fitting data only and then frozen.

Ridge lambda: chosen on task-0 validation data only from logspace(-3, 4, 15), then frozen (legitimate
continual protocol). Also report an oracle where lambda is chosen on validation data of all tasks
(labelled ORACLE).

Feature conditions:
- C1 MR-task0 (primary, legitimate): MiniRocket fit (biases/dilations) on task-0 fitting data only, then frozen.
- C2 MR-all (oracle, NOT a legitimate continual method): MiniRocket fit on all tasks' fitting data.
  Measures the cost of data-calibrated biases fitted on task 0 only ("calibration drift").
- C3 ROCKET-random (legitimate, data-free): original ROCKET (random weights, biases, dilations;
  10k kernels, PPV + max), no data used to fit the transform.
- C4 (optional, if time allows): MultiRocket fit on task 0.

Sanity test (pytest): for one dataset and one order, assert that the recursive-update predictions after
the final task equal joint ridge predictions on all tasks' data to numerical tolerance (relative weight
difference < 1e-6). Report per-task accuracy curves (accuracy on all seen classes after each task) and
the standard average-forgetting metric (should be ~0 for the head; any decline comes from the growing
label space, not from parameter overwriting).

## 4. Metrics
- Final average accuracy after the last task (primary), per dataset and 5-dataset mean, mean +/- SD over
  25 runs, plus 95% CI across the five order-level means (t-distribution, df=4), matching TRACE.
- Average incremental accuracy (mean of accuracies after each task).
- Retained memory (MiB): G (d x d), C, standardization statistics, MiniRocket parameters, in native
  dtype; report float32 and float64.
- Wall-clock time (CPU) for feature extraction and all updates.

## 5. Pre-registered decision (applied mechanically to C1 with task-0 lambda)
- STRONG GO: C1 5-dataset mean >= 88.85 (TRACE).
- GO: 84.61 < C1 mean < 88.85 (beats the best analytic baseline TS-ACL without any pretraining).
- STOP: C1 mean <= 84.61.

Informational: whether C1 >= TRACE N=0 random-CNN numbers on the four datasets where they exist; the
C2 - C1 gap per dataset (calibration drift; flag datasets where gap > 2 pt); C3 vs C1 (data-free vs
data-calibrated).

Borderline (within the 95% CI of a threshold): report as borderline and decide using the point estimate,
noting it in DECISIONS.md.

Thresholds come from TRACE (arXiv 2610.35727) Table 2 as given in the task brief; if verification of the
paper shows different numbers, the paper's numbers replace them and the discrepancy is logged
(the rule structure, TRACE mean = STRONG GO bar, TS-ACL mean = GO bar, is fixed).
