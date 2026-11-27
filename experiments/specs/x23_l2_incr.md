# Spec x23_l2_incr — exact (no-SGD) incremental heads on the leak-free L2 features

Follow-up to x19 Part 1 (exact arc-cos kernel ridge on the data-free L2 features reaches GrabMyo
84.43 offline, VAL-selected lambda). This experiment asks which *incremental* (2 classes/task, A_T)
head on the same features beats TRACE 82.46 without SGD and without any statistic from non-task-0
labels or rows.

## Features (reuse exactly)
`L2` = x19 `load_x16_fr` = x16 F-R (aeon Rocket PPV, 10 000 data-free kernels, input channels
`[x, |x|, env]`) + channel-covariance log-map extras (406 dims), with the **data-free scaling b**:
PPV columns `(p − 0.5)/0.5`, covariance columns `/ sqrt(406)`. No task-0 z-score (that is scaling
variant "a"). Cached at `cache/features/x16_fr/grabmyo_s0` (n = 28888 / 3632 / 12040).

## Protocol
GrabMyo, class order 0 (`RandomState(1234)`), seed 0, 2 classes/task, real incremental stream:
a class is fitted from its own fit rows when its task arrives and never updated; at every step the
classifier scores every test row over the classes seen so far (no task identity). Feature statistics
fitted outside the classifier (PCA basis, lift standardiser) use **task-0 fit rows only** and are
frozen; val/test are never read for any fitted quantity; the ridge lambda is chosen by GCV from fit
statistics only.

## Heads
- **H1**: per-class full-covariance GMM (K=16, LW shrinkage as x14 H3-full) on PCA-128 of the L2
  block; PCA fitted on task-0 fit rows, exact top-p SVD, deterministic signs.
- **H2**: the same with PCA-256 and with K=8 (two runs).
- **H3**: exact recursive ridge on `relu(Z R)`, M = 20 000, `R ~ N(0, 1/d)`, R seed 0, bias column;
  lift standardiser fitted on the task-0 fit lift rows; per-task lambda by the x9 GCV formulas
  (`G = Σφφᵀ`, `C = Σφyᵀ`, dual sample Gram when n < M+1).
- **H4**: same with M = 40 000.
- **H5**: ensemble of 8 independent 20 000-wide lifts (R seeds 0–7), each with its own per-task GCV
  lambda; ridge logits averaged across lifts.
- **H6**: fusion of H1 (GMM log-likelihood) and H3 (ridge logits), both z-scored per column, weight
  `a ∈ {0, 0.1, …, 1}` chosen on task-0 VAL rows only (accuracy of the task-0 columns).

## Reported per run
final A_T, average incremental accuracy (mean over steps of the seen-class pooled accuracy),
forgetting (mean over tasks of best post-arrival − final accuracy), retained MiB in fp32 (ridge:
primal `(M+1)² + (M+1)·classes + 2(M+1)`; GMM: PCA mean/basis + weights/means/Cholesky), wall time.

## Gate
Any head with order-0 A_T > 78 is run on orders 0–4 (seed 0) and reported as mean ± SD and a 95% CI
(t, df = 4) against TRACE 82.46.

## Acceptance / sanity
- `tests/test_x23.py`: no fitted statistic sees a non-task-0 row (PCA, lift standardiser), the GCV
  lambda sequence and the ridge weights are invariant to val/test corruption, GMM batch ==
  incremental, recursive ridge == one-shot statistics == closed-form solve, dual GCV == x9 sample
  GCV, memory formula, deterministic PCA.
- `--dry-run` passes for every head before a full launch.

## Output
`experiments/reports/x23_report.md` (one row per head × order, gate summary), raw metrics +
per-step score matrices in `results/raw_x23/<run_id>/`, one line per run in `experiments/results.jsonl`.
New files only: `src/x23_l2_incr.py`, `tests/test_x23.py`.
