# Spec n1_main — MiniRocket / ROCKET + exact recursive ridge on TSCIL

Governing document: PREREG.md (commit b71f530). Nothing here may loosen it.

## Goal
Final accuracy after all tasks of a training-free random-kernel feature extractor with an exact
recursive (analytic) ridge head on the five TSCIL datasets, under the TRACE protocol.

## Data and protocol
- Loader: `src/tscil_data.py` (TSCIL official preprocessing, official train/test split, official
  class orders, official input normalization as documented in experiments/reports/data_report.md).
- 2 new classes per task, tasks: HAR 3, UWave 4, DailySports 9, WISDM 9, GrabMyo 8.
- Runs: 5 class orders x 5 seeds (seeds 0..4) = 25 runs per (dataset, condition).
- Per seed, each task's training data is split stratified by class 80/10/10 into fit / early-stop /
  val (seeded). Ridge has no iterative training, so the early-stop part is unused (documented).
  The head is fitted on the fit part only. The test set is used for evaluation only.

- Pinned details (from experiments/reports/data_report.md):
  - Class order for order index o in 0..4: `np.random.RandomState(1234 + o).permutation(C)` (TSCIL
    `get_cls_order`), all classes streamed 2 per task (TRACE horizon: 3/4/9/9/8 tasks).
  - Dev pool = `x_train.pkl` only (HAR/UWave `x_val.pkl` not used). 80/10/10 split per class with
    `np.random.default_rng(seed)`; seed s in 0..4 also seeds MiniRocket/ROCKET.
  - Input normalization: TSCIL per-sample, non-fitted: UWave InstanceNorm (per sample, per channel,
    over time, eps 1e-5), HAR/DailySports/GrabMyo LayerNorm (per sample, per time step, over channels,
    non-affine, eps 1e-5) — implementer must match exactly the `models/base.py` norm layers;
    WISDM identity. Applied to every input before the transform.

## Feature conditions
- C1 MR-task0: aeon multivariate MiniRocket (default num_kernels=10000, random_state=seed) fitted on
  task-0 fit data only, then frozen.
- C2 MR-all (oracle): same, fitted on the union of all tasks' fit data.
- C3 ROCKET-random: aeon Rocket (num_kernels=10000, PPV+max, random_state=seed). Rocket's fit uses
  only shapes (n_channels, length), no data values; the implementer must confirm this from the aeon
  source and assert it in a test (fitting on random noise vs real data gives identical transforms).
- Features cast to float64 after transform.

## Head (identical for all conditions)
- Standardization: per-feature mean and std computed on task-0 fit features, then frozen. std < 1e-8
  is replaced by 1. Then append a constant 1 column (bias), so d' = d + 1.
- Targets: one-hot {0,1} in a global class index ordered by arrival.
- State: G = sum phi phi^T (d' x d', float64), C = sum phi y^T (d' x K_seen, columns appended as new
  classes arrive). After task t: W_t = (G + lambda I)^-1 C (Cholesky or eigendecomposition; float64).
- Prediction: argmax over seen classes of phi W_t.
- Lambda (legitimate): grid logspace(-3, 4, 15); choose the lambda that maximizes accuracy on task-0
  val data using the task-0 head (ties: larger lambda); frozen for all later tasks.
- Lambda ORACLE: choose lambda maximizing accuracy on the union of all tasks' val data using the final
  head; report its final test accuracy only (labelled ORACLE).
  Efficient path: one eigendecomposition G = U S U^T gives W(lambda) for all lambdas.

## Outputs per run: results/raw/<run_id>/metrics.json (+ config.json, git hash)
run_id = <dataset>_<cond>_o<order>_s<seed>. Fields: dataset, cond, order_idx, class_order, seed,
lambda, acc_per_task (accuracy on test samples of all seen classes after each task, %),
acc_matrix (a[t][j] = test accuracy on task j's classes after task t), final_acc, avg_inc_acc,
avg_forgetting (mean over j < T-1 of max_{t<T-1} a[t][j] - a[T-1][j]), oracle_lambda, oracle_final_acc,
d, memory_mib {float32, float64} counting G (d'^2), C (d' x K), mean+std (2d), transform parameters
(sizes of the fitted aeon object's arrays), time_sec {transform, head_updates, total}.
One line per run appended to results/registry.csv.

## Aggregation: scripts/make_tables.py
results/agg/main.csv: per dataset x cond: mean, SD over 25 runs, 95% CI from the 5 order-level means
(t, df=4), avg_inc_acc, forgetting, oracle-lambda accuracy; 5-dataset mean (mean of dataset means; its CI
from the 5 order-level 5-dataset means). paper/tab_main.tex, tab_memory.tex, tab_drift.tex
(C2 - C1 per dataset, flag > 2 pt) generated from CSVs only. Reference numbers from a single
scripts/reference_numbers.py (values from experiments/reports/lit_report.md), labelled "reported in [TRACE]".

## Tests (pytest, fast)
1. Recursive == joint: one dataset, one order, after the final task, recursive W vs W from a single
   ridge solve on all tasks' fit data stacked; relative Frobenius difference < 1e-6; predictions equal.
2. Label expansion: columns for unseen classes never influence earlier columns.
3. ROCKET data-independence (see C3).
4. Loader shapes and class counts.

## Sanity values
- Recursive head forgetting on old tasks may be nonzero only via competition with new classes.
- UWave/HAR accuracy expected in 85-97 range for ROCKET-family; anything < 50 means a bug.

## CLI
`uv run python -m src.run_n1 --dataset X --cond C1|C2|C3 --orders 0-4 --seeds 0-4 --n-jobs N [--dry-run]`.
`--dry-run`: one order, one seed, 500 kernels, subsample 200 train samples.

## Acceptance
All tests pass, dry-run passes on all 5 datasets, reviewer APPROVE.
