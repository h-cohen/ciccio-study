# N4 GrabMyo branch-R diagnostic — offline ceiling and lambda/competition probes

Authorized by the user on 2026-11-30 as a cheap, read-only diagnostic of existing N4 evidence.
No method change and no new continual result is authorized.

## Decision informed

Why branch R (MiniRocket + EMG/cov features, 40k ReLU lift, recursive ridge) degrades from 98.1%
at task 0 to 64.3% on the last task's rows at step 8 on GrabMyo while branch G stays at 80.5-99.2%.
Note: 64.34% is the N4 branch-R task-8 accuracy, **not** its final A_T; branch-R A_T is 75.7469%.
Distinguish:

1. feature-limited: even an offline joint fit cannot separate the 16 classes;
2. lambda-schedule causal: a fixed smaller lambda recovers the lost accuracy;
3. shared-head competition causal: per-class one-vs-rest heads recover accuracy.

## Bounded protocol

- Single run: `grabmyo_o0_s0`; same class order `RandomState(1234).permutation`, dev split seed 0,
  same 80/10/10 per-class fit/val/test rows, same 8 tasks (2 classes each).
- Reproduce the exact branch-R feature pipeline of `src/x26_br.py` / `src/x25_heads.py`:
  identity input normalization for GrabMyo, task-0-fitted MiniRocket biases, task-0 standardization,
  F2+H3 raw features, seeded M=40000 ReLU lift. Nothing fitted on test.
- No x25/x26 feature cache exists for this run; rebuild features once and share them across all arms.
- Fit ONE joint all-16-class model on all fit rows. This is an offline ceiling, not a continual result.
- One eigendecomposition of `K = Phi Phi^T` (dual, n x n) is shared by all arms to keep cost bounded.

## Arms (all on the same frozen features)

| arm | fit | lambda | purpose |
|---|---|---|---|
| A (primary ceiling) | joint one-hot ridge, 16 classes | GCV over the same 41-point grid on fit rows only | can the features separate all classes at all? |
| B | joint one-hot ridge | fixed 316.227766 (task-0 GCV value) | does the growing lambda cause the collapse? |
| C | joint one-hot ridge | fixed 5623.413252 (task-7 GCV value) | isolates lambda from incremental accumulation |
| D | one-vs-rest binary ridge, one head/class | per-class GCV | does shared-head competition cause the collapse? |

The task-0 two-class ridge (same pipeline, fit rows of task 0 only) is a mandatory sanity check:
its GCV lambda and A_T must reproduce the N4 diagonal (lambda ~316.23, A_T ~98.1%, tolerance 1 pt).

## Evaluation

For every arm report:
- official test overall accuracy and TSCIL final A_T (mean over the 8 task-level test accuracies at the
  final all-seen prediction);
- per-class recall, number of classes with recall < 0.2, predicted-class histogram;
- class-mean spread and within-class SD for the fused/one-hot scores.

No test row is used to choose any fitted statistic. Fixed-lambda arms B/C and the OVR arm D are
explicitly post-hoc sensitivity probes, not new confirmatory candidates.

## Interpretation rule

Post-run correction (2026-11-30): the original rule used 64.34% as the incremental reference, conflating
task-8 accuracy with A_T. The correct branch-R A_T is 75.7469%. The worker applied the original rule verbatim
and returned "inconclusive"; the durable report instead interprets the measured contrasts directly:

- **Incremental mechanism ruled out** if the offline joint arm A reproduces N4 A_T and the per-task curve.
- **Lambda schedule causal** only if the fixed-lower-lambda arm B materially improves on A.
- **Shared-head competition causal** only if the OVR arm D materially improves on A; an OVR implementation
  driven to the top of the GCV grid by class imbalance is an invalid probe and must be flagged, not used to
  refute competition.
- If A reproduces N4 but B does not recover, conclude that the **branch-R feature/linear-head combination**
  has the observed ceiling; do not claim this separates weak features from linear-head inadequacy.

## Budget / stop

- One worker, CPU, one script, one eigendecomposition; target <=2 h wall time.
- Stop after the four arms and the sanity check. No parameter search beyond the predeclared grid,
  no additional datasets, no code changes to the N4 method, no new runs.
- Outputs live in `/tmp/opencode/n4_grabmyo_r_diag/`; the orchestrator writes the durable prose report
  in `experiments/reports/n4_grabmyo_r_diag.md`.

## Acceptance

- Task-0 sanity reproduces N4 within 1 pt.
- Every arm has a JSON record with its fit specification, lambda(s), test metrics, and runtime.
- Final report states which mechanism is supported and which is refuted, with exact numbers.
