# N4 GrabMyo branch-R diagnostic — offline ceiling, lambda schedule, and one-vs-rest probes

Authorized by the user on 2026-11-30. Spec: `experiments/specs/n4_grabmyo_r_diag.md`.
Raw output: `/tmp/opencode/n4_grabmyo_r_diag/results.json` (status `ok`); script: `run_diag.py` in the same directory.

## Question

Why branch R on GrabMyo drops from 98.1% on the two task-0 classes to 64.3% on the last task's rows at step 8,
while branch G remains at 80.5% there. This diagnostic tests whether the loss is caused by incremental updates,
the growing GCV-lambda schedule, or shared-head class competition.

**Bookkeeping correction:** 64.3426% is N4 branch-R **task-8 accuracy**, not its final A_T. Branch-R final A_T
is **75.7469%**. The original spec's interpretation rule conflated the two; the measured contrasts below are
interpreted directly and the spec now records the correction.

## Protocol

Single run `grabmyo_o0_s0`, class order `RandomState(1234).permutation(16)`, dev split seed 0, 8 tasks x 2 classes.
Exact branch-R pipeline: identity input normalization; task-0-fitted MiniRocket biases and standardizer;
F2+H3 features (PPV + MPV + classic EMG + covariance tangent); seeded M=40,000 ReLU lift plus bias column;
no VAL path; no test row used for fit or lambda. All 28,888 fit rows and 12,040 test rows were used.

One offline joint 16-class one-hot ridge was fit on all fit rows. This is an **oracle ceiling**, not a continual
result. One CPU `scipy evr` eigendecomposition of the 28,888 x 28,888 dual Gram was shared by every arm.
GCV used the existing 41-point `logspace(-3, 7, 41)` grid and the existing `src/x25_heads.gcv_curves_gv` formula.

## Sanity gate — PASS

Reproducing branch R at task 0 only:

| quantity | diagnostic | N4 reference | difference |
|---|---:|---:|---:|
| GCV lambda | 316.227766 | 316.227766 | 0 |
| task-0 A_T | 98.139535% | 98.139535% | 0.000000 pt |

This confirms the feature pipeline, split, lift, target encoding, and GCV implementation are exact.

## Results

| arm | fit / lambda | overall test acc | final A_T | task-8 acc | recall min-max | classes recall <20% |
|---|---|---:|---:|---:|---:|---:|
| N4 branch R (reference) | incremental, per-task GCV | - | 75.7469 | 64.3426 | - | - |
| A | joint one-hot, GCV lambda = 5623.413 | 75.7890 | **75.7884** | **64.4754** | 59.18-96.55 | 0 |
| B | joint one-hot, fixed lambda = 316.228 | 74.7010 | 74.7003 | 66.3347 | 61.04-95.49 | 0 |
| C | joint one-hot, fixed lambda = 5623.413 | 75.7890 | 75.7884 | 64.4754 | 59.18-96.55 | 0 |
| D | per-class OVR, per-class GCV | 46.7857 | 46.7844 | 27.8884 | 7.85-94.16 | 3 |

Arm A vs the N4 incremental per-task final curve:

| task | N4 incremental | offline A | difference (pt) |
|---|---:|---:|---:|
| 0 | 89.2359 | 89.3023 | +0.0664 |
| 1 | 72.7756 | 72.6428 | -0.1328 |
| 2 | 78.1250 | 78.0585 | -0.0665 |
| 3 | 86.3878 | 86.5206 | +0.1328 |
| 4 | 65.0931 | 65.2926 | +0.1995 |
| 5 | 72.4069 | 72.4734 | +0.0665 |
| 6 | 77.6080 | 77.5415 | -0.0664 |
| 7 | 64.3426 | 64.4754 | +0.1328 |
| **A_T** | **75.7469** | **75.7884** | **+0.0415** |

Maximum per-task discrepancy: 0.20 pt. This is reproduction, not an approximate ceiling.

## Interpretation

### 1. Incremental mechanics are ruled out

The offline joint model, which sees all 16 classes and all fit rows at once, reproduces the incremental branch-R
curve to within 0.20 pt at every step and within 0.05 pt on A_T. The degradation is therefore **not** caused by
recursive accumulation, forgetting, old/new column handling, or per-task lambda changes. It is the intrinsic
behaviour of the branch-R feature/linear-head combination when asked to separate 16 GrabMyo classes.

### 2. The growing lambda schedule is not causal

Holding the offline fit fixed and reducing lambda from 5623 to 316 changes A_T from 75.7884 to 74.7003
(-1.09 pt). It improves only the last task's rows (64.4754 -> 66.3347, +1.86 pt) while making the other task
rows worse. This does not recover the method toward TRACE (82.46) or branch G (90.17). Heavy shrinkage may
shape the curve locally, but it is not the source of the ~15 pt gap to G.

### 3. The OVR arm is an invalid probe, not evidence against competition

The implemented per-class 0/1 one-vs-rest GCV selected lambdas at grid indices 37-39 of 40
(1.78e6-5.62e6), collapsing A_T to 46.78% and three classes below 20% recall. With a 15:1 negative/positive
imbalance, squared-error GCV drives each binary head toward a near-zero constant prediction; the multiclass
argmax of these shrunken outputs is not a meaningful competition test. Therefore **shared-head competition
remains unresolved**, and D must not be cited as proof that independent heads would be worse.

### 4. What is settled

The exact branch-R pipeline has an offline all-class ceiling of about **75.8 A_T** on this run, essentially
identical to its incremental A_T. The collapse is intrinsic to the **feature + linear-head pair**, not the
continual protocol and not the lambda schedule alone. This diagnostic does **not** separate weak features from
linear-head inadequacy: branch G's much stronger result uses a different feature/head pipeline (whitening,
bias-free MPV, PCA-64, per-class GMM), so it cannot serve as a controlled head swap on these same features.

The earlier raw-score observation that class means hug 1/16 is common-mode offset geometry, not evidence of
random predictions. Under the report's 16-D score geometry, arm A's class-centroid spread / within-class SD is
0.669 / 0.436 = 1.535; every class is predicted, with diffuse recall 59-97%.

## Operational notes

- Successful run: 1683.9 s (28.1 min), peak RSS 29,166 MiB (28.48 GiB), one all-fit eigendecomposition.
- Stage times: features 379.3 s, lift 119.8 s, joint Gram 77.0 s, eigendecomposition 1055.6 s,
  joint GCV/predictions 5.3 s, OVR GCV 25.0 s.
- Two pre-fit script issues (import path, then task/class indexing) were corrected before any scientific fit.
  The successful run used one deterministic feature build and one eigendecomposition; no failed attempt
  reached the all-class eigendecomposition or produced arm results.
- No repo source or result files were modified. This report and the spec are the durable record.

## Recommendation

Report GrabMyo branch R as a **feature/linear-head ceiling**, not an incremental failure: offline and incremental
A_T agree to 0.05 pt, and smaller lambda does not recover it. Do not spend a new sweep trying to fix branch R
before submission; fusion already rescues GrabMyo to 90.89.

If the remaining features-vs-head distinction must be settled, the next bounded test is a controlled head swap
on the **same cached lifted features** (e.g. fixed-lambda OVR or a nonlinear head). That is a new diagnostic
and requires user authorization; the current OVR/GCV arm is not a valid substitute.
