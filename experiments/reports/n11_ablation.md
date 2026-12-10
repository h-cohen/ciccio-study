# N11b — branch-G ablations at M = 18,500 (R scores reused)

Pre-registration: `PREREG_N11.md`. Branch G recomputed with `src.x26_bg.run_bg` (no `src/` edit; input arms use the `scripts/n7_run.py` channel builder); branch R reused from `results/raw_n10/m18500`. R3 at the frozen w = 0.75, G-only = R0a, rank fusion = R4 (re-fusion of the stored scores), all through the unchanged `src/x26_rules.py`.

## Step 0 — alignment check (K = 32, full input stack)

| dataset | run | max abs dG | rel. dG | A_T recomputed | A_T N10 | diff (pt) | pass |
|---|---|---|---|---|---|---|---|
| dailysports | dailysports_o0_s0 | 31.5 | 5.09e-06 | 99.5370 | 99.5370 | +0.0000 | **PASS** |
| grabmyo | grabmyo_o0_s0 | 0.181 | 1.05e-05 | 89.0035 | 89.0035 | +0.0000 | **PASS** |
| har | har_o0_s0 | 0.0204 | 7.06e-06 | 95.3670 | 95.3670 | +0.0000 | **PASS** |
| uwave | uwave_o0_s0 | 0.000183 | 2.19e-07 | 98.0137 | 98.0137 | +0.0000 | **PASS** |
| wisdm | wisdm_o0_s0 | 0.0412 | 6.05e-07 | 81.6554 | 81.6554 | +0.0000 | **PASS** |

**Alignment: PASS** (5/5 datasets).

## Per dataset (paired to the stored N10 R3 w = 0.75)

Mean A_T, SD over runs, 95 % CI over the order-level means, and the paired difference to the full method (same runs; CI over the order-level mean differences). Verdict language of PREREG_N11: an ablation *hurts* if the paired mean difference is negative with the CI excluding 0; a positive CI > 0 is labelled descriptively.

| dataset | arm | n | mean A_T | SD | 95 % CI | paired delta [95 % CI] | verdict |
|---|---|---|---|---|---|---|---|
| **HAR** |  |  |  |  |  |  |  |
| HAR | K = 1 (one Gaussian per class) | 25 | 96.64 | 0.37 | [96.35, 96.93] | +0.85 [-0.04, +1.74] | no detectable effect |
| HAR | no whitening | 25 | 96.15 | 0.45 | [95.82, 96.48] | +0.37 [-0.01, +0.74] | no detectable effect |
| HAR | x_w only | 25 | 95.54 | 0.80 | [94.84, 96.23] | -0.25 [-0.45, -0.05] | **hurts** |
| HAR | raw x only | 25 | 96.25 | 0.51 | [95.96, 96.54] | +0.46 [+0.04, +0.88] | helps (CI > 0) |
| HAR | rank fusion (R4) | 25 | 94.89 | 0.97 | [93.99, 95.78] | -0.90 [-1.39, -0.40] | **hurts** |
| **UWave** |  |  |  |  |  |  |  |
| UWave | K = 1 (one Gaussian per class) | 25 | 98.10 | 0.14 | [98.04, 98.17] | +0.24 [+0.16, +0.31] | helps (CI > 0) |
| UWave | no whitening | 25 | 97.77 | 0.24 | [97.63, 97.90] | -0.10 [-0.24, +0.04] | no detectable effect |
| UWave | x_w only | 25 | 97.94 | 0.15 | [97.86, 98.02] | +0.07 [-0.05, +0.19] | no detectable effect |
| UWave | raw x only | 25 | 97.92 | 0.17 | [97.83, 98.00] | +0.05 [-0.07, +0.17] | no detectable effect |
| UWave | rank fusion (R4) | 25 | 97.53 | 0.20 | [97.45, 97.61] | -0.34 [-0.42, -0.26] | **hurts** |
| **DailySports** |  |  |  |  |  |  |  |
| DailySports | K = 1 (one Gaussian per class) | 25 | 99.48 | 0.09 | [99.43, 99.52] | -0.03 [-0.08, +0.03] | no detectable effect |
| DailySports | no whitening | 25 | 99.52 | 0.08 | [99.45, 99.58] | +0.01 [-0.01, +0.04] | no detectable effect |
| DailySports | x_w only | 25 | 99.52 | 0.09 | [99.46, 99.58] | +0.01 [-0.02, +0.05] | no detectable effect |
| DailySports | raw x only | 25 | 99.53 | 0.08 | [99.48, 99.59] | +0.03 [-0.01, +0.07] | no detectable effect |
| DailySports | rank fusion (R4) | 25 | 98.02 | 0.21 | [97.91, 98.13] | -1.48 [-1.55, -1.41] | **hurts** |
| **WISDM** |  |  |  |  |  |  |  |
| WISDM | K = 1 (one Gaussian per class) | 25 | 77.81 | 1.14 | [76.41, 79.20] | -3.56 [-4.49, -2.63] | **hurts** |
| WISDM | no whitening | 25 | 81.12 | 0.75 | [80.41, 81.84] | -0.24 [-0.51, +0.03] | no detectable effect |
| WISDM | x_w only | 25 | 80.79 | 0.77 | [80.04, 81.54] | -0.57 [-0.72, -0.43] | **hurts** |
| WISDM | raw x only | 25 | 80.69 | 0.87 | [79.80, 81.58] | -0.68 [-1.16, -0.19] | **hurts** |
| WISDM | rank fusion (R4) | 25 | 74.79 | 0.89 | [73.97, 75.61] | -6.58 [-8.01, -5.14] | **hurts** |
| **GrabMyo** |  |  |  |  |  |  |  |
| GrabMyo | K = 1 (one Gaussian per class) | 25 | 66.03 | 0.52 | [65.40, 66.66] | -24.46 [-25.04, -23.87] | **hurts** |
| GrabMyo | no whitening | 25 | 89.12 | 0.78 | [88.16, 90.08] | -1.36 [-1.42, -1.30] | **hurts** |
| GrabMyo | x_w only | 25 | 89.13 | 0.41 | [88.71, 89.56] | -1.35 [-2.02, -0.69] | **hurts** |
| GrabMyo | raw x only | 25 | 88.12 | 0.65 | [87.29, 88.95] | -2.37 [-2.60, -2.13] | **hurts** |
| GrabMyo | rank fusion (R4) | 25 | 81.11 | 0.55 | [80.48, 81.75] | -9.37 [-9.87, -8.88] | **hurts** |

## Five-dataset mean

Per order the mean over the datasets that have the arm, then t (df = 4) over the five order-level values.

| arm | datasets | mean A_T | 95 % CI | paired delta [95 % CI] | verdict |
|---|---|---|---|---|---|
| K = 1 (one Gaussian per class) | 5/5 | 87.61 | [87.26, 87.96] | -5.39 [-5.71, -5.08] | **hurts** |
| no whitening | 5/5 | 92.74 | [92.45, 93.02] | -0.26 [-0.37, -0.16] | **hurts** |
| x_w only | 5/5 | 92.58 | [92.43, 92.74] | -0.42 [-0.57, -0.26] | **hurts** |
| raw x only | 5/5 | 92.50 | [92.32, 92.68] | -0.50 [-0.68, -0.32] | **hurts** |
| rank fusion (R4) | 5/5 | 89.27 | [88.97, 89.56] | -3.73 [-4.12, -3.35] | **hurts** |

## Notes

- Full grid: 125 runs per recomputed arm (25 per dataset); rank fusion is a re-fusion of the stored scores (125 pairs).
- G-only (R0a) values are stored per run in each `metrics.json`; the per-run paired difference is `A_T_R3 - A_T_full_N10`.
- Test data is used for evaluation only; no arm changes the method.
- Report generated 2026-12-10T08:01:16.

