POST-HOC analyses on test data — sensitivity only, not used for any selection.

Cached branch scores of all 125 N4 runs (`results/raw_n4`); fusion and the TSCIL `A_T` metric are the unchanged code of `src/x26_rules.py` (`rule_predictions` + `summarize`) that `src/n4_run.py` uses. Generated 2026-11-30T21:49:26.

## Step 0 — sanity (recomputation vs `metrics.json`)

| rule | w | max abs diff (pt) | runs > 0.01 pt |
|---|---|---|---|
| R3 | 0.75 | 0.0e+00 | 0 |
| R0a | 1 | 0.0e+00 | 0 |
| R0b | 0 | 0.0e+00 | 0 |

**Step 0: PASS** — all 125 runs reproduced for R3, R0a and R0b within 0.01 pt (the frozen per-run `w` is 0.75 for all 125 runs).

## A — w sensitivity (test split, R3 z-fusion)

Mean `A_T` per dataset (25 runs) and the 5-dataset mean (mean over datasets per order, then over orders); `*` = the pre-registered operating point w = 0.75.

| w | HAR | UWave | DailySports | WISDM | GrabMyo | 5-mean |
|---|---|---|---|---|---|---|
| 0.00 | 96.89 | 97.82 | 99.55 | 83.49 | 76.08 | 90.77 |
| 0.05 | 96.88 | 97.84 | 99.55 | 83.56 | 76.98 | 90.96 |
| 0.10 | 96.86 | 97.86 | 99.55 | 83.62 | 77.90 | 91.16 |
| 0.15 | 96.85 | 97.88 | 99.55 | 83.67 | 78.87 | 91.36 |
| 0.20 | 96.83 | 97.90 | 99.55 | 83.74 | 79.88 | 91.58 |
| 0.25 | 96.80 | 97.92 | 99.55 | 83.78 | 80.93 | 91.80 |
| 0.30 | 96.78 | 97.95 | 99.55 | 83.83 | 82.01 | 92.02 |
| 0.35 | 96.76 | 97.98 | 99.55 | 83.86 | 83.12 | 92.25 |
| 0.40 | 96.72 | 98.00 | 99.55 | 83.89 | 84.25 | 92.48 |
| 0.45 | 96.67 | 98.02 | 99.55 | 83.92 | 85.41 | 92.71 |
| 0.50 | 96.64 | 98.03 | 99.55 | 83.89 | 86.57 | 92.93 |
| 0.55 | 96.56 | 98.05 | 99.55 | 83.84 | 87.64 | 93.13 |
| 0.60 | 96.43 | 98.03 | 99.54 | 83.74 | 88.65 | 93.28 |
| 0.65 | 96.29 | 98.00 | 99.54 | 83.58 | 89.55 | 93.39 |
| 0.70 | 96.10 | 97.96 | 99.53 | 83.32 | 90.30 | 93.44 |
| 0.75 | 95.84 | 97.88 | 99.52 | 82.87 | 90.89 | 93.40 * |
| 0.80 | 95.51 | 97.70 | 99.50 | 82.14 | 91.29 | 93.23 |
| 0.85 | 95.08 | 97.44 | 99.48 | 80.83 | 91.48 | 92.86 |
| 0.90 | 94.36 | 96.93 | 99.44 | 78.16 | 91.43 | 92.06 |
| 0.95 | 91.61 | 95.95 | 99.35 | 71.33 | 91.06 | 89.86 |
| 1.00 | 82.40 | 94.09 | 96.07 | 59.52 | 90.17 | 84.45 |

- HAR: argmax w = 0.00; w-range within 0.5 pt of w = 0.75: [0.65, 0.80]
- UWave: argmax w = 0.55; w-range within 0.5 pt of w = 0.75: [0.00, 0.85]
- DailySports: argmax w = 0.00; w-range within 0.5 pt of w = 0.75: [0.00, 0.95]
- WISDM: argmax w = 0.45; w-range within 0.5 pt of w = 0.75: [0.70, 0.75]
- GrabMyo: argmax w = 0.85; w-range within 0.5 pt of w = 0.75: [0.75, 0.80]
- 5-dataset mean: argmax w = 0.70; w-range within 0.5 pt of w = 0.75: [0.50, 0.80]

## B — rank fusion at w = 0.75 (`f = w r(s_G) + (1 - w) r(s_R)`, `r` = per-sample rank over the seen classes scaled to [0, 1])

| dataset | rank fusion | R3 (z-fusion) | delta |
|---|---|---|---|
| HAR | 84.61 | 95.84 | -11.23 |
| UWave | 95.03 | 97.88 | -2.85 |
| DailySports | 96.78 | 99.52 | -2.74 |
| WISDM | 66.20 | 82.87 | -16.68 |
| GrabMyo | 89.86 | 90.89 | -1.03 |
| 5-dataset mean | 86.49 | 93.40 | -6.91 |

## C — seed-0-excluded robustness (R3, w = 0.75, seeds 1-4, 20 runs per dataset)

SD over the 20 runs; 95 % CI = t (df = 4) over the five order-level means.

| dataset | mean A_T | SD | 95 % CI | TRACE | verdict |
|---|---|---|---|---|---|
| HAR | 95.83 | 0.71 | [95.06, 96.60] | 90.06 | **WIN** |
| UWave | 97.86 | 0.17 | [97.78, 97.94] | 93.22 | **WIN** |
| DailySports | 99.53 | 0.10 | [99.45, 99.60] | 98.52 | **WIN** |
| WISDM | 82.74 | 0.79 | [81.79, 83.70] | 80.02 | **WIN** |
| GrabMyo | 90.89 | 0.75 | [89.95, 91.84] | 82.46 | **WIN** |

5-dataset mean (seeds 1-4): **93.37**, 95 % CI [93.03, 93.71] — vs TRACE 88.85: **WIN**; vs TS-ACL 84.61: **WIN**. Per-order 5-dataset values: o0 92.97, o1 93.47, o2 93.44, o3 93.71, o4 93.27.
