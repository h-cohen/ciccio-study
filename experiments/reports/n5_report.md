# N5 report: M = 15000 confirmatory verdicts (+ partial memory curve)

Source: results/raw_n5_prereg/m15000/*/metrics.json, 125/125 runs, 0 gaps, 0 anomalies; M = 40000 curve row = N4 R3 records.
Rules: PREREG_N5.md. A_T %, mean over 25 runs/dataset (5 orders x 5 seeds); 95% CI = t(df=4) over order means.

| dataset | A_T mean | 95% CI | TRACE | verdict | retained MiB |
|---|---|---|---|---|---|
| HAR | 95.77 | [95.11, 96.44] | 90.06 | WIN | 433.8 |
| UWave | 97.86 | [97.75, 97.97] | 93.22 | WIN | 432.1 |
| DailySports | 99.47 | [99.39, 99.55] | 98.52 | WIN | 440.1 |
| WISDM | 75.61 | [61.90, 89.33] | 80.02 | TIE | 441.4 |
| GrabMyo | 90.30 | [89.38, 91.23] | 82.46 | WIN | 440.0 |
| 5-dataset mean | 91.80 | [88.87, 94.74] | 88.85 | WIN | 437.5 |

H1 (primary): 5-dataset mean 91.80 [88.87, 94.74] vs TS-ACL 84.61, mean retained state 437.5 MiB (<= 525) -> WIN.
Avg inc / forgetting / wall-h per dataset (means over 25 runs): HAR 95.50 / 1.25 / 0.9; UWave 98.49 / 0.61 / 3.1; DailySports 99.30 / 0.24 / 2.6; WISDM 86.45 / 10.94 / 2.1; GrabMyo 94.21 / 3.60 / 3.1.

Memory curve (seed 0, orders 0-4; exploratory, no verdicts):

| M | n | HAR | UWave | DailySports | WISDM | GrabMyo | 5-ds mean |
|---|---|---|---|---|---|---|---|---|
| 2500 | 25 | 94.93 | 97.72 | 98.99 | 71.05 | 88.56 | 90.25 |
| 5000 | 25 | 95.28 | 97.80 | 99.23 | 75.21 | 89.34 | 91.37 |
| 10000 | 25 | 95.69 | 97.90 | 99.40 | 78.83 | 89.92 | 92.35 |
| 15000 (seed 0) | 25 | 95.72 | 97.92 | 99.51 | 80.97 | 90.30 | 92.88 |
| 20000 (partial) | 6/25 | -- | -- | -- | 81.73 (n=1) | 90.53 | 89.79 (2/5 ds) |
| 40000 (N4 R3) | 25 | 95.88 | 97.94 | 99.49 | 83.39 | 90.89 | 93.52 |

Notes:
- m40000 row = N4 R3 records (M = 40000 per PREREG_N4.md).
- confirmatory gaps/anomalies: none (125/125 runs valid).
- WISDM H2 TIE: order-level means (o0-o4) 55.87 / 81.16 / 80.42 / 80.55 / 80.07.
- H2 mean margin: CI low 88.87 vs TRACE 88.85 (+0.02).
- m20000 partial (6/25 cells: har 0/5, uwave 0/5, dailysports 0/5, wisdm 1/5, grabmyo 5/5; sweep running at analysis time).
