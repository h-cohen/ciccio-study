# x19_calibration — leak-free MiniRocket calibration + strong heads

GrabMyo, seed 0. Calibration quantiles, standardiser, PCA and latent statistics use only task-0 fit rows of the order under test; C4 uses unlabeled HAR/DailySports/WISDM/UWave windows resampled to 28x128 and **zero** GrabMyo rows. Test is reporting only. VAL is the held-out validation split (never used for test).

| part | features | calibration | head | order | val | test/final | MiB | time s |
|---|---|---|---|---|---|---|---|---|
| P1 | L1 | task0 | arccos-ridge | 0 | 75.33 | 75.31 | 1174.5 | 3600 |
| P1 | L1 | task0 | gmm-full-K16 | 0 | 73.68 | 73.86 | 21.4 | 29 |
| P1 | L2 | data_free_b | arccos-ridge | 0 | 84.69 | 84.43 | 1150.3 | 3491 |
| P1 | L2 | data_free_b | gmm-full-K16 | 0 | 70.18 | 69.41 | 21.3 | 77 |
| P2 | C1 | C1 | gmm-full-K16-pca128 | 0 | 72.66 | 72.81 | 21.4 | 229 |
| P2 | C1 | C1 | ridge-lift20k-gcv | 0 | 63.30 | 63.38 | 812.1 | 1934 |
| P2 | C2 | C2 | gmm-full-K16-pca128 | 0 | 79.43 | 78.59 | 21.4 | 40 |
| P2 | C2 | C2 | ridge-lift20k-gcv | 0 | 67.24 | 66.17 | 812.1 | 4546 |
| P2 | C3 | C3 | gmm-full-K16-pca128 | 0 | 73.32 | 72.54 | 36.3 | 1226 |
| P2 | C3 | C3 | ridge-lift20k-gcv | 0 | 63.79 | 62.69 | 3100.0 | 1752 |
| P2 | C4 | C4 | gmm-full-K16-pca128 | 0 | 60.49 | 61.99 | 21.4 | 472 |
| P2 | C4 | C4 | ridge-lift20k-gcv | 0 | 60.21 | 60.51 | 812.1 | 2579 |
| P2 | C5 | C5 | gmm-full-K16-pca128 | 0 | 74.37 | 74.10 | 41.2 | 504 |
| P2 | C5 | C5 | ridge-lift20k-gcv | 0 | 63.60 | 62.93 | 3862.6 | 1954 |
| P3 | C2 | C2 | ae-latent-gmm-pca128 | 0 | 40.91 | 40.27 | 11.3 | 789 |
| P3 | C2 | C2 | ae-pca128 | 0 | 64.51 | 64.53 | 10.2 | 217 |
| GATE | C2 | C2 | gmm-full-K16-pca128 | 0 | 80.04 | 79.00 | 21.4 | 149 |
| GATE | C2 | C2 | gmm-full-K16-pca128 | 1 | 80.64 | 79.52 | 21.4 | 113 |
| GATE | C2 | C2 | gmm-full-K16-pca128 | 2 | 79.02 | 79.15 | 21.4 | 95 |
| GATE | C2 | C2 | gmm-full-K16-pca128 | 3 | 79.02 | 78.57 | 21.4 | 96 |
| GATE | C2 | C2 | gmm-full-K16-pca128 | 4 | 79.52 | 79.84 | 21.4 | 68 |

Part 1 vs leaky references (arc-cos 82.86, GMM 82.74): L1/arccos-ridge 75.31 (-7.55); L1/gmm-full-K16 73.86 (-8.88); L2/arccos-ridge 84.43 (+1.57); L2/gmm-full-K16 69.41 (-13.33).

Gate Stage 2 (variant C2, orders 0-4): final 79.21 ± 0.49, 95% CI [78.61, 79.82]; Δ TRACE 82.46 = -3.25 ± 0.60 (significant). Leak check passed for all five orders.

Leaky references for Part 1: arc-cos 82.86, GMM 82.74. TRACE reference 82.46. Gate: order-0 incremental final > 76.
