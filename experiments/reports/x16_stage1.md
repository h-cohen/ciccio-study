# x16_rosa — Stage 1 (offline, seed 0)

Spec: `experiments/specs/x16_rosa.md`. Offline per-class 80/10/10 dev split (x1 split), GrabMyo then WISDM, seed 0. Features are cached raw F-R (ROCKET PPV-only on [x, |x|, env] + x4 Q3 covariance log-map) and F-M (MiniRocket, biases fitted on task-0 fit rows + covariance); scaling a = task-0 fit standardisation, b = data-free (PPV-0.5)/0.5 and covariance /sqrt(cov_dim); shared projection R ~ N(0, 1/p) seeded, z = R phi. Hyperparameters chosen on VAL only; test reported, never selected. MiB = atlas state k(p+pr+1) fp32 per class (plus ridge state for +R); R MiB = the p x d projection, regenerable from its seed. `*` marks the VAL-best config per dataset. Prune: anchor F-R/a/p512/k8/r8, then one factor at a time (k, r, p, scaling, features) plus one refinement pass of k, r, p at the selected feature/scaling.

Stage 0 (x14 ingredients, best VAL seen in the x14 logs): H1 class-subspace residual 65.61, H2 prototypes 71.23 (GrabMyo).

| sel | dataset | features | scaling | p | k | r | variant | val | test | MiB | R MiB | time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|  | grabmyo | F-M | a | 256 | 4 | 8 | ROSA | 47.60 | 47.07 | 0.56 | 10.16 | 13s |
|  | grabmyo | F-M | a | 256 | 8 | 8 | ROSA | 51.93 | 52.49 | 1.13 | 10.16 | 43s |
|  | grabmyo | F-M | a | 256 | 8 | 8 | +R(a=0.25) | 52.48 | 51.92 | 1.39 | 10.16 | 33s |
|  | grabmyo | F-M | a | 256 | 8 | 8 | FB1(T=0.25) | 54.46 | 53.29 | 1.13 | 10.16 | 52s |
|  | grabmyo | F-M | a | 256 | 8 | 8 | FB2(h=16.9) | 42.21 | 44.02 | 1.13 | 10.16 | 56s |
|  | grabmyo | F-M | a | 256 | 16 | 4 | ROSA | 52.37 | 53.29 | 1.25 | 10.16 | 104s |
|  | grabmyo | F-M | a | 256 | 16 | 8 | ROSA | 54.32 | 53.53 | 2.25 | 10.16 | 22s |
|  | grabmyo | F-M | a | 256 | 16 | 16 | ROSA | 50.63 | 50.02 | 4.25 | 10.16 | 109s |
|  | grabmyo | F-M | a | 256 | 16 | 32 | ROSA | 42.51 | 41.93 | 8.25 | 10.16 | 52s |
|  | grabmyo | F-M | a | 256 | 32 | 8 | ROSA | 52.31 | 52.16 | 4.50 | 10.16 | 32s |
|  | grabmyo | F-M | a | 512 | 16 | 8 | ROSA | 56.25 | 56.31 | 4.50 | 20.32 | 68s |
|  | grabmyo | F-M | a | 512 | 16 | 8 | +R(a=0.5) | 56.19 | 56.70 | 5.54 | 20.32 | 519s |
| * | grabmyo | F-M | a | 512 | 16 | 8 | FB1(T=0.1) | 56.91 | 57.87 | 4.50 | 20.32 | 221s |
|  | grabmyo | F-M | a | 512 | 16 | 8 | FB2(h=16.5) | 51.79 | 52.38 | 4.50 | 20.32 | 199s |
|  | grabmyo | F-M | a | 1024 | 16 | 8 | ROSA | 55.86 | 56.59 | 9.00 | 40.63 | 119s |
|  | grabmyo | F-M | b | 256 | 8 | 8 | ROSA | 50.83 | 51.07 | 1.13 | 10.16 | 49s |
|  | grabmyo | F-R | a | 256 | 8 | 8 | ROSA | 17.24 | 16.76 | 1.13 | 10.16 | 40s |
|  | grabmyo | F-R | a | 512 | 4 | 8 | ROSA | 14.51 | 14.14 | 1.13 | 20.32 | 598s |
|  | grabmyo | F-R | a | 512 | 8 | 4 | ROSA | 12.83 | 13.06 | 1.25 | 20.32 | 56s |
|  | grabmyo | F-R | a | 512 | 8 | 8 | ROSA | 15.72 | 15.47 | 2.25 | 20.32 | 52s |
|  | grabmyo | F-R | a | 512 | 8 | 16 | ROSA | 15.25 | 14.83 | 4.25 | 20.32 | 57s |
|  | grabmyo | F-R | a | 512 | 8 | 32 | ROSA | 14.62 | 14.24 | 8.25 | 20.32 | 84s |
|  | grabmyo | F-R | a | 512 | 16 | 8 | ROSA | 13.38 | 13.51 | 4.50 | 20.32 | 724s |
|  | grabmyo | F-R | a | 512 | 32 | 8 | ROSA | 15.53 | 15.27 | 9.00 | 20.32 | 149s |
|  | grabmyo | F-R | a | 1024 | 8 | 8 | ROSA | 13.16 | 13.57 | 4.50 | 40.65 | 131s |
|  | grabmyo | F-R | b | 256 | 8 | 8 | ROSA | 45.73 | 45.17 | 1.13 | 10.16 | 36s |
|  | wisdm | F-M | a | 1024 | 16 | 8 | ROSA | 55.57 | 60.16 | 10.13 | 39.07 | 45s |
|  | wisdm | F-M | b | 256 | 16 | 8 | ROSA | 54.80 | 57.74 | 2.53 | 9.77 | 9s |
|  | wisdm | F-M | b | 512 | 16 | 8 | ROSA | 56.88 | 59.57 | 5.06 | 19.54 | 15s |
|  | wisdm | F-M | b | 1024 | 4 | 8 | ROSA | 47.93 | 48.48 | 2.53 | 39.07 | 152s |
|  | wisdm | F-M | b | 1024 | 8 | 8 | ROSA | 54.91 | 57.62 | 5.06 | 39.07 | 150s |
|  | wisdm | F-M | b | 1024 | 16 | 4 | ROSA | 51.26 | 53.56 | 5.63 | 39.07 | 21s |
|  | wisdm | F-M | b | 1024 | 16 | 8 | ROSA | 57.64 | 60.51 | 10.13 | 39.07 | 71s |
| * | wisdm | F-M | b | 1024 | 16 | 8 | +R(a=0.5) | 65.17 | 66.91 | 14.20 | 39.07 | 30s |
|  | wisdm | F-M | b | 1024 | 16 | 8 | FB1(T=0.25) | 59.06 | 61.68 | 10.13 | 39.07 | 26s |
|  | wisdm | F-M | b | 1024 | 16 | 8 | FB2(h=1.85) | 44.54 | 46.85 | 10.13 | 39.07 | 11s |
|  | wisdm | F-M | b | 1024 | 16 | 16 | ROSA | 57.26 | 59.95 | 19.13 | 39.07 | 23s |
|  | wisdm | F-M | b | 1024 | 16 | 32 | ROSA | 50.60 | 51.75 | 37.13 | 39.07 | 25s |
|  | wisdm | F-M | b | 1024 | 32 | 8 | ROSA | 55.02 | 55.76 | 20.25 | 39.07 | 52s |
|  | wisdm | F-R | a | 256 | 16 | 8 | ROSA | 37.39 | 38.68 | 2.53 | 9.77 | 11s |
|  | wisdm | F-R | a | 512 | 4 | 8 | ROSA | 28.38 | 28.32 | 1.27 | 19.54 | 49s |
|  | wisdm | F-R | a | 512 | 8 | 8 | ROSA | 36.95 | 37.73 | 2.53 | 19.54 | 27s |
|  | wisdm | F-R | a | 512 | 16 | 4 | ROSA | 34.50 | 34.63 | 2.81 | 19.54 | 28s |
|  | wisdm | F-R | a | 512 | 16 | 8 | ROSA | 37.77 | 39.44 | 5.06 | 19.54 | 44s |
|  | wisdm | F-R | a | 512 | 16 | 16 | ROSA | 37.55 | 41.14 | 9.56 | 19.54 | 27s |
|  | wisdm | F-R | a | 512 | 16 | 32 | ROSA | 35.21 | 37.81 | 18.56 | 19.54 | 35s |
|  | wisdm | F-R | a | 512 | 32 | 8 | ROSA | 34.88 | 36.94 | 10.13 | 19.54 | 42s |
|  | wisdm | F-R | a | 1024 | 16 | 8 | ROSA | 43.72 | 43.30 | 10.13 | 39.09 | 74s |
|  | wisdm | F-R | b | 1024 | 16 | 8 | ROSA | 29.26 | 29.66 | 10.13 | 39.09 | 119s |

VAL-selected (grabmyo): FB1(T=0.1), features F-M, scaling a, p=512, k=16, r=8 -> val 56.91, test 57.87, retained 4.50 MiB (+R 20.32 MiB).
VAL-selected (wisdm): +R(a=0.5), features F-M, scaling b, p=1024, k=16, r=8 -> val 65.17, test 66.91, retained 14.20 MiB (+R 39.07 MiB).

Stage 2 trigger (spec: GrabMyo test > 76 or WISDM test > 81.6 at the VAL-selected config): grabmyo test 57.87 <= 76; wisdm test 66.91 <= 81.6 -> trigger NOT met

Notes: F-R with scaling (a) is far below scaling (b) on GrabMyo: standardising the ROCKET PPV block with task-0 statistics amplifies its near-degenerate / skewed columns (384 zero-variance columns on the task-0 fit rows), which gives heavy-tailed z; the data-free scaling (b) avoids it. MiniRocket (F-M) has no such degenerate columns and works with both scalings. Fitting is per class and order-free (tests/test_x16.py); Stage 2 was not started.

