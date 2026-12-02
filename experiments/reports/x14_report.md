# x14_nonlinear_heads — exemplar-free nonlinear per-class heads (seed 0, 80/10/10; hyper on VAL; test reporting only).
| head | dataset | features | P | hyper | val | test | mem MiB | time |
|---|---|---|---|---|---|---|---|---|
| H1-r64 | grabmyo | x4q3 | pca512 | r=64 | 65.61 | 65.12 | 23 | 114s |
| H1k-r64 | grabmyo | x4q3 | pca512 | r=64 | 72.00 | 72.59 | 45 | 56s |
| H2-mahal-k64 | grabmyo | x4q3 | pca128 | variant=mahal, k=64 | 71.23 | 71.63 | 6 | 38s |
| H3-diag-K16 | grabmyo | x4q3 | pca256 | cov=diag, K=16, max_iter=15 | 62.83 | 64.28 | 11 | 22s |
| H3-full-K16 | grabmyo | x4q3 | pca128 | cov=full, K=16, max_iter=10 | 83.12 | 82.74 | 21 | 33s |
| QDA | grabmyo | x4q3 | pca256 | variant=qda | 64.73 | 65.80 | 14 | 55s |
| LDA | grabmyo | x4q3 | pca512 | variant=lda | 60.66 | 61.42 | 37 | 92s |
| H5-fuse | grabmyo | x4q3 | pca128 | base=H3-full-K16, w=0.9, lambda=1000.0 | 86.32 | 86.25 | 1547 | 21s |
| H1-r32 | grabmyo | x4q3 | rnd512 | r=32 | 60.05 | 59.29 | 22 | 6s |
| H1k-r32 | grabmyo | x4q3 | rnd512 | r=32 | 63.77 | 63.10 | 37 | 43s |
| H2-euclid-k64 | grabmyo | x4q3 | rnd512 | variant=euclid, k=64 | 63.16 | 62.80 | 23 | 14s |
| H3-full-K16 | grabmyo | x4q3 | rnd512 | cov=full, K=16, max_iter=10 | 67.32 | 67.03 | 277 | 18s |
| H3-full-K16 | grabmyo | x13base | pca128 | cov=full, K=16, max_iter=10 | 84.00 | 82.76 | 26 | 35s |
| H5-fuse | grabmyo | x13base | pca128 | base=H3-full-K16, w=0.9, lambda=1000.0 | 87.17 | 86.63 | 1552 | 20s |
| H1k-r32 | grabmyo | x13base | rnd512 | r=32 | 63.63 | 63.51 | 55 | 56s |
| H3-full-K16 | grabmyo | x13base | pca128 | cov=full, K=16, max_iter=10, orders0-4, avgInc=89.3 | 83.55 | 82.94±0.40 | 26 | 18s |
| H3-full-K16 | grabmyo | x13base | rnd256 | cov=full, K=16, max_iter=10, orders0-4, avgInc=73.3 | 60.97 | 60.59±0.27 | 84 | 19s |
| H1-r64 | wisdm | x4q3 | pca512 | r=64 | 63.48 | 64.86 | 22 | 6s |
| H1k-r64 | wisdm | x4q3 | pca512 | r=64 | 63.54 | 64.02 | 46 | 27s |
| H2-mahal-k64 | wisdm | x4q3 | pca512 | variant=mahal, k=64 | 55.13 | 57.60 | 23 | 8s |
| H3-full-K16 | wisdm | x4q3 | pca512 | cov=full, K=16, max_iter=10 | 62.50 | 65.98 | 308 | 21s |
| H1-r64 | wisdm | x4q3 | rnd512 | r=64 | 74.18 | 75.80 | 22 | 36s |
| H1k-r64 | wisdm | x4q3 | rnd512 | r=64 | 73.20 | 74.63 | 46 | 38s |
| H2-mahal-k64 | wisdm | x4q3 | rnd512 | variant=mahal, k=64 | 63.65 | 66.33 | 23 | 10s |
| H3-full-K16 | wisdm | x4q3 | rnd512 | cov=full, K=16, max_iter=10 | 71.56 | 74.33 | 308 | 12s |
| QDA | wisdm | x4q3 | rnd512 | variant=qda | 70.36 | 72.96 | 38 | 11s |
| H5-fuse | wisdm | x4q3 | rnd512 | base=H1-r64, w=1.0, lambda=1e-06 | 74.18 | 75.80 | 1548 | 20s |
| H1-r64 | wisdm | x4q3 | pca512 | r=64, orders0-4, avgInc=78.6 | 68.37 | 68.58±0.84 | 22 | 41s |
| H1-r64 | wisdm | x4q3 | rnd512 | r=64, orders0-4, avgInc=81.4 | 71.21 | 72.56±2.28 | 22 | 9s |
| H1k-r64 | wisdm | x13base | pca512 | r=64 | 63.05 | 63.81 | 65 | 34s |
| H1-r64 | wisdm | x13base | rnd512 | r=64 | 73.80 | 75.75 | 41 | 30s |
| H5-fuse | wisdm | x13base | rnd512 | base=H1-r64, w=0.9, lambda=316.2277660168379 | 74.67 | 75.95 | 1567 | 20s |
Bars: GrabMyo 73.11 lift20k (TRACE 82.46); WISDM 81.59 offline / 80.76 incremental (TRACE 80.02).
H1/H1k: per-class mean + top-r PCA residual; H2: k-means prototypes (euclid/cosine/Mahalanobis); H3: GMM diag/LW-full; H4: x13 N5 QDA/LDA; H5: fusion with ridge-lift-20k (w,lambda on VAL).
mem = fp32 retained state (projection + per-class statistics); full val grid and timings in results/raw_x14/*/grid.jsonl.
Features: x4q3 = x4 Q3 MiniRocket+extras; x13base = x13 N1 base ppv+max (best VAL pooling). P = PCA on task-0 fit rows or data-free Gaussian projection. Incremental: 2 classes/task, orders 0-4.
