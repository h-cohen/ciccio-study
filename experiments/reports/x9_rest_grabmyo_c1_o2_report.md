# x9_gcv — exemplar-free lambda re-selection by exact GCV (EXPLORATORY)
Spec: experiments/specs/x9_gcv.md. Protocol and features identical to x6 (EnvCov-Lift: MiniRocket 10k + classic EMG + cov-tangent -> task-0 standardisation -> Gaussian ReLU lift M=20000 -> exact recursive ridge); `lift` re-chooses lambda after every task by GCV from the fit sufficient statistics only (logspace(-3,7,41), no val/test). `c1` = n1_main C1 MiniRocket head with the same GCV schedule (informational). Seed 0, orders 0-4, 8 threads, 1 run at a time.

| dataset | method | order | per-task lambdas | final acc | avg inc acc | forgetting |
|---|---|---|---|---|---|---|
| wisdm | lift | 0 | 0.01, 17.78, 177.8, 316.2, 562.3, 562.3, 1000, 1000, 1000 | 79.56 | 84.67 | 7.16 |
| wisdm | lift | 1 | 562.3, 100, 31.62, 17.78, 56.23, 177.8, 177.8, 177.8, 316.2 | 81.67 | 89.43 | 7.28 |
| wisdm | lift | 2 | 0.001, 177.8, 100, 100, 100, 177.8, 177.8, 316.2, 316.2 | 81.19 | 89.70 | 7.56 |
| wisdm | lift | 3 | 0.01, 10, 0.001, 0.001, 177.8, 177.8, 316.2, 316.2, 316.2 | 81.03 | 87.75 | 7.95 |
| wisdm | lift | 4 | 0.001, 0.03162, 100, 177.8, 316.2, 562.3, 562.3, 562.3, 1000 | 80.33 | 87.33 | 8.10 |
| wisdm | c1 | 0 | 0.005623, 177.8, 316.2, 562.3, 562.3, 1000, 1000, 1000, 1000 | 68.69 | 76.62 | 13.73 |
| wisdm | c1 | 1 | 100, 31.62, 177.8, 177.8, 316.2, 562.3, 562.3, 562.3, 562.3 | 70.16 | 81.88 | 11.29 |
| wisdm | c1 | 2 | 0.001, 100, 177.8, 177.8, 316.2, 316.2, 316.2, 562.3, 562.3 | 70.55 | 83.72 | 11.95 |
| wisdm | c1 | 3 | 0.005623, 100, 0.001, 0.001, 316.2, 562.3, 562.3, 562.3, 562.3 | 71.48 | 77.97 | 10.89 |
| wisdm | c1 | 4 | 0.003162, 177.8, 316.2, 562.3, 562.3, 1000, 1000, 1000, 1000 | 70.02 | 80.80 | 13.40 |
| grabmyo | lift | 0 | 562.3, 1778, 1778, 3162, 3162, 3162, 3162, 5623 | 72.45 | 85.52 | 11.47 |
| grabmyo | lift | 1 | 562.3, 1778, 1778, 3162, 3162, 3162, 5623, 5623 | 72.55 | 83.64 | 10.95 |
| grabmyo | lift | 2 | 562.3, 1000, 3162, 3162, 3162, 3162, 3162, 3162 | 72.14 | 83.87 | 11.25 |
| grabmyo | lift | 3 | 1000, 3162, 5623, 5623, 5623, 1e+04, 1e+04, 1e+04 | 67.15 | 77.80 | 13.94 |
| grabmyo | lift | 4 | 562.3, 1778, 3162, 3162, 3162, 3162, 5623, 5623 | 72.27 | 83.57 | 13.45 |
| grabmyo | c1 | 0 | 177.8, 1778, 3162, 3162, 5623, 1e+04, 1e+04, 1.778e+04 | 57.42 | 74.36 | 15.55 |
| grabmyo | c1 | 1 | 177.8, 1778, 3162, 5623, 1e+04, 1.778e+04, 1.778e+04, 1.778e+04 | 57.31 | 71.17 | 16.39 |
| grabmyo | c1 | 2 | 56.23, 1000, 3162, 5623, 1e+04, 1e+04, 1.778e+04, 1.778e+04 | 57.31 | 72.89 | 16.65 |
| grabmyo | c1 | 3 | 100, 1778, 3162, 5623, 1e+04, 1e+04, 1.778e+04, 1.778e+04 | 57.59 | 70.50 | 18.67 |

| dataset | method | mean final acc | SD (orders) | x6 | C1 (n1_main) | TRACE |
|---|---|---|---|---|---|---|
| wisdm | lift | 80.76 | 0.82 | 77.43 (n=5) | 65.77 | 80.02 |
| wisdm | c1 | 70.18 | 1.01 | 77.43 (n=5) | 65.77 | 80.02 |
| grabmyo | lift | 71.31 | 2.33 | 71.71 (n=5) | 56.17 | 82.46 |
| grabmyo | c1 | 57.41 | 0.13 | 71.71 (n=5) | 56.17 | 82.46 |

x6 = mean over finished raw_x6 runs (seed 0, orders 0-4) at report time; C1 from results/agg/main.csv (25 runs); TRACE = reported in [TRACE]. Test set used for reporting only; ORACLE lambda (x6 grid, val of all tasks under the final head) is in metrics.json.
