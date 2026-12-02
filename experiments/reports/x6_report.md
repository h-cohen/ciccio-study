# x6_incremental — EnvCov-Lift under the n1_main class-incremental protocol (EXPLORATORY)
Spec: experiments/specs/x6_incremental.md. Stage A: orders 0-4, seed 0. MiniRocket 10k (task-0 fit) + classic EMG + cov-tangent -> task-0 standardisation -> Gaussian ReLU lift M=20000 -> exact recursive ridge; lambda on task-0 val (logspace(-3,7,21)), frozen. `*` = grid edge. 8 threads, 1 run at a time. C1 from results/agg/main.csv (25 runs); TRACE reported in [TRACE]; ORACLE lambda per run is in metrics.json.

| dataset | order | input norm | lambda | final acc | avg inc acc | forgetting |
|---|---|---|---|---|---|---|
| wisdm | 0 | tscil | 316.2 | 80.81 | 84.90 | 6.50 |
| wisdm | 1 | tscil | 1000 | 78.35 | 86.75 | 7.30 |
| wisdm | 2 | tscil | 3162 | 72.60 | 83.75 | 9.32 |
| wisdm | 3 | tscil | 100 | 81.55 | 88.29 | 7.87 |
| wisdm | 4 | tscil | 31.62 | 73.84 | 84.41 | 13.08 |
| grabmyo | 0 | identity | 1000 | 73.41 | 85.94 | 11.15 |
| grabmyo | 1 | identity | 1000 | 73.79 | 84.12 | 10.32 |
| grabmyo | 2 | identity | 3162 | 72.14 | 83.75 | 11.08 |
| grabmyo | 3 | tscil | 1000 | 65.96 | 76.75 | 13.83 |
| grabmyo | 4 | identity | 3162 | 73.25 | 83.67 | 12.50 |

| dataset | mean final acc | SD (orders) | C1 (n1_main) | TRACE |
|---|---|---|---|---|
| wisdm | 77.43 | 4.05 | 65.77 | 80.02 |
| grabmyo | 71.71 | 3.27 | 56.17 | 82.46 |
