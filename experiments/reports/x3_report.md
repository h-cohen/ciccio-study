# x3_wide_lift — wider random ReLU lift (EXPLORATORY)
Spec: experiments/specs/x3_wide_lift.md. Seed 0. MiniRocket 10k -> fixed Gaussian R (N(0,1/d)) -> ReLU -> joint ridge, offline fit.
Extended grid logspace(-3,7,21); lambda on val, test reporting only. `*` = lambda on a grid edge. Threads: 16.

| dataset | input norm | M | val acc | test acc | lambda | time | primal G MiB fp32 |
|---|---|---|---|---|---|---|---|
| grabmyo | tscil | 20000 | 64.73 | 65.60 | 3.162e+04 | 1021s | 1526 |
| grabmyo | identity | 20000 | 69.38 | 69.18 | 3162 | 975s | 1526 |
| wisdm | tscil | 40000 | 79.04 | 80.04 | 316.2 | 546s | 6104 |
| wisdm | tscil | 80000 | 81.50 | 81.49 | 1000 | 1019s | 24414 |
| grabmyo | identity | 40000 | 71.78 | 71.31 | 1e+04 | 4206s | 6104 |

Step 4 uses input norm `identity` (better val acc of steps 1-2).
WISDM's TSCIL input norm is identity. Primal Gram = M x M float32 (bias column adds < 1 MiB).
