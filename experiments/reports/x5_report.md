# x5_perchannel — channel-identity-preserving MiniRocket (EXPLORATORY)
Spec: experiments/specs/x5_perchannel.md. Seed 0. Identity input norm; per-channel univariate MiniRocket features concatenated over channels; offline joint ridge, extended grid logspace(-3,7,21); lambda on val, test reporting only. `*` = lambda on a grid edge. Threads: 16.
R1 840 kernels/channel; R2 420 per series on [x, env] (env: |x| moving average, window 8); R3/R4 ReLU lift M=20000 on the R1/R2 with better VAL acc.

| dataset | probe | d | val acc | test acc | lambda | time |
|---|---|---|---|---|---|---|
| grabmyo | R1 | 23520 | 60.74 | 61.84 | 3.162e+04 | 3054s |
| grabmyo | R2 | 23520 | 60.71 | 60.86 | 1e+05 | 1462s |

