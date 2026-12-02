# x4_grabmyo — EMG-aware random-kernel features (EXPLORATORY)
Spec: experiments/specs/x4_grabmyo.md. Seed 0. Identity input norm; offline joint ridge, extended grid logspace(-3,7,21); lambda on val, test reporting only. `*` = lambda on a grid edge. Threads: 12.
Q2/Q3 add per-channel classic EMG features / covariance tangent features to Q1; Q4 lifts the best Q1-Q3 set (by VAL acc) with a ReLU M=20000.

| dataset | probe | d | val acc | test acc | lambda | time |
|---|---|---|---|---|---|---|
| grabmyo | Q1 | 9996 | 62.58 | 63.80 | 3162 | 533s |
| grabmyo | Q2 | 10220 | 62.97 | 63.81 | 1e+04 | 321s |
| grabmyo | Q3 | 10626 | 66.16 | 65.83 | 1e+04 | 320s |
| grabmyo | Q4 lift M=20000 on Q3 | 20000 | 72.77 | 73.11 | 1e+04 | 1224s |
| wisdm | Q1 | 9996 | 77.67 | 79.94 | 100 | 354s |
| wisdm | Q2 | 10020 | 77.67 | 80.35 | 100 | 182s |
| wisdm | Q3 | 10026 | 77.73 | 80.29 | 100 | 188s |
| wisdm | Q4 lift M=20000 on Q3 | 20000 | 80.19 | 81.23 | 1000 | 1111s |

WISDM repeats the best GrabMyo probe; Q4 there re-selects its base on WISDM val.
