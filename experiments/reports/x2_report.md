# x2_probe — fast-signal probes (EXPLORATORY)
Spec: experiments/specs/x2_probe.md. Seed 0. Offline joint ridge, extended grid logspace(-3,7,21); lambda on val, test reporting only. `*` = lambda on a grid edge.
Threads: 8. d = feature dim before bias. Data: TSCIL dev split (fit/val), held-out test.

| dataset | probe | d | val acc | test acc | lambda | time |
|---|---|---|---|---|---|---|
| wisdm | P0 baseline (x1 F1) | 9996 | 69.81 | 70.55 | 100 | 426s |
| wisdm | P1 lift M=10000 | 10000 | 73.42 | 74.79 | 316.2 | 348s |
| wisdm | P1 lift M=20000 | 20000 | 76.47 | 77.45 | 1000 | 1516s |
| wisdm | P3a identity | 9996 | 69.81 | 70.55 | 100 | 514s |
| wisdm | P3b z-score | 9996 | 68.72 | 70.70 | 100 | 266s |
| wisdm | P4 envelope | 9996 | 77.67 | 79.94 | 100 | 281s |
| wisdm | P2 diff | 9996 | 68.18 | 70.60 | 100 | 208s |
| wisdm | P5 bank 30k | 29988 | 72.82 | 73.87 | 316.2 | 694s |
| wisdm | P6 P4 + P1 M=20000 | 29996 | 81.11 | 81.59 | 316.2 | 714s |
| grabmyo | P0 baseline (x1 F1) | 9996 | 57.49 | 58.21 | 3.162e+04 | 349s |
| grabmyo | P1 lift M=10000 | 10000 | 62.22 | 63.40 | 1e+04 | 402s |
| grabmyo | P1 lift M=20000 | 20000 | 64.73 | 65.60 | 3.162e+04 | 1511s |
| grabmyo | P3a identity | 9996 | 62.67 | 62.49 | 1e+04 | 625s |
| grabmyo | P3b z-score | 9996 | 62.69 | 62.16 | 3162 | 492s |

Standard-grid test accuracy is in each run's metrics.json (acc_std). Test acc is pooled over all classes.
Sanity: wisdm P0 = 70.55 vs x1 F1 seed-0 70.55 (differs only by ext-grid lambda choice).
