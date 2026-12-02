# x10b_fast — GrabMyo offline, seed 0, identity norm, 16 threads (EXPLORATORY)
Config B1 = aeon MultiRocket (default, ~50k) | B2 = Hydra(n_kernels=8, n_groups=256); channels [x, |x|, env(w=8)] + x4 EMG/cov extras; standardized; lambda on val over logspace(-6,7,27); test reporting only.
Baseline to beat: 73.11 (x4 MiniRocket 10k, lift 20k). time = cumulative config wall time.

| config | head | d | val | test | lambda | time |
|---|---|---|---|---|---|---|
| B1 | A | 50358 | 65.23 | 64.79 | 3.162e+04 | 3830s |
| B1 | B | 20000 | 64.12 | 64.24 | 1e+04 | 5537s |
| B2 | A | 17014 | 56.58 | 55.27 | 3.162e+04 | 2591s |
| B2 | B | 20000 | 56.03 | 55.22 | 1e+05 | 4084s |
