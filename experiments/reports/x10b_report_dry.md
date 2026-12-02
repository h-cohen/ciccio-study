# x10b_fast — GrabMyo offline, seed 0, identity norm, 16 threads (EXPLORATORY)
Config B1 = aeon MultiRocket (default, ~50k) | B2 = Hydra(n_kernels=8, n_groups=256); channels [x, |x|, env(w=8)] + x4 EMG/cov extras; standardized; lambda on val over logspace(-6,7,27); test reporting only.
Baseline to beat: 73.11 (x4 MiniRocket 10k, lift 20k). time = cumulative config wall time.

| config | head | d | val | test | lambda | time |
|---|---|---|---|---|---|---|
| B1 | A | 1974 | 35.00 | 38.50 | 1000 | 13s |
| B1 | B | 400 | 25.50 | 30.25 | 1000 | 14s |
| B2 | A | 758 | 35.50 | 35.00 | 3162 | 3s |
| B2 | B | 400 | 28.50 | 27.25 | 3162 | 4s |
