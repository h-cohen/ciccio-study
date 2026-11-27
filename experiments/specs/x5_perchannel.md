# Spec x5_perchannel — channel-identity-preserving MiniRocket (EXPLORATORY)

Hypothesis: multivariate MiniRocket sums random channel subsets inside each kernel, so a feature cannot
say *which* of GrabMyo's 28 electrodes fired. Gesture identity lives in the spatial activation pattern.
Fix: per-channel (univariate) MiniRocket, features concatenated over channels, so each feature is tied
to one electrode.

## Protocol
Same as x2-x4 (offline joint ridge, lambda on val, extended grid logspace(-3, 7, 21), seed 0, test for
reporting only). Identity input norm. Reuse earlier src/x*.py by import; new code src/x5_perchannel.py.
Max 16 threads.

## Probes
- R1 GrabMyo: univariate MiniRocket fitted per channel on that channel's fit data, n_kernels per channel
  = 840 (-> 28 x 840 = 23,520 features). Ridge (primal if d <= 25k).
- R2 GrabMyo: R1 on [x, env] per channel (env = moving average of |x|, window 8), 420 kernels each
  (-> 28 x 2 x 420 = 23,520).
- R3 best of R1/R2 (by VAL) -> standardize -> ReLU lift M=20000 -> ridge.
- R4 WISDM: R1 and R2 analogues (3 channels; 3,360 kernels per series so d ~ 10k / 20k), then lift if better.

## Output
results/raw_x5/...; experiments/reports/x5_report.md (<= 20 lines), updated after each probe:
dataset | probe | d | val acc | test acc | lambda (edge flag) | time.
