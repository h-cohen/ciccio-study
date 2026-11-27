# Spec x4_grabmyo — EMG-aware random-kernel features for GrabMyo (EXPLORATORY)

Evidence so far (offline, seed 0): MiniRocket+ridge 58.21; +ReLU lift M=20k 65.60; with identity input
norm instead of the TSCIL per-time-step LayerNorm 69.18. Hypothesis: gestures are encoded in the
relative amplitude / power across the 28 EMG channels; per-time-step LayerNorm over channels and
MiniRocket's channel summing wash this out. Target: TRACE 82.46, Offline CNN 87.73.

## Protocol
Same as x2/x3 (offline joint ridge, lambda on val, extended grid logspace(-3, 7, 21), seed 0, test for
reporting only). Input norm: identity for all probes below. Reuse src/x2_probe.py / src/x3_wide_lift.py
by import; new code src/x4_grabmyo.py only. Max 12 threads.

## Probes (all: GrabMyo; repeat the best on WISDM as a check)
- Q1 [x, |x|, env] channels (env = moving average of |x|, window 8) -> MiniRocket 10k -> ridge.
- Q2 Per-channel classic EMG features, data-free: per channel log(mean x^2), mean |x|, waveform length
  (sum |dx|), zero-crossing rate, log band power in 4 equal FFT bands. Concatenate with Q1 features.
- Q3 Channel covariance tangent features: per sample C = x x^T / L + 1e-6 I (28 x 28), matrix log,
  upper triangle (406 features). Concatenate with Q2's feature set.
- Q4 Best of Q1-Q3 (by VAL acc) -> standardize -> ReLU lift M=20000 -> ridge.
Standardization of every block uses all-fit-data statistics (offline probe); report d per probe.

## Output
results/raw_x4/...; experiments/reports/x4_report.md (<= 20 lines), updated after each probe:
dataset | probe | d | val acc | test acc | lambda (edge flag) | time.
