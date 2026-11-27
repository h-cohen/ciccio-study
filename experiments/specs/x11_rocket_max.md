# Spec x11_rocket_max — original ROCKET (PPV + MAX) on GrabMyo (EXPLORATORY, offline)

Hypothesis (user, 2026-11-26): MiniRocket's PPV-only pooling discards amplitude, which carries the GrabMyo
gesture signal (evidence: raw input > per-time-step LayerNorm by ~4 pt; envelope and covariance/power
features help; MultiRocket, also without MAX, does not help). Original ROCKET pools PPV and MAX, uses
random normal weights and random biases (fully data-free transform).

## Protocol
Offline, GrabMyo, seed 0, identity input norm, 80/10/10 split as before, lambda on val over
logspace(-6, 7, 27), test for reporting only. One process, 16 threads (aeon n_jobs=16; numba/BLAS 16).
Reuse src/x10b_fast.py / src/x4_grabmyo.py / src/x8*.py by import; new code src/x11_rocket.py.
aeon Rocket with normalise=False, n_kernels=10000 (-> 20,000 features: PPV + MAX per kernel).

## Runs (in order; append one line per run to experiments/reports/x11_report.md)
- K1 ROCKET on raw x, PPV+MAX, Head A (ridge, dual).
- K2 ablation: same transform, PPV columns only / MAX columns only, Head A.
- K3 ROCKET on [x, |x|, env] channels + x4 EMG/cov extras, Head A.
- K4 K3 features -> ReLU lift M=20000 -> ridge (Head B).
- K5 if K4 > 73.11 on VAL: K3 features -> lift M=40000, and MiniRocket 10k + ROCKET-MAX columns
  concatenated + extras -> lift 20000.
Baselines (same split): MiniRocket+extras Head A 65.83, lift20k 73.11; TRACE 82.46.

Report columns: run | features | d | head | val | test | lambda (edge) | time.
