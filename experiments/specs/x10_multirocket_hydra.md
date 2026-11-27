# Spec x10_multirocket_hydra — honest MultiRocket / Hydra with the x2-x9 fixes (EXPLORATORY)

User request (2026-11-26): a rocket-style recipe that beats TRACE on WISDM and GrabMyo; memory is not
a constraint for now. x1 handicapped MultiRocket (cut to ~10k features) and Hydra (default 5,120
features) and gave them none of the later fixes. Redo them properly.

## Feature extractors (aeon; report exact class names, versions and actual d)
- MR: MultiRocket at its DEFAULT configuration (n_kernels default -> ~50k features: 4 pooling operators
  on the raw and first-difference series). No feature cap.
- HY: Hydra with a larger budget: n_kernels=8, n_groups=128 and n_groups=256 (report d), on raw and
  first-difference series as in the Hydra paper's default (if aeon's transformer does this natively,
  use it; otherwise concatenate).
- MRH: MR + HY(best n_groups) concatenated (the MultiRocket-Hydra combination of Dempster et al.).
- Reference: MiniRocket 10k (x4/x9 baseline).

## Fixes applied (as in x2-x9)
- Input normalization: TSCIL per-sample norm vs identity, chosen on VAL accuracy per dataset.
- Extra channels: [x, |x|, env] (env = moving average of |x|, window 8) fed to the extractor, on/off by VAL.
- Data-free extras: per-channel classic EMG features + channel covariance log-map (x4 Q2+Q3).
- Head A: ridge directly on standardized features (dual solve offline).
- Head B: standardized features -> random ReLU lift M=20000 -> ridge. Also M=40000 for the best config.
- Lambda on val, grid logspace(-6, 7, 27).

## Stage 1: offline, seed 0 (fast signal). GrabMyo first, then WISDM.
Order: for each extractor (MR, HY128, HY256, MRH): norm x env variants with Head A (pick by VAL),
then the picked variant + EMG/cov extras with Heads A and B. Compare against MiniRocket baselines:
GrabMyo 73.11 (x4 Q4, lift 20k), WISDM offline 81.59 (x2 P6).

## Stage 2: incremental (only for configs beating the MiniRocket baseline offline on VAL)
x9 protocol: extractor fitted on task-0 fit data only (Hydra/ROCKET-type random parts are data-free),
standardization frozen at task 0, exact recursive ridge, lambda by per-task GCV, orders 0-4 seed 0.
Reuse src/x9_gcv.py by import.

## Code / output
New src/x10_mrh.py only (reuse earlier modules by import; do not modify existing files). Max 16 threads.
experiments/reports/x10_report.md (<= 30 lines), updated after each run: stage | dataset | extractor |
norm | env | extras | head | d | val | test | lambda (edge) | time. Test set for reporting only.
