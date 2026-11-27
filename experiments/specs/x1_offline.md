# Spec x1_offline — offline upper bound for random-kernel features + ridge (EXPLORATORY)

Not part of the pre-registered decision. Requested by the user on 2026-11-26.

## Question
Is the WISDM/GrabMyo gap (C1 65.8 / 56.2 vs TSCIL Offline CNN 85.83 / 87.73) due to the features
or to the incremental setup? Fit everything offline on all classes at once.

## Data
`src/tscil_data.py`, same per-sample input norm as n1_main, same 80/10/10 per-class dev split
(fit / early-stop / val) seeded by seed. Datasets: wisdm, grabmyo. Test used for reporting only.

## Feature sets (transform fitted on ALL fit data)
- F1 MiniRocket (aeon, n_kernels=10000, ~10k features) — same as C2's transform.
- F2 MultiRocket (aeon), feature count set to ~10k (pick n_kernels accordingly; report actual d).
- F3 Hydra (aeon HydraTransformer, defaults k=8, g=64; report actual d).
- F4 MultiRocket + Hydra (concatenate F2 and F3).
- F5 MiniRocket + Hydra (cheap extra, include if time allows).
Seeds: the transform random_state = seed.

## Head
Joint ridge on one-hot targets over all classes at once: standardize features on all fit data
(std < 1e-8 -> 1), add bias column, W = (G + lambda I)^-1 C, G and C from all fit data (float64).
Solve for all lambdas from one eigendecomposition of G (primal if d <= 25k; else dual/kernel form with
the n x n Gram matrix). Lambda chosen on the val split (all classes), ties to larger lambda.
Two grids, both reported: standard logspace(-3, 4, 15) and extended logspace(-3, 7, 21).
Flag when the chosen lambda sits on a grid edge.

## Replicates
Class order has no effect on an offline joint fit, so the 5 replicates are seeds 0..4 (dev split
and kernel randomness). Report mean +- SD over 5 seeds.

## Outputs
results/raw_x1/<dataset>_<feat>_s<seed>/metrics.json (test acc for both grids, chosen lambdas, d,
time); results/agg/x1_offline.csv; experiments/reports/x1_report.md with a table:
dataset | feature set | d | acc std-grid | acc ext-grid | lambda (ext) | C1 (from results/agg/main.csv) |
TSCIL Offline CNN (WISDM 85.83, GrabMyo 87.73, reported in TRACE).
Accuracy: plain test accuracy over all classes (offline: TSCIL A_T reduces to this up to class
balance; report both pooled and mean per-class-pair accuracy).

## Constraints
Shared CPU node with other sweeps running: at most 8 threads total. Do not modify src/ files used by
the running sweeps (put new code in src/x1_offline.py, tests in tests/test_x1.py). --dry-run first.
Sanity: F1 with the standard grid should land close to C2's final accuracy on these datasets
(WISDM 67.4); a big mismatch means a bug.
