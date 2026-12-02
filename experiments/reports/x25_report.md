# x25_wisdm — Stage 1 (exploration): high-capacity exact ridge on WISDM

Spec: `experiments/specs/x25_wisdm.md`. Stage 1 (seed 0, exploratory) tables below; Stage 2 rows (other seeds, separate pre-registration) are listed separately at the end and never enter a Stage-1 mean. WISDM, TSCIL protocol (class order `RandomState(1234+o)`, 2 classes/task, 9 tasks, per-task stratified 80/10/10 split, test reporting only). Bars: TRACE 80.02; x9 lift (x6 features, M=20k, exact GCV) 79.56 at order 0; x13's leaky 86.29 (MiniRocket fitted on all classes) is not comparable.

Features (MiniRocket parameters and the standardiser fitted on the **task-0 fit rows only**; input norm = TSCIL = identity for WISDM):
- F1 = x9 recipe: MiniRocket 10k PPV (task-0 biases) + classic EMG + covariance-tangent features, d = 10 026.
- F2 = F1 + MPV pooled at the same task-0 biases, d = 20 022.
- F3 = F1 + bias-free MPV0 (x22 K1: threshold 0, one column per (kernel, dilation) at the same dilations/channel combinations), d = 11 538.

Heads: exact recursive ridge on a fixed seeded ReLU lift, per-task exact GCV lambda (x9 formulas, logspace(-3,7,41)); H1 = one 20k lift, H2K4 / H2K8 = 4 / 8 independent 20k lifts with their own lambda and averaged logits, H3 = one 40k lift. Exemplar free; no SGD, no backprop, no optimizer.

## All runs

| feature | head | order | A_T | avg inc | forget | MiB | time s |
|---|---|---|---|---|---|---|---|
| F1 | H1 | 0 | 79.62 | 84.66 | 7.15 | 1526 | 54 |
| F1 | H2K4 | 0 | 81.11 | 85.77 | 6.81 | 6104 | 207 |
| F1 | H2K8 | 0 | 81.11 | 85.97 | 7.31 | 12208 | 402 |
| F1 | H3 | 0 | 81.73 | 86.07 | 6.18 | 6104 | 126 |
| F2 | H1 | 0 | 80.67 | 85.40 | 6.48 | 1526 | 64 |
| F2 | H2K4 | 0 | 82.53 | 86.93 | 6.18 | 6104 | 229 |
| F2 | H2K8 | 0 | 82.77 | 87.10 | 6.23 | 12208 | 443 |
| F2 | H2K8 | 1 | 84.09 | 90.60 | 6.02 | 12208 | 466 |
| F2 | H2K8 | 2 | 83.15 | 91.27 | 7.13 | 12208 | 515 |
| F2 | H2K8 | 3 | 82.81 | 89.58 | 7.92 | 12208 | 505 |
| F2 | H2K8 | 4 | 83.40 | 89.24 | 6.82 | 12208 | 569 |
| F2 | H3 | 0 | 82.57 | 86.76 | 6.29 | 6104 | 138 |
| F2 | H3 | 1 | 84.34 | 90.63 | 6.10 | 6104 | 143 |
| F2 | H3 | 2 | 85.00 | 91.50 | 6.00 | 6104 | 193 |
| F2 | H3 | 3 | 84.04 | 89.92 | 7.02 | 6104 | 253 |
| F2 | H3 | 4 | 81.95 | 88.16 | 7.11 | 6104 | 141 |
| F3 | H1 | 0 | 79.97 | 85.16 | 7.35 | 1526 | 57 |
| F3 | H2K4 | 0 | 81.32 | 86.42 | 7.24 | 6104 | 208 |
| F3 | H2K8 | 0 | 81.47 | 86.61 | 7.25 | 12208 | 404 |
| F3 | H3 | 0 | 82.23 | 86.30 | 5.96 | 6104 | 129 |

## Order-0 ranking (Stage 1 selection, seed 0)

| rank | feature | head | A_T (order 0) | avg inc | forget |
|---|---|---|---|---|---|
| 1 | F2 | H2K8 | 82.77 | 87.10 | 6.23 |
| 2 | F2 | H3 | 82.57 | 86.76 | 6.29 |
| 3 | F2 | H2K4 | 82.53 | 86.93 | 6.18 |
| 4 | F3 | H3 | 82.23 | 86.30 | 5.96 |
| 5 | F1 | H3 | 81.73 | 86.07 | 6.18 |
| 6 | F3 | H2K8 | 81.47 | 86.61 | 7.25 |
| 7 | F3 | H2K4 | 81.32 | 86.42 | 7.24 |
| 8 | F1 | H2K4 | 81.11 | 85.77 | 6.81 |
| 9 | F1 | H2K8 | 81.11 | 85.97 | 7.31 |
| 10 | F2 | H1 | 80.67 | 85.40 | 6.48 |
| 11 | F3 | H1 | 79.97 | 85.16 | 7.35 |
| 12 | F1 | H1 | 79.62 | 84.66 | 7.15 |

Top two by order-0 A_T: **F2 + H2K8** (82.77) and **F2 + H3** (82.57); these go to orders 1-4.

## Per-config mean over orders (Stage 1)

| feature | head | orders run | mean A_T | SD | mean inc | mean forget | MiB |
|---|---|---|---|---|---|---|---|
| F1 | H1 | 0 | 79.62 | nan | 84.66 | 7.15 | 1526 |
| F1 | H2K4 | 0 | 81.11 | nan | 85.77 | 6.81 | 6104 |
| F1 | H2K8 | 0 | 81.11 | nan | 85.97 | 7.31 | 12208 |
| F1 | H3 | 0 | 81.73 | nan | 86.07 | 6.18 | 6104 |
| F2 | H1 | 0 | 80.67 | nan | 85.40 | 6.48 | 1526 |
| F2 | H2K4 | 0 | 82.53 | nan | 86.93 | 6.18 | 6104 |
| F2 | H2K8 | 0,1,2,3,4 | 83.24 | 0.54 | 89.56 | 6.82 | 12208 |
| F2 | H3 | 0,1,2,3,4 | 83.58 | 1.27 | 89.40 | 6.50 | 6104 |
| F3 | H1 | 0 | 79.97 | nan | 85.16 | 7.35 | 1526 |
| F3 | H2K4 | 0 | 81.32 | nan | 86.42 | 7.24 | 6104 |
| F3 | H2K8 | 0 | 81.47 | nan | 86.61 | 7.25 | 12208 |
| F3 | H3 | 0 | 82.23 | nan | 86.30 | 5.96 | 6104 |

Mean over orders 0-4 (all five orders present):

| feature | head | mean A_T (orders 0-4) | SD | vs TRACE 80.02 |
|---|---|---|---|---|
| F2 | H2K8 | 83.24 | 0.54 | +3.22 |
| F2 | H3 | 83.58 | 1.27 | +3.56 |

Stage 1 outcome (exploration only): over orders 0-4 the best mean A_T is **F2 + H3** at 83.58 (SD 1.27, 6104 MiB), ahead of F2 + H2K8 at 83.24 (SD 0.54, 12208 MiB). Order 0 alone ranks F2 + H2K8 first (82.77) and F2 + H3 second (82.57), which is why those two got orders 1-4. A configuration must be frozen in PREREG_N3_WISDM.md before Stage 2; this report freezes nothing.

Per-task GCV lambda of the final task, per member (logspace(-3,7,41) grid):

| feature | head | order | lambda (task 9) |
|---|---|---|---|
| F2 | H3 | 0 | 1000 |
| F2 | H3 | 1 | 316.228 |
| F2 | H3 | 2 | 316.228 |
| F2 | H3 | 3 | 316.228 |
| F2 | H3 | 4 | 1000 |
| F2 | H2K8 | 0 | 562.341 (identical for all 8 members) |
| F2 | H2K8 | 1 | 177.828 (identical for all 8 members) |
| F2 | H2K8 | 2 | 316.228 (identical for all 8 members) |
| F2 | H2K8 | 3 | 316.228 (identical for all 8 members) |
| F2 | H2K8 | 4 | 562.341 (identical for all 8 members) |

## Stage 2 rows (other seeds; separate pre-registration)

Produced by the pre-registered confirmatory runs (not part of the Stage-1 selection, no Stage-1 mean includes them).

| feature | head | seed | orders run | mean A_T | SD | A_T per order |
|---|---|---|---|---|---|---|
| F2 | H3 | 1 | 0,1,2,3,4 | 83.53 | 1.40 | o0 82.51, o1 84.61, o2 84.73, o3 84.21, o4 81.59 |
| F2 | H3 | 2 | 0,1,2,3,4 | 83.32 | 1.49 | o0 82.15, o1 85.13, o2 84.12, o3 83.76, o4 81.46 |
| F2 | H3 | 3 | 0,1,2,3,4 | 83.48 | 1.59 | o0 82.42, o1 84.87, o2 84.69, o3 84.20, o4 81.24 |
| F2 | H3 | 4 | 0,1,2,3,4 | 83.50 | 1.50 | o0 81.92, o1 85.32, o2 83.95, o3 84.31, o4 81.99 |

MiB = retained head state `K (M+1)^2 * 4` bytes (fp32 Gram per member, the incremental-deployment state); the lift projection matrices are reported separately in metrics.json (`memory_mib.projections`) and are not counted here. Peak VRAM per run is in metrics.json (`peak_vram_mib`; max over these runs 9255 MiB). Time = total wall clock of the run (feature cache hit + head).

## Numerics and validity

- Every fitted statistic uses task-0 fit rows only: the aeon MiniRocket parameters (channel combinations, dilations, quantile biases) and the per-feature standardiser; F1's classic/covariance blocks and F3's MPV0 have no fitted state. `tests/test_x25.py` spies on `fit_params` and rebuilds the blocks with all non-task-0-fit rows corrupted; parameters, task-0 standardiser and task-0 feature rows stay bit-identical.
- GCV is exact and uses fit statistics only (spectrum of the lifted Gram, no val/test). The per-task solution is the joint ridge on all rows seen so far at the selected lambda, so no lambda schedule can introduce forgetting: `tests/test_x25.py` checks the per-task recursion against the joint float64 solve (1e-12 relative) and the production fp32 Gram against it (<= 1e-5; measured 1.2e-6 on the toy problem, 5e-6 against a direct float64 solve on a 3k x 4k synthetic lift).
- Implementation route: the cumulative fit-row count (14 542) stays below d' = M+1, so GCV and the weights are computed from the dual Gram `Phi Phi^T` (float32 on GPU, float32 eigensolve, float64 weights) instead of a d' x d' eigensolve; the d' x d' state G is still accumulated per task in float32, which is the reported MiB. The GCV curves use the algebraically identical eigenvalue-free form of the x9 formula (no relative eigenvalue cut, so numerical null directions contribute their exact rank terms); it matches x9's `_curves_from_spectrum` to 1e-10 and reproduces x9's per-task lambda sequence and A_T on F1 + H1 (79.62 here vs 79.56 in x9).
- Members are processed one at a time (spec allows sequential members), so one Gram plus one lift buffer is resident per run; the reported MiB is the K-member deployment state, not the peak.
- Deviations: F3 uses the x22 K1 bank (the 84 fixed MiniRocket kernels at the fitted dilations, 1 512 bias-free columns), not the K2 random bank (10k), because it must share F1's task-0 parameters and keeps the feature block near F1's size. Test rows are used for reporting only; no early stopping (the ridge head is closed form).
- Run records: the tables above are built from the 20 `results/raw_x25/*/metrics.json` files (20 seed-0 runs + 20 other-seed Stage-2 runs). `experiments/results.jsonl` additionally keeps two superseded `wisdm_F1_H1_o0_s0` lines from development (one 75.02 from the first GCV implementation, whose rank cut biased lambda upwards, and its metrics file was deleted; one orphaned duplicate of the final 79.62 run). The final code reproduces x9's 79.56 on the same features and the report's 79.62 is the value in `results/raw_x25/wisdm_F1_H1_o0_s0/metrics.json`.

_Report regenerated 2026-11-27T07:54:11 from 20 runs._

