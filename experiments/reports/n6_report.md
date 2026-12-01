# N6 — branch G with K = 1 (one full-covariance Gaussian per class) on the N4 grid

Pre-registration: `PREREG_N6.md` (commit a0646b6). Branch G is the N4 recipe (`src/x26_bg` -> `src/n2_method`: task-0 whitened channels, bias-free MiniRocket 10k, task-0 standardiser + PCA-64, per-class full-covariance GMM fitted once on that class's fit rows). The only change is the mixture size, `K_FIXED` = 32 -> 1, set by the driver `scripts/n6_run.py` (no `src/` file was edited); K = 1 is QDA in the PCA-64 space. Branch R is **not** recomputed: its per-task test scores `R_t*` are read from `results/raw_n4/<run>/scores.npz`, the identical computation (PREREG_N6). Rule R3 = `0.75 z(s_G) + 0.25 z(s_R)` with `w = 0.75` fixed (not re-tuned); G-only = rule R0a; both use the unchanged `src/x26_rules.py` functions N4 used.

Protocol: 5 datasets x class orders 0-4 (`RandomState(1234+o)`) x seeds 0-4 = 25 runs per dataset (125 total), 2 classes per task, official test split only for evaluation, metric TSCIL final `A_T`. 95 % CI = t (df = 4) over the five order-level means; verdict vs TRACE: WIN if the CI lower bound > reference, TIE if the CI contains it, LOSS otherwise. All runs executed on CPU (the K = 32 alignment check below shows the CPU path reproduces N4 exactly).

## Per dataset (25 runs: orders 0-4 x seeds 0-4)

| dataset | method | runs | mean A_T | SD | 95 % CI | TRACE | verdict |
|---|---|---|---|---|---|---|---|
| har | R3, K = 1 (n6) | 25/25 | 96.68 | 0.34 | [96.52, 96.83] | 90.06 | **WIN** |
| har | G-only, K = 1 (n6) | 25/25 | 89.94 | 1.02 | [88.69, 91.20] | 90.06 | **TIE** |
| har | R3, K = 32 (N4) | 25/25 | 95.84 | 0.70 | [95.04, 96.64] | 90.06 | **WIN** |
| har | G-only, K = 32 (N4) | 25/25 | 82.40 | 2.34 | [79.61, 85.19] | 90.06 | **LOSS** |
| uwave | R3, K = 1 (n6) | 25/25 | 98.14 | 0.14 | [98.10, 98.18] | 93.22 | **WIN** |
| uwave | G-only, K = 1 (n6) | 25/25 | 96.72 | 0.28 | [96.53, 96.90] | 93.22 | **WIN** |
| uwave | R3, K = 32 (N4) | 25/25 | 97.88 | 0.17 | [97.77, 97.98] | 93.22 | **WIN** |
| uwave | G-only, K = 32 (N4) | 25/25 | 94.09 | 0.57 | [93.71, 94.47] | 93.22 | **WIN** |
| dailysports | R3, K = 1 (n6) | 25/25 | 99.50 | 0.08 | [99.46, 99.53] | 98.52 | **WIN** |
| dailysports | G-only, K = 1 (n6) | 25/25 | 97.57 | 0.23 | [97.34, 97.80] | 98.52 | **LOSS** |
| dailysports | R3, K = 32 (N4) | 25/25 | 99.52 | 0.10 | [99.46, 99.58] | 98.52 | **WIN** |
| dailysports | G-only, K = 32 (N4) | 25/25 | 96.07 | 0.36 | [95.70, 96.45] | 98.52 | **LOSS** |
| wisdm | R3, K = 1 (n6) | 25/25 | 79.71 | 1.34 | [77.93, 81.49] | 80.02 | **TIE** |
| wisdm | G-only, K = 1 (n6) | 25/25 | 35.55 | 0.82 | [34.50, 36.60] | 80.02 | **LOSS** |
| wisdm | R3, K = 32 (N4) | 25/25 | 82.87 | 0.77 | [82.03, 83.71] | 80.02 | **WIN** |
| wisdm | G-only, K = 32 (N4) | 25/25 | 59.52 | 2.71 | [56.14, 62.90] | 80.02 | **LOSS** |
| grabmyo | R3, K = 1 (n6) | 25/25 | 67.38 | 0.55 | [66.72, 68.05] | 82.46 | **LOSS** |
| grabmyo | G-only, K = 1 (n6) | 25/25 | 47.35 | 0.62 | [46.56, 48.15] | 82.46 | **LOSS** |
| grabmyo | R3, K = 32 (N4) | 25/25 | 90.89 | 0.74 | [89.97, 91.82] | 82.46 | **WIN** |
| grabmyo | G-only, K = 32 (N4) | 25/25 | 90.17 | 0.94 | [88.95, 91.38] | 82.46 | **WIN** |

## Five-dataset mean

Mean of the five per-dataset values; CI over the five order-level 5-dataset means (t, df = 4), as in N4.

| method | mean A_T | 95 % CI | vs TRACE 88.85 | vs TS-ACL 84.61 |
|---|---|---|---|---|
| R3, K = 1 (n6) | 88.28 | [87.89, 88.67] | **LOSS** | **WIN** |
| G-only, K = 1 (n6) | 73.43 | [73.08, 73.77] | **LOSS** | **LOSS** |
| R3, K = 32 (N4) | 93.40 | [93.07, 93.73] | **WIN** | **WIN** |
| G-only, K = 32 (N4) | 84.45 | [83.60, 85.30] | **LOSS** | **TIE** |

## PREREG_N6 decision rule (stated mechanically)

- per dataset vs TRACE: har WIN (96.68 [96.52, 96.83] vs 90.06); uwave WIN (98.14 [98.10, 98.18] vs 93.22); dailysports WIN (99.50 [99.46, 99.53] vs 98.52); wisdm TIE (79.71 [77.93, 81.49] vs 80.02); grabmyo LOSS (67.38 [66.72, 68.05] vs 82.46). All five WIN = **False**.
- 5-dataset mean vs TRACE 88.85: 88.28 [87.89, 88.67] -> LOSS (mean WIN = False).
- 5-dataset mean >= 92.90 (N4 93.40 - 0.5 pt): 88.28 -> **False**.
- Rule: ADOPT K = 1 iff all five datasets and the 5-dataset mean are WIN vs TRACE and the mean is >= 92.90; otherwise KEEP K = 32. Inputs: all-WIN = False, mean-WIN = False, mean >= 92.90 = False.
- **Outcome: KEEP K = 32 as the main method** (K = 1 reported as an ablation).

## Cost

- branch G retained state (fp32 mixtures + PCA + standardiser): mean 0.56 MiB at K = 1 (per dataset: har 0.41, uwave 0.57, dailysports 0.58, wisdm 0.67, grabmyo 0.57), vs N4 K = 32: 6.2 MiB.
- branch G wall time: mean 72 s per run on CPU (per dataset: har 16s, uwave 10s, dailysports 45s, wisdm 28s, grabmyo 263s); N4 K = 32 mean 202 s (same feature path, GPU-capable convolution, K = 32 head).

## Branch-G alignment sanity (K = 32 rerun vs stored N4 scores)

One run per dataset (order 0, seed 0), branch G recomputed with K = 32 through the same driver; `max |dG|` is the largest absolute difference over all `G_t*` entries, `rel` the same divided by the largest |G| entry, `dA_T` the R3 difference. Acceptance: rel <= 1e-4 and |dA_T| <= 0.01 pt.

| run | max abs dG | rel | dA_T (pt) | K_mean n6 / N4 | pass |
|---|---|---|---|---|---|
| har_o0_s0 | 0.0204 | 7.06e-06 | +0.0000 | 32 / 32 | True |
| uwave_o0_s0 | 0.000213 | 2.55e-07 | +0.0000 | 7.5 / 7.5 | True |
| dailysports_o0_s0 | 31.7 | 5.12e-06 | +0.0000 | 28 / 28 | True |
| wisdm_o0_s0 | 0.0412 | 6.05e-07 | +0.0000 | 32 / 32 | True |
| grabmyo_o0_s0 | 0.000894 | 5.16e-08 | +0.0000 | 32 / 32 | True |

Notes:
- The five order-0 seed-0 cells are the runs whose branch-R scores come from the reused x26 records copied into `results/raw_n4` by N4; their `R_t*` is identical to the one N4 used.
- `results/raw_n6/<run>/scores_G.npz` holds the K = 1 `G_t*` test scores (float32); `metrics.json` holds the fields listed above plus `avg_inc_R3`, `forgetting_R3`, `K_mean`, `n_test`, `p_bg`.
- Per-run records were appended to `experiments/results.jsonl` with `exp_id = n6`.

