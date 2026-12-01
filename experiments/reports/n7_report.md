# N7 — branch-G input simplification arms A / B / AB on the N4 grid

Pre-registration: `PREREG_N7.md` (commit d9aeca2). Branch G is the N4 recipe (`src/x26_bg` ->
`src/n2_method`: task-0 channels, bias-free MiniRocket 10k MPV0, task-0 standardiser + PCA-64,
per-class full-covariance GMM with K = 32 capped at `floor(n_c/10)`, fitted once per class). The
only thing an arm changes is the channel block that feeds MiniRocket; the driver
`scripts/n7_run.py` monkeypatches `x26_bg.build_features` (no `src/` file edited). Branch R is
**not** recomputed: `R_t*` is read from `results/raw_n4/<run>/scores.npz`; R3 =
`0.75 z(s_G) + 0.25 z(s_R)` with `w = 0.75` fixed (PREREG_N7), G-only = rule R0a, both through the
unchanged `src/x26_rules.py`.

## What MiniRocket receives per arm (measured `n_ch` per run)

The per-sample TSCIL input normalisation is unchanged (GrabMyo identity); `x` is that normalised
signal, `x_w = W (x - mu)` the task-0 ZCA version (fitted on task-0 fit rows only), and
`|x|` / `MA(|x|, 8)` are exactly N4's blocks of the **unwhitened** `x` (`x2_probe.envelope_channels`,
window 8, as `x24_combo.whitened_channels` "wx" builds them).

| dataset | C (raw channels) | n4 (reference) | A | B | AB |
|---|---|---|---|---|---|
| har | 9 | 27 `[x_w, |x|, MA]` | 27 `[x, |x|, MA]` | 9 `[x_w]` | 9 `[x]` |
| uwave | 3 | 9 | 9 | 3 | 3 |
| dailysports | 45 | 135 | 135 | 45 | 45 |
| wisdm | 3 | 9 | 9 | 3 | 3 |
| grabmyo | 28 | 84 | 84 | 28 | 28 |

Arm A = N4 minus whitening; B = N4 minus the two envelope blocks; AB = both removed, i.e. MiniRocket
sees the raw normalised channels only. MiniRocket's fitted dilations/column count are unchanged
(`d_raw` identical to N4 in every arm: har 1260, uwave 1764, dailysports 1176, wisdm 1512, grabmyo
1260), because only the channel count, not the length, differs.

Protocol: 5 datasets x class orders 0-4 (`RandomState(1234+o)`) x seeds 0-4 = 25 runs per dataset
(125 per arm, 375 total, **all ok, 0 failed**), 2 classes/task, official test split for evaluation
only, metric TSCIL final `A_T`. 95 % CI = t (df = 4, t = 2.7764) over the five order-level means;
verdict vs TRACE: WIN if the CI lower bound > reference, TIE if the CI contains it, LOSS otherwise.

## Per dataset and arm (25 runs each), next to N4

| dataset | method | arm | mean A_T | SD | 95 % CI | TRACE | verdict |
|---|---|---|---|---|---|---|---|
| har | R3 | AB | 96.29 | 0.62 | [95.82, 96.77] | 90.06 | **WIN** |
| har | R3 | A | 96.24 | 0.53 | [95.79, 96.70] | 90.06 | **WIN** |
| har | R3 | B | 95.64 | 0.88 | [94.73, 96.55] | 90.06 | **WIN** |
| har | R3 | N4 | 95.84 | 0.70 | [95.04, 96.64] | 90.06 | **WIN** |
| har | G-only | AB | 83.50 | 2.48 | [81.57, 85.44] | 90.06 | **LOSS** |
| har | G-only | A | 83.48 | 1.57 | [82.15, 84.81] | 90.06 | **LOSS** |
| har | G-only | B | 81.70 | 3.14 | [78.11, 85.28] | 90.06 | **LOSS** |
| har | G-only | N4 | 82.40 | 2.34 | [79.61, 85.19] | 90.06 | **LOSS** |
| uwave | R3 | AB | 97.94 | 0.17 | [97.84, 98.03] | 93.22 | **WIN** |
| uwave | R3 | A | 97.77 | 0.22 | [97.64, 97.90] | 93.22 | **WIN** |
| uwave | R3 | B | 97.95 | 0.15 | [97.89, 98.02] | 93.22 | **WIN** |
| uwave | R3 | N4 | 97.88 | 0.17 | [97.77, 97.98] | 93.22 | **WIN** |
| uwave | G-only | AB | 95.32 | 0.52 | [95.18, 95.47] | 93.22 | **WIN** |
| uwave | G-only | A | 94.06 | 0.53 | [93.78, 94.34] | 93.22 | **WIN** |
| uwave | G-only | B | 95.54 | 0.48 | [95.17, 95.91] | 93.22 | **WIN** |
| uwave | G-only | N4 | 94.09 | 0.57 | [93.71, 94.47] | 93.22 | **WIN** |
| dailysports | R3 | AB | 99.54 | 0.09 | [99.48, 99.59] | 98.52 | **WIN** |
| dailysports | R3 | A | 99.53 | 0.08 | [99.48, 99.58] | 98.52 | **WIN** |
| dailysports | R3 | B | 99.53 | 0.09 | [99.48, 99.58] | 98.52 | **WIN** |
| dailysports | R3 | N4 | 99.52 | 0.10 | [99.46, 99.58] | 98.52 | **WIN** |
| dailysports | G-only | AB | 96.22 | 0.53 | [95.63, 96.82] | 98.52 | **LOSS** |
| dailysports | G-only | A | 96.31 | 0.48 | [95.78, 96.85] | 98.52 | **LOSS** |
| dailysports | G-only | B | 95.63 | 0.45 | [95.27, 95.99] | 98.52 | **LOSS** |
| dailysports | G-only | N4 | 96.07 | 0.36 | [95.70, 96.45] | 98.52 | **LOSS** |
| wisdm | R3 | AB | 82.33 | 0.76 | [81.42, 83.25] | 80.02 | **WIN** |
| wisdm | R3 | A | 82.62 | 0.80 | [81.66, 83.58] | 80.02 | **WIN** |
| wisdm | R3 | B | 82.38 | 0.76 | [81.47, 83.29] | 80.02 | **WIN** |
| wisdm | R3 | N4 | 82.87 | 0.77 | [82.03, 83.71] | 80.02 | **WIN** |
| wisdm | G-only | AB | 56.13 | 2.40 | [53.14, 59.12] | 80.02 | **LOSS** |
| wisdm | G-only | A | 60.50 | 2.27 | [57.52, 63.48] | 80.02 | **LOSS** |
| wisdm | G-only | B | 56.28 | 2.48 | [53.15, 59.40] | 80.02 | **LOSS** |
| wisdm | G-only | N4 | 59.52 | 2.71 | [56.14, 62.90] | 80.02 | **LOSS** |
| grabmyo | R3 | AB | 88.57 | 0.62 | [87.80, 89.33] | 82.46 | **WIN** |
| grabmyo | R3 | A | 89.51 | 0.74 | [88.63, 90.38] | 82.46 | **WIN** |
| grabmyo | R3 | B | 89.59 | 0.39 | [89.19, 89.99] | 82.46 | **WIN** |
| grabmyo | R3 | N4 | 90.89 | 0.74 | [89.97, 91.82] | 82.46 | **WIN** |
| grabmyo | G-only | AB | 86.76 | 0.88 | [85.67, 87.85] | 82.46 | **WIN** |
| grabmyo | G-only | A | 88.03 | 1.02 | [86.78, 89.28] | 82.46 | **WIN** |
| grabmyo | G-only | B | 88.14 | 0.58 | [87.45, 88.84] | 82.46 | **WIN** |
| grabmyo | G-only | N4 | 90.17 | 0.94 | [88.95, 91.38] | 82.46 | **WIN** |

## Five-dataset mean (CI over the five order-level 5-dataset means)

| method | arm | mean A_T | 95 % CI | vs TRACE 88.85 | vs TS-ACL 84.61 |
|---|---|---|---|---|---|
| R3 | AB | 92.93 | [92.70, 93.16] | **WIN** | **WIN** |
| R3 | A | 93.13 | [92.80, 93.47] | **WIN** | **WIN** |
| R3 | B | 93.02 | [92.76, 93.28] | **WIN** | **WIN** |
| R3 | N4 | 93.40 | [93.07, 93.73] | **WIN** | **WIN** |
| G-only | AB | 83.59 | [82.79, 84.39] | **LOSS** | **LOSS** |
| G-only | A | 84.48 | [83.87, 85.09] | **LOSS** | **TIE** |
| G-only | B | 83.46 | [82.68, 84.23] | **LOSS** | **LOSS** |
| G-only | N4 | 84.45 | [83.60, 85.30] | **LOSS** | **TIE** |

## PREREG_N7 decision rule, stated mechanically

Rule: an arm **qualifies** iff (i) all five datasets are WIN vs TRACE, (ii) the 5-dataset mean is
WIN vs TRACE and (iii) its 5-dataset mean is >= 92.90 (N4 93.40 - 0.5 pt). ADOPT the simplest
qualifying arm: AB if it qualifies; else whichever of A / B qualifies (both -> higher mean); if none
qualifies, keep N4 branch G.

- **AB**: har WIN (96.29 [95.82, 96.77] vs 90.06); uwave WIN (97.94 [97.84, 98.03] vs 93.22);
  dailysports WIN (99.54 [99.48, 99.59] vs 98.52); wisdm WIN (82.33 [81.42, 83.25] vs 80.02);
  grabmyo WIN (88.57 [87.80, 89.33] vs 82.46) -> all five WIN = **True**; mean 92.93
  [92.70, 93.16] vs TRACE -> WIN = **True**; mean 92.93 >= 92.90 = **True** -> **qualifies = True**.
- **A**: all five datasets WIN; mean 93.13 [92.80, 93.47] WIN; 93.13 >= 92.90 -> **qualifies = True**.
- **B**: all five datasets WIN; mean 93.02 [92.76, 93.28] WIN; 93.02 >= 92.90 -> **qualifies = True**.
- **Outcome: ADOPT arm AB** — branch G's input is reduced to the raw (input-normalised) channels
  `[x]`, i.e. no task-0 ZCA whitening and no `|x|` / `MA(|x|, 8)` blocks; MiniRocket sees C channels
  instead of 3C. A and B also qualify; per the rule AB is adopted because it is the simplest
  qualifying arm (it is not the highest-scoring one: A 93.13, B 93.02, AB 92.93).

Margins and qualifiers to record honestly: AB clears the 92.90 threshold by 0.03 pt (its CI lower
bound 92.70 is below the threshold, so the qualification rests on the pre-registered point-estimate
rule); every arm sits 0.27-0.47 pt below N4 on the R3 mean, driven by grabmyo (N4 90.89 vs 88.57 /
89.51 / 89.59). G-only remains far from TRACE on wisdm (56-61) and dailysports (95.6-96.3) in every
arm, as in N4; on GrabMyo G-only AB 86.76 is 3.4 pt below N4 90.17 while A (88.03) and B (88.14)
stay closer.

## Cost

- branch G retained state (fp32 mixtures + PCA basis + standardiser), mean per arm: **6.21 MiB**
  (unchanged from N4, 6.21 MiB; per dataset: har 3.37, uwave 1.40, dailysports 8.30, wisdm 9.52,
  grabmyo 8.44). MiB is identical across arms because PCA-64 + K = 32 fix the head state; only the
  (discarded) feature front end differs.
- branch G wall time per run, CPU, 5 workers x 5 threads: AB 109 s, A 134 s, B 80 s (N4: 202 s on
  GPU-capable convolution). Per dataset: AB har 25 s, uwave 11 s, dailysports 63 s, wisdm 116 s,
  grabmyo 331 s; A har 49 s, uwave 19 s, dailysports 95 s, wisdm 106 s, grabmyo 401 s; B har 21 s,
  uwave 9 s, dailysports 44 s, wisdm 104 s, grabmyo 220 s.
- whole sweep (375 runs) 2 h 27 min wall including arm AB -> A -> B in PREREG order; peak worker
  RSS ~4.1 GB (GrabMyo), >= 30 GB RAM kept available throughout.

## Step-0 sanity (N4 configuration through `scripts/n7_run.py` vs stored N4)

One run per dataset (order 0, seed 0), arm `n4` (K = 32); `rel` = max |dG| / max |G|; `dA_T` = R3
difference. Acceptance rel <= 1e-4 and |dA_T| <= 0.01 pt.

| run | max abs dG | rel | dA_T (pt) | K_mean n7 / N4 | pass |
|---|---|---|---|---|---|
| har_o0_s0 | 0.0204 | 7.06e-06 | +0.0000 | 32 / 32 | True |
| uwave_o0_s0 | 0.000213 | 2.55e-07 | +0.0000 | 7.5 / 7.5 | True |
| dailysports_o0_s0 | 31.7 | 5.12e-06 | +0.0000 | 28 / 28 | True |
| wisdm_o0_s0 | 0.0412 | 6.05e-07 | +0.0000 | 32 / 32 | True |
| grabmyo_o0_s0 | 0.000894 | 5.16e-08 | +0.0000 | 32 / 32 | True |

Notes: `results/raw_n7/<arm>/<run>/{metrics.json,scores_G.npz}` holds each run's R3 / G-only `A_T`,
K_mean, n_ch, d_raw, MiB, time and the `G_t*` test scores; one line per run was appended to
`experiments/results.jsonl` with `exp_id` = `n7_AB` / `n7_A` / `n7_B`; sanity artefacts live in
`results/raw_n7_sanity/`.
