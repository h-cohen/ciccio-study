# Research state (compact) — as of 2026-12-01 (+0200)

## Goal / phase
- Goal: training-free, exemplar-free random-kernel TSCIL method that clearly beats TRACE (CI lower bound > reference)
  on all 5 datasets, with no meaningful accuracy compromise (user ruling D21); memory reported, minimized where free.
- Phase: **headline result done (N4)**; robustness/ablations done (post-hoc, N6, N7); N5 memory-scaling code under
  final fix + review r2 (not launched); paper writing (T7) not started.

## Main method (D21) = N4 rule R3, pre-registered `PREREG_N4.md` (d6bd50c)
- Branch G: whitened `[x_w, |x|, MA(|x|,8)]` -> MiniRocket bias-free MPV0 -> task-0 standardization + PCA-64 ->
  per-class full-covariance GMM K=32, fitted once per class.
- Branch R: MiniRocket PPV+MPV (task-0 biases) on `[x, |x|, MA(|x|,8)]` + EMG + channel-covariance features -> task-0
  standardization -> random ReLU lift M=40,000 -> exact recursive ridge, lambda per task by GCV.
- Fusion: `w z(s_G) + (1-w) z(s_R)`, **w = 0.75 = tunable hyperparameter, fixed for all datasets (D10)**.

## Key evidence (measured)
| Result | Value | Source |
|---|---|---|
| **N4 R3 per dataset (25 runs, 95% CI)** | HAR 95.84 [95.04, 96.64]; UWave 97.88 [97.77, 97.98]; DSports 99.52 [99.46, 99.58]; WISDM 82.87 [82.03, 83.71]; GrabMyo 90.89 [89.97, 91.82] — **WIN 5/5** | `experiments/reports/n4_report.md` |
| **N4 5-dataset mean** | **93.40 [93.07, 93.73]** vs TRACE 88.85, TS-ACL 84.61 — WIN both | same |
| Seeds 1-4 only (20 runs) | 93.37 [93.03, 93.71], WIN 5/5 | `experiments/reports/n4_posthoc.md` |
| w sensitivity (post-hoc, test) | 5-mean >= 92.93 for w in [0.50, 0.80]; peak 93.44 @0.70; w=0 90.77; w=1 84.45 | same |
| Rank fusion instead of z | 86.49 (-6.91) | same |
| Determinism | WISDM o0s0 rerun bit-exact (83.1316) | D12, `results/n4_det/` |
| N6: G with K=1 | 88.28 [87.89, 88.67] LOSS (GrabMyo 67.38) -> mixture is essential | `experiments/reports/n6_report.md` |
| N7: G input simplified | AB [x] 92.93; A no-whitening 93.13; B [x_w] 93.02; all WIN 5/5 vs TRACE; -0.27..-0.47 vs N4 | `experiments/reports/n7_report.md` |
| Memory (N4) | branch-R Gram 6103.8 MiB + G 1.4-9.5 MiB; data-free lift weights 3148 MiB (regenerable from seed, reported separately) | `experiments/reports/g0_audit.md` |
| Exemplar-free in code | N4 code (dual route) keeps lifted past rows during a run; estimator is a function of (G, C) only. State-only primal re-implementation: M=40k HAR 95.64 = N4; WISDM 83.81 vs 83.13 (GCV lambda one grid step) | D11, D19 |

## Decisions / rulings this period
D10 (w wording, x26 closed), D11 (G0), D12 (determinism), D13 (post-hoc), D14 (N5 impl), D15/D16 (N6 KEEP K=32),
D17/D18 (N7 AB), D19 (N5-FIX accepted), D20 (rank rule), **D21 (main method = N4 full)**. See `DECISIONS.md`.

## Open items
1. **N5-RANK** (running at pause): final rss0 rule (n <= d + stateless duplicate guard) + duplicate audit
   (`experiments/reports/n5_dup_audit.md`). Then review r2 (last round, mimo-v2.6-pro), commit code + `PREREG_N5.md`,
   launch N5 (`--g-input n4`, M=10k x 125 + M in {2.5k, 5k, 20k} x 25).
2. Paper exemplar-free claim for the N4 numbers: equivalence evidence is 2 runs at M=40k (E2) + 5 at M=10k (E1b).
   A full primal M=40k rerun costs ~5-12 h/run CPU (~45 GiB) — user decision.
3. Device sensitivity: fp32 route CPU vs GPU can move WISDM up to ~0.7 (GCV lambda flips); disclose.
4. GrabMyo identity input norm (deviation from TSCIL LayerNorm) and GrabMyo subject overlap: disclose.
5. Rogue opencode automation `aut_22e955ef1001PvhfYDYk45hzT6` ("N5-FIX agent check-back") created by a worker;
   it was told to self-delete — verify and delete if present.

## Next action
Collect N5-RANK result -> review r2 -> commit -> launch N5 (authorized). In parallel start T7 paper tables from
N4 / post-hoc / N6 / N7 (no new runs needed).

## Relevant artifacts
Pre-registrations `PREREG.md`, `PREREG_N2.md`, `PREREG_N3_WISDM.md`, `PREREG_N4.md`, `PREREG_N6.md` (a0646b6),
`PREREG_N7.md` (d9aeca2), `PREREG_N5.md` (draft). Reports `experiments/reports/{n4_report,n4_posthoc,g0_audit,
n6_report,n7_report}.md`; reviews `experiments/reviews/n5_code_review.md`. Prompts used: `PROMPTS/{g0_audit,
n4_posthoc,n4_determinism,n5_impl,n5_fix_gcv,n5_ab,n5_review,n5_review_fix,n5_rank_rule,n6_k1,n7_ginput}.md`.
