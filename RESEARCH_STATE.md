# Research state (compact) — as of 2026-12-10 (+0200)

## Goal / phase
- Goal: training-free, exemplar-free random-kernel TSCIL method (CICCIO) that beats TRACE (CI lower bound > reference)
  on all 5 datasets with the least retained memory (user direction D37).
- Phase: **main result done (N10, D41)**; main-width analyses (N11, D42) and the M=5000 low-memory
  confirmatory (N12, D43) done; paper at 55d7814 (12 pp, body p1-8), public repo at M=18500 (af9dc25).

## Main method = N4 rule R3 with lift width M=18500, primal solver, guard n5b, lift regenerated (PREREG_N10)
- Branch G: whitened MiniRocket -> task-0 standardization + PCA-64 -> per-class GMM K=32, fitted once per class.
- Branch R: MiniRocket PPV+MPV + EMG + covariance -> task-0 standardization -> ReLU lift M=18500 (regenerated from
  seed) -> exact recursive ridge (packed fp32 Gram), GCV lambda per task.
- Fusion: `w z(s_G) + (1-w) z(s_R)`, w = 0.75 hyperparameter. Design rule D35: final rows/M outside [0.8, 1.25].

## Key evidence (measured)
| Result | Value | Source |
|---|---|---|
| **N10 main (125 runs, M=18500)** | HAR 95.78 [95.13, 96.44]; UWave 97.87 [97.80, 97.94]; DSports 99.50 [99.42, 99.59]; WISDM 81.37 [80.70, 82.03]; GrabMyo 90.49 [89.51, 91.46] — **WIN 5/5**; mean **93.00 [92.73, 93.27]** WIN vs TRACE 88.85 and TS-ACL 84.61; 656-666 MiB | D41, `results/raw_n10/m18500/` |
| N5 memory-matched (125 runs, M=15000, 441 MiB) | mean 91.96 [89.44, 94.47] WIN vs both; WISDM TIE (in-band artefact) | D36 |
| N5 curve (seed 0) | 2.5k 90.25 (22 MiB) ... 20k 93.16 (776 MiB) | `results/n5_tables.md` |
| N11a w sweep (M=18500, re-fusion of stored scores) | sanity 125/125 exact; peak 93.02 at w=0.70, 93.00 at 0.75; >=92.40 on w in [0.50, 0.80]; w=0 89.96, w=1 84.45 | D42, `experiments/reports/n11_wsens.md` |
| N11b ablations (M=18500, 125 runs/arm, alignment 5/5) | K=1 87.61 [87.26, 87.96]; no whitening 92.74; x_w only 92.58; raw x 92.50; rank fusion 89.27 [88.97, 89.56] — all hurt (paired CI < 0); agrees with M=40000 | D42, `results/raw_n11/`, `experiments/reports/n11_ablation.md` |
| N11c per-class (M=18500) | GrabMyo G wins >= 5 pt on 14/16 classes; WISDM R wins >= 5 pt on 14/18; fused >= 2 pt below better head on HAR c0, WISDM c6/c7, GrabMyo c0/c4/c9 | `experiments/reports/n11_perclass.md`, `paper/fig_perclass.pdf` |
| **N12 low memory (125 runs, M=5000)** | HAR 95.62, UWave 97.81, DSports 99.27, WISDM 75.01 **LOSS (-5.01)**, GrabMyo 89.19; mean **91.38 [91.04, 91.73]** +2.53 vs TRACE; H1 PASS, H2 4/5; retained 50.0-58.5 MiB | D43, `results/raw_n12/m5000/`, `experiments/reports/n12_report.md` |
| Ablations at M=40000 (superseded rows) | K=1 88.28 LOSS (N6); G-input variants all WIN (N7); w robust [0.5, 0.8]; rank fusion -6.91 | n6/n7/n4_posthoc reports; replaced by N11b in the paper |

## Open items
1. ICML paper checker + deadline check (commit 55d7814 is on `origin/main`).
2. Ng & Jordan 2001 citation unverified.
3. AI-disclosure wording is a Claude draft, not yet approved; humanizer pass not yet run on the N11/N12 additions.
4. Memory gap vs TRACE: 50-58.5 MiB retained state at M=5000 vs TRACE ~9 MiB.
5. WISDM at M=5000 is a pre-declared LOSS (-5.01); no tuning without user authorization.

## Decisions
D28-D43 this period (public release, band avoidance D35, main = smallest all-win D37, M*=18500 D38, primal-only
paper D40, N10 verdicts D41, N11 analyses D42, N12 low-memory verdicts D43). See `DECISIONS.md`.
