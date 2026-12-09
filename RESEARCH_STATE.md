# Research state (compact) — as of 2026-12-09 (+0200)

## Goal / phase
- Goal: training-free, exemplar-free random-kernel TSCIL method (CICCIO) that beats TRACE (CI lower bound > reference)
  on all 5 datasets with the least retained memory (user direction D37).
- Phase: **main result done (N10, D41)**; paper main numbers filled (`paper/`, commit 3957e99); public repo update
  to M=18500 in progress (PUBLIC-N10 agent).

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
| Ablations (M=40000, labelled) | K=1 88.28 LOSS (N6); G-input variants all WIN (N7); w robust [0.5, 0.8]; rank fusion -6.91 | n6/n7/n4_posthoc reports |

## Open items
1. PUBLIC-N10 agent (public repo results/README -> M=18500), then orchestrator commit + push (user consent given).
2. N10-RECORDS agent: append 125 runs to `experiments/results.jsonl`.
3. Paper stubs: w-sensitivity figure, overview diagram; memory-curve figure with the 18.5k point.
4. Rogue opencode automation `aut_22e955ef1001PvhfYDYk45hzT6`: verify deleted.

## Decisions
D28-D41 this period (public release, band avoidance D35, main = smallest all-win D37, M*=18500 D38, primal-only
paper D40, N10 verdicts D41). See `DECISIONS.md`.
