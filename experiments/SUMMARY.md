# Experiment summary (compact)

Use `EXPERIMENT_MAP.md` for decision-oriented tracking and the full list of exploratory runs (x1–x26).
This table is a quick index of the confirmatory line and its direct precursors.

| Experiment | Spec | Status | Key run(s) | Outcome / next decision |
|---|---|---|---|---|
| N1 | `PREREG.md`, `experiments/specs/n1_main.md` | done | `results/registry.csv` (C1 125, C2 125, C3 2) | C1 82.27 [80.85, 83.68] -> STOP (D1) |
| x9_gcv | `experiments/specs/x9_gcv.md` | done | x9_gcv, WISDM o0–o4 s0 | GCV lambda WISDM 80.76 (tie with TRACE) |
| x18_clean | `experiments/specs/x18_clean.md` | done | x18_clean | leak-free GMM GrabMyo 73.95; x17 82.21 was leaky |
| x24_combo | `experiments/specs/x24_combo.md` | done | x24_combo, GrabMyo o0 s0 | 83.48 -> N2 |
| N2 | `PREREG_N2.md` | done | n2 (250 runs), `results/raw_n2/` | GrabMyo A 90.17 [88.95, 91.38] WIN; other datasets below ridge |
| x25_wisdm | `experiments/specs/x25_wisdm.md` | done | x25_wisdm | F2+H3 83.58 +- 1.27 -> N3 |
| N3-WISDM | `PREREG_N3_WISDM.md` | done | `results/raw_n3w/` (25 runs) | 83.48 [81.72, 85.24] WIN |
| x26_dualhead | `experiments/specs/x26_dualhead.md` | done | x26 | order-0 5-mean R3 93.18 -> N4 |
| N4 | `PREREG_N4.md`, `experiments/specs/n4_debug_fix.md` | done | n4 (125 runs), `results/raw_n4/` | **WIN 5/5** vs TRACE; 5-mean 93.40 [93.07, 93.73] (`experiments/reports/n4_report.md`) |
| N4-G-R-DIAG | `experiments/specs/n4_grabmyo_r_diag.md` | done | `grabmyo_o0_s0` offline | offline R A_T 75.788 = incremental 75.747; incremental/lambda ruled out; exact feature/head ceiling ~75.8 (`experiments/reports/n4_grabmyo_r_diag.md`) |
| x17, x23 | — | invalid | — | leak (x17), pipeline bug (x23) |
| x20 | `experiments/specs/x20_kestrel_encoder.md` | stopped | — | user ruling: training-free only |
| N4-PH | `PROMPTS/n4_posthoc.md` | done | `results/n4_posthoc/` | w robust [0.5, 0.8]; rank fusion -6.91; seeds 1-4 93.37 WIN 5/5 (`experiments/reports/n4_posthoc.md`) |
| N6 | `PREREG_N6.md` | done | n6 (125), `results/raw_n6/` | K=1 88.28 LOSS -> KEEP K=32 (`experiments/reports/n6_report.md`) |
| N7 | `PREREG_N7.md` | done | n7_AB/A/B (375), `results/raw_n7/` | AB 92.93 / A 93.13 / B 93.02, all WIN; ablation (D21) (`experiments/reports/n7_report.md`) |
| N5 | `PREREG_N5.md` (draft) | code review r2 pending | dev checks `results/raw_n5_e1*/`, `raw_n5_e2/` | memory-scaling study, not launched |
| N10 | `PREREG_N10.md` | done | n10 (125), `results/raw_n10/m18500/` | **WIN 5/5** vs TRACE at M=18500; 5-mean 93.00 [92.73, 93.27]; retained 656-666 MiB (D41) |
| N11 | `PREREG_N11.md` | done | re-fusion of `results/raw_n10/m18500`; `results/raw_n11/` (125/arm) | w peak 93.02 at 0.70 (93.00 at 0.75); K=1 87.61, no-w 92.74, x_w 92.58, raw x 92.50, rank 89.27 — all hurt; paper ablated at 18.5k (D42) |
| N12 | `PREREG_N12.md` | done | n12 (125), `results/raw_n12/m5000/` | mean 91.38 [91.04, 91.73] +2.53 vs TRACE; H1 PASS, H2 4/5 with WISDM -5.01 LOSS; 50.0-58.5 MiB (D43) |
