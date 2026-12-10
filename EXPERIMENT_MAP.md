# Experiment map

All numbers = TSCIL final `A_T` (%) on test unless stated. "offline" = joint fit of all classes (ceiling, not a
continual result). "s0" = seed 0. Specs in `experiments/specs/<ID>*.md`; reports in `experiments/reports/<ID>_report.md`;
run records in `experiments/results.jsonl` (exp_id in parentheses) or `results/registry.csv` (N1).

| ID | Question/decision | Status | Run IDs | Key result | Next/stop decision |
|---|---|---|---|---|---|
| N1 (C1/C2/C3) | Plain MiniRocket + recursive ridge competitive? (`PREREG.md`) | done, confirmatory | registry.csv, 125 C1 + 125 C2 + 2 C3 | C1 82.27 [80.85, 83.68] -> STOP; C2 ~ C1 (+<=1.7) | stopped (D1) |
| x1_offline | Kernel family ceiling WISDM | stopped | (x1_offline) | MiniRocket ~71 > MultiRocket ~63 > Hydra ~50.5 | family swap no help |
| x2_probe | Lift, norm, envelopes | stopped | (x2_probe) | GrabMyo identity norm +4; lift 20k 65.6 | -> x3/x4 |
| x3_wide_lift | Lift width | done | (x3_wide_lift) | GrabMyo lift 40k 71.31 | -> x8 |
| x4_grabmyo | EMG/cov/envelope features | done | (x4_grabmyo) | GrabMyo 73.11, WISDM 81.23 (offline) | -> x6 |
| x5_perchannel | Per-channel MiniRocket | stopped | (x5_perchannel) | 61.84 < 62.49 | rejected |
| x6_incremental | Recipe under incremental protocol | stopped | (x6_incremental) | WISDM task-0 lambda 77.43 vs oracle 81.70 | -> GCV (x9) |
| x7_kernel_ceiling | Exact kernel ceilings | stopped | (x7_kernel_ceiling) | arc-cos 82.86 GrabMyo (on leaky x4q3 features) | ceiling invalid for legit features |
| x8_width_curve | Width curve | done | (x8_width_curve) | 160k WISDM 85.40, GrabMyo 320k 81.25 offline | memory-infeasible |
| x9_gcv | Per-task exact GCV lambda | done | (x9_gcv) | WISDM 80.76 [79.71, 81.81] (5 orders s0) | tie; GCV adopted |
| x10 / x10b | MultiRocket/Hydra with fixes | stopped | (x10_mrh, x10b_fast) | GrabMyo MultiRocket 64.8; Hydra 55.3 | Hydra discarded (U) |
| x11_rocket_max | ROCKET PPV+MAX | done | (x11_rocket) | MAX adds nothing; +40k lift 77.26 offline | PPV/MAX hypothesis rejected |
| x12_gpu | GPU fast path | done | (x12_gpu) | reproduced 73.11 / 82.86 | infrastructure |
| x13_novel | Amplitude pooling, ensembles | done (audited) | (x13_novel) | WISDM ens8x20k 84.15 offline; pre-fix rows invalid | -> x25 |
| x14_nonlinear_heads | Exemplar-free per-class heads | done (leaky features) | (x14_nonlinear_heads) | GMM full-cov 82.74 offline (leaky) | -> x17/x18 |
| x15_trees | Tree ceilings | done | (x15_trees) | XGBoost GrabMyo val ~0.81-0.82 | ceiling only |
| x16_rosa | ROSA subspace atlas (user proposal) | stopped Stage 1 | (x16_rosa) | GrabMyo 57.87, WISDM 66.91 | failed trigger |
| x17 | Incremental GMM | **invalid (leak)** | (x17_gmm_incr) | 82.21 (all-class biases) | superseded by x18 |
| x18_clean | Leak-free GMM | done | (x18_clean) | GrabMyo o0 73.95 | leak = ~8 pt |
| x19_calibration | Leak-free bias calibration, ceilings | done | (x19_calibration) | arc-cos on data-free ROCKET 84.43 offline | head is the lever |
| x20_kestrel_encoder | SGD encoder | **stopped (U: training-free)** | — | — | rejected |
| x21_trainfree_adapt | Training-free task-0 adaptation | done | (x21_trainfree_adapt) | ZCA whitening + GMM GrabMyo o0 78.01 | -> x24 |
| x22_freerocket | FreeRocket-CIL + saturation test | done | (x22_freerocket) | mechanism rejected; bias-free MPV GMM GrabMyo 87.77 (5 orders) but not global | -> x24 |
| x23_l2_incr | L2 incremental | **invalid (bug)** | (x23_l2_incr) | chance-level | discarded |
| x24_combo | Whitening + bias-free MPV + GMM | done | (x24_combo) | GrabMyo o0 83.48 | -> N2 |
| N2 | `PREREG_N2.md` confirmatory | done | (n2) 250 | GrabMyo A 90.17 [88.95, 91.38] WIN; B 72.56 LOSS | GrabMyo won |
| x25_wisdm | High-capacity ridge for WISDM | done | (x25_wisdm) | F2+H3 83.58 +- 1.27 (5 orders s0) | -> N3 |
| N3 | `PREREG_N3_WISDM.md` confirmatory | done | `results/raw_n3w/` (not in results.jsonl) | 83.48 [81.72, 85.24] WIN | WISDM won |
| x26_dualhead | One rule for all datasets | done (exploration) | (x26) | order-0 5-mean R3 93.18 | -> N4 |
| N4 | `PREREG_N4.md` confirmatory, R3 fusion | **done, confirmatory WIN** | (n4) 125, `results/raw_n4/` | 5/5 WIN: HAR 95.84, UWave 97.88, DS 99.52, WISDM 82.87, GrabMyo 90.89; 5-mean 93.40 [93.07, 93.73] vs 88.85 | disclosure [NEEDS INPUT]; w wording; exemplar-free/memory audit; T6 done (`f3a060c`) |
| N4-G-R-DIAG | Offline GrabMyo branch-R ceiling + lambda/competition probes | **done (authorized 2026-11-30)** | `grabmyo_o0_s0`, report `experiments/reports/n4_grabmyo_r_diag.md` | offline A_T 75.788 = incremental 75.747; fixed lambda 316 A_T 74.70; OVR invalid | incremental and lambda ruled out; exact feature/linear-head ceiling ~75.8; features-vs-head unresolved |

## Dependencies / sequencing
- N1 -> (goal: WISDM, GrabMyo) -> features (x1–x5, x11) -> head capacity/lambda (x3, x6, x8, x9, x13, x25) -> N3.
- Nonlinear per-class heads (x14) -> leak found (x17 -> x18) -> training-free adaptation (x21, x22) -> x24 -> N2.
- N2 + N3 -> x26 -> N4.

## Stop rules / remaining uncertainty
- N4 decision rules are fixed in `PREREG_N4.md`; no further method changes before its report.
- **Contradiction — DISCLOSED in `n4_report.md` (Disclosure section, 16 runs, none enter any mean/CI/verdict);
  still [NEEDS INPUT]:** whether the x26 orders 1-4 seed 0 runs (15:05–15:21, before commit d6bd50c 15:51) were seen
  before choosing R3.
- Minor: x26 WISDM R3 appears as 83.91 (first run) and 83.13 (rerun); N4 uses 83.13. Cause of the 0.78 gap
  (CPU/GPU or code revision) [NEEDS INPUT].
- Open: ridge branch near chance on task-0 VAL; legit GrabMyo kernel ceiling unknown; memory reduction of branch R.
| G0 audit | Is branch R exemplar-free in code? memory accounting | done | read-only | estimator = f(G, C); N4 code keeps past lifted rows (dual route); lift weights 3148 MiB data-free | -> state-only primal solver (N5) |
| N4-PH | w sensitivity, rank fusion, seeds 1-4 (post-hoc, test) | done | from `results/raw_n4/*/scores.npz` | w in [0.5, 0.8] >= 92.93; rank fusion 86.49; seeds 1-4 93.37 WIN 5/5 | w = fixed hyperparameter 0.75 |
| N4-DET | determinism | done | (n4_det) | WISDM o0s0 bit-exact 83.1316 | closed |
| N5-IMPL/FIX/RFIX/RANK | state-only primal branch R, configurable M | code under review r2 | E1/E1b (M=10k o0s0), E2 (M=40k HAR/WISDM o0s0) dev checks | primal==dual A_T within 0.07 (M=10k); M=40k HAR =, WISDM +0.68 | review r2 -> N5 launch |
| N6 | branch G K=1 (`PREREG_N6.md`) | done, confirmatory | (n6) 125 runs | 88.28 [87.89, 88.67] LOSS; GrabMyo 67.38 | KEEP K=32 |
| N7 | branch G input simplification (`PREREG_N7.md`) | done, confirmatory | (n7_AB/A/B) 375 runs | AB 92.93, A 93.13, B 93.02, all WIN 5/5 | ablation only (D21: main = N4 full) |
| N5 | memory scaling M (`PREREG_N5.md` draft) | not launched | — | — | after review r2 |
| N9 | `experiments/specs/n9_block_ensemble.md` | stopped (D36) | seed-0 pilot | best 2x11000 WISDM 80.19 < 80.52 adopt bar | not adopted |
| N10 | `PREREG_N10.md` | done, confirmatory | n10 (125), `results/raw_n10/m18500/` | **WIN 5/5**; mean 93.00 [92.73, 93.27]; 656-666 MiB | main paper result (D41) |
| N11a | `PREREG_N11.md` w sensitivity at main width | done, descriptive | re-fusion of `results/raw_n10/m18500` | peak 93.02 at w=0.70, 93.00 at 0.75; >= 92.40 on [0.50, 0.80]; w=0 89.96, w=1 84.45 | w stays 0.75 (D42); `experiments/reports/n11_wsens.md` |
| N11b | `PREREG_N11.md` branch-G ablations at M=18500 | done, confirmatory | `results/raw_n11/{K1,A,B,AB,rank}` (125/arm, ledger 124) | K=1 87.61; no whitening 92.74; x_w 92.58; raw x 92.50; rank 89.27 — all hurt; agrees with M=40000 | no method change (D42) |
| N11c | `PREREG_N11.md` per-class head diagnostic | done, descriptive | stored N10 final-task scores | G carries GrabMyo (14/16 classes >= +5); R carries WISDM (14/18); fused >= 2 pt low on HAR c0, WISDM c6/c7, GrabMyo c0/c4/c9 | `experiments/reports/n11_perclass.md`, `paper/fig_perclass.pdf` |
| N12 | `PREREG_N12.md` low memory M=5000 | done, confirmatory | n12 (125), `results/raw_n12/m5000/` | H1 PASS: mean 91.38 [91.04, 91.73] +2.53 vs TRACE; H2 4/5, **WISDM 75.01 LOSS -5.01**; 50.0-58.5 MiB | M=18500 stays main; low-memory variant reported as 4/5 (D43) |
| N13 | Speech Commands direction (other session) | not this track | — | — | N11 ID clash -> renamed (D42) |
