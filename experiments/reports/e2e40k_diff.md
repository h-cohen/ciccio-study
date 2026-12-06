# E2E40K-DIFF — study (dual) vs public code (primal), WISDM o0 s0, M=40000 — 2026-12-06

Runs: study `results/raw_n4/wisdm_o0_s0` (x26 reuse, DUAL route, cuda:0, A_T 83.1316; reproduced identically by `results/raw_n5_check/wisdm_o0_s0`: solver=dual, same lambdas, same A_T) vs public `/tmp/ciccio_e2e/runs40k/wisdm_o0_s0` (PRIMAL, CPU, guard on — inactive here, n/M<=0.36 — A_T 83.9058).
Public metrics.json records no branch-only accuracies; branch-only numbers below are recomputed from stored `scores.npz` (argmax over sorted seen-class columns; method validated: reproduces the study's recorded R0a/R0b matrices bit-exactly).

Per task, final step — lambda dual/primal | R-only stu/pub | fused stu/pub (G-only identical in both runs at every step):
- t0 0.001/0.001 | 75.8/78.2 | 76.4/77.9 ; t1 17.78/0.001 | 78.6/80.7 | 79.1/80.9 ; t2 56.23/17.78 | 80.4/80.4 | 82.0/81.5
- t3 562/177.8 | 95.0/95.4 | 95.9/96.1 ; t4 562/316.2 | 80.9/82.9 | 79.7/80.6 ; t5 1000/316.2 | 82.6/83.8 | 83.3/84.4
- t6 1000/562.3 | 75.7/77.5 | 75.8/77.3 ; t7 1000/562.3 | 87.5/88.2 | 89.3/88.5 ; t8 1000/562.3 | 86.8/88.2 | 86.7/87.9
- A_T: R-only 82.57 vs 83.92 (+1.35 pub) | fused 83.13 vs 83.91 (+0.77) | G-only 60.0531 in both (max score diff 4e-2, zero argmax flips).

Divergence order: G never. R already at step 0 with IDENTICAL lambda=0.001 (93.43 vs 93.58, exactly 1/670 rows; max |dR| 0.031; includes a small R-feature tau mismatch 0.50022 vs 0.49999). Lambda paths split at t1: dual grid idx [0,17,19,23,23,24,24,24,24] vs primal [0,0,17,21,22,22,23,23,23] — dual 1-17 steps higher at every t1-t8, all interior/harmless-edge picks, NOT the n5b n/M~1 band artifact. Fused first differs at step 1 (85.67 vs 85.97); fused step 0 is bit-identical (83.4328 both).

Cause: branch R only. Dual (n x n Gram, dense fp32, cuda:0) vs primal (d x d packed fp32, CPU) evaluate GCV rss/df differently in fp32, so argmins separate (dual systematically more regularized) and the difference compounds through the recursive R state (pooled R-only study-pub: -0.15 at step 0 to -1.35 at step 8). Not branch G (identical predictions), not fusion (same z-fusion w=0.75), not device alone. Route signature: every primal run at any M/device, and dual-10k, cap at idx 23 (562.3) on t6-t8; only dual-40k ends at idx 24 (1000).

M=10000 consistency: YES. Both primal — study (cuda:0) 78.629 vs public (CPU) 78.677, delta 0.05 pt, lambdas agree 7/9 (t0 near-tie gcv 0.1153 vs 0.1147; t5 study hit the known GPU fp32 edge artifact lambda=0.001, gcv 0.0048, n/M~0.97, which the CPU run avoided). Study dual-10k = 78.698, also within 0.07 pt. So same route => match regardless of device/codebase; route change => gap. The 40k lambda split is route-attributable, not codebase- or device-attributable.

VERDICT: the 83.13-vs-83.91 gap is branch-R solver-route numerics — dual-vs-primal fp32 GCV drives a systematically higher-lambda path (plus small equal-lambda coefficient shifts) in the study's dual runs; branch G and fusion are bit-identical. The study's M=40000 table value (83.1316) is dual-route-locked (reproduced twice in-study: x26 and n5_check) and cannot be reproduced by the public primal code as-is, which returns its own primal-route result — 83.9058, on this cell higher; matching 83.13 requires running the dual route. Caveat: the 40k dual runs store no per-lambda GCV curves (gcv_diags null), so the low-lambda mechanism is inferred from recorded argmins plus the 10k evidence; the per-lambda replay that would settle it remains compute-blocked (n5b_diag.md).
