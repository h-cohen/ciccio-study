# N8-DIAG — WISDM o0 s0, M=40000, `--g-input n4`, `--no-exact`, 9 tasks: ORACLE / DIAGNOSTIC only, never a selection rule
Reference, same cell: exact N4 R-only 82.6 / fused 83.13; branch-G only 60.05. Grid 1e-3..1e7 (41 values), every lambda re-solved from the retained state (B, C, Delta, counts are lambda-free) and the test rows of all seen classes scored per task; `results/raw_n8_diag/wisdm_o0_s0/metrics.json` (2503 s, peak 11.6 GiB, CPU, features cached), pipeline-vs-sweep cross-check at the GCV lambda within 0.02 A_T.
| arm | MiB | GCV A_T R/F | best single fixed lambda: R A_T (lambda) / fused A_T (lambda) | per-task oracle A_T R/F |
|---|---|---|---|---|
| fd512 | 84 | 45.22/58.48 | 64.72 (3.2e4) / 69.29 (3.2e4) | 64.72/69.29 |
| rfd512 | 84 | 39.31/56.68 | 61.58 (1e-3) / 66.61 (56) | 61.58/66.61 |
| fd1024 | 162 | 48.56/59.98 | 71.70 (1e4) / 74.05 (1e4) | 71.70/74.05 |
| rfd1024 | 162 | 44.87/58.53 | 69.77 (1e-3) / 72.57 (1e2) | 69.77/72.57 |
| fd2048 | 319 | 48.33/59.87 | 77.50 (5.6e3) / 79.37 (3.2e3) | 77.50/79.37 |
| rfd2048 | 319 | 51.48/61.51 | 77.25 (5.6) / 78.45 (1e-3) | 77.25/78.45 |
- Per-task oracle == best single fixed lambda (A_T reads the last task's row, so the last choice decides); the new-class oracle differs by <=0.7 fused / <=0.03 R. GCV is 19-29 pt below the best fixed lambda (tuning is *not* irrelevant for today's rule), but even that lambda stays 9-14 pt (l=512/1024 R) and 9-11 pt (l=1024 fused) below exact: FD 71.70/74.05, RFD 69.77/72.57 vs 82.6/83.13, i.e. the sketch is incapable at l<=1024 whatever lambda is used.
- l=2048 halves the gap but is still short (R -5.1/-5.3, fused -3.8/-4.7) at 319 MiB; at the oracle lambda Delta_eff/lambda = 4.7/4.95 (FD: optimum sits at lambda ~ Delta) and 1.3e3/2.5e2/7.3e6 (RFD: lambda << Delta/2), Delta_eff/trace(G) = 1.4e-6..2.9e-5, so the loss is the dropped C-complement / small-eigen directions, not the a-priori spectral bound. Verdict: no single or per-task lambda makes the sketch competitive; pilot stays blocked as an accuracy claim, and any keep would need a Delta-scaled lambda rule plus re-picked memory point.
