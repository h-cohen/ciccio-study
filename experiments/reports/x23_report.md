# x23_l2_incr — exact (no-SGD) incremental heads on the leak-free L2 features

GrabMyo, 2 classes/task, real task-incremental stream (A_T), seed 0. Features: x19 `L2` = x16 F-R ROCKET PPV (10k data-free kernels on `[x, |x|, env]`) + channel-covariance log-map extras, data-free scaling `b` (PPV centred at 0.5 then / 0.5, covariance entries / sqrt(406)); no task-0 z-score of the L2 block. Every fitted statistic that is not the classifier itself (PCA basis, lift standardiser) uses the task-0 fit rows of the order under test only; test is reporting only; the GCV lambda sees fit statistics only.

| head | order | A_T | avg inc | forgetting | mem MiB | time s |
|---|---|---|---|---|---|---|
| H1 | 0 | 73.84 | 83.74 | 7.83 | 21.3 | 128 |
| H2-256 | 0 | 73.10 | 83.19 | 7.76 | 74.5 | 165 |
| H2-K8 | 0 | 70.24 | 81.98 | 10.17 | 13.3 | 128 |
| H3 | 0 | 66.00 | 21.37 | 0.00 | 1527.4 | 270 |
| H5 | 0 | 68.63 | 74.62 | 11.45 | 12219.2 | 1804 |
| H6 | 0 | 73.84 | 83.74 | 7.83 | 1548.7 | 0 |

### Diagnostic (not part of H1-H6): the same heads with the **task-0 z-score** of the L2 block (x16 variant "a", fitted on task-0 fit rows only)

| head | order | A_T | avg inc | forgetting | mem MiB | time s |
|---|---|---|---|---|---|---|
| H1z | 0 | 72.24 | 82.64 | 9.60 | 21.4 | 148 |
| H3z | 0 | 72.34 | 68.03 | 9.58 | 1527.4 | 212 |

A_T = mean over tasks of that task's test accuracy after the final task; avg inc = mean over steps of the seen-class pooled accuracy; forgetting = mean over tasks of (best post-arrival accuracy − final accuracy); mem = fp32 retained state (ridge: primal `(M+1)^2` + `(M+1)`×classes + 2(M+1); GMM: PCA mean/basis + weights/means/Cholesky factors). The Gaussian `R` lift of H3/H4/H5 is regenerable from its seed; its fp32 size is recorded in `results/raw_x23`.

## Findings

1. **Leak contract.** Only the task-0 fit rows of the order feed the PCA basis (H1/H2) and the lift standardiser (H3/H4/H5); the GCV lambda uses fit statistics only (`G`, `C`, `n`); val/test are never read by a fitted quantity. `tests/test_x23.py` asserts this (corrupting every non-task-0 row leaves the PCA basis and the lift mean/std bit-identical; corrupting val/test leaves the lambda sequence and the ridge weights identical), plus GMM batch == incremental, recursive ridge == one-shot statistics == closed-form solve, and dual-Gram GCV == x9 sample GCV.

2. **Two numerical bugs were found and fixed during the run** (they changed the numbers, so they are recorded):
   * the x14 standardiser floor (1e-8) is unsafe for a ReLU lift: 4894/20000 lifted columns are identically 0 on the task-0 rows and ~5500 have std < 1e-3 (median 0.064), so three near-degenerate columns were amplified to |value| ~ 4.7e5 and dominated the ridge/GCV (A_T 7.5). The std is now floored at 1e-2 x median(std) over task-0 rows and such columns are left unscaled;
   * the ridge emits score columns in class-arrival order while test labels are global class ids; the first evaluation compared the two directly (A_T near chance). Columns are now relabelled to global class ids (the GMM path had the same mistake).
   `experiments/results.jsonl` is append-only, so it also contains the superseded first-pass rows (same `run_id`, A_T 7-15); the values in this report are the corrected ones.

3. **Head comparison (order 0).** The per-class full-covariance GMM on PCA-128 is the best and cheapest head (A_T 73.84, 21.3 MiB); PCA-256 costs 3.5x the memory for -0.7 pt and K=8 loses 3.6 pt. The exact recursive ridge on the 20k ReLU lift reaches 66.0 at 1527 MiB and its 8-lift ensemble 68.6 at 12219 MiB, i.e. the ensemble buys 2.6 pt for 8x the memory and still trails the GMM. The H6 fusion weight chosen on task-0 VAL collapses to a = 1.0 (all GMM), so H6 reproduces H1 exactly (its 0 s is the fusion step only, the component heads are counted once).

4. **Why the generative head is not the ceiling here.** The data-free PPV block is strongly low-rank (PCA-128 explains 86% of the variance; top PC std 10.4 vs 1.6-3.1 for the next ones) and none of the heads reaches the offline arc-cos 84.43: a linear ridge on the same 128-d subspace gets 52.3 offline, nearest-centroid 27.3, and the exact arc-cos kernel ridge on the full 10406-d block 84.43 (x19). The gap between 73.8 (GMM) and 84.4 (kernel ridge) is head capacity, not feature information.

5. **Caveat on the 84.43 reference.** `x19_calibration.arc_cos_ridge` calls `fit_task0_stats(..., with_pca=False)` and `transform_frozen`, i.e. the 84.43 row *does* apply a task-0 z-score on top of the data-free scaling `b`, although the x19 spec text says scaling `b` only. H1-H5 here follow the instruction and skip that z-score; the `-z` rows above repeat H1/H3 with it (task-0 fit rows only): the GMM loses 1.6 pt, the ridge gains 6.3 pt (H3z 72.34), so the z-score matters mostly for the lift.

6. **H4 (M = 40000) is missing from the table.** Its last two tasks need the dual sample Gram (28888^2 float32 = 3.3 GiB) plus the cuSOLVER eigenvector/workspace buffers (~10 GiB in total) on an 11 GiB card; on the shared 2080 Ti pool every attempt was pre-empted by another job before the final task (eight attempts, documented in `experiments/logs/x23_h4_*.log`), and the CPU fallback costs ~10 h per run. The 20k-vs-8x20k comparison (H3 66.0 vs H5 68.6) and H1 73.8 carry the conclusion; H4 (a single 40k lift, ~6.1 GiB of primal state) was not obtained. `--wait-vram-sec` and `--eigh-mode host` exist to retry it on an idle card.

7. **Time** includes waiting for free VRAM and CPU starvation (load average 35-110 on 40 shared cores during the runs), so it is an upper bound rather than a throughput measurement.

8. **Gate.** No head reaches the 78.0 order-0 gate (best: H1 = 73.84), so the pre-registered follow-up (orders 0-4, mean ± SD, 95% CI vs TRACE 82.46) is not triggered. All runs are order 0, seed 0.


## Gate (> 78.0 at order 0): orders 0-4, mean ± SD, 95% CI vs TRACE 82.46

No head cleared the gate at order 0 so far.

