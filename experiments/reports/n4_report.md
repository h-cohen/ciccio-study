# N4 confirmatory report — one training-free, exemplar-free method for all five TSCIL datasets (rule R3)

Pre-registration: `PREREG_N4.md` (commit d6bd50c). Method: dual-head fusion R3 of `src/x26_*`
(`f(c) = w z(s_G)(c) + (1 - w) z(s_R)(c)`, `w` chosen once per run on task-0 VAL rows from
{0, 0.25, 0.5, 0.75, 1} and frozen; per-sample z over currently seen classes). No SGD, no backprop, no stored
exemplars; every shared statistic (whitening, MiniRocket biases/quantiles, standardization, PCA, GCV lambda) is fitted
on task-0 data only or is data-free.

- Branch G = PREREG_N2 variant A: whitened `[x_w, |x|, MA(|x|,8)]`, MiniRocket fixed kernels, bias-free MPV0, task-0
  standardization + PCA-64, per-class full-covariance GMM K = 32 (cap `floor(n_c/10)`), fitted once per class.
- Branch R = PREREG_N3_WISDM: MiniRocket (PPV + MPV at task-0 biases) on `[x, |x|, MA(|x|,8)]` + per-channel EMG +
  channel-covariance features, task-0 standardization, ReLU lift M = 40 000, exact recursive ridge, lambda re-chosen
  per task by GCV from sufficient statistics.

Protocol: 5 datasets x class orders 0-4 (`RandomState(1234+o)`) x seeds 0-4 = 25 runs per dataset (125 total),
2 classes per task, TSCIL final `A_T` on the official test split only. The five order-0 seed-0 x26 exploration runs
are regular runs of the fixed method, reused unchanged (`source: x26_reuse`) and **included** in all primary means as
pre-registered; the 24-run means excluding them are reported alongside. Statistics: mean and SD over the 25 runs,
95 % CI = t (df = 4) over the five **order-level** means (t = 2.7764). The SD column is the SD of the 25 run values;
the CI uses the SD of the 5 order means (also shown). Verdict vs TRACE: WIN if the CI lower bound > reference, TIE if
the CI contains it, LOSS otherwise.

## Result summary

All 125/125 planned runs completed: exactly one accepted record per (dataset, order, seed), every record `status: ok`,
no dry runs, no failed records, no cell excluded or dropped. **5/5 datasets WIN against TRACE, and the 5-dataset mean
WINs against both TRACE 88.85 and TS-ACL 84.61.**

## Per dataset — final TSCIL `A_T` (rule R3, 25 runs)

| dataset | runs | mean `A_T` | SD | SD (order means) | 95 % CI | TRACE | delta | verdict |
|---|---|---|---|---|---|---|---|---|
| HAR | 25/25 | 95.84 | 0.70 | 0.65 | [95.04, 96.64] | 90.06 | +5.78 | **WIN** |
| UWave | 25/25 | 97.88 | 0.17 | 0.08 | [97.77, 97.98] | 93.22 | +4.66 | **WIN** |
| DailySports | 25/25 | 99.52 | 0.10 | 0.05 | [99.46, 99.58] | 98.52 | +1.00 | **WIN** |
| WISDM | 25/25 | 82.87 | 0.77 | 0.68 | [82.03, 83.71] | 80.02 | +2.85 | **WIN** |
| GrabMyo | 25/25 | 90.89 | 0.74 | 0.75 | [89.97, 91.82] | 82.46 | +8.43 | **WIN** |

## Per dataset — incremental metrics, memory, runtime (rule R3, 25 runs)

Memory is the retained state of each branch as reported by the run (branch G + branch R), in MiB.

| dataset | avg inc | forgetting | MiB G | MiB R | MiB total | time (s) | time range (s) |
|---|---|---|---|---|---|---|---|
| HAR | 95.54 ± 2.43 | 1.23 ± 1.03 | 3.4 | 6103.8 | 6107.2 | 151 ± 22 | 84 - 221 |
| UWave | 98.48 ± 0.36 | 0.59 ± 0.24 | 1.4 | 6103.8 | 6105.2 | 124 ± 18 | 75 - 143 |
| DailySports | 99.33 ± 0.16 | 0.21 ± 0.08 | 8.3 | 6103.8 | 6112.1 | 259 ± 83 | 168 - 467 |
| WISDM | 88.16 ± 2.18 | 5.60 ± 0.77 | 9.5 | 6103.8 | 6113.3 | 488 ± 264 | 240 - 1312 |
| GrabMyo | 94.63 ± 0.38 | 3.47 ± 0.30 | 8.4 | 6103.8 | 6112.3 | 15601 ± 4171 | 5134 - 23722 |

Values are mean ± SD over the 25 runs. Branch R's retained state is constant by construction (fixed 40 000-wide lift,
sufficient statistics only, 6103.8 MiB); branch G's is 1.4-9.5 MiB (GMM sufficient statistics, no exemplars). Total
retained state is ~5.97 GiB in every dataset. Runtime is wall-clock per run (features + head + all tasks), dominated by
branch R on GrabMyo (mean 14835 s of the 15601 s); 8 of the 125 runs ran on CPU (DailySports 1, WISDM 2, GrabMyo 5,
see Run notes). GrabMyo's mean is 4 h 20 min per run; the other four datasets are 2.1-8.1 min.

## Per-order `A_T` means (order 0-4)

| dataset | o0 | o1 | o2 | o3 | o4 | mean |
|---|---|---|---|---|---|---|
| HAR | 95.64 | 95.46 | 95.43 | 96.98 | 95.69 | 95.84 |
| UWave | 97.87 | 97.74 | 97.96 | 97.88 | 97.93 | 97.88 |
| DailySports | 99.48 | 99.54 | 99.56 | 99.45 | 99.56 | 99.52 |
| WISDM | 82.45 | 83.43 | 83.18 | 83.40 | 81.90 | 82.87 |
| GrabMyo | 89.62 | 91.05 | 91.31 | 90.95 | 91.54 | 90.89 |

## Robustness — 24-run means excluding order 0, seed 0 (pre-registered secondary analysis)

Delta = 24-run order-level mean minus 25-run order-level mean.

| dataset | mean `A_T` (24 runs) | SD | 95 % CI | TRACE | verdict | delta |
|---|---|---|---|---|---|---|
| HAR | 95.85 | 0.71 | [95.04, 96.64] | 90.06 | **WIN** | -0.00 |
| UWave | 97.87 | 0.18 | [97.77, 97.98] | 93.22 | **WIN** | -0.00 |
| DailySports | 99.52 | 0.10 | [99.45, 99.58] | 98.52 | **WIN** | -0.00 |
| WISDM | 82.86 | 0.78 | [81.96, 83.71] | 80.02 | **WIN** | -0.03 |
| GrabMyo | 90.95 | 0.70 | [89.96, 91.82] | 82.46 | **WIN** | -0.00 |

Excluding the exploration runs changes no mean by more than 0.03 pt and no verdict.

## Five-dataset mean (rule R3)

Mean over the five per-dataset order-level means; CI over the five order-level 5-dataset values (t, df = 4).

| comparison | reference | mean `A_T` | SD | 95 % CI | delta | verdict |
|---|---|---|---|---|---|---|
| 5-dataset vs TRACE | 88.85 | 93.40 | 0.26 | [93.07, 93.73] | +4.55 | **WIN** |
| 5-dataset vs TS-ACL | 84.61 | 93.40 | 0.26 | [93.07, 93.73] | +8.79 | **WIN** |

Per-order 5-dataset means: o0 93.01, o1 93.45, o2 93.49, o3 93.73, o4 93.32. For reference (same rule, 24 runs
excluding order 0 seed 0): 93.39, 95 % CI [93.04, 93.74], WIN vs TRACE and vs TS-ACL.

## Chosen fusion weight `w`

| dataset | w = 0 | w = 0.25 | w = 0.5 | w = 0.75 | w = 1 | modal w |
|---|---|---|---|---|---|---|
| HAR | 0 | 0 | 0 | 25 | 0 | 0.75 |
| UWave | 0 | 0 | 0 | 25 | 0 | 0.75 |
| DailySports | 0 | 0 | 0 | 25 | 0 | 0.75 |
| WISDM | 0 | 0 | 0 | 25 | 0 | 0.75 |
| GrabMyo | 0 | 0 | 0 | 25 | 0 | 0.75 |

All 125 runs froze `w = 0.75`. This is a deterministic tie-break, not 125 independent agreements: in every run the
task-0 VAL accuracy of `w = 0.75` and `w = 1` is **exactly equal** (difference 0.000 pt in all 125 runs), while
`w = 0.5` is already worse than `w = 0.75` by 4.55-32.54 pt depending on the run. The selection rule
`argmax (val_acc, -w)` therefore returns the lowest of the tied optima, 0.75, in every run. The equality is consistent
with the frozen task-0 branch scores, where G reaches 79-100 % and R 32-70 % VAL accuracy, so the extra 0.25 of R weight
does not reorder the VAL predictions. Consequence for interpretation: the operating point is effectively fixed by the
protocol, and the method's performance is not evidence that 0.75 is optimal; the VAL-selected region is simply flat
between 0.75 and 1.

Open item that must be reported rather than diagnosed away (`RESEARCH_STATE.md`, unresolved 2): branch R is close to
chance on the task-0 VAL rows (~46-55 % on 2 classes in the 10-run diagnostic) although its final `A_T` is the stronger
of the two branches on four of five datasets, so `w` was selected while one branch looked broken; the per-run
diagnostic is `experiments/reports/n4_selection_diag.md`, and the technical cause (GCV lambda at task 0, or score
scale) is undiagnosed. At `w = 0.75` the task-0 decision is dominated by the G term (weight 0.75 on G, 0.25 on R).

## Supplementary — branch-only `A_T` (same runs, no fusion)

| dataset | G only (R0a) | R only (R0b) | R3 | R3 - R |
|---|---|---|---|---|
| HAR | 82.40 | 96.89 | 95.84 | -1.05 |
| UWave | 94.09 | 97.82 | 97.88 | +0.05 |
| DailySports | 96.07 | 99.55 | 99.52 | -0.03 |
| WISDM | 59.52 | 83.49 | 82.87 | -0.62 |
| GrabMyo | 90.17 | 76.08 | 90.89 | +14.81 |

The two branches fail on different datasets (G on WISDM, R on GrabMyo); fusion is what makes one method cover all
five, and it is what lifts GrabMyo from 76.08 for R alone (6.4 pt below TRACE) to 90.89. The cost is small on HAR
(-1.05) and WISDM (-0.62). These branch-only rules were not pre-registered as decision candidates for N4 and are
context only.

## Cross-checks

- `grabmyo_o0_s0` R3 `A_T` = 89.63467, identical to the x26 reference 89.63 (`source: x26_reuse`, CPU run).
- `wisdm_o0_s0` R3 `A_T` = 83.1316, identical to the x26 rerun reference 83.13 (`source: x26_reuse`). The older x26
  first-run WISDM value 83.91 is not used anywhere in this report.
- Slow regression tests defined in `experiments/specs/n4_debug_fix.md` pass: GrabMyo order 0 seed 0 rule R3 =
  89.63 ± 0.05 (wall 8:53:08) and WISDM order 0 seed 0 rule R3 = 83.13 ± 0.05 (410 s), both within tolerance.
- Every number above was recomputed from `results/raw_n4/*/metrics.json` and cross-checked against the 125
  `"exp_id": "n4"` records in `experiments/results.jsonl`: 125 unique run_ids, no duplicates, zero `A_T(R3)`
  discrepancies, every (dataset, order) cell has exactly 5 seeds.

## Disclosure — x26 runs that predate the pre-registration

The run ledger (`experiments/results.jsonl`, `exp_id: x26`) contains sixteen x26 orders 1-4 seed-0 runs for HAR, UWave,
DailySports and WISDM timestamped 2026-11-27 15:05-15:21, i.e. **before** the PREREG_N4 commit `d6bd50c`
(2026-11-27 15:51:54), while `PREREG_N4.md` defines exploration as order 0 seed 0 only. They are disclosed here in full.
None of them enters any mean, CI or verdict in this report (the only x26 records reused by N4 are the five order-0
seed-0 runs).

| dataset | x26 run (order, seed) | timestamp | x26 rule R3 `A_T` |
|---|---|---|---|
| DailySports | o2 s0 | 2026-11-27 15:05:31 | 99.49 |
| WISDM | o1 s0 | 2026-11-27 15:06:42 | 83.61 |
| WISDM | o4 s0 | 2026-11-27 15:06:48 | 82.93 |
| UWave | o1 s0 | 2026-11-27 15:08:39 | 97.65 |
| UWave | o2 s0 | 2026-11-27 15:08:49 | 98.04 |
| WISDM | o3 s0 | 2026-11-27 15:09:01 | 83.50 |
| DailySports | o1 s0 | 2026-11-27 15:09:04 | 99.35 |
| WISDM | o2 s0 | 2026-11-27 15:09:10 | 83.83 |
| DailySports | o4 s0 | 2026-11-27 15:10:27 | 99.63 |
| UWave | o3 s0 | 2026-11-27 15:10:46 | 97.90 |
| HAR | o1 s0 | 2026-11-27 15:11:01 | 95.40 |
| UWave | o4 s0 | 2026-11-27 15:11:07 | 98.17 |
| HAR | o2 s0 | 2026-11-27 15:11:10 | 95.54 |
| HAR | o3 s0 | 2026-11-27 15:11:25 | 97.21 |
| HAR | o4 s0 | 2026-11-27 15:13:02 | 95.62 |
| DailySports | o3 s0 | 2026-11-27 15:21:14 | 99.49 |

The contradiction with `x26_report.md` (which states the orders 1-4 tie-break phase did not fire) is recorded in
`EXPERIMENT_MAP.md` and `RESEARCH_STATE.md` (unresolved 1). **Whether these runs influenced the choice of rule R3 is
[NEEDS INPUT]: this is flagged for the user and is not answered in this report.**

## Run notes (operational; no effect on any reported number)

- **2026-11-27 23:54 — user-ordered stop** of all runs (usage reset), with N4 at 10/125. In-flight runs were discarded
  and recomputed by the launcher's skip-existing rule. Execution was handed to the project's `RUNBOOK_AGENT.md`
  (launcher plus watchdog pid 2110737 with a 15 GB available-RAM guard), which brought the sweep back up after midnight
  (`experiments/AGENT_STATUS.md`, 00:26).
- **Periodic worker SIGTERMs during 28 Nov** were the runbook watchdog's RAM-guard kills (RAM guard threshold 15 GB
  available); the dispatcher retried every affected run, so no cell was lost or excluded.
- **2026-11-28 18:33 — one deliberate kill** of the `grabmyo_o2_s0` worker after 18.1 h: it had been pathologically
  slow (branch-R task-8 silent for > 15 h against 4.2-4.4k s in peer runs, progressive slowdown since task 5) while
  CPU-active. Auto-rerun per the runbook; the retry completed in 23722 s and is the run of record (the sweep's maximum
  runtime).
- **2026-11-27 — one RAM near-OOM episode** (224/251 GB) led to killing the two least-advanced GrabMyo jobs to protect
  four jobs at tasks 7/8; both were recomputed (reruns, not exclusions).
- **GPU contention:** the OOM/kill events on the shared node came from other users' processes. The dispatcher fell back
  to CPU each time, so 8 of 125 runs executed on CPU (DailySports 1, WISDM 2, GrabMyo 5). Same code path and same
  float64 math, only slower; those wall-clock times (and GrabMyo's mean) are upper bounds on GPU runtime.
- **Orchestrator session contributions:** the original sweep launch; the SSYEVD root-cause fix (CPU `eigh` routed
  through scipy float64 `driver='evr'`) together with dispatcher hardening, independently reviewed and approved
  (`experiments/reviews/n4_debug_fix_r2.md`); the relaunch of the regression tests after the user stop; periodic
  monitoring logged in `experiments/AGENT_STATUS.md`; a SIGSTOP/SIGCONT RAM throttle of 3 workers at ~12:30-15:10 on
  28 Nov (resumed cleanly; wall clock only); and removal of one stray duplicate regression test.
- The `evr` fix changes numerical routing only: ridge/GCV and GMM math are unchanged, and the fix was validated by
  reproducing 89.63 (GrabMyo) and 83.13 (WISDM) to 0.01.

## Provenance

- Run records: `results/raw_n4/<dataset>_o<order>_s<seed>/metrics.json` (125/125, `status: ok`), plus the one-line
  summary per run in `experiments/results.jsonl` (`"exp_id": "n4"`).
- Rule R3 recomputation from the cached branch scores: `results/raw_n4/<run>/scores.npz` (`G_t*`, `R_t*`, float32) via
  `uv run python -m src.n4_run --stage fuse`, which also checks the recomputation against the stored numbers.
- The five order-0 seed-0 records are copied unchanged from `results/raw_x26` (`source: x26_reuse`).
- Aggregation: mean/CI computed from the run records above with t (df = 4) over the 5 order-level means; no value in
  this report is estimated or interpolated.
- Report written 2026-11-29 after full verification of the auto-generated draft against the raw run records.
- Code provenance: the 120 fresh N4 records report `git_hash d6bd50c` (HEAD at run time) and the 5 `x26_reuse` records
  report `c35dca8`; the N4 code (`src/n4_run.py`, `src/n4_gpu.py`, `tests/test_n4.py`, `scripts/n4_launch.sh`) is
  untracked in the working tree, so the recorded hashes identify the commits at run time rather than the exact code
  tree that produced them. Committing the N4 code is pending user authorization.
