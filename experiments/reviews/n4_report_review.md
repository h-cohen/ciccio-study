# Independent numeric review — `experiments/reports/n4_report.md` (N4 confirmatory, rule R3)

Reviewer: independent reviewer, different model family from the aggregator that wrote/verified the report.
Method: full recomputation from `results/raw_n4/*/metrics.json` and `experiments/results.jsonl`; report numbers
taken as claims only. Reviewer changed nothing in the report or any artifact.

## VERDICT: CHANGES_REQUIRED

All scientific numbers approved (issue 1 is a provenance sentence, not a number).

## Per-check results

1. **Coverage — PASS.** 125 raw dirs (5×5×5), 125 unique (dataset, order, seed) cells, 125 `"exp_id":"n4"`
   records in `results.jsonl` (125 unique run_ids, no duplicates), cell sets identical, all `status: ok`,
   no dry runs. jsonl `metrics.A_T.R3` vs metrics.json `n4.final_A_T`: 0 discrepancies over 125.
2. **Per-dataset table — PASS (all values match to 2 dp).** Recomputed: HAR 95.84 ± 0.70, SD_o 0.65,
   CI [95.04, 96.64] WIN; UWave 97.88 ± 0.17, 0.08, [97.77, 97.98] WIN; DailySports 99.52 ± 0.10, 0.05,
   [99.46, 99.58] WIN; WISDM 82.87 ± 0.77, 0.68, [82.03, 83.71] WIN; GrabMyo 90.89 ± 0.74, 0.75,
   [89.97, 91.82] WIN. Deltas +5.78 / +4.66 / +1.00 / +2.85 / +8.43 all exact. Per-order means all match.
   24-run robustness table also matches under its stated order-level-mean definition (incl. WISDM delta −0.03).
3. **5-dataset mean — PASS.** Order values 93.01 / 93.45 / 93.49 / 93.73 / 93.32; mean 93.40, SD 0.26,
   CI [93.07, 93.73]; WIN vs TRACE 88.85 (+4.55) and TS-ACL 84.61 (+8.79). 24-run ref 93.39,
   CI [93.04, 93.74] matches.
4. **Cross-checks — PASS.** `grabmyo_o0_s0` R3 = 89.634669 (report 89.63467); `wisdm_o0_s0` R3 = 83.131647
   (report 83.1316). Exact.
5. **Disclosure — PASS.** Exactly 16 x26 (orders 1–4, seed 0) records exist (HAR/UWave/DailySports/WISDM);
   all 16 table rows match the ledger (cells, timestamps 15:05:31–15:21:14 on 2026-11-27, R3 values to 2 dp);
   all precede PREREG commit d6bd50c (git: 2026-11-27 15:51:54). `[NEEDS INPUT]` present. None enters any
   mean/CI/verdict: the only x26 material in `raw_n4` is 5 × `source: x26_reuse` order-0 seed-0; the 16 cells
   were rerun natively post-commit (2 reruns even differ from their x26 values, e.g. dailysports_o3_s0
   99.444 vs x26 99.491).
6. **Regression statements — PASS as stated, with caveat.** Report lines 138–139 state 89.63 ± 0.05 (wall
   8:53:08) and 83.13 ± 0.05 (410 s); logs show `1 passed` in 31988.46 s (8:53:08) and 410.64 s, and the
   spec (`experiments/specs/n4_debug_fix.md` l.71–73) defines exactly these targets/tolerances. Caveat: the
   logs contain no literal numeric verdict lines (only pytest pass + wall time; wisdm log names
   `test_slow_wisdm_o0_s0_r3_reproduces_83_13`, grabmyo log does not name its test).
7. **Sanity — PASS.** avg inc / forgetting / MiB G/R/total / time ± SD / time ranges recomputed for all 125
   runs: every figure in the one-liners matches. w: 125/125 chose 0.75, exact 0.75-vs-1.0 VAL ties in 125/125;
   VAL G 79.15–100.00 (report "79–100"), R 31.82–69.57 (report "32–70"); CPU runs 8 (DailySports 1, WISDM 2,
   GrabMyo 5); GrabMyo branch-R mean 14835 s of 15601 s. Branch-only table (R0a/R0b/R3) exact. 3 random
   spot-checked runs (grabmyo_o3_s1, wisdm_o4_s1, dailysports_o3_s4) consistent.

## Issues

1. **[MINOR — provenance, false statement]** Provenance section: "all 125 records report `git_hash d6bd50c`".
   False: 120 do; the 5 `x26_reuse` records report `c35dca8` (N3-WISDM commit) and predate the prereg commit.
   Suggested text only: "120 native records report d6bd50c; the 5 reused x26 runs report c35dca8". No numeric
   impact.
2. **[TRIVIAL — rounding]** "w = 0.5 is already worse ... by 4.6–32.5 pt": actual range is 4.55–32.54
   (min `uwave_o0_s2` = 4.5455), which rounds to 4.5–32.5, not 4.6–32.5.
3. **[INFO]** Regression logs have no numeric verdict lines (see check 6); the values are supported by the
   passing tests + spec tolerances, not by printed measurements in the logs.

## Prereg acceptance-list coverage

125 runs ✓ · per-dataset CIs/verdicts ✓ · 5-dataset mean CIs/verdicts (vs both refs) ✓ · disclosure table with
[NEEDS INPUT] ✓ · diagnostic reference (`experiments/reports/n4_selection_diag.md`) ✓. Nothing missing.
