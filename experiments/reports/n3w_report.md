# N3-WISDM confirmatory report — MiniRocket PPV+MPV (task-0) + 40k lift + recursive ridge GCV

Configuration: `F2 + H3` exactly as pre-registered in `PREREG_N3_WISDM.md` (commit `2fc6425`):
MiniRocket 10k fitted on task-0 FIT rows only, pooling PPV and MPV at those biases, plus the
per-channel EMG and channel-covariance log-map features (d = 20 022); standardisation from task-0
fit rows, frozen; fixed Gaussian ReLU lift M = 40,000 (seeded); exact recursive ridge with
per-task exact GCV lambda (logspace(-3, 7, 21)); no SGD, no stored exemplars.

Runs: WISDM, TSCIL protocol, class order `RandomState(1234 + o)`, 2 classes/task, 9 tasks,
per-task stratified 80/10/10 split (seed-controlled), test used for reporting only.
25 runs = orders 0-4 x seeds 0-4. The seed controls the split, the lift matrix and the
MiniRocket randomness. The 5 seed-0 runs are the x25 exploration runs of the same fixed
configuration and are reused (marked `seed 0`, `note_seed0` in their metrics) per the
pre-registration; the 20 seeds 1-4 runs are new (per-run metrics in
`results/raw_n3w/wisdm_o<o>_s<s>/metrics.json`).

## All 25 runs (A_T, %)

| order | s0 | s1 | s2 | s3 | s4 | mean | SD |
|---|---|---|---|---|---|---|---|
| 0 | 82.57 | 82.51 | 82.15 | 82.42 | 81.92 | 82.31 | 0.27 |
| 1 | 84.34 | 84.61 | 85.13 | 84.87 | 85.32 | 84.86 | 0.39 |
| 2 | 85.00 | 84.73 | 84.12 | 84.69 | 83.95 | 84.50 | 0.44 |
| 3 | 84.04 | 84.21 | 83.76 | 84.20 | 84.31 | 84.10 | 0.21 |
| 4 | 81.95 | 81.59 | 81.46 | 81.24 | 81.99 | 81.65 | 0.32 |

Per-run avg incremental accuracy: 86.79 / 90.73 / 91.36 / 89.54 / 88.10 (order-level means);
avg forgetting: 6.19 / 6.01 / 6.45 / 6.77 / 7.44. Retained head state 6104 MiB per run.

## Primary result (25 runs)

| quantity | value |
|---|---|
| Mean A_T over 25 runs | **83.48** |
| SD over 25 runs (run-level) | 1.33 |
| Mean of the 5 order-level means | 83.48 |
| SD over the 5 order-level means | 1.42 |
| 95% CI over the 5 order-level means (t, df = 4) | **[81.72, 85.24]** |
| TRACE WISDM bar | 80.02 |

## Verdict (decision rule of PREREG_N3_WISDM.md)

WIN: the 95% CI lower bound 81.72 > 80.02 (TRACE). The mean is +3.46 over the bar.

## Robustness: seeds 1-4 only (20 new runs, no seed-0 reuse)

| order | s1 | s2 | s3 | s4 | mean |
|---|---|---|---|---|---|
| 0 | 82.51 | 82.15 | 82.42 | 81.92 | 82.25 |
| 1 | 84.61 | 85.13 | 84.87 | 85.32 | 84.98 |
| 2 | 84.73 | 84.12 | 84.69 | 83.95 | 84.37 |
| 3 | 84.21 | 83.76 | 84.20 | 84.31 | 84.12 |
| 4 | 81.59 | 81.46 | 81.24 | 81.99 | 81.57 |

Mean A_T over seeds 1-4 only: **83.46** (SD 1.38 run-level); order-level means
82.25 / 84.98 / 84.37 / 84.12 / 81.57, 95% CI over the 5 order-level means (t, df = 4)
**[81.64, 85.28]** — same WIN verdict as the 25-run primary.

## Provenance

- Pre-registration: `PREREG_N3_WISDM.md` (commit `2fc6425`), written before the confirmatory runs.
- Runner: `src.x25_run` (x25 "F2 + H3" configuration, unmodified); launcher `scripts/n3w_launch.sh`,
  assembly `scripts/n3w_finish.sh`; launcher PID in `experiments/pids/n3w.pid`.
- 20 new runs under `results/raw_x25/wisdm_F2_H3_o<o>_s<s>/` (seeds 1-4), each also appended to
  `experiments/results.jsonl`; all 25 converted/marked under `results/raw_n3w/`.
- Reported here: 2026-11-27.
