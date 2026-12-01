# Sub-agent task: N4-PH — post-hoc analyses from cached N4 branch scores (no new runs)

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. Always `cd` there first.
No research decisions, no interpretation beyond the facts requested. Authorized by the user.

## Inputs
- 125 runs: `results/raw_n4/<dataset>_o<order>_s<seed>/scores.npz` (keys `G_t*`, `R_t*`, float32 per-task
  branch scores on the test split) and `metrics.json`.
- Existing fusion recomputation: `uv run python -m src.n4_run --stage fuse` (rule R3,
  `f(c) = w*z(s_G)(c) + (1-w)*z(s_R)(c)`, z = per-sample standardization over currently seen classes).
  Reuse its functions (import them); do NOT reimplement the TSCIL A_T metric or the z-fusion differently.

## Step 0 — sanity (stop if it fails)
With w=0.75 your code must reproduce `metrics.json` R3 A_T for all 125 runs to |diff| <= 0.01 pt; R0a (w=1) and
R0b (w=0) likewise. If any run fails, stop and report the run ids and diffs.

## Analyses
A. **w sensitivity (post-hoc, test data):** for w in {0.00, 0.05, ..., 1.00} compute A_T for all 125 runs. Report per
   dataset: mean A_T per w (25 runs) and the 5-dataset mean per w (mean over datasets per order, then over orders).
   Table rows = w, columns = 5 datasets + 5-mean. Also: for each dataset, the w-range over which mean A_T is within
   0.5 pt of the value at w=0.75.
B. **Rank fusion (post-hoc):** replace z(s) by per-sample rank over currently seen classes (rank normalized to
   [0,1]), same w=0.75. Report per-dataset mean A_T and 5-mean, next to R3.
C. **Seed-0-excluded robustness (R3, w=0.75):** use only seeds 1-4 (20 runs per dataset). Report per dataset mean,
   SD, 95% CI = t(df=4) over the 5 order-level means (t=2.7764), verdict vs TRACE (HAR 90.06, UWave 93.22,
   DailySports 98.52, WISDM 80.02, GrabMyo 82.46; WIN if CI lower > ref, TIE if CI contains it, else LOSS), and the
   5-dataset mean with CI and verdict vs TRACE 88.85 and TS-ACL 84.61.

## Code
Put the analysis in `scripts/n4_posthoc.py` (new file, < 200 lines, imports from `src.n4_run`). Run it with `uv run`.
It must write `experiments/reports/n4_posthoc.md` with header line
"POST-HOC analyses on test data — sensitivity only, not used for any selection." and tables A, B, C, plus the
Step-0 sanity line. Also save raw numbers to `results/n4_posthoc/posthoc.json`.

## Final chat report (<= 20 lines)
Sanity pass/fail; for A: 5-mean at w=0, 0.5, 0.75, 1 and the argmax w (report only); B 5-mean; C 5-mean+CI+verdicts.
Append one line to `experiments/AGENT_STATUS.md`: `<YYYY-MM-DD HH:MM> | N4-PH | STATUS ok | <one line> | NEXT none`.

## Allowed
Read `src/`, `results/raw_n4/`. Create `scripts/n4_posthoc.py`, `results/n4_posthoc/`, `experiments/reports/n4_posthoc.md`.
Append to `experiments/AGENT_STATUS.md`.

## Forbidden
Editing `src/`, `tests/`, `PREREG*.md`, any existing results or `metrics.json`; appending to `experiments/results.jsonl`;
running the pipeline (no `--stage` other than importing functions); `rm`; git commit/push/reset/clean; `pkill`;
package changes.
