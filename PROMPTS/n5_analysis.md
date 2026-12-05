# Sub-agent task: N5-ANALYSIS — confirmatory M=15000 verdicts (+ partial memory curve)

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. `cd` there first.
Do it YOURSELF: no delegation, no automations. Bounded commands. Target <= 45 min. Read-only on results.
The N5 sweep is still running (M=20000 cells): do not touch it, its pid, or its output dirs except reading.

## Rules: `PREREG_N5.md` (read sections Arms, Evaluation, Decision rules). Apply them exactly.
Runs: `results/raw_n5_prereg/m<M>/<dataset>_o<o>_s<s>/metrics.json` (field `final_acc`; also read retained-state MiB,
avg inc acc, forgetting, wall-clock if present). M=40000 reference = N4 R3 (`scripts/make_tables_n4.py` / its records).

## Do
1. Write `scripts/n5_tables.py` (reuse `scripts/make_tables_n4.py` helpers where possible). It must:
   - Verify M=15000 has exactly 125 runs (5 datasets x o0-4 x s0-4), each with a finite `final_acc`; list any gap.
   - Per dataset: mean +- SD over 25 runs; order-level means (mean over seeds per order); 95% CI = t(df=4) over the
     5 order means. 5-dataset mean: per order, mean over datasets; CI over those 5 values.
   - H1: 5-dataset mean vs TS-ACL 84.61, plus mean retained state <= 525 MiB -> WIN/TIE/LOSS per PREREG rule.
   - H2: per dataset vs TRACE (HAR 90.06, UWave 93.22, DailySports 98.52, WISDM 80.02, GrabMyo 82.46) and mean vs
     88.85 -> WIN/TIE/LOSS.
   - Retained-state MiB per dataset (branch R packed Gram + C + counts; branch G; lift weights listed separately).
   - Exploratory curve (no verdicts): for each M in {2500, 5000, 10000, 15000, 20000, 40000} using ONLY seed 0 runs,
     orders 0-4, per dataset and 5-dataset mean, with the count of runs present (M=20000 is partial; label it).
     For M=15000 report the seed-0-only row too, so the curve is like-for-like.
2. Run it; save `results/n5_tables.json` and `results/n5_tables.md`.
3. Report `experiments/reports/n5_report.md` (<= 40 lines): main table (dataset | A_T mean | 95% CI | TRACE | verdict
   | MiB), H1 line, curve table, any gap/anomaly. Numbers only from the records; no interpretation beyond verdicts.

## Status line in `experiments/AGENT_STATUS.md`
`<time> | N5-ANALYSIS | STATUS ok|failed | H1 <verdict> mean <x> [lo, hi] MiB <m>; H2 <per-dataset verdicts> | NEXT orchestrator`
## Allowed
Create `scripts/n5_tables.py`, `results/n5_tables.*`, `experiments/reports/n5_report.md`; status line.
## Forbidden
Editing other code; touching running jobs; `rm`; `pkill`; git; package changes.
