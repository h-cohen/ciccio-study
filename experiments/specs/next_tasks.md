# Next tasks for OpenCode agents (queued 2026-11-27, migration)

Each task: objective, scope, allowed/forbidden files, acceptance, report format. T1–T4 are **authorized** (they finish
or document the already-authorized N4 experiment and fix bookkeeping; no new science). T5–T7 are **proposals awaiting
user authorization** — do not run them without it.

Common rules: no new scientific choices; no test-set use; never `pkill -f`; kill only PIDs in `experiments/pids/`;
report <= 20 lines; no secrets/personal data. Roles/models: `AGENT_ROUTING.md`.

## T1 (authorized) — Keep the N4 sweep running to 125 runs
- Role: Ops (`glm-5.3-flash#low`). Launcher PID: `experiments/pids/n4.pid`; launch script `scripts/n4_launch.sh`
  (skip-existing; reruns killed jobs). Output `results/raw_n4/<dataset>_o<o>_s<s>/metrics.json`.
- Every 30–60 min: launcher alive? count of `metrics.json`; free RAM (`free -g`). If free RAM < 15 GB, kill the
  youngest `src.n4_run --job-file` process by explicit PID (it will be rerun). If the launcher dies with runs missing,
  relaunch the same script once (skip-existing) with `nohup`, record PID.
- Acceptance: 125 `metrics.json`, each with `rules.R3.final_acc`. Failure -> `WORKFLOWS/failure-recovery.md` digest.
- Report: `RUN n4 | STATUS | n/125 | RAM | failures | NEXT`.

## T2 (authorized, after T1) — N4 report per PREREG_N4
- Role: Implementation (report script) + independent Reviewer (different family) checks numbers.
- Write `experiments/reports/n4_report.md`: per dataset mean +- SD of R3 `A_T`, 95% CI t(df=4) over 5 order-level
  means, verdict WIN/TIE/LOSS vs TRACE (HAR 90.06, UWave 93.22, DailySports 98.52, WISDM 80.02, GrabMyo 82.46);
  5-dataset mean (per order: mean over datasets; CI over 5 order values) vs 88.85 and 84.61; 24-run robustness
  excluding each dataset's o0 s0; distribution of chosen w; branch-only (R0a, R0b) A_T alongside; avg inc,
  forgetting, retained MiB, time.
- **Disclosure section (required):** list x26 runs with exp_id `x26` (orders 1-4 s0, HAR/UWave/DailySports/WISDM,
  timestamps before 2026-11-27 15:51) and report N4 means with and without those (order, seed) cells.
- Acceptance: reviewer recomputes the 5-dataset mean and one per-dataset CI from raw metrics; match to 0.01.

## T3 (authorized) — Ledger backfill (bookkeeping only)
- Append to `experiments/results.jsonl` (flock, existing schema) one record per N1 run from `results/registry.csv`
  (exp_id `n1`, notes `backfill from registry.csv`) and per N3 run from `results/raw_n3w/*/metrics.json` (exp_id `n3w`),
  only if not already present. Do not alter existing lines. Also append missing N4 runs (only 3 n4 lines exist vs 8
  folders).
- Acceptance: counts per exp_id reported; N1 C1 5-mean recomputed = 82.27; N3 mean = 83.48.

## T4 (authorized, read-only diagnostic of existing N4 outputs) — Ridge branch on task-0 VAL
- Question: why is branch R ~52–55% on task-0 VAL (2 classes) while final A_T is strong? From existing metrics
  (selection block), report per run: task-0 VAL acc of G and R, chosen w, task-0 GCV lambda. Inspect code path that
  scores VAL for R (class->column map, lambda used, score scale). Classify: code bug | expected behaviour.
- No reruns, no code changes. If a bug is found, STOP and report; the user decides (it touches a pre-registered method).

## T5 (proposal, needs user authorization) — Memory reduction of branch R
- Ensembles K x smaller lifts / low-rank G under the same per-task GCV; target < 1 GiB at <= 1 pt loss on x26 order-0.

## T6 (proposal) — Commit code state used for N3/N4
- Commit `src/x25_run.py`, `src/x26_run.py`, `tests/test_x25.py` etc. after review, so paper numbers trace to a commit.
  Requires user consent for commits.

## T7 (proposal) — Paper tables for N2–N4 via `scripts/make_tables.py` after T2.
