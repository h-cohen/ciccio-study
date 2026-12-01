# RUNBOOK for the execution agent (no research decisions) — written 2026-11-28

You are an execution agent. Follow these steps exactly. Do NOT change any method, parameter, data split, or code
logic. Do NOT start any experiment not listed here. Do NOT commit or push. If anything below fails twice, STOP and
write the failure into `experiments/AGENT_STATUS.md` (format at the end), then wait.

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. Always `cd` there first.

## State at hand-off (2026-11-28 ~00:10)
- All runs were stopped on purpose by the orchestrator. No project process is running.
- N4 (pre-registered in `PREREG_N4.md`): 10 of 125 runs finished, in `results/raw_n4/<dataset>_o<o>_s<s>/metrics.json`:
  dailysports_o0_s0, grabmyo_o0_s0..s3, grabmyo_o1_s0, har_o0_s0, har_o1_s0, uwave_o0_s0, wisdm_o0_s0.
- The launcher skips finished runs, so restarting it continues where it stopped. Stale files in `experiments/locks/`
  are flock files and are safe to leave.

## Job 1 — Finish N4 (the main job, ~2–3 days)
1. Start (once):
   ```bash
   cd /mnt5/home/hadar/projects/minirocket-incremental-learning
   nohup bash scripts/n4_launch.sh > experiments/logs/n4_launch_resume.log 2>&1 &
   echo $! > experiments/pids/n4_supervisor.pid
   ```
   The script restarts its own dispatcher if it dies and writes the dispatcher PID to `experiments/pids/n4.pid`.
2. After 60 s check it is alive: `ps -p $(cat experiments/pids/n4_supervisor.pid) -o pid,etime`.
3. Every 30–60 min:
   - Progress: `ls results/raw_n4/*/metrics.json | wc -l` (target 125).
   - RAM: `free -g` (column "available"). **If available < 15 GB**: find the newest worker
     `ps -eo pid,etimes,args --sort=etimes | grep "[s]rc.n4_run --job" | head -n 1` and `kill <that pid>`.
     It will be rerun automatically. Never use `pkill -f`. Never kill anything that is not `src.n4_run` or the
     N4 launcher.
   - Append one line to `experiments/AGENT_STATUS.md`: `<time> | n4 <count>/125 | RAM avail <G> | notes`.
4. If the supervisor is dead and count < 125: restart once with step 1. If it dies again within 1 h: STOP, report.
5. Done when count = 125 and no `src.n4_run` processes remain.
Notes: GrabMyo runs take ~3–4 h and ~37 GB RAM each (CPU); other datasets are minutes to ~1 h.

## Job 2 — Ledger backfill (can run while Job 1 runs; bookkeeping only)
Append missing run records to `experiments/results.jsonl` using the existing JSON schema (see any existing line).
Use `flock experiments/results.jsonl.lock` around appends. Never edit or delete existing lines.
- N1: one record per row of `results/registry.csv` not starting with `dry_`; `exp_id` = `n1`; notes `backfill`.
- N3: one record per `results/raw_n3w/*/metrics.json`; `exp_id` = `n3w`; notes `backfill`.
- N4: one record per `results/raw_n4/*/metrics.json` whose run_id has no `"exp_id": "n4"` line yet.
Check: N1 C1 mean over the 5 datasets (each dataset = mean of its 25 runs; then mean of 5) is 82.27 +- 0.01;
N3 WISDM mean of 25 runs is 83.48 +- 0.01. Write counts and these two checks into `AGENT_STATUS.md`.

## Job 3 — Read-only diagnostic (no reruns, no code edits)
For every finished N4 run, read its `metrics.json` `selection` block and write a table to
`experiments/reports/n4_selection_diag.md`: run | task-0 VAL acc branch G | task-0 VAL acc branch R | chosen w |
R3 A_T | R0a A_T | R0b A_T. Add one line: how many runs have branch R task-0 VAL acc < 60%.
Do not interpret, do not fix anything.

## Job 4 — N4 report (only after Job 1 reaches 125)
Write `experiments/reports/n4_report.md` exactly per `PREREG_N4.md`, section "Evaluation" and "Decision rules":
- Per dataset: mean +- SD of `rules.R3.final_acc` over 25 runs; 95% CI = t(df=4) over the 5 order-level means
  (order-level mean = mean over its 5 seeds); verdict WIN if CI low > TRACE, TIE if CI contains TRACE, else LOSS.
  TRACE: har 90.06, uwave 93.22, dailysports 98.52, wisdm 80.02, grabmyo 82.46.
- 5-dataset mean: for each order, mean over datasets of the order-level means; CI t(df=4) over those 5 values;
  verdicts vs 88.85 and vs 84.61.
- Same tables for R0a and R0b (branch-only) as extra rows.
- Robustness: means excluding each dataset's `o0_s0` run (24 runs).
- Disclosure table: also report per-dataset means excluding (order 1–4, seed 0) cells for har, uwave, dailysports,
  wisdm (these were seen during exploration run x26).
- Distribution of chosen w per dataset; mean retained MiB and time.
Then ask an independent reviewer agent (different model family) to recompute the 5-dataset mean and the GrabMyo CI
from the raw files; record "REVIEW: match/mismatch" in `AGENT_STATUS.md`.

## Forbidden
New experiments, method or parameter changes, any edit under `src/`, `scripts/`, `tests/`, `PREREG*.md`; git commit,
push, reset, clean; `rm -rf`; using test data for any choice; interpreting results scientifically.

## AGENT_STATUS.md entry format
```
<YYYY-MM-DD HH:MM> | JOB <n> | STATUS ok|running|failed|done | <one-line facts> | NEXT <action>
```
On failure add: `FAILURE CLASS config|data|environment|memory|numerical|code | KEY ERROR <one line> | LOG <path>`.
