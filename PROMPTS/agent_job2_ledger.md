# Sub-agent task: JOB 2 — Ledger backfill (bookkeeping only, no research decisions)

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. Always `cd` there first.
You make NO research decisions, NO code changes, NO reruns. Follow the task exactly, then report.

## TASK (quoted from RUNBOOK_AGENT.md, Job 2)
Append missing run records to `experiments/results.jsonl` using the existing JSON schema (see any existing line).
Use `flock experiments/results.jsonl.lock` around appends. Never edit or delete existing lines.
- N1: one record per row of `results/registry.csv` not starting with `dry_`; `exp_id` = `n1`; notes `backfill`.
- N3: one record per `results/raw_n3w/*/metrics.json`; `exp_id` = `n3w`; notes `backfill`.
- N4: one record per `results/raw_n4/*/metrics.json` whose run_id has no `"exp_id": "n4"` line yet.
Check: N1 C1 mean over the 5 datasets (each dataset = mean of its 25 runs; then mean of 5) is 82.27 +- 0.01;
N3 WISDM mean of 25 runs is 83.48 +- 0.01. Write counts and these two checks into `AGENT_STATUS.md`.

## NOTES
- The N4 sweep is running concurrently (10/125 finished at dispatch time) and the N4 dispatcher itself already
  appends `"exp_id": "n4"` records as runs finish — so only backfill N4 runs that are finished AND missing from the
  ledger right now. Do not wait for the sweep to finish.
- First inspect one existing `results.jsonl` line per `exp_id` (n1 if present, n3w if present, n4) to copy the exact
  JSON schema (keys, nesting). Match the existing schema exactly.
- Compute the two verification means with throwaway code run from stdin (e.g. `uv run python - <<'EOF' ... EOF`);
  do NOT save any script file into the repo.
- The two checks are pass/fail against the stated targets; report the numbers, do not interpret them.
- After finishing, append ONE line to `experiments/AGENT_STATUS.md`:
```
<YYYY-MM-DD HH:MM> | JOB 2 | STATUS ok | ledger backfill: n1 +X, n3w +Y, n4 +Z records | checks N1 C1 mean <val> (target 82.27+-0.01) PASS|FAIL, N3 WISDM mean <val> (target 83.48+-0.01) PASS|FAIL | NEXT none
```
If something fails: `STATUS failed` + `FAILURE CLASS data|code|environment | KEY ERROR <one line> | LOG <path>`.

## REPORT (max 15 lines)
Records added per experiment (n1, n3w, n4); `results.jsonl` line count before/after; the two check values with
PASS/FAIL; any rows/files you could not parse (with run_id).

## ALLOWED
Read: `results/registry.csv`, `results/raw_n3w/*/metrics.json`, `results/raw_n4/*/metrics.json`,
`experiments/results.jsonl` (use grep/tail/head for matching; full read only if needed to collect existing run_ids).
Write: append new lines to `experiments/results.jsonl` (only inside `flock experiments/results.jsonl.lock`);
append to `experiments/AGENT_STATUS.md`; throwaway parsing code via stdin only (no script files saved anywhere).

## FORBIDDEN (from RUNBOOK "Forbidden")
Editing or deleting existing `results.jsonl` lines; new experiments; method or parameter changes; any edit under
`src/`, `scripts/`, `tests/`, `PREREG*.md`; saving scripts into the repo; git commit, push, reset, clean; `rm -rf`;
`pkill -f`; killing any process; using test data for any choice; interpreting results scientifically.
