# Sub-agent task: JOB 3 — read-only N4 selection diagnostic (no research decisions)

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. Always `cd` there first.
NO research decisions, NO code edits, NO reruns, NO interpretation. Follow the task exactly, then report.

## TASK (quoted from RUNBOOK_AGENT.md, Job 3)
For every finished N4 run, read its `metrics.json` `selection` block and write a table to
`experiments/reports/n4_selection_diag.md`: run | task-0 VAL acc branch G | task-0 VAL acc branch R | chosen w |
R3 A_T | R0a A_T | R0b A_T. Add one line: how many runs have branch R task-0 VAL acc < 60%.
Do not interpret, do not fix anything.

## NOTES
- 10 N4 runs are currently finished (`ls results/raw_n4/*/metrics.json`); the N4 sweep is still running. Cover the
  runs that are finished when you start; state that count in the report. More runs may finish while you work —
  that is expected and fine.
- The exact key names live inside each `metrics.json`: look at the `selection` block for the branch task-0 VAL
  accuracies and chosen `w`, and under `rules` for `R3`/`R0a`/`R0b` final accuracies (`final_acc` / A_T).
  Read one file first to confirm key names, then parse all.
- Use throwaway code run from stdin (e.g. `uv run python - <<'EOF' ... EOF`); do NOT save any script file
  into the repo.
- Write the table to `experiments/reports/n4_selection_diag.md` (one row per run, sorted by run name), plus the
  one summary line (count of runs with branch R task-0 VAL acc < 60%). Nothing else — no commentary, no
  interpretation, no conclusions.
- Then append ONE line to `experiments/AGENT_STATUS.md`:
```
<YYYY-MM-DD HH:MM> | JOB 3 | STATUS ok | n4_selection_diag.md written for <N> runs; branch R task-0 VAL acc < 60% in <K> runs | NEXT none
```
If something fails: `STATUS failed` + `FAILURE CLASS data|code|environment | KEY ERROR <one line> | LOG <path>`.

## REPORT (max 15 lines)
Number of runs covered; count of runs with branch R task-0 VAL acc < 60%; the file written; any `metrics.json`
missing the `selection` block or the expected keys (with run_id).

## ALLOWED
Read: `results/raw_n4/*/metrics.json`. Write: `experiments/reports/n4_selection_diag.md`; append to
`experiments/AGENT_STATUS.md`; throwaway parsing code via stdin only (no script files saved anywhere).

## FORBIDDEN (from RUNBOOK "Forbidden")
Reruns; new experiments; method or parameter changes; any edit under `src/`, `scripts/`, `tests/`, `PREREG*.md`;
editing any `metrics.json` or other results file; saving scripts into the repo; git commit, push, reset, clean;
`rm -rf`; `pkill -f`; killing any process; interpreting results scientifically (table only — no commentary).
