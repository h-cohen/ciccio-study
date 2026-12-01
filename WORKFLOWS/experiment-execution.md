# Experiment execution workflow

## Isolation
- One config per run: `experiments/configs/<run_id>.yaml` or `.json`.
- One log per run: `experiments/logs/<run_id>.log`.
- One PID record per run: `experiments/pids/<run_id>.pid`.
- Separate GPU assignments for concurrent runs.
- Avoid concurrent edits to shared source files.

## Launch
Use an operations agent to launch long jobs (typically with `nohup`), record the PID immediately, and verify startup after ~30 seconds:
- process remains alive;
- log shows expected startup;
- expected accelerator/resource use is present, if applicable;
- no immediate crash or out-of-memory error.

Example command pattern (adapt to the spec):
```bash
nohup uv run <command> > experiments/logs/<run_id>.log 2>&1 &
```
Do not rely on Claude Code background shells for long-running jobs.

## Monitoring report
Claude does not tail raw logs. Ask the agent to return a compact digest:
```text
RUN: <run_id>
STATUS: running | completed | failed | oom
PROGRESS: <step/epoch and percent, if available>
METRICS: <latest compact metrics>
ETA: <if available>
WARNINGS: <actionable warnings only>
NEXT ACTION: continue | inspect | retry | stop | escalate
```
Normally <=20 lines. No raw log dump.

## Run record
Every completed, failed, or OOM run appends one record to `experiments/results.jsonl`. Use the project schema and lock concurrent writes (e.g. `flock`). Minimum recommended fields:
```json
{
  "run_id": "",
  "exp_id": "",
  "timestamp": "",
  "hardware": {},
  "models": {"implementer": "", "reviewer": ""},
  "params": {},
  "metrics": {},
  "duration_sec": 0,
  "status": "ok|oom|error",
  "notes": ""
}
```
Every reported value must trace to a run record. Do not invent or silently estimate/round values.
