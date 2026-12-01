# Sub-agent task: N4-DET — one determinism rerun of N4 WISDM order 0 seed 0 (user-authorized)

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. Always `cd` there first.
Ops task. No code edits, no research decisions.

## Goal
Rerun the exact N4 method (rule R3) for WISDM, order 0, seed 0, ONCE, with output redirected to a NEW directory
`results/n4_det/wisdm_o0_s0/`, and compare to the run of record `results/raw_n4/wisdm_o0_s0/metrics.json`
(R3 A_T 83.1316). Earlier, an x26 first run gave 83.91 for the same config; we want to know whether the method is
deterministic.

## Steps
1. Find how `scripts/n4_launch.sh` / `src/n4_run.py` launch one run and how the output directory is chosen
   (CLI flag or env var). If output cannot be redirected without editing code, STOP and report — do not edit code
   and do not overwrite anything in `results/raw_n4/`.
2. Pick a GPU by UUID with enough free memory (`nvidia-smi --query-gpu=uuid,memory.used,memory.total --format=csv`;
   map by UUID via `CUDA_VISIBLE_DEVICES=<UUID>`; one card breaks index mapping). If none is free, use the CPU path.
3. Launch with `nohup ... > experiments/logs/n4_det_wisdm_o0_s0.log 2>&1 &`, write the PID to
   `experiments/pids/n4_det.pid`. Expected runtime ~7 min GPU, longer on CPU. Wait for completion (poll every 60 s
   with `ps -p`; give up after 90 min and report).
4. Compare R3, R0a, R0b A_T and per-task accuracies with the run of record: report |diff| for each.
5. Append ONE line to `experiments/results.jsonl` following the existing schema exactly (copy the schema of an
   `"exp_id": "n4"` record) with `"exp_id": "n4_det"` and `status` ok/failed.
6. Append to `experiments/AGENT_STATUS.md`: `<YYYY-MM-DD HH:MM> | N4-DET | STATUS ok | R3 <value> vs 83.1316 diff <d> | NEXT none`.

## Final chat report (<= 15 lines)
Device used (GPU UUID or CPU), runtime, R3/R0a/R0b A_T vs record, max per-task |diff|, results.jsonl line written.

## Forbidden
Any edit to `src/`, `scripts/`, `tests/`; writing in `results/raw_n4/`; more than one run; `rm`; `pkill`;
killing any PID not written by you; git commit/push/reset/clean; package changes.

## AMENDMENT (orchestrator, authorized)
`src/n4_run.py` hard-codes `N4_DIR = REPO_ROOT/"results"/"raw_n4"` (line 60). Use Option A: create
`scripts/n4_det_driver.py` (new file, < 40 lines) that imports `src.n4_run`, sets
`n4_run.N4_DIR = REPO_ROOT/"results"/"n4_det"` BEFORE calling `n4_run.run_job_n4(job)` for WISDM order 0 seed 0
(same job definition the launcher uses), and asserts after the run that `results/raw_n4/wisdm_o0_s0/metrics.json`
mtime is unchanged. Before launching, verify by reading the code that no other path in run_job_n4 still writes
under `results/raw_n4` (e.g. a second constant or `x26.RESULTS_DIR` set from something else); if one does, patch it
the same way in the driver or STOP. Then follow Steps 2-6 above. The driver file is allowed; still no edits to `src/`.
