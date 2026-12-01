# Sub-agent task: N5-AB — add branch-G input option AB to src/n5_run.py

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. Always `cd` there first.
Small implementation task. Do it YOURSELF: no spawning/relaunching agents, no automations, no HANDOFF/research edits.

## Context
N7 (`PREREG_N7.md`, `experiments/reports/n7_report.md`) adopted branch-G input arm AB: input-normalized raw channels
`[x]` only (no task-0 ZCA whitening, no |x|, no MA(|x|,8)); K=32, PCA-64 unchanged. `scripts/n7_run.py` implements
AB via override from a script. N5 (`src/n5_run.py`) must use AB by default.

## Do
1. Add `--g-input {n4,AB}` (default `AB`) to `src/n5_run.py`; implement AB cleanly (reuse/move the N7 logic into a
   small function in `src/n5_*.py`, no monkeypatching inside `src/`). Record `g_input` in `metrics.json`.
2. Tests in `tests/test_n5.py`: with `--g-input AB`, branch G receives exactly C channels and no whitening is fitted;
   with `n4`, behavior unchanged.
3. Equivalence: run `src/n5_run.py --g-input AB --m 10000` is NOT needed. Instead verify branch G only: for HAR and
   UWave o0s0, the AB branch-G scores from `src/n5_run.py` equal `results/raw_n7/AB/<run>/scores_G.npz` (<= 1e-4
   relative). Write outputs to `results/raw_n5_abcheck/`.
4. `uv run pytest -m 'not slow' -q` all pass; `uv run python -m src.n5_run --dry-run` passes.

## Report (<= 12 lines) + status line
Files changed; tests; equivalence diffs. Append to `experiments/AGENT_STATUS.md`:
`<YYYY-MM-DD HH:MM> | N5-AB | STATUS ok|failed | <one line> | NEXT review`.

## Allowed
Edit `src/n5_run.py`, `src/n5_*.py`, `tests/test_n5.py`; write `results/raw_n5_abcheck/`, `experiments/logs/n5_ab*`.
## Forbidden
Editing `src/n5_primal.py` solver logic, N4/x2x files, `PREREG*.md`, `HANDOFF.md`, `RESEARCH_*`, `DECISIONS.md`,
`research_log.md`, `experiments/results.jsonl`, `results/raw_n4/`, `results/raw_n7/`; `rm` of files you did not
create; `pkill`; git commit/push/reset/clean; package changes.
