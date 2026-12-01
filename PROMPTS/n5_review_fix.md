# Sub-agent task: N5-RFIX — apply review round-1 fixes

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. Always `cd` there first.
Do it YOURSELF: no spawning/relaunching agents, no automations, no HANDOFF/research-file edits.
Read `experiments/reviews/n5_code_review.md` (round 1). Fix exactly these:

1. BLOCKER `src/n5_primal.py:177-178,182-213`: use the interpolating identity (`rss0 := 0`) ONLY when the retained
   positive spectrum has numerical rank == n (`Sp.size == n` under the existing rank rule); otherwise fall back to
   `_curves_from_spectrum` (x9 stable form). `rss0_mode` in metrics must record which path ran per task.
   Add a fast test: n <= d with duplicate rows carrying conflicting labels -> rank < n -> fallback path used and
   lambda equals the dual route's lambda.
2. MINOR-2 `src/n5_run.py:673,681`: job-list mode must honor `--out-dir` exactly (no doubled `m<M>`); make all modes
   consistent with `n5_launch.sh` and the docstring; test it.
3. MINOR-3 `src/n5_run.py:449-450`: include `g_input` (and m) in log/pid names.
4. MINOR-4 `src/n5_run.py:334-336`: write `scores.npz` before `metrics.json` (atomic: temp file + rename).
5. MINOR-5: add `device` and a boolean `cpu_fallback` to each metrics.json (true if the run was retried/fell back
   to CPU). No change to numerics.
6. MINOR-6 `scripts/n5_launch.sh:23-27`: correct the comments.

Re-run E1b-style check is NOT needed for HAR/UWave/DailySports/GrabMyo; DO re-run primal M=10000 WISDM o0s0 with
`--g-input n4` into `results/raw_n5_rfix/` and confirm A_T equals `results/raw_n5_e1b/wisdm_o0_s0` (|diff| <= 0.01),
and report the per-task `rss0_mode`.
Acceptance: `uv run pytest -m 'not slow' -q` all pass; `--dry-run` ok.

## Report (<= 12 lines) + status line
`<YYYY-MM-DD HH:MM> | N5-RFIX | STATUS ok|failed | <one line> | NEXT review r2` in `experiments/AGENT_STATUS.md`.
## Allowed
Edit `src/n5_primal.py`, `src/n5_run.py`, `src/n5_ginput.py`, `tests/test_n5.py`, `scripts/n5_launch.sh`; write
`results/raw_n5_rfix/`, `experiments/logs/n5_rfix*`.
## Forbidden
Everything else (N4/x2x code, PREREG, research files, results.jsonl, raw_n4/raw_n7); `rm` of files you did not
create; `pkill`; git commit/push/reset/clean; package changes.
