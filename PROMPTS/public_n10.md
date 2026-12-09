# Sub-agent task: PUBLIC-N10 — public repo main result -> M=18500 (records + docs only)

Public repo: `/mnt5/home/hadar/projects/ciccio`. Work only there (plus the status line). Do it YOURSELF: no
delegation, no automations. Bounded commands. Target <= 1.5 h. No model runs.

## Source of truth
125 run records: `/mnt5/home/hadar/projects/minirocket-incremental-learning/results/raw_n10/m18500/*/metrics.json`
(5 datasets x orders 0-4 x seeds 0-4; fused `final_acc`, `avg_inc_acc`, `forgetting`, `mib_total_state`).
Expected aggregates (t df=4 over order means): HAR 95.78 [95.13, 96.44], UWave 97.87 [97.80, 97.94],
DailySports 99.50 [99.42, 99.59], WISDM 81.37 [80.70, 82.03], GrabMyo 90.49 [89.51, 91.46],
mean 93.00 [92.73, 93.27]; retained state 656-666 MiB.

## Do
1. Replace the repo's shipped per-run results (currently the M=40000 set) with these 125 runs, same CSV schema.
   Drop the M=40000 results entirely (paper is M=18500 only).
2. Default lift width in the method config / CLI / README run commands: 18500 (only if it is currently 40000).
   No other numerics change.
3. README: main results table = the numbers above (+ TRACE 90.06/93.22/98.52/80.02/82.46/88.85, TS-ACL mean 84.61),
   memory line "about 665 MiB retained (lift regenerated from its seed)". Remove any 93.40 / M=40000 mention.
   Keep the existing M=15000 memory-matched line if present. No other README edits.
4. `make_tables.py --check` (or the repo's equivalent) reproduces the README numbers from the CSV;
   `uv run pytest -q` passes; acceptance grep
   `grep -rniE "claude|opencode|deepseek|glm|/home/|/mnt5|hadar|N4|N5|N9|N10|x26|PREREG|DECISIONS|rkf"`
   (excluding .venv, uv.lock, LICENSE) is empty.

## Report (<= 10 lines) + status line in
`/mnt5/home/hadar/projects/minirocket-incremental-learning/experiments/AGENT_STATUS.md`:
`<time> | PUBLIC-N10 | STATUS ok|failed | tables, tests, grep | NEXT orchestrator commit+push`
## Forbidden
git operations; numerics/method changes; dependency changes; `rm` outside the repo; `pkill`; editing the study repo
(except the status line).
