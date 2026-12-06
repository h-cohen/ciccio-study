# Sub-agent task: N9-LAUNCH — update the pilot grid and launch

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. `cd` there first.
Do it YOURSELF: no delegation, no automations. Bounded commands; never wait idle on runs. Target <= 30 min.
Spec: `experiments/specs/n9_block_ensemble.md` (Arms section updated; review `experiments/reviews/review_n9.md` APPROVE).

## Do
1. `scripts/n9_launch.sh` only: replace the arms with B=4 m=7500, B=3 m=9000, B=2 m=11000 (WISDM + GrabMyo,
   orders 0-4, seed 0, `--g-input n4`, `--lambda-guard n5b`, device policy unchanged) -> 30 jobs, out
   `results/raw_n9/b<B>_m<m>/`. No change to `src/`.
2. `--dry-run`: 30 jobs. Fast tests still pass.
3. Launch detached with `nohup` (the launcher's own queue/pid handling). Check GPU/RAM first; do not touch other
   jobs listed in `experiments/pids/`. After ~10 min confirm progress, then EXIT.
## Status line in `experiments/AGENT_STATUS.md`
`<time> | N9-LAUNCH | STATUS ok|failed | dry-run 30; launcher pid <pid>; first jobs running | NEXT orchestrator waits`
## Forbidden
Editing anything except `scripts/n9_launch.sh`; touching other jobs; `rm`; `pkill`; git.
