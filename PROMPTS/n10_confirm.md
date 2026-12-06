# Sub-agent task: N10-CONFIRM — launch the PREREG_N10 Step-2 confirmatory arm at M=18500

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. `cd` there first.
Do it YOURSELF: no delegation, no automations. Bounded commands; never wait idle on runs. Target <= 30 min.
Read `PREREG_N10.md` (Step 2). Use `scripts/n10_launch.sh` (extend it with a confirmatory grid; no `src/` change).

## Do
1. Grid: 5 datasets (har, uwave, dailysports, wisdm, grabmyo) x orders 0-4 x seeds 0-4 at M=18500, `--blocks 1`,
   primal, `--g-input n4`, `--lambda-guard n5b`, device policy as N5 (cuda:0, one job per healthy GPU, UUID mapping;
   GrabMyo per N5 policy), out `results/raw_n10/m18500/`, skip-existing (the 5 wisdm s0 pilot cells exist and must be
   skipped, not rerun). Queue order: wisdm and grabmyo first, then dailysports, har, uwave.
2. `--dry-run`: 120 jobs to run (125 cells, 5 skipped). Fast tests pass.
3. Launch detached with `nohup`, pid file `experiments/pids/n10_confirm.pid`. Leave other jobs untouched. Confirm
   progress after ~10 min, EXIT.
## Status line in `experiments/AGENT_STATUS.md`
`<time> | N10-CONFIRM | STATUS ok|failed | dry-run 120 (+5 skipped); pid <pid> | NEXT orchestrator waits`
## Forbidden
Editing `src/`; touching other jobs or existing results; `rm`; `pkill`; git.
