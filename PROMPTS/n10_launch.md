# Sub-agent task: N10-PILOT — launch the PREREG_N10 Step-1 pilot (and fix stale N9 launcher tests)

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. `cd` there first.
Do it YOURSELF: no delegation, no automations. Bounded commands; never wait idle on runs. Target <= 45 min.
Read `PREREG_N10.md` (Step 1). Use the existing N5 primal path (`src/n5_run.py`, `scripts/n5_launch.sh` or the N9
launcher's job mechanism) — no science code changes.

## Do
1. `tests/test_n9.py`: update the 2 stale launcher pins to the 30-job D35 grid (tests only). Fast suite passes.
2. Launch WISDM orders 0-4, seed 0, M=18500, `--g-input n4`, `--lambda-guard n5b`, primal, `--blocks 1`, device
   policy as N5 (cuda:0, one job per healthy GPU, map GPUs by UUID), detached with `nohup`, out
   `results/raw_n10/m18500/`, pid file `experiments/pids/n10_pilot.pid`. A `--dry-run` first must show 5 jobs.
3. Leave the public M=40000 job (`experiments/pids/public_e2e40k.pid`) untouched. Confirm progress after ~10 min, EXIT.
## Status line in `experiments/AGENT_STATUS.md`
`<time> | N10-PILOT | STATUS ok|failed | tests <n>; 5 jobs launched pid <pid> | NEXT orchestrator waits`
## Allowed
Edit `tests/test_n9.py`; a launcher-only addition (new script `scripts/n10_launch.sh` reusing existing job code);
write `results/raw_n10/`, `experiments/logs/n10_*`, `experiments/pids/n10_*`.
## Forbidden
Editing `src/`; touching other jobs; `rm`; `pkill`; git; package changes.
