# Sub-agent task: N9-IMPL — block-diagonal ridge ensemble (pilot implementation + dry-run; do NOT launch)

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. `cd` there first.
Do it YOURSELF: no delegation, no automations. Bounded commands with timeouts; never wait idle. Target <= 3 h.
Spec: `experiments/specs/n9_block_ensemble.md` (read fully). Base code: `src/n5_primal.py`, `src/n5_run.py`
(incl. `--lambda-guard n5b`). Other jobs run on this node (N5 sweep tail, 4 GPU reruns from `experiments/pids/`):
do not touch them; new code paths must not change default behaviour of existing scripts.

## Do
1. Add `--blocks B` (default 1 = current behaviour, bit-identical) to the N5 primal path: B independent lifts of
   width M/B with distinct seeds derived deterministically from the run seed (document the derivation), B packed
   ridge states, per-block GCV lambda per task with the guard, s_R = mean of the B block scores, fusion unchanged.
   Record per block: lambda_idx per task, mib per block; record total retained state (`mib_state_R` = sum).
2. Tests (`tests/test_n9.py`, fast): B=1 bit-identical to current; B=2 on a tiny problem equals averaging two
   independent single-block runs with the derived seeds; state accounting = sum of blocks; no past rows retained.
3. Launcher `scripts/n9_launch.sh`: the 20 pilot jobs (WISDM + GrabMyo, orders 0-4, seed 0, B in {4: m=7500,
   8: m=5000}, `--g-input n4`, `--lambda-guard n5b`, device policy identical to the N5 launcher), out
   `results/raw_n9/b<B>_m<m>/`, skip-existing, pid file, no `pkill`. `--dry-run` prints the job count (20) and the
   first jobs; reuse cached features.
4. One smoke cell end-to-end is NOT required; do a tiny-M smoke (e.g. UWave o0 s0, B=2, M=400, CPU) to check it runs.

## Report (<= 12 lines) + status line in `experiments/AGENT_STATUS.md`
`<time> | N9-IMPL | STATUS ok|failed | tests <n>; dry-run <count>; smoke A_T <x> | NEXT orchestrator review`
## Allowed
Edit `src/n5_primal.py`, `src/n5_run.py` (additive), create `tests/test_n9.py`, `scripts/n9_launch.sh`; write
`results/raw_n9_smoke/`, `experiments/logs/n9_*`.
## Forbidden
Changing default behaviour; launching the pilot; touching running jobs; `rm`; `pkill`; git; package changes.
