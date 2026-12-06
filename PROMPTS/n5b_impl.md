# Sub-agent task: N5B-IMPL — implement the PREREG_N5b lambda guard and rerun 4 cells

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. `cd` there first.
Do it YOURSELF: no delegation, no automations. Bounded commands with timeouts; never wait idle on a run.
Rules: `PREREG_N5b.md` (read fully). The N5 sweep (M=20000 cells) is still running and imports `src/n5_*` per job:
the new behaviour MUST be behind a flag that defaults OFF, so running/queued sweep jobs are unaffected.

## Do
1. `src/n5_primal.py` (+ CLI plumbing in `src/n5_run.py`): add `--lambda-guard {none,n5b}` (default `none`).
   With `n5b`, at each task: if 0.8 <= n/d <= 1.25, mark grid points with RSS(lambda)/||Y||_F^2 < 1e-5 inadmissible;
   GCV argmin over admissible points, same tie rule; if none admissible, fall back to the original choice and log it.
   Record per task in metrics.json: `guard_band` (bool), `guard_bound` (bool: chosen point changed), `n_inadmissible`,
   lambda_idx before/after. Applies to every rss0 path.
2. Tests (`tests/test_n5.py`): guard off == current behaviour bit-identical; out of band -> no effect; synthetic
   in-band case with a round-off edge minimum -> guard moves the pick to the interior; all-inadmissible fallback.
   `uv run pytest -m 'not slow' -q` passes.
3. Rerun, CPU, `nice -n 10`, detached with `nohup`, `--g-input n4`, primal, `--lambda-guard n5b`, out
   `results/raw_n5b/m<M>/`: M=15000 wisdm o0 s1, o0 s2, o0 s4; M=10000 wisdm o4 s0. Check free RAM first; run them
   in parallel if RAM allows. Write their PIDs to `experiments/pids/n5b_<cell>.pid`. Verify after ~10 min they
   progress, then write status line and EXIT (do not wait for completion).

## Status line in `experiments/AGENT_STATUS.md`
`<time> | N5B-IMPL | STATUS ok|failed | tests <n passed>; 4 reruns launched pids <...> out results/raw_n5b | NEXT orchestrator waits`
## Allowed
Edit `src/n5_primal.py`, `src/n5_run.py`, `tests/test_n5.py`; write `results/raw_n5b/`, `experiments/logs/n5b_*`,
`experiments/pids/n5b_*`.
## Forbidden
Changing default behaviour; touching the running sweep or its outputs; `rm`; `pkill`; git; package changes.
