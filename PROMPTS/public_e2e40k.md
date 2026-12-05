# Sub-agent task: PUBLIC-E2E40K — relaunch the M=40000 end-to-end check of the public repo (launch only)

Public repo: `/mnt5/home/hadar/projects/ciccio`. Do it YOURSELF: no delegation, no automations. Target <= 10 min.
The earlier M=40000 run produced no metrics.json (it was likely killed by a `timeout 4h` wrapper).

## Do
1. `cd /mnt5/home/hadar/projects/ciccio`. Launch, detached, with NO timeout wrapper, at low priority:
   `nohup nice -n 15 uv run python -u scripts/run.py --dataset wisdm --order 0 --seed 0 --m 40000 --device cpu --out-dir /tmp/ciccio_e2e/runs40k > /tmp/ciccio_e2e/wisdm_o0_s0_m40000_r2.log 2>&1 &`
2. Write the python process PID (the `scripts/run.py` python process, not uv) to
   `/mnt5/home/hadar/projects/minirocket-incremental-learning/experiments/pids/public_e2e40k.pid`.
3. Check for 2 minutes that the process is alive and the log shows progress; then EXIT. Do not wait for the run.

## Report (<= 5 lines) + status line in `/mnt5/home/hadar/projects/minirocket-incremental-learning/experiments/AGENT_STATUS.md`
`<time> | PUBLIC-E2E40K | STATUS ok|failed | pid <pid>, log path | NEXT orchestrator waits`
## Forbidden
Editing any code or file in either repo (except the pid file and status line); git; `rm`; `pkill`; touching the
running N5 sweep or its GPUs.
