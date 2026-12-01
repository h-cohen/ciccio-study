# Sub-agent task: JOB 1 — start the N4 launcher and the RAM watchdog (ops, no research decisions)

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. Always `cd` there first.
You make NO research decisions and NO code/method/parameter changes. Follow the steps exactly, then report.

CONTEXT: The N4 sweep is currently STOPPED with 10/125 runs finished (`results/raw_n4/<dataset>_o<o>_s<s>/metrics.json`).
The launcher script skips finished runs and continues where it stopped. RAM available is currently ~207 GB.
A leftover process (`uv run pytest tests/test_n4.py -m slow -k grabmyo`, PID 1770458) may still be running: DO NOT touch it.
Do not start anything that is already running: first check `cat experiments/pids/n4_supervisor.pid experiments/pids/n4_watchdog.pid 2>/dev/null` and `ps -p` them; if a live supervisor AND watchdog already exist, do nothing and report that.

## STEP 1 — Start the N4 launcher (run exactly):
```bash
cd /mnt5/home/hadar/projects/minirocket-incremental-learning
nohup bash scripts/n4_launch.sh > experiments/logs/n4_launch_resume.log 2>&1 &
echo $! > experiments/pids/n4_supervisor.pid
```
The script restarts its own dispatcher if it dies and writes the dispatcher PID to `experiments/pids/n4.pid`.

## STEP 2 — Wait 60 s, then check the supervisor is alive:
`ps -p $(cat experiments/pids/n4_supervisor.pid) -o pid,etime` and confirm `experiments/pids/n4.pid` now exists
(`cat` it). If the supervisor died within these 60 s, report it and STOP (no second attempt).

## STEP 3 — Start the RAM watchdog (nohup background shell loop, no LLM). Run exactly:
```bash
cd /mnt5/home/hadar/projects/minirocket-incremental-learning
nohup bash -c '
i=0
while true; do
  c=$(ls results/raw_n4/*/metrics.json 2>/dev/null | wc -l)
  if [ "$c" -ge 125 ] && ! pgrep -f "[s]rc.n4_run --job" >/dev/null; then exit 0; fi
  avail=$(free -g | awk "/^Mem:/{print \$7}")
  if [ "$avail" -lt 15 ]; then
    pid=$(ps -eo pid,etimes,args --sort=etimes | grep "[s]rc.n4_run --job" | head -n 1 | awk "{print \$1}")
    if [ -n "$pid" ]; then kill "$pid"; fi
  fi
  i=$((i+1))
  if [ "$i" -ge 60 ]; then
    i=0
    echo "$(date "+%F %T") | JOB 1 | running | n4 ${c}/125 | RAM avail ${avail}G" >> experiments/AGENT_STATUS.md
  fi
  sleep 60
done
' > experiments/logs/n4_watchdog.log 2>&1 &
echo $! > experiments/pids/n4_watchdog.pid
```
Semantics of this watchdog: every 60 s it kills the NEWEST `src.n4_run --job` worker only if `free -g` "available"
< 15 GB (the run is rerun automatically; never use `pkill -f`; never kill anything that is not `src.n4_run`);
every 60 min it appends one status line to `experiments/AGENT_STATUS.md`; it exits when count = 125 and no
`src.n4_run` process remains.

## STEP 4 — Verify both are alive (60 s after STEP 3):
`ps -p $(cat experiments/pids/n4_supervisor.pid) -o pid,etime` and `ps -p $(cat experiments/pids/n4_watchdog.pid) -o pid,etime`.

## STEP 5 — Append ONE line to `experiments/AGENT_STATUS.md` (use the actual time and PIDs):
```
<YYYY-MM-DD HH:MM> | JOB 1 | STATUS ok | n4 launcher + watchdog started (supervisor <pid>, watchdog <pid>) | count <c>/125 | NEXT monitor via orchestrator every 2-3 h
```
If anything failed, use `STATUS failed` and add: `FAILURE CLASS environment | KEY ERROR <one line> | LOG experiments/logs/n4_launch_resume.log`.

## REPORT (max 15 lines)
supervisor PID + alive?; dispatcher PID (`experiments/pids/n4.pid`); watchdog PID + alive?; current count/125;
RAM available (GB); any errors.

## ALLOWED
Writes only to: `experiments/pids/n4_supervisor.pid`, `experiments/pids/n4_watchdog.pid`, append to
`experiments/AGENT_STATUS.md`, logs `experiments/logs/n4_launch_resume.log` and `experiments/logs/n4_watchdog.log`.
Read-only: `ps`, `free`, `ls`, `cat` of pid files, `tail -n 30` of logs.

## FORBIDDEN (from RUNBOOK "Forbidden")
New experiments; method or parameter changes; any edit under `src/`, `scripts/`, `tests/`, `PREREG*.md`;
git commit, push, reset, clean; `rm -rf`; `pkill -f`; killing anything that is not a `src.n4_run` worker
(including the leftover pytest PID 1770458); using test data for any choice; interpreting results scientifically.
