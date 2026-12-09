# Sub-agent task: N10-RECORDS — append the 125 N10 runs to experiments/results.jsonl

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. Do it YOURSELF: no delegation, no
automations. Target <= 30 min. No model runs.
- Inputs: `results/raw_n10/m18500/*/metrics.json` (125 runs, PREREG_N10).
- Append one line per run to `experiments/results.jsonl`, using the existing schema exactly (copy the field set
  of the latest N5 lines; exp id `n10`, M=18500). Skip any run already present (idempotent).
- Check: `wc -l` grows by exactly 125; every new line parses as JSON; mean fused final_acc of the new lines per
  dataset matches HAR 95.78, UWave 97.87, DailySports 99.50, WISDM 81.37, GrabMyo 90.49 (2 dp).
## Report (<= 6 lines) + status line in `experiments/AGENT_STATUS.md`:
`<time> | N10-RECORDS | STATUS ok|failed | lines added, check | NEXT orchestrator`
## Forbidden
Editing other files; git; `rm`; `pkill`.
