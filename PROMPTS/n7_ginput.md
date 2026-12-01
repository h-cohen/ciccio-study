# Sub-agent task: N7 — branch-G input simplification arms A / B / AB (125 runs each), reuse N4 branch-R scores

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. Always `cd` there first.
Authorized, pre-registered (`PREREG_N7.md`, commit d9aeca2 — read it). No research decisions. Do it YOURSELF:
do not spawn, relaunch, or delegate to other agents/sessions and do not create automations.

## Build
Extend the N6 pattern: create `scripts/n7_run.py` (new, < 220 lines; you may import helpers from
`scripts/n6_run.py`). Arms override ONLY branch G's input construction (find it: `src/x26_bg.py`,
`src/n2_method.py`, `src/x21_feats.py`; do not edit `src/` — override via arguments/monkeypatch from the script):
- A: no ZCA whitening -> channels `[x, |x|, MA(|x|,8)]` (same per-sample input norm as N4; GrabMyo identity).
- B: whitened raw channels only `[x_w]`.
- AB: raw channels only `[x]`.
K=32 (N4 cap rule), PCA-64, task-0 standardization, everything else as N4. Load `R_t*` from
`results/raw_n4/<run>/scores.npz`; R3 (w=0.75) and G-only A_T via the same functions as N4 (`src/x26_rules.py`).
Note: |x| and MA(|x|,8) of the whitened or raw signal must be built exactly as N4 builds them, minus the removed part;
state precisely in the report what each arm feeds MiniRocket (channel count).
Output `results/raw_n7/<arm>/<run>/{metrics.json,scores_G.npz}`; skip existing; parallel CPU workers, keep >= 30 GB
RAM available (other jobs share the node, incl. PID 2863456 — do not touch it).

## Step 0 — sanity (stop if it fails)
N4 configuration through your script on o0s0 per dataset reproduces N4 `G_t*` (<= 1e-4 relative) and R3 A_T
(|diff| <= 0.01 pt). Output to `results/raw_n7_sanity/`.

## Then
Run arms AB, A, B (that order) x 125 runs (`nohup`, logs `experiments/logs/n7_*.log`, pid `experiments/pids/n7.pid`).
Append one line per run to `experiments/results.jsonl` (existing schema, `"exp_id": "n7_<arm>"`).
Write `experiments/reports/n7_report.md`: per arm and dataset, R3 and G-only mean/SD/95% CI (t df=4 over 5 order
means, t=2.7764), next to N4 (R3 93.40; G-only); verdicts vs TRACE (HAR 90.06, UWave 93.22, DailySports 98.52,
WISDM 80.02, GrabMyo 82.46; mean 88.85) and TS-ACL 84.61 (mean); per-arm "qualifies" flag and the mechanical ADOPT
outcome per PREREG_N7; MiB G; time.

## Report (<= 20 lines) + status line
Sanity; per arm: 5-mean R3 with CI, per-dataset R3, G-only GrabMyo and WISDM; qualifies flags; ADOPT outcome; runtime.
Append to `experiments/AGENT_STATUS.md`: `<YYYY-MM-DD HH:MM> | N7 | STATUS ok|failed | <one line> | NEXT review`.

## Allowed
Create `scripts/n7_run.py`, `results/raw_n7*/`, `experiments/reports/n7_report.md`, `experiments/logs/n7_*`,
`experiments/pids/n7*`; append to `experiments/results.jsonl`, `experiments/AGENT_STATUS.md`.
## Forbidden
Editing `src/`, `tests/`, `PREREG*.md`, `scripts/n6_run.py`, anything under `results/raw_n4/`, `results/raw_n6/`,
`results/raw_n5*`; touching PID 2863456; `rm` of anything you did not create; `pkill`; git commit/push/reset/clean;
package changes; spawning agents or automations.
