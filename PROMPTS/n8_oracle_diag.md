# Sub-agent task: N8-DIAG — is the sketch capable at any lambda? (diagnostic only, never a selection rule)

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. `cd` there first.
Do it YOURSELF: no delegation, no automations. Bounded commands with timeouts; never wait idle. Target <= 2 h total.

## Question
On WISDM o0 s0, M=40000, `--g-input n4`, `--no-exact`, l in {512, 1024, 2048}, FD and RFD: is there any SINGLE
lambda (the same for all tasks) or per-task lambda from the existing grid where the sketch arm's R-only and fused
A_T come close to exact (R-only 82.6, fused 83.13)? If even the best lambda is far below, the sketch is incapable
at that l and lambda tuning is irrelevant.

## Do
- Add a diagnostic flag to `scripts/n8_run.py` (e.g. `--lambda-sweep`). After each task's solve, for every lambda in
  the GCV grid, compute weights from the retained state and score the test rows of seen classes. Store per-task,
  per-lambda R-only and fused accuracies plus the GCV-chosen lambda. Then compute final A_T for (a) the best single
  fixed lambda and (b) per-task best lambda. Label everything ORACLE / DIAGNOSTIC in outputs.
- Reuse cached features where present. Output to `results/raw_n8_diag/`.
- Also report for each arm: Delta / lambda at the oracle lambda, and ||G - G_hat|| bound vs the trace of G.

## Report (<= 12 lines) -> `experiments/reports/n8_diag.md` + status line
Table: arm | MiB | GCV A_T (R/fused) | best-fixed-lambda A_T (R/fused) + lambda | per-task-oracle A_T (R/fused).
`<time> | N8-DIAG | STATUS ok|failed | <one line: best oracle fused A_T at l=1024 FD/RFD> | NEXT orchestrator`
in `experiments/AGENT_STATUS.md`.
## Allowed
Edit `scripts/n8_run.py`, `src/n8_sketch.py` (additive, diagnostic path only), `tests/test_n8.py`; write
`results/raw_n8_diag/`, `experiments/logs/n8_*`, `experiments/reports/n8_diag.md`.
## Forbidden
Touching N5 files or the running N5 sweep (do not use GPUs it is using: check `nvidia-smi --query-compute-apps`;
prefer CPU if all GPUs are busy); `rm` of files you did not create; `pkill`; git operations; package changes.
