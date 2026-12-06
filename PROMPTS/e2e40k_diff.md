# Sub-agent task: E2E40K-DIFF — explain public-code vs study gap at M=40000 (records only)

Do it YOURSELF: no delegation, no automations. Read-only, records only, no model runs. Target <= 40 min.
- Study run: `/mnt5/home/hadar/projects/minirocket-incremental-learning/results/raw_n4/wisdm_o0_s0/metrics.json`
  (rule R3 fused final_acc 83.1316; N4 used the DUAL solver route on cuda:0).
- Public-code run: `/tmp/ciccio_e2e/runs40k/**/metrics.json` (final_acc 83.9058; PRIMAL solver, CPU, guard on).
- Also available: the study's N5 pipeline check (dual, M=40000, reproduced 83.1316) under
  `/mnt5/home/hadar/projects/minirocket-incremental-learning/results/raw_n5_check/`.

## Answer
1. Per task: chosen lambda (study vs public), branch-R-only and branch-G-only accuracy if recorded, fused per-task
   accuracy. Where do they first diverge?
2. Is the gap from branch G (GMM/EM numerics, device), branch R (lambda choice; dual vs primal solver; CPU vs GPU
   Gram), or fusion? Is the M=10000 public-vs-study match (78.677 vs 78.629, both primal) consistent with that?
3. Verdict line: the cause, and whether the study's M=40000 table (dual) can be reproduced by the public primal code.

## Output
`/mnt5/home/hadar/projects/minirocket-incremental-learning/experiments/reports/e2e40k_diff.md` (<= 25 lines) and status line in
`/mnt5/home/hadar/projects/minirocket-incremental-learning/experiments/AGENT_STATUS.md`:
`<time> | E2E40K-DIFF | STATUS ok|failed | <cause in one line> | NEXT orchestrator`
## Forbidden
Running models; editing code; `rm`; `pkill`; git.
