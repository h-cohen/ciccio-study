# Sub-agent task: N8-IMPL — Frequent Directions sketch arms for branch R (authorized pilot, D24)

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. Always `cd` there first.
Do it YOURSELF: no spawning/relaunching agents, no automations, no HANDOFF/research/paper edits.
Spec: `experiments/specs/n8_sketch.md` (read it first).

## Goal
In one feature pass per run, evaluate branch R (and the fused method) with several Gram representations:
exact primal (as `src/n5_primal.py`), FD and RFD sketches at l in {256, 512, 1024, 2048}. M = 40000,
`--g-input n4`, branch G / fusion / w = 0.75 exactly as `src/n5_run.py`. Reuse the N5 pipeline by import.
**Do not edit any `src/n5_*` file, `scripts/n5_*` or `tests/test_n5.py`** (under review).

## Sketch definition
- Rows = lifted features incl. the constant column (dimension M+1). Stream each task's rows in chunks.
- FD (Ghashami et al. 2016): buffer of 2l rows; when full, shrink: eigen/SVD in fp64 (via the 2l x 2l buffer Gram is
  fine), sigma_i^2 <- max(sigma_i^2 - sigma_l^2, 0), keep l rows; Delta += sigma_l^2. Store B as l x (M+1) fp32.
  Shrink once more at the end of each task, so the retained state between tasks is B only (+ C, counts, Delta).
- FD solve: G_hat = B^T B. RFD solve: G_hat = B^T B + (Delta/2) I. FD and RFD share the same B.
- C = Phi^T Y and counts stay exact. Ridge + GCV on G_hat using the eigen system from SVD of B: eigvals
  sigma_i^2 (+alpha) on span(V), alpha (0 for FD) on the complement; the C component outside span(V) = C - V V^T C.
  Same lambda grid, tie rule and rss0 rule as `src/n5_primal.py` (import, do not copy-modify).
  For FD, alpha = 0 gives exact zero eigenvalues on the complement; treat it like the n <= d case in n5.
- Retained MiB per arm: l(M+1)*4 bytes + C + counts. Report `mib_state_R` per arm.

## Per task and per arm, log to metrics.json
lambda, Delta, ||w||_F, R-only accuracy, fused accuracy, certified-agreement rate on the test set of seen classes:
fraction of R-branch predictions whose top-2 score margin > 2 (Delta_eff/lambda) max_c ||w_c|| ||phi(x)||,
with Delta_eff = Delta (FD) or Delta/2 (RFD). Also the measured agreement rate with the exact arm's R predictions.
Final A_T per arm (fused and R-only).

## Tests (`tests/test_n8.py`, fast, synthetic)
1. Rows seen <= l: B^T B equals G (allclose rtol 1e-5) and predictions equal the exact arm.
2. Random data: 0 <= eig(G - B^T B) and ||G - B^T B||_2 <= Delta (+tol); Delta <= ||A - A_k||_F^2/(l-k) for k = l/2.
3. RFD: ||G - G_hat||_2 <= Delta/2 (+tol).
4. Fixed lambda: ||w_hat - w|| <= (Delta_eff/lambda) ||w|| (+tol).
5. Multi-task streaming equals one-shot FD guarantees (bound 2 holds after each task).
6. No (M+1)^2 array is retained between tasks for sketch arms (the exact arm keeps its packed Gram).

## Deliver
- `src/n8_sketch.py`, `scripts/n8_run.py` (flags `--dataset --order --seed --m --ls 256,512,1024,2048 --out-dir
  --dry-run --no-exact`), `scripts/n8_launch.sh` (nohup, pid files in `experiments/pids/`, GrabMyo on CPU, others
  GPU mapped by UUID like n5_launch.sh), `tests/test_n8.py`.
- `uv run pytest -m 'not slow' -q` all pass (whole suite); `--dry-run` ok.
- Smoke: WISDM o0 s0 into `results/raw_n8_smoke/`. Accept: exact arm fused A_T within 0.7 of N4 83.13; sketch arms
  finish; report per-arm A_T, MiB, final Delta/lambda, certified rate, wall time. Do NOT launch the pilot.

## Report (<= 15 lines) + status line
`<YYYY-MM-DD HH:MM> | N8-IMPL | STATUS ok|failed | <one line> | NEXT review` in `experiments/AGENT_STATUS.md`.
## Allowed
Create/edit `src/n8_sketch.py`, `scripts/n8_run.py`, `scripts/n8_launch.sh`, `tests/test_n8.py`; write
`results/raw_n8_smoke/`, `experiments/logs/n8_*`.
## Forbidden
Everything else; edits to N5 files; `rm` of files you did not create; `pkill`; git commit/push/reset/clean;
package changes; launching the pilot.
