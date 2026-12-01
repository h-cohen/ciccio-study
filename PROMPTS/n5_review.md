# Independent review: N5 code (state-only primal branch R + AB branch G) before a 200-run launch

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. READ-ONLY except the review file.
Do it YOURSELF: no spawning/relaunching agents, no automations, no edits to code or research files.

## Scope
`src/n5_primal.py`, `src/n5_run.py`, `src/n5_ginput.py`, `scripts/n5_launch.sh`, `tests/test_n5.py`, and the
functions they call in `src/x25_heads.py`, `src/x26_br.py`, `src/x26_rules.py`, `src/x9_gcv.py`, `src/n2_method.py`.
Context: `PREREG_N5.md` (draft), `PREREG_N7.md`, `experiments/reports/g0_audit.md`, `PROMPTS/n5_fix_gcv.md`.

## Check (answer each: OK / ISSUE with file:line and a concrete failure scenario)
1. Exemplar-free: between tasks branch R retains only G (fp32), C, counts, scalars; no feature rows of past tasks in
   memory or on disk; the pre-lift feature cache is read only for current-task rows (+ task-0 for shared stats).
2. Leakage: every shared statistic (MiniRocket biases, standardizers, PCA, lift draw) from task-0 fit rows or
   data-free; GCV uses fit rows only; test rows never enter any fit; w = 0.75 fixed, no VAL selection.
3. Primal math: G/C updates incl. new-class columns for old rows; eigh; GCV curve equals the dual route's formula;
   W = U diag(1/(s+lam)) U^T C. **Special focus:** `rss0 := 0 when n <= d` assumes full row rank of the lifted
   design. Is that safe if rank < n (duplicate rows, constant features, ReLU dead units)? What does the code do then?
4. AB branch G: exactly C input-normalized raw channels, no whitening fitted, K=32 cap rule, PCA-64 task-0, GrabMyo
   identity input norm — consistent with N7 `scripts/n7_run.py`.
5. `--m`, `--out-dir`, `--g-input` honored; memory block fields correct (G = (M+1)^2*4 bytes; lift weights separate).
6. Launcher: skip-existing keyed on (m, g_input, dataset, order, seed); GPU by UUID; RAM guard; never kills foreign
   PIDs; no `pkill -f`; results never written under `results/raw_n4/`.
7. Anything that would silently change results across the 200 runs (device-dependent routes, nondeterminism).

## Output
Write `experiments/reviews/n5_code_review.md` (<= 60 lines): table of checks 1-7, then issues ranked
BLOCKER / MAJOR / MINOR, then final line `VERDICT: APPROVE` or `VERDICT: CHANGES REQUIRED - <one line>`.
Chat report <= 15 lines: verdict + blockers/majors.
## Forbidden
Any edit outside `experiments/reviews/n5_code_review.md`; running long jobs (fast `pytest -m 'not slow'` and
`--dry-run` are allowed); `rm`; `pkill`; git commit/push/reset/clean.
