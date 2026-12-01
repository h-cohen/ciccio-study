# Sub-agent task: G0 — read-only audit of branch-R retained state (exemplar-free check) + N5 feasibility

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. Always `cd` there first.
READ-ONLY. No code edits, no runs, no research decisions. Report facts with `file:line` citations.

## Context
N4 method = fusion of branch G (per-class GMM) and branch R (MiniRocket features -> ReLU lift M=40000 -> exact
recursive ridge, lambda re-chosen per task by GCV). Code: `src/n4_run.py`, `src/n4_gpu.py`, `src/x26_*.py`,
`src/featcache.py` and whatever they import. The paper will claim "exemplar-free: no stored raw samples or features
of past classes; only sufficient statistics". Reported branch-R retained state is 6103.8 MiB = exactly one
40000x40000 fp32 Gram. We must verify this claim is true of the code.

## Questions (answer each, with file:line)
Q1. Between task t and task t+1, which arrays does branch R keep alive (name, shape, dtype)? List all.
Q2. When fitting/re-solving the ridge head and choosing lambda by GCV at task t, does the code read ANY feature
    rows, lifted rows, raw samples, or labels of tasks < t (from memory, a list, a cache on disk such as
    `cache/` or featcache, or by recomputing features of old data)? Quote the exact lines that compute the GCV
    residual and the hat-matrix trace.
Q3. Same question for branch G (GMM): anything of past classes kept besides per-class GMM parameters?
Q4. Is the retained-MiB number computed from all retained arrays, or only from the Gram? Which line computes it?
    What would the full total be (Gram + X^T Y + any eigendecomposition kept + feature standardization stats +
    lift weights + G-branch state)? Give MiB per item.
Q5. Does any shared statistic use non-task-0 data (MiniRocket biases/quantiles, standardization, whitening, PCA,
    lift weights)? Cite where each is fitted.
Q6. N5 feasibility: is the lift width M a CLI/config parameter of `src/n4_run.py`? Exact flag name, or the
    minimal place it is hard-coded. Can branch-R features before the lift be cached and reused across M values?
    Is there an existing feature cache? Where does output go (results dir) and can it be redirected?
Q7. GrabMyo input normalization: where is "identity for GrabMyo, TSCIL per-sample norm otherwise" set?
Q8. Determinism: any unseeded randomness or nondeterministic GPU ops in branch R/G (e.g. cuBLAS atomics,
    unseeded RNG, set iteration order)?

## Output
Write `experiments/reports/g0_audit.md` (<= 80 lines: Q1-Q8 answers, citations, a final line
`VERDICT: EXEMPLAR-FREE CONFIRMED` or `VERDICT: VIOLATION - <one line>` or `VERDICT: UNCLEAR - <one line>`).
Append one line to `experiments/AGENT_STATUS.md`:
`<YYYY-MM-DD HH:MM> | G0 | STATUS ok | <verdict> | NEXT none`

## Final chat report (<= 20 lines)
Verdict, Q4 total MiB, Q6 flag/answer, anything surprising.

## Allowed
Read any file under `src/`, `scripts/`, `tests/`, `configs/` and one `results/raw_n4/*/metrics.json`.
Write only `experiments/reports/g0_audit.md` and append to `experiments/AGENT_STATUS.md`.

## Forbidden
Any edit to code/configs/results; running experiments or the pipeline; `rm`; git commit/push/reset/clean;
`pkill`; changing packages.
