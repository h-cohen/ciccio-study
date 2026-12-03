# Sub-agent task: PUBLIC-RENAME — rename the public repo to CICCIO

Repo: `/mnt5/home/hadar/projects/ciccio` (already moved there from `rkf-tscil`). Work only inside it, except the
status line. Do it YOURSELF: no delegation, no automations. Bounded commands. Target <= 30 min.

## Do
1. Rename the package `rkf/` -> `ciccio/` and every import, entry point, CLI name, pyproject project name
   (`ciccio`), test, script and README mention. RKF / Random-Kernel Fusion -> CICCIO, full name on first README
   mention: "CICCIO — Class-Incremental Classification with Closed-form, Iteration-free Optimization".
2. Refresh the lockfile only if the project name change requires it (`uv lock`), with no version changes.
3. `grep -rniE "rkf|random-kernel fusion"` returns nothing; `uv run pytest -q` passes; `scripts/make_tables.py`
   still reproduces the M=40k means (93.40 mean).
4. README: add a "License: MIT (see LICENSE)" line. Do not create LICENSE.

## Report (<= 8 lines) + status line in `/mnt5/home/hadar/projects/minirocket-incremental-learning/experiments/AGENT_STATUS.md`
`<time> | PUBLIC-RENAME | STATUS ok|failed | <tests, grep, tables> | NEXT orchestrator push`
## Forbidden
Changing any numerics or method logic; git operations; `rm` outside the repo; network pushes; `pkill`.
