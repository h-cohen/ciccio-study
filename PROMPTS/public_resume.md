# Sub-agent task: PUBLIC-RESUME — finish + rename the public repo (CICCIO)

Repo: `/mnt5/home/hadar/projects/ciccio` (built by a previous attempt as `rkf-tscil`, which hung; dir already moved).
Spec of the repo: `/mnt5/home/hadar/projects/minirocket-incremental-learning/PROMPTS/public_repo.md` (read it; its
acceptance list applies). Work only inside the repo, except the status line. Do it YOURSELF: no delegation, no
automations. EVERY command with `timeout`; never wait idle; if a step fails twice, report it and move on.
A long N5 sweep uses this node: do not touch it; use CPU or a GPU it does not use.

## Do, in order
1. Inspect what exists; finish what is missing per the spec.
2. Rename: package `rkf/` -> `ciccio/`, all imports/CLI/pyproject name `ciccio`; RKF / Random-Kernel Fusion ->
   CICCIO; README first mention "CICCIO — Class-Incremental Classification with Closed-form, Iteration-free
   Optimization"; README line "License: MIT (see LICENSE)" (do not create LICENSE).
3. Checks: `uv run pytest -q`; `scripts/make_tables.py` reproduces the M=40k means (HAR 95.84, UWave 97.88,
   DSports 99.52, WISDM 82.87, GrabMyo 90.89, mean 93.40); grep from the spec acceptance (+ `rkf`) returns nothing.
4. End-to-end WISDM o0 s0 at M=10000 (expect 78.629) and then M=40000 (expect 83.13), launched with `nohup` and
   `timeout 4h`, outputs in `/tmp/ciccio_e2e/` (outside the repo). Write the status line as soon as 1-3 and the
   M=10000 run are done, with the M=40000 run noted as running (pid + output path); do not block on it.

## Status line in `/mnt5/home/hadar/projects/minirocket-incremental-learning/experiments/AGENT_STATUS.md`
`<time> | PUBLIC-RESUME | STATUS ok|failed | <tests; tables; grep; e2e 10k diff; 40k pid/out> | NEXT orchestrator`
## Forbidden
Changing numerics/method logic beyond the spec; git operations; `rm` outside the repo; network pushes; `pkill`.
