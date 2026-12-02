# Sub-agent task: PUBLIC-REPO — build the clean public code repo for the paper (method + paper results)

Study repo (read-only source): `/mnt5/home/hadar/projects/minirocket-incremental-learning`.
New public repo dir: `/mnt5/home/hadar/projects/rkf-tscil` (create it). Write ONLY inside the new dir, except the
status line. Do it YOURSELF: no delegation, no automations. Bounded commands; never wait idle.
A long N5 sweep is running on this node: do NOT touch it, its results, or GPUs it uses
(`nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv`); use CPU or a free GPU.

## Method to release: RKF (= study rule R3, `PREREG_N4.md`; facts in `paper/FACTS.md`)
- Branch G: task-0 Ledoit-Wolf ZCA whitening of [x_w, |x|, MA(|x|,8)] -> MiniRocket bias-free MPV0 -> task-0
  standardize + PCA-64 -> per-class full-covariance GMM, K=32 (cap floor(n_c/10)), fitted once per class.
- Branch R: MiniRocket PPV+MPV (task-0 biases) on [x, |x|, MA(|x|,8)] + EMG + channel-covariance features -> task-0
  standardize -> random ReLU lift N(0,1/d), M (default 40000), no bias, + constant column -> exact recursive ridge,
  state = packed upper-triangle fp32 Gram + C + counts; lambda per task by GCV (logspace(-3,7,41), smallest on ties),
  with the rss0 rule exactly as `src/n5_primal.py` (state-only primal solver, the only solver in the public repo).
- Fusion w*z(s_G) + (1-w)*z(s_R), w = 0.75.
- Ablation switches only: `--K` (K=1 ablation), `--g-input {full,no_whiten,xw,x}` (N7 arms A/B/AB),
  `--fusion {z,rank}`, `--m`.
Port from `src/n5_primal.py`, `src/n5_run.py`, `src/n5_ginput.py`, `src/x26_*`, `src/x25_*`, and their real
dependencies only. Rewrite into a small readable package `rkf/` (data, features, branch_g, branch_r, fusion,
protocol, metrics). No exploration code (x1-x24), no dual solver, no sketch code, no agent/orchestration text, no
absolute or home paths, no personal names, no internal experiment IDs (N4/N5/x26/D21...) in code or README.

## Repo contents
- `rkf/` package; `scripts/run.py` (one cell: dataset, order, seed, M, switches -> metrics.json + scores.npz);
  `scripts/run_grid.py` (grid with skip-existing, CPU/GPU option); `scripts/make_tables.py` (per-dataset mean and
  95% CI = t(df=4) over the 5 order means; main table, memory-curve table, ablation tables, w-sensitivity from
  saved scores); `scripts/memory.py` (retained-state MiB: packed Gram, C, counts, GMM params; lift weights reported
  separately as data-free).
- `results/` with per-run CSVs copied from the study's run records (final A_T per dataset/order/seed per
  configuration): main M=40k (`results/raw_n4`), K=1 (`results/raw_n6`), G-input arms (`results/raw_n7`), memory
  curve (`results/raw_n5_prereg`, whatever is finished now; leave a regeneration command). These let
  `make_tables.py` rebuild the tables without rerunning.
- `tests/` (fast): recursive ridge == joint ridge; packed Gram reconstruction bit-identical; no past-task rows retained;
  task-0-only fitting of shared statistics (leakage guard); GCV tie rule.
- `pyproject.toml` + `uv.lock` (python and package versions pinned as in the study; drop unused deps);
  `README.md` (what it is, install with uv, data download + preprocessing for the 5 TSCIL datasets with the
  upstream source cited, protocol, commands, expected numbers table filled from `results/`, memory notes, citation
  placeholder `TODO`); `.gitignore`. Do NOT add a LICENSE (the orchestrator adds it). Do not vendor third-party code
  unless its license allows it and it is attributed.

## Acceptance
1. `uv run pytest -q` passes in the new repo; `make_tables.py` reproduces the study's per-dataset means for
   M=40k: HAR 95.84, UWave 97.88, DSports 99.52, WISDM 82.87, GrabMyo 90.89, mean 93.40 (from the CSVs).
2. End-to-end: the new code at M=10000 WISDM o0 s0 reproduces the study run `results/raw_n5_prereg/m10000/wisdm_o0_s0`
   final_acc 78.629 (report the diff; bit-exact expected on the same device class), and at M=40000 WISDM o0 s0 vs
   83.13 (report the diff).
3. `grep -rniE "claude|opencode|deepseek|/home/|/mnt5|hadar|N4|N5|x26|PREREG|DECISIONS"` in the new repo returns
   nothing (except the README's data-path placeholders).

## Report (<= 15 lines) + status line in the STUDY repo's `experiments/AGENT_STATUS.md`
`<time> | PUBLIC-REPO | STATUS ok|failed | <tests, tables match, e2e diffs> | NEXT orchestrator`
## Forbidden
Edits in the study repo (except that status line); git operations; `rm` outside the new dir; `pkill`; network
pushes.
