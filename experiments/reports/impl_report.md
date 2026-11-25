# Impl report — n1_main (MiniRocket / ROCKET + exact recursive ridge)

Status: implemented, tests pass, all 15 dry-runs pass. Nothing committed (git hash in run configs is `b71f530` + dirty).

## Files
- `src/features.py` — TSCIL per-sample norm (UWave InstanceNorm over time, HAR/DSA/GrabMyo LayerNorm over channels, WISDM identity, eps 1e-5, biased var); aeon `MiniRocket`/`Rocket` wrappers (float64 output); fitted-parameter memory accounting.
- `src/head.py` — `RecursiveRidge` (G, C with label expansion, Cholesky solve, `solve_all` from one `eigh`, frozen standardization, bias column, lambda selection with larger-lambda tie break).
- `src/run_n1.py` — spec CLI, joblib over runs, per-run `results/raw/<run_id>/{metrics,config}.json` (git hash included), flock-appended `results/registry.csv`; thread env set before numpy/numba import; `--n-jobs * --threads <= 32` enforced.
- `scripts/make_tables.py`, `scripts/reference_numbers.py` — `results/agg/main.csv` + `paper/tab_main|memory|drift.tex` from the CSV only; reference values from lit_report §2, labelled reported in [TRACE].
- `tests/test_features.py`, `tests/test_head.py`, `tests/test_n1.py` (spec tests 1–4; loader/task tests also covered by existing `tests/test_data.py`).
- Dependencies: `aeon==1.6.0` added. aeon caps numba<0.64 and pandas<3.1; resolved with `[tool.uv] override-dependencies = ["numba>=0.68.1"]` and pandas 3.0.6. `uv lock --check` clean.

## Tests
`uv run pytest -q` → **40 passed** in ~18 s (includes torch reference checks of both norm layers, recursive-vs-joint on UWave order 0, label expansion, ROCKET fit-data independence, split stratification).

## Dry-run (all pass; 500 kernels, 200 fit samples/task)
final_acc: har C1/C2/C3 = 92.1/91.4/95.2; uwave 92.4/92.4/93.8; dailysports 91.9/92.5/94.4; wisdm 41.0/43.4/39.1; grabmyo 41.5/43.2/42.9. Low WISDM/GrabMyo are expected with 200 samples/task only. All runs 5.6–67.7 s.

## Full timing runs (n_jobs=1, threads=8, 10k kernels, order 0 seed 0, C1)
| dataset | run time | wall (incl. startup) | peak RSS | final_acc | lambda | oracle acc |
|---|---|---|---|---|---|---|
| uwave | 156.1 s | 2:37 | 4.86 GiB | 94.87 | 1e4 | 96.98 |
| grabmyo | 288.7 s | 4:50 | 7.85 GiB | 57.31 | 1e4 | 57.31 |

Retained memory (metrics): 381.7 MiB float32 / 763.3 MiB float64 for d=9996 (G, C, stats, transform). Extra sanity run: HAR C1 95.44 (156 s), inside the 85–97 band, as is UWave.

## GrabMyo 57.3 vs TRACE 82.5 — checked, not a head bug
Same features: logistic regression 57.9–60.5 (C=1/0.01/0.1), LDA 52.7, per-task binary ridge 93.6 (task 4 alone). Replacing GrabMyo LayerNorm with identity gives 60.6 (2k kernels). So MiniRocket features, not the recursive ridge, cap the 16-way GrabMyo accuracy. Lambda lands on the grid maximum (1e4) for legit and oracle selection (likely under-regularised/over-regularised boundary); grid is fixed by spec.

## Ambiguities and resolutions
1. aeon names the kernel count `n_kernels`; spec's `num_kernels=10000` mapped there. MiniRocket rounds to a multiple of 84 → d=9996.
2. `Rocket` defaults to `normalise=True`; set `normalise=False` because the spec applies the TSCIL per-sample norm before the transform (no second, unregistered norm).
3. Dry-run outputs go to `results/raw/dry_<run_id>/` so a later real run cannot overwrite them; `make_tables.py` skips `dry_run` rows.
4. 80/10/10 per class: `n_fit=int(0.8n)`, `n_early=int(0.1n)`, rest val, drawn from one `default_rng(seed)` in task order. Early-stop split is recorded but unused (closed-form head).
5. Ties in lambda selection (legit and oracle) go to the larger lambda by construction.
6. `--dry-run` forces order 0/seed 0 and 500 kernels; 200 fit samples per task (val/test kept full).
7. Transform fit: C1/C3 on task-0 fit, C2 on the union of all tasks' fit data; C3 fit only reads shapes (tested).
8. No per-run cache of transformed features: each run loads its dataset and re-extracts (memory-safe, costs ~2 s/run load).
