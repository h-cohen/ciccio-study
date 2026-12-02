# Review n4_debug_fix r2 — independent reviewer, round 2

Date: 2026-11-27. Spec: `experiments/specs/n4_debug_fix.md`. Files in scope:
`src/n4_gpu.py`, `src/n4_run.py`, `scripts/n4_launch.sh`, `tests/test_n4.py`.
Round 1: `experiments/reviews/n4_debug_fix_r1.md` (CHANGES_REQUIRED: 1 blocker, 5 minors).
Deferred by PI ruling and NOT re-examined: issue 3 (unregistered `slow` marker), issue 6
(per-run flock files not unlinked).

## VERDICT: APPROVE

## Issue-by-issue verification

1. **blocker — `run_job_n4` returned dict lacked `"n4"`: FIXED.**
   Traced the exact path the slow tests use (not just names):
   `tests/test_n4.py:148/176` call `n4_run.run_job_n4(job, verbose=False)` →
   `src/n4_run.py:231 out = x26.run_job(...)` → `:234 out = _rewrite_with_n4(path, out)` →
   `_rewrite_with_n4` (`:149-159`) builds the copy, sets `out["n4"] = _n4_block(out)` and
   **returns it** (`:159`) → `run_job_n4:239 return out`. So `out["n4"]["final_A_T"]`
   (`tests/test_n4.py:152,180`) resolves on the real path. Path cross-check: `run_dir`
   (`:103-105`) reads the monkeypatched module global `N4_DIR` at call time → writes
   `tmp_path/raw_n4/grabmyo_o0_s0/metrics.json` / `wisdm_o0_s0/metrics.json`, exactly where
   the tests cross-check `stored["n4"]["final_A_T"]`. Empirical confirmation on the live
   path: the dry-run's `[n4] done har_o0_s0_dry: A_T=92.89` line reads `out["n4"]` in
   `run_job_n4:236-238` and printed successfully.
2. **minor — WISDM skip gate: FIXED.** `@pytest.mark.skipif(not CUDA_TORCH, reason=...)`
   (`tests/test_n4.py:165-170`) with an explicit, informative reason; `pytest -rs` shows it
   (see command results). GrabMyo test device handling consistent: env-selected device,
   explicit `pytest.skip` with reason only when `cuda` requested without the CUDA env
   (`tests/test_n4.py:139-142`); default `cpu` route never silently skips.
3. **minor — marker registration: DEFERRED BY PI RULING, not re-flagged.** (Warning still
   appears in output; documented in spec ledger.)
4. **minor — eigenvector finite assert: FIXED.** `src/n4_gpu.py:115-116` asserts
   `torch.isfinite(U).all()` right after the scipy fp64 result is cast back to the caller's
   dtype (`:110-114`, with shape + dtype asserts). Eigenvalue finiteness assert retained
   (`:109`).
5. **minor — lock-held exit code: FIXED.** `EXIT_LOCK_HELD = 75` (`src/n4_run.py:483`);
   `dispatch` returns it when the singleton flock fails (`:492-496`); `main` propagates
   `int(rc)` (`:837`) via `raise SystemExit(main())`. `scripts/n4_launch.sh:32-35` treats
   75 as "another dispatcher already owns the lock; supervisor exits" (visible message,
   exit 0, no restart loop → no restart storm). Other non-zero codes still restart with
   WARNING per the ATTEMPTS loop. No-duplicate-workers property intact: per-run flock in
   `_try_lock` (`src/n4_run.py:250-263`) with fd inheritance via `pass_fds` unchanged.
6. **minor — lock-file unlink: DEFERRED BY PI RULING, not re-flagged.**

## Regression / scope re-check

- Fix window = 18:33–18:35 (r1 written 18:33). In that window only N4-owned files changed:
  `src/n4_gpu.py` (18:34), `src/n4_run.py` (18:34), `scripts/n4_launch.sh` (18:34),
  `tests/test_n4.py` (18:35); spec updated 18:36 (PI rulings).
- `src/x26_br.py` (14:45), `src/x25_heads.py` (06:58), `src/x26_run.py` (16:00),
  `src/x9_gcv.py` (Nov 26), `PREREG_N4.md` (15:51) all predate the window;
  `git diff --stat` on all four code files + PREREG_N4.md is empty (clean vs HEAD).
  All other `git status` modifications (`.gitignore`, paper/*.tex, `pyproject.toml`,
  `uv.lock`, `src/x25_run.py`, `tests/test_x25.py`, `research_log.md`,
  `experiments/results.jsonl`) have mtimes before the window → pre-existing, not this
  experiment's.
- `results/raw_n4` untouched: all 6 `metrics.json` predate 17:05; dry-run output went only
  to `results/raw_n4_dry/har_o0_s0_dry/`.
- `git status --short` shows no new N4-unrelated changes from this round.

## Command results

- `uv run pytest tests/test_n4.py -m "not slow" -rs`: **PASS** — 8 passed, 2 slow
  deselected; 2 warnings = the deferred marker issue only.
- `uv run python -m src.n4_run --dry-run`: **PASS** — full tiny HAR pipeline, R3 A_T =
  92.89, `raw_n4_dry/har_o0_s0_dry` only.
- `uv lock --check`: **PASS** (resolved 150 packages, in sync).
- `bash -n scripts/n4_launch.sh`: **PASS** (BASH_SYNTAX_OK).
- `uv run pytest tests/test_n4.py -m slow -k wisdm -rs`: **PASS (explicit skip)** —
  `SKIPPED [1] ... WISDM reference 83.13 needs the CUDA torch env (gpu/.venv, torch
  2.5.1+cu121): the CPU fp32 eigensolver selects different GCV lambdas. Run the slow suite
  with gpu/.venv/bin/python -m pytest ...` — visible reason, no silent pass, no crash.
- GrabMyo slow regression NOT run (operations phase), per instructions.

## Notes

- `is_done` (`src/n4_run.py:513-514`) requires `status == "ok"` + `"n4"` block with finite
  `final_A_T`, consistent with the new return contract; relaunch skip-existing logic
  unchanged and still keys on `<dataset>_o<o>_s<s>`.
- Math invariance analysis from r1 stands (unchanged `solve_memory_safe` math; only the
  finite-assert and docstring changed in `n4_gpu.py`).
