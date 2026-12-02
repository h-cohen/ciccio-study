# Review n4_debug_fix r1 — independent reviewer (MiMo family; implementer DeepSeek family)

Date: 2026-11-27. Spec: `experiments/specs/n4_debug_fix.md`. Files in scope:
`src/n4_gpu.py`, `src/n4_run.py`, `scripts/n4_launch.sh`, `tests/test_n4.py`.

## VERDICT: CHANGES_REQUIRED

## Scope / ownership check

- `git status --short` + mtimes: within the experiment window (spec 18:15, code 18:15–18:21) only
  N4-owned files changed: `src/n4_gpu.py`, `src/n4_run.py`, `scripts/n4_launch.sh`,
  `tests/test_n4.py`, plus the spec itself and expected artifacts (`experiments/locks/` flock
  files, `results/raw_n4_dry/` dry-run output).
- `src/x26_br.py`, `src/x25_heads.py`, `src/x26_run.py`, `src/x9_gcv.py` untouched by this
  experiment (mtimes 14:45 / 06:58 / 16:00 / Nov-26, all before the experiment window; x26_run's
  pre-existing working-tree diff predates the window).
- `PREREG_N4.md` untouched (mtime 15:51, clean vs HEAD). No method setting changed; RULE=R3,
  branch definitions, GCV grid and fusion rule all come from the unchanged x26 driver.
- `results/raw_n4` untouched: all 6 run dirs predate 18:15; verified again after running the
  dry-run (0 entries newer than 18:30).

## Math invariance (scipy fp64 route) — verified OK

- Only `{s_k, (U^T Y)_k}` enter the ridge solution and GCV: `gcv_curves_gv` (`src/x25_heads.py:68-112`)
  uses `S` and `Gv**2` only (RSS, gap, GCV all sign-invariant; per-k sums permutation-invariant
  when s and Gv stay paired). scipy `eigh(driver='evr')` returns ascending eigenvalues with
  eigenvectors as columns, same convention as `torch.linalg.eigh`, so order/pairing preserved.
- fp32→fp64→fp32 round-trip: solve in fp64, cast back to input dtype with shape + dtype asserts
  (`src/n4_gpu.py:107-114`); eigenvector sign flips cancel exactly in `U @ diag(1/(s+lam)) @ U^T`.
- CPU path never touches `torch.linalg.eigh` (route `'cuda'` is only reachable when
  `Kd.device.type == 'cuda'`); every CPU eigendecomposition goes through scipy float64 `evr`
  exactly as the spec mandates. GPU cuSOLVER path unchanged.
- Docstring fix correct (wheel-specific SSYEVD LWORK rejection; int32 overflow would need
  n > 32768 — arithmetic checked; xerbla kills the process so no exception fallback).
- `GPU_EIGH_MAX_N = 16384` < every observed GrabMyo CPU solve (n ≥ 21667) → scipy path used;
  named module constant, monkeypatchable (spec "Parameters" satisfied).
- Dispatcher keys match `results/raw_n4` naming exactly (`<dataset>_o<o>_s<s>`); all 6 existing
  records carry `status: ok` + `n4` block → `is_done` true → exactly 119 queued (verified against
  directory listing). Per-run flock fd inherited by workers via `pass_fds` → a restarted
  dispatcher cannot duplicate an in-flight worker; skip-existing covers completed ones.

## Issues

1. **blocker** — `tests/test_n4.py:145` and `tests/test_n4.py:169` (root cause `src/n4_run.py:149-151`
   / `:231`): `_rewrite_with_n4` rebinds `out = dict(out)` and writes `"n4"` only to the copy, so
   `run_job_n4` returns a dict without `"n4"` and both slow regression tests crash with `KeyError:
   'n4']` before asserting (empirically confirmed: caller dict has no `"n4"` key after
   `_rewrite_with_n4`); acceptance 1b cannot pass as written. Fix: return the rewritten dict from
   `run_job_n4` (or read `metrics.json` in the tests).
2. **minor** — `tests/test_n4.py:155-159`: the WISDM slow test is additionally gated on
   `torch.cuda.is_available()`, an extra gate not authorized by the spec; on a CPU-only host the
   required 83.13 reproduction silently skips instead of failing loudly.
3. **minor** — `tests/test_n4.py:131,155`: the `slow` marker is unregistered
   (`PytestUnknownMarkWarning`); register it in pytest config or a conftest.
4. **minor** — `src/n4_gpu.py:107-109`: `_eigh_cpu` asserts finiteness of eigenvalues but not of
   the eigenvector matrix `U` at the boundary (fail-fast standard asks finite checks at the cast-back).
5. **minor** — `src/n4_run.py:480-490` + `scripts/n4_launch.sh:26-28`: when the singleton
   dispatcher lock is held, `dispatch()` returns and `main` exits 0, which the supervisor loop
   reads as "finished cleanly" and stops supervising; a duplicate supervisor silently abandons
   the restart loop (no duplicate workers, but lost supervision).
6. **minor** — `src/n4_run.py:242-260`: per-run lock files under `experiments/locks/` are never
   unlinked (flock is fd-based so this is tolerable; empty files just accumulate).

## Command results

- `uv run pytest tests/test_n4.py -m "not slow"`: **PASS** — 8 passed, 2 slow deselected,
  2 warnings (unregistered `slow` marker, issue 3).
- `uv run python -m src.n4_run --dry-run`: **PASS** — full tiny HAR pipeline, R3 A_T = 92.89,
  output only in `results/raw_n4_dry/har_o0_s0_dry/`.
- `uv lock --check`: **PASS** (resolved 150 packages, in sync).
- `git status --short`: only N4-owned files + expected artifacts; `results/raw_n4` untouched.
- Slow tests NOT run (operations phase), per instructions; issue 1 was found by static analysis
  and a 10-line empirical check of the return contract.

## Notes

- Retry semantics match the spec's ATTEMPTS logic (GPU retry then CPU-only on attempt 3,
  `[n4] WARNING` logged, `ATTEMPTS = 3`).
- Signal survival (SIGHUP/SIGTERM ignored with WARNING) and the loop-wide `except Exception`
  keep the dispatcher alive across worker death; per-run locks make the supervisor restart loop
  duplication-safe.
- Structured logging protocol unchanged (JSONL still appended inside the unchanged
  `x26.run_job`); no data-leakage, seeding, or CLI regressions found.
