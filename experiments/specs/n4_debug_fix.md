# Spec n4_debug_fix — Fix GrabMyo SSYEVD crash in N4 sweep

Date: 2026-11-27. Owner: PI. Implementer: sub-agent. Reviewer: independent sub-agent (different model family).

## Problem

N4 sweep workers on GrabMyo die with `Intel oneMKL ERROR: Parameter 8 was incorrect on entry to SSYEVD`
(logs `experiments/logs/n4_grabmyo_o0_s1..s4.log`, `n4_grabmyo_o1_s0..s1.log`). Workers launched
17:04 from pid 1658750 (experiments/pids/n4.pid); o1 dead by 17:12, o0 by 17:38–17:41.

## Confirmed root cause (from log + code investigation, 2026-11-27)

- Failing call chain: `src/x26_br.py:250 mem.solve()` → patched `src/n4_gpu.py:86 solve_memory_safe` →
  `src/n4_gpu.py:118 _eigh(Kd, n)` → CPU branch `src/n4_gpu.py:79-81` → `src/n4_gpu.py:56 torch.linalg.eigh(Kc)`.
  `Kc` is the float32 n×n dual Gram `K = Phi @ Phi.T` (Phi = 40001-wide ReLU lift).
- n at failure: 28888 (o0, task 8 solve; earlier tasks n up to 25278) and ≈21668 (o1, task 6).
  GPU-fit heuristic (`n4_gpu.py:70-73`) sends these to CPU on the 11 GiB cards.
- Environment: `gpu/.venv` torch 2.5.1+cu121, MKL LAPACK. This wheel's `SSYEVD` rejects LWORK
  (parameter 8) for large float32 n.
- **The documented-minimum int32 overflow hypothesis is numerically FALSE at observed n**:
  SSYEVD needs lwork ≥ 1+6n+2n²; at n=28888 that is 1,669,251,089 < 2^31−1. Overflow of the
  documented minimum would need n > 32768. The rejection at n≈21.7k–28.9k is a wheel-specific
  workspace-sizing defect (the same sizes succeeded under the main venv torch 2.15.0+cpu / oneMKL
  2024.2, see `experiments/logs/x26_grabmyo_o0_s0.log`). The existing docstring in `src/n4_gpu.py:51-53`
  ("overflows the 32-bit lwork") is wrong arithmetic and must be corrected.
- oneMKL `xerbla` prints the error and **terminates the process inside the LAPACK call**, so the
  existing `except RuntimeError` fallback (`n4_gpu.py:57`) is dead code for this failure mode.

## Fix (N4-owned code only: `src/n4_gpu.py`, plus tests/launch hardening in `src/n4_run.py`, `scripts/n4_launch.sh` if needed)

1. **CPU eigendecomposition route:** in `src/n4_gpu.py`, the CPU branch of `_eigh` must NOT use
   `torch.linalg.eigh` on the float32 matrix. Route every CPU eigendecomposition through
   `scipy.linalg.eigh(a, driver='evr', check_finite=False)` on the matrix cast to **float64**
   (driver 'evr' has O(n) workspace, no n² workspace block, and is not the failing SSYEVD path).
   Cast the returned spectrum/eigenvectors back to the caller's expected dtype and preserve
   existing output shapes/ordering conventions exactly (assert shapes at the boundary, per the
   fail-fast standard). GPU path (cuSOLVER, `n4_gpu.py:75`) stays unchanged.
   Math invariance: the ridge solution and GCV argmin depend only on {s_k, (U^T Y)_k}
   (`src/n4_gpu.py:119-140`, `src/x25_heads.py:68-112`) and are invariant to eigenvector
   sign/order and to the fp64 round-trip within fp tolerance. GCV grid, branch definitions,
   fusion rule and every PREREG_N4.md method setting remain UNCHANGED.
   (Rejected alternatives: GPU float64 fits only n ≲ 18k on the 11 GiB cards — insufficient for
   late tasks alone; per-lambda Cholesky over the 41-point grid is correct but needlessly more
   code and ~41 factorizations per task.)
2. **Docstring fix:** correct the wrong 2n²-overflow arithmetic explanation in `src/n4_gpu.py:51-53`
   to state the real cause (wheel-specific MKL SSYEVD LWORK rejection at large fp32 n; xerbla
   terminates the process, so exception-based fallback cannot catch it).
3. **Dispatcher hardening (secondary):** the launcher/dispatcher (pid 1658750) died before any
   worker failed, so per-run retries never fired. Investigate why the dispatcher exited early and
   make it robust: it must survive worker death, log `[n4] WARNING` + retry per the existing
   ATTEMPTS logic, and skip (dataset, order, seed) combos whose results already exist in
   `results/raw_n4` (so a relaunch runs ONLY the missing runs). Keep the nohup/detached pattern.
4. **No changes** to `src/x26_br.py`, `src/x25_heads.py`, `src/x26_run.py`, `src/x9_gcv.py`, or any
   non-N4 file. No PREREG_N4.md method setting may change.

## Parameters

- Routing: all CPU eigh via scipy float64 driver='evr'. If an n-threshold constant is introduced
  (e.g. torch CPU eigh kept only for tiny n), it must be a named module constant with a default
  chosen so that every GrabMyo-sized CPU solve (n ≥ 21667 observed) uses the scipy path, and the
  constant must be overridable in tests (monkeypatch, not CLI-only) for the fast regression test.

## Acceptance criteria

1. `--dry-run` / fast tests pass: `uv run pytest tests/test_n4.py -m "not slow"` (new file; it does
   not exist yet). Suite must include:
   a. **Overflow-size regression (fast, mocked):** a synthetic SPD float32 matrix routed through
      the new scipy-fp64 path (threshold monkeypatched small, or a pure routing-decision function
      asserted at GrabMyo sizes n ∈ {21668, 28888} and at the 40k primal-Gram scale) completes and
      matches a float64 reference eigendecomposition within tolerance.
   b. **Slow regression (env/`slow`-gated, full pipeline):** GrabMyo order 0 seed 0 rule R3
      reproduces **89.63 ± 0.05**; WISDM order 0 seed 0 rule R3 reproduces the x26_report.md value
      **83.13 ± 0.05**. Mark `@slow` (these are ~1 h runs); do not run them in the fast suite.
2. The 6 existing `results/raw_n4` runs are untouched; a relaunch would compute exactly the 119
   missing (dataset, order, seed) combos.
3. Structured logging: each completed/failed run appends its JSON line to
   `experiments/results.jsonl` as before; fix itself changes no logging protocol.
4. Reviewer verdict APPROVE with dry-run + fast tests green, `uv lock --check` clean.

## PI rulings / deferred minors (review ledger)

- r1 verdict: CHANGES_REQUIRED (1 blocker, 5 minors). Verdict file: `experiments/reviews/n4_debug_fix_r1.md`.
- r1 issue 3 (unregistered `slow` pytest marker warning): DEFERRED. Marker registration requires
  `pyproject.toml`/`pytest.ini`/`conftest.py`, all outside the N4-owned file set permitted for this
  task. Cosmetic warning only; fast suite green.
- r1 issue 6 (per-run flock lock files never unlinked): DEFERRED intentionally. Unlinking would
  break the supervisor-restart dedup property; empty lock files under `experiments/locks/` are
  tolerable.
- All other r1 issues (blocker 1, minors 2, 4, 5) fixed by implementer; fresh review follows.

## Relaunch (after review gate)

- Regression verification runs (GrabMyo o0 s0, WISDM o0 s0) + the 119 missing runs, launched
  detached (`nohup uv run ... > experiments/logs/<run_id>.log 2>&1 &`), launcher PID recorded in
  `experiments/pids/n4.pid`. Ridge branch on free GPUs by UUID where possible; CPU fallback where
  GPUs are unavailable (note: `nvidia-smi` was failing on 2026-11-27 16:06 UTC — probe first).
  After completion: write `experiments/reports/n4_report.md` per PREREG_N4.md.
