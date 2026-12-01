# Independent review: N5 code (primal branch R + AB branch G) before the 200-run launch

Date 2026-12-01. Read-only review executed by the orchestrator itself (no agents spawned).
Evidence: line-by-line read of the scope + called code; `uv run pytest tests/test_n5.py` → 10/10 pass;
`--dry-run` (har o0 s0, M=400) → ok, A_T 93.22, memory block inspected in the written metrics.json.

| # | Check | Verdict | Evidence / concrete failure scenario |
|---|-------|---------|--------------------------------------|
| 1 | Exemplar-free | OK (nuance) | `PrimalLiftRidge` owns only G (fp32), C, counts, scalars + data-free R (`n5_primal.py:290-322`); task rows freed after folding (`:363-409`), pre-lift rows zeroed and asserted (`:508-509,:538-540`); only task-0 rows briefly returned for tau (`:525-530`). Nuance: `x26_br.features` loads the whole F2 fit block (all tasks) once (`x26_br.py:107-121`), so future-task rows sit in memory pre-lift and the disk cache keeps all rows; lifted TEST rows of all tasks stay alive for re-scoring (`:497`) — evaluation rows, not exemplars. Retained-state claim itself holds. |
| 2 | Leakage | OK | MiniRocket params / standardiser / PCA on task-0 fit rows only (`n5_ginput.py:74,:80`, `x26_br.py:65-70,129`, `n2_method.py:180-209`); lift seeded Gaussian, data-free (`x2_probe.py:103-110`); GCV from (G,C,n) of fit rows only; test rows only scored; w = 0.75 constant (`n5_run.py:71,265`), no VAL selection anywhere (`select_weight`/`select_branch` never called; tests pin this, `tests/test_n5.py:217-223`). |
| 3 | Primal math | ISSUE (BLOCKER-1) | Label expansion exact: new-class columns filled by task-t rows, old-row block asserted zero (`n5_primal.py:361,380-383`), bias row == counts (`:400-403`); float64 host `evr` eigh (`:100-124`); W = U diag(1/(s+lam)) U^T C (`:426-431`); GCV algebra == dual (tests `:426-456,:462-539`). BUT the special-focus point fails: `rss0 := 0` is keyed on the dimension condition `n <= S.size` (= n <= d, `:177`), not on full row rank. If rank(Phi) < n while n <= d (e.g. bit-identical flat-line windows in two classes in WISDM/GrabMyo → duplicate lifted rows, conflicting labels), the true LS residual is > 0, the constant RSS_0 term is silently dropped from the whole GCV curve (biasing lambda to the small end), the assert `0 < rank <= n` still passes and nothing falls back to the x9 difference form. The N5-FIX prompt's option was conditioned on "when the retained spectrum has rank n"; the condition was dropped. E1 validation covers o0s0 only; the sweep runs 25 states/dataset. |
| 4 | AB branch G | OK | `n5_ginput.build_features_ab` == `scripts/n7_run.py` arm AB step for step: `[x]` only, no whitening fit (n5 test forces `fit_whitening` to raise, `tests/test_n5.py:298-355`), MiniRocket on task-0 rows, `xr.mpv0`, task-0 standardiser + PCA-64 (`n2.P_PCA`), GrabMyo identity input norm (`n2_method.py:97-105` → `x22_features.input_norm`); head loop == `x26_bg.run_bg` (`PerClassMix("A")`, K = min(32, floor(n_c/10)) `n2_method.py:267-269`), scores reproduce N7 per `src/n5_abcheck.py`. |
| 5 | --m / --out-dir / --g-input + memory | OK (MINOR-2,3) | m flows to both solvers and default tree; g_input asserted and recorded in metrics + branches; memory block correct: G = (M+1)^2*4 verified in the dry metrics.json (mib_G 0.6134 at M=400), lift weights separate (mib_lift_weights, excluded from mib_total_state), rows_retained 0 on primal. Over-count: counts line adds n_classes^2*8 for Y^T Y although diag(counts) is derivable (conservative, harmless). |
| 6 | Launcher / supervisor | OK (MINOR-3,4) | skip-existing keyed on (m, g_input, solver, dataset, order, seed, dry) and checks finite A_T (`n5_run.py:389-404`); GPU by UUID (`free_gpus_n4` per-device `nvidia-smi -i`, `CUDA_VISIBLE_DEVICES=<uuid>`, `n4_run.py:266-293`); RAM guard before every spawn (24/40 GiB, `:521-549`); nothing is ever killed, no pkill anywhere; no write path touches results/raw_n4/. |
| 7 | Silent cross-run changes | ISSUE (MINOR-5) | Eigh is fixed host float64 `evr` (good), TF32 off, all RNGs seeded; but G accumulation and the lift run on the run's device (GPU fp32 GEMM vs CPU), and the dispatch falls back / retries on CPU (`:544-577`) while `_spawn` even uses a different interpreter for GPU workers (`gpu/.venv`, `:66,435-441`). fp32 accumulation-order differences can flip near-tied GCV lambdas (repo documents up to ~0.7 A_T CPU-vs-GPU on WISDM, g0_audit Q8). Device is recorded per run, so it is detectable but not prevented. |

## Issues
1. **BLOCKER — `src/n5_primal.py:177-178,182-213`: `rss0 := 0` applied on `n <= d` instead of `rank == n`.**
  Under row rank < n with n <= d (duplicate lifted rows with conflicting labels — plausible in flat-line
  sensor segments), the true residual is silently discarded and GCV picks lambdas unlike the dual/N4
  reference; no assert fires. Fix (2 lines): use `_curves_interpolating` only when `Sp.size == n`,
  else `_curves_from_spectrum`; make `rss0_mode` report the actual condition. Required before launch.
2. **MINOR — `src/n5_run.py:673,681`: job-list output tree doubles `m<M>`.** `out_dir_for(base, job["m"])`
  appends `m<M>` to a base that already ends in `m<M>` (default or the launcher's `--out-dir
  results/raw_n5/m<M>`), so runs land in `<out-dir>/m<M>/<run_id>/`, contradicting `n5_launch.sh:11` and
  `n5_run.py:42`. Skip-existing is self-consistent (no loss/rerun), but post-processing expecting the
  documented tree finds nothing. Dry/single modes honor `--out-dir` exactly — inconsistent.
3. **MINOR — `src/n5_run.py:449-450`: log/pid names omit `g_input`.** Two jobs differing only in g_input
  share one log and overwrite each other's pidfile.
4. **MINOR — `src/n5_run.py:334-336`: metrics.json is committed before scores.npz.** A crash in between
  leaves `is_done()` true with no scores.npz (offline re-fusion impossible). Write scores first.
5. **MINOR — device/interpreter mixing (check 7).** Report per-device cells, or pin CPU accumulation for
  branch R if uniform numerics across the 200 runs are required; avoid CPU retries silently substituting
  a different numeric route (at least flag such runs in the summary).
6. **MINOR — `scripts/n5_launch.sh:23-27` comments wrong** ("free card with >500 MiB used"; "default 28,
  GrabMyo 44" — launcher guard is 28 flat, the Python guard is 24/40, `n5_run.py:82-83`). Cosmetic.

VERDICT: CHANGES REQUIRED - guard the rss0 zero-identity on rank == n (BLOCKER-1) before the 200-run launch; MINOR-2 (out-dir doubling) should be fixed in the same pass.
