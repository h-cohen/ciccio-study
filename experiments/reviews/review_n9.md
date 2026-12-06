# Independent review: N9 block-diagonal ridge ensemble + PREREG_N5b guard

Date 2026-12-06. Read-only review executed by the REVIEW-N9 worker (no delegation, no automations).
Evidence: line-by-line read of `experiments/specs/n9_block_ensemble.md`, `PREREG_N5b.md`, the
`git diff HEAD -- src/n5_primal.py src/n5_run.py`, `tests/test_n9.py`, the guard section of
`tests/test_n5.py`, and `scripts/n9_launch.sh`; `uv run pytest -m 'not slow' -q` →
**353 passed, 5 deselected**; `scripts/n9_launch.sh --dry-run` → **20 jobs, nothing launched**.

| # | Check | Verdict | Evidence |
|---|-------|---------|----------|
| 1 | Default unchanged (`--blocks 1`, `--lambda-guard none`) | OK | `PrimalLiftRidge.__init__` and `run_br_primal` append `lambda_guard="none"` (backward compatible); `solve()` with `"none"` leaves `guard_diag={}` so `idx=argmin(gcv)` and `diag.update({})` are no-ops, bit-identical. `n5_run.py` defaults `LAMBDA_GUARD="none"`, `BLOCKS=1`, CLI defaults `--lambda-guard none` / `--blocks 1`; `record["lambda_guard"]`/`record["blocks"]` added only when ≠none / >1; `is_done` reads absence as default both ways (`or 1` / `or "none"`). `_run_job_impl` asserts `blocks==1 or primal` and `primal or lambda_guard=="none"`. Tests `test_lambda_guard_off_keeps_behaviour_bit_identical`, `test_cli_default_and_blocks1_records_identical` (no new keys, identical `lambdas`/`gcv_diags`/`memory`/`scores.npz`). |
| 2 | Block seeds: distinct, deterministic, data-free | OK | `block_seeds(seed,B)`: `B=1 → [seed]`; `B≥2 → SeedSequence(seed).spawn(B)[b].generate_state(1,np.uint64)[0]` (canonical numpy spawn, no ad-hoc offset, no data). Test `test_block_seeds_derivation` pins distinctness, determinism, run-seed dependence, `B≥1` assert. Blocks share only the input F2 blocks + the task-0-fitted standardiser/MiniRocket (counted once). |
| 3 | Per-block state / GCV / mean score / fusion | OK | `BlockPrimalRidge` holds B independent `PrimalLiftRidge` members (own packed G/C/counts, own data-free R, own GCV+guard). `run_br_blocks` folds the same rows into every block (`mem.add_task`), erases `Z_fit` only after all blocks folded, solves per block; `s_R = (Σ_b sc_b)/B` in float64 block order. Fusion is the unchanged `rules.rule_predictions(RULE, bg["scores"], br["scores"], seen_steps, w=W_R3)` with `W_R3=0.75`. Test `test_blocks2_equals_average_of_two_single_block_runs` verifies bit-for-bit scores/lambdas/gcv_diags, and `test_run_br_blocks_refuses_blocks1`. |
| 4 | Guard: band=block width, floor 1e-5, tie, fallback | OK | `apply_lambda_guard` called with `d=self.d=m+1` (the *per-block* width; `n/d ∈ [0.8,1.25]` inclusive). `inadmissible = (rss/y_sq) < 1e-5` with `y_sq = ||Y||² = n` (one-hot invariant asserted). Tie rule = `np.argmin` first occurrence = smallest lambda; `n_inad≥k` → unguarded choice with `fallback=True`; `bound = idx≠idx_orig`. Applied per block in `solve()`, so the band is evaluated at the block width (by design — check 4). No test data in the rule (`n`, `rss`, `y_sq` are fit-side). Tests `test_apply_lambda_guard_band_move_tie_and_fallback`, `test_lambda_guard_n5b_moves_in_band_edge_pick_to_interior`, `test_lambda_guard_out_of_band_leaves_run_bit_identical`, `test_lambda_guard_all_inadmissible_fallback_recorded`. |
| 5 | Exemplar-free / leakage | OK | No past rows retained: `Z_fit[fit_idx[t]]=0.0` after all blocks fold; `add_task` frees `Phi` (`return_rows` only t==0, deleted after tau); `test_no_row_buffers_survive_a_task` asserts `_row_buffers==[]` per member and packed-triangle-only `G`. Shared statistics (standardiser/MiniRocket) fitted once on task 0; block seeds data-free; guard uses fit-side quantities only; test data only scored. |
| 6 | Memory: sum over blocks, matches ~430/~382 | OK | `memory_accounting_blocks`: `mib_G = B·gram_packed_size(m+1)·4`, `mib_C = B·d·n_cls·8`, shared standardiser/MiniRocket/YᵀY counted once; `BlockPrimalRidge.state_bytes() = Σ(G_b+C_b+counts_b)`. B=4 m=7500 → Gram 429.3 MiB; B=8 m=5000 → 381.7 MiB (spec ~430/~382; single M=15000 = 429.2 MiB — memory-matched). Test `test_state_accounting_is_the_sum_of_blocks` checks the sum and the single-at-total-width cross-term inequality. |
| 7 | Launcher: 20 jobs, g-input n4, guard on, N5 device policy, skip-existing, pid | OK | `pilot_grid_n9` pins `blocks/m` in `N9_ARMS=((4,7500),(8,5000))`, `g_input="n4"`, `lambda_guard="n5b"`, `rules=["R3"]`, asserts `len==20` and no duplicate cells; per-job `out_dir=b<B>_m<m>`. `scripts/n9_launch.sh` reuses the N5 device policy verbatim (GPU-by-UUID per-device probe, RAM wait 28 GiB + 24/40 GiB dispatch guard, nohup supervisor with bounded restarts, per-run pid files, no kill); `is_done` gates on dataset/order/seed/m/blocks/solver/g_input/lambda_guard; launcher pid `experiments/pids/n9_${TAG}.pid`. Dry-run prints 20 jobs, writes only the job list. |
| 8 | pytest + dry-run | PASS | `uv run pytest -m 'not slow' -q` → 353 passed, 5 deselected (5 pre-existing "unknown mark slow" warnings). `scripts/n9_launch.sh --dry-run --out-dir /tmp/opencode/n9_review_dryrun` → "20 jobs" twice (grid + preview), queue grabmyo-b4 → wisdm-b4 → grabmyo-b8 → wisdm-b8, "nothing launched", no repo writes. |

## Issues

**Blockers: none.**

Minors (informational, none require changes before the pilot):

1. **`tau` semantics differ for B≥2** — `src/n5_primal.py:1111-1120` computes `tau = std(mean_b(rows_b @ Wf_b))`
   while the single-lift `tau = std(rows @ Wf)`. `tau` is purely diagnostic (recorded, never fed to the fusion
   or any choice), but the block value is not directly comparable to the single-lift value (std of a mean is
   ~tau/√B for independent blocks). A one-line comment would prevent a future misreading.
2. **`mib_labels_counts` counts a shared `n_classes²` YᵀY term** (`src/n5_primal.py:963,979`) that is derivable
   from diag(counts). This mirrors the single-lift `memory_accounting` convention (already flagged in the N5
   review as a conservative over-count), so it is consistent — noted only for the record.
3. **Spec's "lift regeneration" item (spec N9 lines 30-32) is not part of this diff** and is deferred to the
   public repo (flagged by the N9-IMPL report). Out of this review's scope, but should be tracked so it is not
   forgotten before the confirmatory PREREG_N9.

## Verdict

**APPROVE** — no blockers. The `--blocks` / `--lambda-guard` additions are additive and default to the bit-identical
single-lift / unguarded path (so the running N5 sweep is unaffected), the block seeds are distinct/deterministic/
data-free, each block owns its own packed state and GCV lambda with the guard at the block width, `s_R` is the
float64 mean of block scores with fusion unchanged, no past rows or test data are retained/used for any choice, the
memory accounting matches the spec (~430/~382 MiB), and the 20-job pilot launcher pins `--g-input n4 --lambda-guard
n5b` with the N5 device policy and skip-existing. 353 fast tests pass and the launcher dry-run shows exactly the
20 spec jobs and launches nothing.
