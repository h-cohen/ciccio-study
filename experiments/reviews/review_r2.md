# REVIEW-R2 — independent code review: N5 (round 2, final) + N8 (round 1)

Date 2026-12-02 05:58 (+0200). Read-only review executed by the orchestrator itself (no agents, no automations).
Scope per `PROMPTS/review_r2.md`. Evidence: line-by-line read of the listed files + round-1 issues list
(`experiments/reviews/n5_code_review.md`), specs (`experiments/specs/n8_sketch.md`, `PROMPTS/n8_impl.md`,
`PREREG_N5.md`); `uv run pytest -m 'not slow' -q` → **319 passed, 5 deselected** (166 s); N5 `--dry-run` → ok
(har o0 s0, m=400, A_T 93.22 / inc 92.74, state 0.4 + 0.8 MiB, 63 s); N8 `--dry-run` → ok (har o0 s0, m=400,
l = 32/64/128/256, 9 arms, 632 s) — and it reproduces N8 BLOCKER-1 at toy scale.

## Verdict

| package | verdict | blockers |
|---------|---------|----------|
| N5 (`src/n5_*.py`, `tests/test_n5.py`, `scripts/n5_launch.sh`) | **CHANGES REQUIRED** | 1 (launcher plumbing only; all scientific code approved) |
| N8 (`src/n8_sketch.py`, `scripts/n8_run.py`, `scripts/n8_launch.sh`, `tests/test_n8.py`) | **CHANGES REQUIRED** | 2 (lambda/GCV rule scientifically degenerate at production scale; launcher cannot pass `--no-exact`) |

## N5 — round-1 issues (from `experiments/reviews/n5_code_review.md`)

| # | round-1 issue | status | evidence |
|---|---------------|--------|----------|
| 1 | BLOCKER-1 `rss0 := 0` keyed on `n <= d` instead of full row rank | **FIXED** (via the D20-approved N5-RANK alternative) | Key is now `n <= d AND not rank_deficient_evidence` (`src/n5_primal.py:340-348`); the stateless duplicate/proportional/zero-row guard (`:260-304`, run per task at `:569-572`, sticky boolean + counts only) catches the round-1 failure scenario (duplicate lifted rows, conflicting labels) and routes it to the x9 stable form; `rss0_mode`/`rss0_reason`/`dup_rows_in_task` recorded per task (`:656-673`). Regression tests pin both directions: dimension key keeps the identity when the fp32 rank < n (`tests/test_n5.py:676-709`), duplicate rows fall back and match the production dual (`:722-771`), proportional/zero rows trip the guard and the flag is sticky (`:777-824`). |
| 2 | MINOR-2 job-list out-dir doubles `m<M>` | **FIXED** | `resolve_out_dir` honors an explicit `--out-dir` verbatim in every mode; the default appends `m<M>` exactly once (`src/n5_run.py:96-113`, `:735-738`); tested (`tests/test_n5.py:295-335`). |
| 3 | MINOR-3 log/pid names omit `g_input` | **FIXED** | tag = `n5_<key>_m<M>_<solver>_g<g_input>` (`src/n5_run.py:490-497`); tested (`tests/test_n5.py:338-361`). |
| 4 | MINOR-4 metrics.json before scores.npz | **FIXED** | scores.npz (tmp + rename) then metrics.json (tmp + rename) (`src/n5_run.py:371-379`); tested (`tests/test_n5.py:364-386`). |
| 5 | MINOR-5 device/interpreter mixing | **FIXED as scoped** ("at least flag") | `device_requested`, `cpu_fallback` in every metrics.json (`src/n5_run.py:215-225,296-301`); dispatcher flags CPU-retry runs in its summary (`:639-642`); tests (`tests/test_n5.py:389-406`). Per-device cells not reported (acceptable). |
| 6 | MINOR-6 launcher comments wrong | **FIXED** | `scripts/n5_launch.sh:18-34` now matches the code (500 MiB / 0 % GPU filter; launcher guard 28 GiB flat; Python guard 24/40 GiB). |

## N5 — newer changes (rss0 rule + packed Gram)

* **rss0 rule (dimension key + stateless guard)** — implemented exactly as documented in D20/N5-RANK
  (`src/n5_primal.py:39-71,307-386`). The guard is exemplar-free by construction (only a sticky boolean and
  per-task integer counts survive; no rows or hashes). Residual accepted risk, see MINOR-1 below.
* **Packed upper-triangle Gram (N5-PACK/D22)** — layout and adds are correct (`gram_packed_add`
  `src/n5_primal.py:148-175`: row-major upper, same fp32 adds in the same order as the dense path);
  `gram_packed_dense` reconstructs bit-identically by mirroring, no arithmetic (`:178-202`); `solve` unpacks to
  fp64 transiently and frees before GCV/weights (`:639-645`); memory accounting reports the packed size with a
  dense reference (`:401-475`). Tests: state/lambda/W/predictions bit-for-bit vs the pre-pack dense path over 3
  tasks and both rss0 regimes (`tests/test_n5.py:878-936`), no dense `(M+1)^2` array survives fold/solve
  (`:939-978`), packed-vs-dense accounting (`:830-849`). Production check bit-identical at M=10k
  (`experiments/AGENT_STATUS.md` N5-PACK entries).

## N5 — check results

1. **Leakage: OK.** MiniRocket / standardiser / PCA fitted on task-0 fit rows only (`src/x26_br.features`, audited
   in round 1, unchanged); GCV reads only `(G, C, n)` of fit rows; `tau` from task-0 fit rows; `w = 0.75` fixed with
   no VAL selection anywhere (pinned by tests `tests/test_n5.py:221-227`); test rows only scored.
2. **Exemplar-free: OK.** Retained state = packed `G`, `C`, counts + data-free `R`; task pre-lift rows zeroed and
   asserted (`src/n5_primal.py:753-754,783-785`); no row buffers (test `tests/test_n5.py:130-151`).
3. **Correctness: OK.** GCV curves == dual route to rounding (tests `:557-587,593-670`); `W = U diag(1/(s+lam)) U^T C`
   (`:661-663`); label-expansion invariants (bias row == counts, zero old block) asserted (`:593-616`);
   `mib_state_R` = packed G + C + std + MiniRocket + counts, lift weights separate (`:401-475`; dry metrics
   consistent).
4. **Launcher: 1 BLOCKER (below).** Otherwise: skip-existing keyed on `(m, solver, g_input, dataset, order, seed,
   dry)` + finite A_T (`src/n5_run.py:432-447`); GPU mapped by UUID; RAM guard 24/40 GiB before every spawn; pid
   files in `experiments/pids/`; nothing is ever killed; no `pkill` anywhere in `scripts/n5_*` / `src/n5_*`.
   Note: the N5 supervisor does **not** force GrabMyo to CPU (unlike N8) — consistent with N4's GrabMyo GPU cells;
   see MINOR-2.

### N5 blockers

* **BLOCKER-1 — `scripts/n5_launch.sh:101-102` + `src/n5_run.py:74`: the pre-registered job grid cannot be launched
  with `--g-input n4` through the launcher.** The launcher forwards only `--job-list/--m/--out-dir/--max-parallel`;
  there is no `--g-input` argument or env var, and the driver default is `G_INPUT = "AB"` (`src/n5_run.py:74,656`).
  Text job lines carry only `dataset order seed [solver] [out_dir]` (`src/n5_run.py:407-419`), so the documented
  launch path (`scripts/n5_launch.sh`, HANDOFF item 3) runs **all 225 runs with branch G = AB**, contradicting
  `PREREG_N5.md:11-12` / D21 (`--g-input n4`). The exact grid is only reachable via a JSON job list with per-job
  `"m"` and `"g_input"` keys (accepted at `src/n5_run.py:403-405,425-426,730-738`) or by invoking
  `uv run python -m src.n5_run --job-list <list> --m <M> --g-input n4` directly (the CLI supports it; the wrapper
  does not forward it). Fix is one line (forward `--g-input` / `N5_G_INPUT` from `scripts/n5_launch.sh:101-102`) or
  pin the JSON path in the launch command. Everything else about this grid is correct: per-job `m` works in JSON,
  skip-existing and log/pid tags key on `m` + `g_input`. **Required before the 225-run launch; the N5 code itself is
  approved.**

### N5 minors (max 5)

1. **Cross-task duplicate blind spot of the N5-RANK guard (accepted-rule residual, disclose).** The guard is
   within-task (`src/n5_primal.py:260-304,569-572`); `experiments/reports/n5_dup_audit.md` shows 25/125 WISDM cells
   contain conflicting-label duplicate rows, 21 trip the guard, but **4 cells (o0 s0, o1 s2, o2 s2, o2 s4) keep the
   rss0 zero-identity on cross-task-only duplicates**. Impact bounded (1-5 duplicate rows of ~14.5k; WISDM only);
   disclose alongside the audit, or let the orchestrator set the sticky flag per run from the audit counts.
2. GrabMyo is not routed to CPU in the N5 supervisor (`src/n5_run.py:568-597`); N8 enforces it. Confirm this is
   intended (N4 ran GrabMyo cells on GPU; N5 primal is lighter than the dual route).
3. `mib_labels_counts` counts `n_classes^2 * 8` for `Y^T Y` although it is derivable from `diag(counts)`
   (`src/n5_primal.py:439`) — conservative over-count, known from round 1.
4. Dispatch pidfile `n5_dispatch_m<M>.pid` (`src/n5_run.py:741`) collides for two concurrent supervisors with the
   same M but different out-dirs / g_input.
5. GPU workers may run a different interpreter (`gpu/.venv`, `src/n5_run.py:66,483-484`) and CPU retries substitute
   a different numeric route — flagged per run (`cpu_fallback`) as accepted in round-1 MINOR-5, but per-device
   cells are still not summarised.

## N8 — check results (spec `experiments/specs/n8_sketch.md`, prompt `PROMPTS/n8_impl.md`)

1. **Leakage: OK.** Features via `src.x26_br.features` (task-0-fitted stats, as N5); `--g-input n4` default
   (`scripts/n8_run.py:448`); `w = 0.75` fixed; no VAL selection; test rows only scored / used for the (reported,
   non-selecting) certified rate.
2. **Exemplar-free: OK.** Retained state per arm = `B` (l x (M+1) fp32), `C`, counts, `Delta` (+ shared data-free
   `R`); the 2l streaming buffer is freed at every task end and asserted (`src/n8_sketch.py:316-324`;
   `tests/test_n8.py:259-285`); pre-lift rows zeroed and asserted (`src/n8_sketch.py:682-683,799-801`);
   `prepare()` transients (fp64 `B`, `C`) freed by the caller.
3. **Correctness: mostly OK, 1 BLOCKER (GCV).**
   - FD shrink + **Delta accounting: correct.** `delta = sigma_l^2` of the (zero-padded-2l) buffer Gram, fp64 eigh,
     `sigma_i^2 <- max(sigma_i^2 - delta, 0)`, keep l rows, `Delta += delta` (`src/n8_sketch.py:172-217`); the
     end-of-task shrink keeps the retained state `B` only. Tested: `0 <= G - B^T B`, `||G - B^T B||_2 <= Delta`,
     `Delta <= ||A - A_k||_F^2/(l-k)` and the multi-task variant (`tests/test_n8.py:168-253`).
   - **RFD = B^T B + Delta/2 I: correct** (`alpha = 0.5 * Delta`, `src/n8_sketch.py:402`; `||G - G_hat||_2 <= Delta/2`
     tested `tests/test_n8.py:191-200`).
   - **Solve incl. the complement component of C: correct.** `W = V diag(1/(s+lam)) Q + (C - V V^T C)/(alpha+lam)`
     implemented without forming `V` (`src/n8_sketch.py:411-417`); algebraically `(G_hat + lam I)^{-1} C`; fixed-lambda
     weight bound tested (`tests/test_n8.py:206-228`).
   - **GCV: BLOCKER-1 below.**
   - **Certified margin: matches the spec** — `margin > 2 (Delta_eff/lam) max_c ||w_c|| ||phi(x)||`
     (`src/n8_sketch.py:556-576`), `Delta_eff = Delta` (FD) / `Delta/2` (RFD); using the arm's own `W` is the
     `w_hat` form of the same perturbation bound (valid); measured agreement with the exact arm logged per task.
   - **Memory accounting: correct** — `mib_state_R` = B (l(M+1) fp32) + C + std + MiniRocket + counts, dense
     reference reported (`src/n8_sketch.py:496-553`).
4. **Launcher: 1 BLOCKER (`--no-exact`, below).** Otherwise: skip-existing (metrics.json written last, atomically:
   `scripts/n8_run.py:404-416`; `is_done` at `scripts/n8_launch.sh:102-105`); **GrabMyo on CPU** (`:197-198`), large M
   on CPU (`:197`, `N8_GPU_MAX_M=20000`, and the in-process footprint guard `scripts/n8_run.py:238-254` records
   `device_note`/`device_r`); pid files per run + supervisor in `experiments/pids/`; nothing is ever killed; no
   `pkill`; RAM guard + per-worker need (24 GiB, GrabMyo 40 GiB, + eigh allowance at M=40k).

### N8 blockers

* **BLOCKER-1 — scientific: the GCV/lambda rule on the compressed problem is degenerate at production scale and
  the criterion ignores the complement component of C.** `gcv_curves_primal` is called with the span spectrum only
  (`S = sigma^2 + alpha`, `Q = V^T C`; `src/n8_sketch.py:405-407`) and `n = rank` (`:372-373`), so neither the
  `C - V V^T C` mass nor the sketch's dropped directions enter `n - df` / RSS. The implementer's own WISDM o0 s0
  M=40k smoke (`experiments/AGENT_STATUS.md` N8-IMPL entries 5-6) shows this is not cosmetic: FD pins lambda at the
  grid top (1e7 from task 5; `||w||_F` 0.01, R-only A_T 35.33 vs 82.6 exact), RFD lambda is erratic (1e-3..1e5,
  A_T 62-73), and the certified rate is vacuous in both regimes — while the same state scores well at a moderate
  lambda (rfd1024 task 1, lambda = 178 -> R-only 93.4), i.e. the sketch/C/solve path is sound and the lambda rule is
  not. This fails check 3 ("GCV on the low-rank eigen system incl. the complement component of C") and the
  implementer's verdict "do not launch the pilot on the current rule" is confirmed. The N8 `--dry-run` run of this
  review reproduces the signature at toy scale (har o0 s0, m=400): fd32 lambda climbs 1e4 -> 1e6 -> 1e7 over the
  three tasks with R-only 34.76 vs exact 92.47, every rfd arm pins lambda at the grid bottom 1e-3, while
  rfd256/large-l arms track the exact arm — lambda pathology, not a sketch-math problem. Fix per the N8-IMPL
  recommendation (Delta-honest dropped directions with `n = n_samples`, `d - r` df multiplicity and mass
  `||C - V V^T C||`, or a fixed/transferred lambda) and re-smoke before the pilot.
* **BLOCKER-2 — `scripts/n8_launch.sh:141-142`: the pilot grid cannot be launched with `--no-exact`.** The launcher
  builds fixed args (`--dataset --order --seed --m --ls --out-dir --verbose`) and never passes `--no-exact`, so every
  launcher run includes the exact arm (the `(M+1)^2` state + ~2(M+1)^2 fp64 eigh per task at M=40k), contradicting
  the pilot decision (HANDOFF item 4: "N8 pilot uses `--no-exact`"; review scope grid). `scripts/n8_run.py` supports
  the flag (`:450-451`); add it (arg or env `N8_NO_EXACT`) to the launcher before the 10-run pilot.

### N8 minors (max 5)

1. `is_done` (`scripts/n8_launch.sh:102-105`) checks only `"status": "ok"` — it does not match `m` / `ls` /
   `g_input`; runs from a different configuration in a shared out-dir would be skipped (default out-dir carries
   `m<M>`, so the default is safe).
2. `tau` is `None` when `--no-exact` is used (`src/n8_sketch.py:719-725`) — record-only; nothing consumes it for R3.
3. `prepare()` cap comment says "never more directions than rows" but caps at `n_samples`
   (`src/n8_sketch.py:360-361`) — benign, cosmetic.
4. `_summ` (`scripts/n8_run.py:105-140`) reproduces `x26_rules.summarize` without the "every seen class predicted"
   assert — intentional and documented (sketch arms can collapse); keep the disclosure in the pilot report.
5. FD/RFD diagonal sub-blocks of the shrink Gram are formed in fp32 on device then eigh'd in fp64
   (`src/n8_sketch.py:185-192`) — guarantee tests pass with 1e-4-relative tolerance; note the approximate-SVD
   caveat when quoting the certificate.

## Test / dry-run counts

* `uv run pytest -m 'not slow' -q` → **319 passed, 5 deselected** (166 s).
* N5 `uv run python -m src.n5_run --dry-run` → **ok**: har o0 s0, m=400, 3 tasks, A_T 93.22 / inc 92.74 /
  forget 0.71, state 0.4 + 0.8 MiB, peak RSS 938 MiB, 63 s (out `results/raw_n5_dry/m400/har_o0_s0_dry/`).
* N8 `uv run python scripts/n8_run.py --dry-run` → **ok**: har o0 s0, m=400, l = [32, 64, 128, 256], 9 arms
  (exact + fd/rfd x 4), one feature pass; A_T fused / R-only: exact 92.83 / 92.47, fd32 83.43 / 34.76,
  rfd32 88.16 / 85.33, fd64 84.51 / 77.44, rfd64 90.73 / 89.23, fd128 86.75 / 83.12, rfd128 92.64 / 91.79,
  fd256 87.52 / 84.31, rfd256 92.80 / 92.80; 632 s (out `results/raw_n8_dry/har_o0_s0_dry/`). FD lambdas ran to the
  grid top (1e7 at fd32 task 3) and all rfd lambdas pinned at 1e-3 — dry-run corroboration of BLOCKER-1.

## Bottom line

* **N5: CHANGES REQUIRED** — all six round-1 issues are fixed and the two newer changes (rss0 rule, packed Gram)
  are correct and well tested; the single blocker is launch plumbing: `scripts/n5_launch.sh` cannot pass
  `--g-input n4`, so the pre-registered sweep would run the wrong branch-G arm via the documented path. One-line
  fix (or pin `src.n5_run --job-list ... --g-input n4` / JSON per-job keys in the launch command) and N5 is
  APPROVE-ready for commit + launch.
* **N8: CHANGES REQUIRED** — implementation is exemplar-free, leakage-free and the FD/RFD math (shrink, Delta,
  RFD, solve, certificate, memory) checks out, but the lambda/GCV rule is scientifically degenerate at production
  scale (BLOCKER-1, worker-flagged and confirmed) and the launcher cannot express the pilot's `--no-exact` grid
  (BLOCKER-2). The pilot must not launch before both are addressed and a re-smoke validates the new rule.
