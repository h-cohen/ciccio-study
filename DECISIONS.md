# Research decisions log

Record only durable decisions that future sessions should not re-derive. Chronological detail: `research_log.md`.
Format: date — decision; alternatives; rationale/evidence; implications. (U) = user ruling, (PI) = orchestrator.

## Decision entries
- 2026-11-25 — (PI) Pre-register N1 before any result (`PREREG.md`, b71f530); thresholds STRONG GO >= 88.85, GO > 84.61,
  STOP <= 84.61; alternatives: none; rationale: fast-signal check per original brief; implications: N1 is the only
  pre-registered test of plain MiniRocket + ridge.
- 2026-11-25 — (PI) Fit head on the 80% fit split only (TRACE merges val back); stricter; logged as protocol deviation.
- 2026-11-25 — (PI) Apply TSCIL per-sample input normalization (non-affine) before MiniRocket (LayerNorm HAR/DSports/
  GrabMyo, InstanceNorm UWave, identity WISDM).
- **D1** 2026-11-26 — (PI) N1 decision = **STOP**: C1 5-mean 82.27 [80.85, 83.68] <= 84.61; oracle-lambda 84.33 also
  below. Lambda hit grid max 1e4 often; grid not changed (pre-registered).
- **D2** 2026-11-26 — (PI) Continue C2/C3 as informational rows required by PREREG.
- **D3** 2026-11-26 — (PI) Skip optional memory preview (only on GO).
- **D4** 2026-11-26 — (PI) C3 (ROCKET d=20k) cut to UWave+HAR, then stopped after 2 UWave runs (budget; CPU moved to
  user goal). C3 reported as anecdote only.
- 2026-11-26 — (U) Goal after N1: win WISDM and GrabMyo with a rocket-style method.
- 2026-11-26 — (U) Memory cost accepted for now; do MultiRocket/Hydra honestly with fixes. (U) GPUs allowed.
- 2026-11-26 — (U) Discard Hydra (GrabMyo 55.3). (U) No TabPFN. (U) Aim for novelty.
- 2026-11-26 — (PI) Trees/XGBoost only as offline ceilings (joint fit = replay).
- 2026-11-27 — (PI) **Leakage ruling**: x17 GMM 82.21 invalid (MiniRocket biases fitted on all classes; ~8 pt leak,
  x18 leak-free 73.95). All shared statistics task-0 only from here on. Evidence `experiments/reviews/x14_gmm_audit.md`.
- 2026-11-27 — (PI) x13 lift/ensemble rows before the bias-column fix are invalid (`experiments/reviews/x13_audit.md`).
- 2026-11-27 — (PI) x23 declared INVALID (chance-level outputs, pipeline bug).
- 2026-11-27 — (U) **Training-free only**: SGD encoder (KESTREL, x20) rejected and stopped.
- 2026-11-27 — (PI) FreeRocket-CIL PPV-saturation mechanism rejected (x22 Part M: 15.72% vs 16.91%).
- 2026-11-27 — (PI) Pre-register N2 (f9e07b7): whitened bias-free MiniRocket MPV0 + per-class GMM K=32 PCA64 (A),
  BIC-K (B). Chosen from x24 GrabMyo o0 s0 exploration.
- 2026-11-27 — (U) **Exploration runs of the fixed method are included** in confirmatory means ("don't be holier than
  the pope"); N2 Amendment 1 (b4c2d50); 24-run mean reported as robustness. Applied to N3 and N4 too.
- 2026-11-27 — (PI) N2 GrabMyo PCA moved to CPU fp64 after GPU eigh crash (same math; technical fix).
- 2026-11-27 — (PI) N2 result: GrabMyo A WIN (90.17 [88.95, 91.38]); B LOSS; N2 is not a 5-dataset method.
- 2026-11-27 — (PI) Pre-register N3-WISDM (2fc6425): F2 + H3 (40k lift, per-task GCV) chosen from x25 seed-0 orders
  0-4 (83.58). Result WIN 83.48 [81.72, 85.24].
- 2026-11-27 — (PI) Pre-register N4 (d6bd50c): fusion rule R3 chosen from x26 (order-0 5-mean R3 93.18 > R2 92.57 >
  ridge 90.53 > GMM 84.38; R1 head selection on task-0 VAL failed). See open issue on x26 extra runs.
- 2026-11-27 — (PI) N4 GrabMyo LAPACK SSYEVD failure (MKL LWORK defect) fixed with scipy fp64 eigh `driver='evr'`;
  verified to reproduce 89.63 / 83.13 (technical fix, spec `experiments/specs/n4_debug_fix.md`).
- 2026-11-27 — (PI) N4 RAM near-OOM: killed 2 least-advanced GrabMyo jobs (PIDs 1805776, 1770647); launcher
  skip-existing reruns them; RAM guard kills youngest `n4_run` job when free RAM < 15 GB. Killed runs are reruns, not
  exclusions.
- 2026-11-27 — (U) Migrate to the research-management system; the user is Research Director; orchestrator recommends,
  user authorizes new experiments.
- **D5** 2026-11-29 — (PI) N4 decision = **WIN** (pre-registered rule, CI lower bound vs TRACE): R3 z-fusion beats TRACE on
  all 5 datasets — HAR 95.84 [95.04, 96.64], UWave 97.88 [97.77, 97.98], DailySports 99.52 [99.46, 99.58],
  WISDM 82.87 [82.03, 83.71], GrabMyo 90.89 [89.97, 91.82] — and on the 5-dataset mean 93.40 [93.07, 93.73]
  vs TRACE 88.85 and TS-ACL 84.61. 24-run (excl o0s0) mean 93.39, verdicts unchanged. Evidence:
  `experiments/reports/n4_report.md` (independent numeric review approved, `experiments/reviews/n4_report_review.md`).
  Open: x26 o1-4 s0 disclosure [NEEDS INPUT]; branch-R task-0 VAL near chance (`experiments/reports/n4_selection_diag.md`);
  N4 code untracked — commit awaits user authorization (T6).
- **D6** 2026-11-30 — (PI) **T6 is complete**: HEAD `f3a060c` tracks the N3/N4 code used for confirmatory runs
  (`src/n4_run.py`, `src/n4_gpu.py`, `tests/test_n4.py`, `scripts/n4_launch.sh`); `paper/tab_n4.tex` exists. The
  earlier "code untracked / awaits authorization" item was stale and is withdrawn.
- **D7** 2026-11-30 — (PI) **Branch-R task-0 VAL near chance is a feature/label-indexing bug**, not an unknown
  mechanism: `x26_br.py` indexes the full training matrix with positions inside the VAL block (`featcache.py`
  returns `y_val = y_tr[val_idx]`), so VAL features and labels are mismatched. Test/A_T path is unaffected; all N4
  numbers stand. Consequence: the `val_acc_R`/`w` table is not valid evidence. Separately, the task-0 z over two
  classes is exactly ±1, so w=0.75 and w=1.0 are the same decision function at task 0; the pre-registered tie-break
  alone selects 0.75. Recommendation: present `w=0.75` as a fixed design constant and drop "selected on VAL" language.
- **D8** 2026-11-30 — (PI) GrabMyo branch-R collapse is diffuse as classes accumulate, not imbalance, a few hard
  classes, forgetting, or rescaling: new-pair accuracy stays 96-99%, final A_T 75.75 (task-8 64.34); lambda
  climbs 178-1000 -> 5623 in 25/25 runs (interior to the 1e-3..1e7 GCV grid). Feature weakness vs lambda
  schedule vs shared-head competition to be separated by the user-authorized offline diagnostic
  `experiments/specs/n4_grabmyo_r_diag.md`.
- **D9** 2026-11-30 — (PI) Offline GrabMyo diagnostic settles the incremental question: joint all-class ridge
  reproduces N4 branch-R A_T to 0.05 pt (75.788 vs 75.747) and every task to 0.20 pt; fixed lower lambda 316
  does not recover (A_T 74.70). Incremental mechanics and lambda schedule are ruled out; the exact branch-R
  feature/linear-head pair has a ~75.8 ceiling. Naive 0/1 OVR with per-class GCV is an invalid probe (15:1
  imbalance drives lambda to 1.8e6-5.6e6 and A_T collapses to 46.78), so features-vs-head remains unresolved.
  Report `experiments/reports/n4_grabmyo_r_diag.md`; no new method or continual result.
- **D10** 2026-11-30 — (U) Rulings on N4 open items: (1) `w = 0.75` is a tunable hyperparameter, fixed for all
  datasets; the paper says only that, with no further disclosure of the selection procedure. (2) x26 orders 1-4
  seed-0 runs did NOT influence the choice of R3 (user); disclosure item closed. (3) Approved: Gate-0 read-only
  exemplar-free/memory code audit of branch R; post-hoc analyses from cached `scores.npz` (w sensitivity sweep,
  rank-fusion comparison, 20-run seed-0-excluded robustness) labelled post-hoc, never selection; one WISDM o0s0
  determinism rerun; drafting `PREREG_N5.md` (memory scaling: lift width M=10k confirmatory 125 runs, M in
  {2.5k, 5k, 20k} exploratory orders 0-4 x seed 0). N4 remains the headline. Execution via opencode, orchestrator
  only (no other Claude agents).
- **D11** 2026-11-30 — (PI) G0 audit (`experiments/reports/g0_audit.md`) verdict UNCLEAR: branch-R reported state
  is honestly one fp32 Gram (6103.8 MiB) and GCV/solve are algebraically functions of retained (G, C), but the N4
  implementation keeps the lifted rows of all past tasks (`mem.phi`) and solves via the dual route. The method is
  exemplar-free in math, not literally in code. No leakage found (Q5). Action (technical fix inside authorized N5):
  implement a primal state-only solver, verify dual==primal (E1 at M=10k all datasets; M=40k reproduction of N4
  WISDM o0s0 83.13), and use primal for N5. Paper must not claim exemplar-free code for N4 until equivalence is
  shown. Memory accounting going forward: state (Gram + C + standardizer + MiniRocket params) and data-free lift
  weights (regenerable from seed; 3148 MiB at M=40k) reported separately. Also disclose GrabMyo identity input
  norm (deviation from TSCIL LayerNorm) and the o0s0 CPU / other-runs GPU eigensolver mix in GrabMyo cells.
- **D12** 2026-11-30 — (PI) N4 determinism confirmed: WISDM o0s0 rerun on GPU reproduces the run of record
  bit-exactly (R3 83.1316, all per-task diffs 0; `results/n4_det/`, `exp_id: n4_det`). The x26 first-run 83.91 is
  not run-to-run noise; most likely the documented fp32 eigensolver device route (CPU vs GPU can flip near-tied GCV
  lambdas, up to ~0.7 A_T on WISDM, G0 Q8). Item closed; disclose device sensitivity in the paper.
- **D13** 2026-11-30 — (PI) N4 post-hoc (`experiments/reports/n4_posthoc.md`, test-data sensitivity only, no
  selection; sanity 125/125 exact). (a) w: 5-mean >= 92.93 for every w in [0.50, 0.80] (>= +4.08 vs TRACE),
  post-hoc peak 93.44 at w=0.70 vs 93.40 at 0.75; w=0 90.77, w=1 84.45. Per dataset the optimum splits (GrabMyo wants
  G-heavy, HAR/WISDM R-heavy) — fusion is a robust compromise, not per-dataset optimal. Paper: w = tunable
  hyperparameter, fixed 0.75, sensitivity figure. (b) rank fusion is much worse (5-mean 86.49, -6.91): score
  magnitudes (z-calibration) matter. (c) seeds 1-4 only (20 runs): 5-mean 93.37 [93.03, 93.71], WIN 5/5 vs TRACE —
  x26 seed-0 runs have no effect on any verdict.
- **D14** 2026-12-01 — (PI) N5-IMPL done: `src/n5_primal.py` state-only primal branch R (G fp32, C, counts; 0 rows
  retained), `src/n5_run.py` (--m/--solver/--out-dir, w=0.75 fixed), `tests/test_n5.py`, `scripts/n5_launch.sh`;
  294 fast tests pass. E1 (dev check, M=10k, o0s0, not a result): primal vs dual A_T max |diff| 0.07; o0s0 5-mean
  ~91.9 (WISDM 78.7 < TRACE 80.02) at 383 MiB state + 787 MiB data-free lift weights. Defect: fp32-Gram primal GCV
  ill-conditioned for n < d (17/33 lambda flips; WISDM t6 grid edge). Fix delegated (N5-FIX, state stays fp32),
  then E2 (primal M=40k reproduces N4 WISDM/HAR o0s0), then independent review, then commit PREREG_N5 and launch.
  E1/E1b/E2 dev runs are excluded from all N5 means.
- **D15** 2026-12-01 — (U) Minimal-method principle: always try to reduce complexity; cheap simplification
  ablations authorized, first K=1 for branch G. (PI) Pre-registered as N6 (`PREREG_N6.md`): K=1 per-class Gaussian,
  w=0.75 fixed, branch-R scores reused from N4; ADOPT K=1 as main method if 5/5 + mean WIN vs TRACE and 5-mean
  >= 92.90. PREREG_N5 stays uncommitted until N6 decides K.
- **D16** 2026-12-01 — (PI) N6 result (`experiments/reports/n6_report.md`, 125 runs, sanity 5/5 exact):
  R3 with K=1 5-mean 88.28 [87.89, 88.67] = LOSS vs TRACE (N4 K=32: 93.40). Per dataset: HAR 96.68, UWave 98.14,
  DailySports 99.50 (all WIN, slightly above K=32), WISDM 79.71 TIE, GrabMyo 67.38 LOSS. G-only K=1 GrabMyo 47.35
  vs 90.17 at K=32. Pre-registered rule -> KEEP K=32; K=1 reported as ablation. Interpretation: per-class
  multimodality is the load-bearing part of branch G (GrabMyo); K is not a removable complexity. N5 uses K=32.
- **D17** 2026-12-01 — (U) Authorized branch-G input simplification ablations. (PI) Pre-registered as N7
  (`PREREG_N7.md`): arms A no whitening, B raw x_w only, AB raw x only; K=32, w=0.75, R scores reused from N4;
  ADOPT simplest qualifying arm (5/5 + mean WIN vs TRACE, 5-mean >= 92.90).
- **D18** 2026-12-01 — (PI) N7 result (`experiments/reports/n7_report.md`, 375 runs, sanity 5/5 exact): all three
  arms qualify (5/5 WIN vs TRACE). R3 5-mean: AB 92.93 [92.70, 93.16], A 93.13, B 93.02, N4 93.40. Pre-registered
  rule -> **ADOPT AB**: branch G input = input-normalized raw channels `[x]` only (no ZCA whitening, no |x|,
  no MA(|x|,8)). Margin over the 92.90 threshold is 0.03 pt (point estimate). Cost vs N4: -0.47 5-mean, GrabMyo
  88.57 vs 90.89. Main method for the paper = N4 with G-input AB ("minimal"); N4 full reported as a variant.
  N5 uses G = AB, K=32.
- **D19** 2026-12-01 — (PI) N5-FIX accepted. Fix: exact identity rss0 := 0 for n <= d (full row rank), stable
  form unchanged for n > d; 295 fast tests. Misses accepted as numerical lambda sensitivity, not bugs: E1b lambda
  agreement 24/33 (remaining flips on flat GCV curves, A_T unchanged except WISDM -0.07 pre-existing); E2 M=40k
  primal HAR 95.64 = N4, WISDM 83.81 vs N4 83.13 (final-task lambda one grid step, same magnitude as the known
  CPU/GPU route sensitivity). Paper: N4 estimator is a function of (G, C) only; dual vs state-only primal
  implementations agree up to GCV-lambda sensitivity (disclosed with these numbers). Full 125-run primal rerun at
  M=40k not done (E2 cost 5-12 h/run). Reviewer to check the rss0 := 0 identity when rank < n (duplicate rows).
  results.jsonl mtime 08:04 = N7 appends (explained). The N5-FIX worker overwrote HANDOFF.md with stale items;
  orchestrator will rewrite it at pause.
- **D20** 2026-12-01 — (PI) N5 review r1 (`experiments/reviews/n5_code_review.md`): CHANGES REQUIRED (rss0 := 0 keyed
  on n <= d, not rank == n) + 5 minors, all fixed (N5-RFIX, 304 tests). Strict rank key backfired: fp32 numerical
  rank is unreliable both ways (WISDM t6 lost 29/9740 directions -> grid-edge lambda returns). Final rule (N5-RANK):
  rss0 := 0 iff n <= d and no data evidence of rank deficiency; stateless per-task guard for duplicate /
  proportional pre-lift rows (sticky boolean, no rows or hashes retained) -> stable fallback; offline duplicate
  audit over the N5 grid. Justification: Gaussian ReLU random features of distinct non-proportional inputs have full
  row rank a.s. for n <= d. Then review r2 (last round).
- **D21** 2026-12-01 — (U) Main method must be a clear, CI-clearing winner with no meaningful accuracy compromise;
  simplicity is preferred only when it does not cost the win. (PI) Consequence: **main method = N4 full (R3, branch G
  K=32 with whitened [x_w, |x|, MA(|x|,8)] input), 93.40 [93.07, 93.73], WIN 5/5.** N7-AB (92.93, cleared the
  92.90 adoption threshold only on the point estimate, CI lower 92.70) is demoted to an ablation; the N7 ADOPT
  outcome is recorded but overridden by user ruling. N5 uses branch G = N4 input (`--g-input n4`).
- **D22** 2026-12-01 — (U) Solver route (dual vs state-only primal) is a code glitch, not a scientific issue: the
  N4 numbers stand, no rerun, no mention in the paper. Released/forward code = state-only primal solver
  (`src/n5_primal.py`; `--solver dual` kept for exact reproduction of N4 runs). (U) Gram stored as packed
  symmetric upper triangle fp32 ((M+1)(M+2)/2 entries; ~3.05 GiB at M=40k, ~191 MiB at M=10k), unpacked
  transiently for eigh; memory reported on the packed size. (U) Paper draft by a Claude Sonnet 5.5 sub-agent
  (overrides opencode routing for this task).
- **D23** 2026-12-01 — (U) N5 confirmatory point changed to **M = 15 000** (packed Gram 429.2 MiB, memory-matched to
  TS-ACL ~525 MiB, chosen a priori by memory budget, not by test). Projection from the M=10k o0s0 dev run: 5-mean
  likely WIN vs TRACE and TS-ACL; WISDM ~80-81 vs TRACE 80.02 is uncertain. Curve points {2.5k, 5k, 10k, 20k} x 25.
  Pre-launch check uses `--solver dual --m 40000` to reproduce N4 WISDM o0s0 83.13.
- **D24** 2026-12-01 — (U) N8 pilot authorized (`experiments/specs/n8_sketch.md`): Frequent Directions / Robust FD
  sketch of the branch-R Gram at M=40k, l in {256, 512, 1024, 2048}, WISDM + GrabMyo, orders 0-4, seed 0
  (exploratory). Adopt rule fixed before runs: l=1024 (156 MiB) must beat plain M=10k (191 MiB, N5 curve) by
  >= 0.3 pt on both datasets. (U) Framing: **not a novelty claim** — a complementary result that answers the memory
  critique (accuracy-memory curve + error bound/certified agreement); headline stays N4. Implementation queued after
  N5-PACK; new files only, N5 modules imported, not edited.
- **D25** 2026-12-02 — Review r2: N5 science APPROVED; the only blocker was launcher plumbing (`--g-input` not
  forwarded). It is fixed as a routine technical fix, with no third review round. Launch order: M=10k WISDM/GrabMyo orders 0-4 seed 0 first (N8
  comparator), then the M=15k confirmatory, then the curve. N8: the sketch-GCV was degenerate (FD lambda pinned at 1e7, R-only
  35.3 vs exact 82.6, WISDM o0s0). Orchestrator rule: full-space GCV with n = samples seen and the complement modelled by
  its exact trace T_perp = trace(G) - ||B||_F^2 (scalar state). Solve unchanged. Exact arm dropped from the pilot
  (`--no-exact`; N4 = exact). The hung N8 smoke exact arm (11.5 h projected) was killed (waste).
- **D26** 2026-12-02 17:10 — N5 launched (commit f56a12d; `scripts/n5_launch.sh --g-input n4 --grid`, 225 jobs,
  M=10k WISDM/GrabMyo o0-4 s0 first) + pipeline check (dual, M=40k, WISDM o0s0, `results/raw_n5_check`). The launch came
  ~11 h after N5-LFIX (06:12) because the orchestrator did not poll. N8-FIX full-space GCV still
  over-regularises (fd1024 fused 59.98, rfd1024 58.53 vs exact 83.13). Next: oracle-lambda diagnostic (N8-DIAG,
  diagnostic only) to decide if the sketch is capable at l <= 2048 at all. If the oracle is also far below exact, drop
  the sketch; the N5 M-curve is the accuracy-memory result.
- **D27** 2026-12-02 18:55 — **N8 sketch dropped (pre-fixed stop rule, `experiments/specs/n8_sketch.md`).** WISDM o0s0
  M=40k diagnostic (`experiments/reports/n8_diag.md`): even with the test-oracle lambda (diagnostic only), fused A_T is
  fd1024 74.05 / rfd1024 72.57 at 162 MiB and fd2048 79.37 / rfd2048 78.45 at 319 MiB, vs exact 83.13. Plain M=10k
  (N5, 192 MiB, GCV, no oracle) gives 78.63 on the same cell. The sketch is no better than a smaller M at equal memory, even
  before the lambda-selection problem, so the adopt rule fails. The rest of the pilot is cancelled. The accuracy-memory result is the N5
  M-curve (packed Gram). Paper: FD/RFD can appear only as a one-line negative ("sketching a large-M Gram does not beat a smaller
  M at equal memory"), or be omitted.

## D28 — 2026-12-03: public repo released
Public code repo https://github.com/h-cohen/ciccio pushed (commit 12e9872, MIT). Agent checks: pytest 17 passed;
`make_tables --check` reproduces M=40k means (mean 93.40); privacy/ID grep clean; e2e WISDM o0 s0 M=10k on CPU
78.677 vs study 78.629 on GPU (+0.048, lambda equal on 8/9 tasks). The README's claim of device-independent lambda
was corrected to state this. README citation fixed (TRACE = Mao et al. arXiv 2610.35727; benchmark = Qiao et al.
KDD 2024). M=40k public-code e2e (CPU, pid 2593862, /tmp/ciccio_e2e/runs40k) still running; expected ~83.13.
Paper LaTeX stays out of the public repo until final.

## D29 — 2026-12-05: N5 confirmatory verdicts + WISDM order-0 anomaly (pending user)
N5-ANALYSIS (M=15000, 125/125 runs, `experiments/reports/n5_report.md`): H1 WIN, mean 91.80 [88.87, 94.74],
437.5 MiB (<= 525). H2: HAR, UWave, DailySports, GrabMyo WIN; WISDM TIE; mean WIN by +0.02 (CI low 88.87 vs 88.85).
Anomaly: WISDM o0 s1/s2/s4 collapse to 43.2/38.4/38.4 (s0 79.7, s3 79.6; orders 1-4 80-82). In all three, the
LAST task's GCV picks lambda_idx 0 (lambda = 1e-3, grid edge); the healthy cells pick idx 23-24. All WISDM o0 cells
use the duplicate-guard stable-GCV path. WISDM's total fit rows (~14.5k) are just below M=15000, so n ~ d at the
last task, where GCV is degenerate as lambda -> 0 (df -> n). Classification: defect of the pre-registered lambda
rule near n ~ M (method rule, not a crash); M=40000 (n << d) and M=10000 (n > d) are not affected. Pre-registered
verdicts stand as computed. Next step needs a user decision: report as is, or diagnose and pre-register an amended
rule (reporting both).

## D30 — 2026-12-05: user chose option 2 (diagnose, then pre-register an amended lambda rule)
Spec `experiments/specs/n5b_lambda_rule.md`. Phase 1 diagnostic (N5B-DIAG) launched; no per-lambda test accuracy is
computed, so the rule choice stays test-free. Original N5 verdicts (D29) are reported regardless.

## D31 — 2026-12-05: amended lambda rule approved (PREREG_N5b)
User approved rule B + round-off floor (in-band n/d in [0.8,1.25]: lambda inadmissible if RSS/||Y||^2 < 1e-5).
Rule A (global floor) rejected: its effect on N4 cannot be verified from records. Rerun: M=15000 wisdm_o0_s1/s2/s4
and M=10000 wisdm_o4_s0. User ruling: the amendment is a numerical fix and is NOT described in the paper; the paper
reports the amended-rule numbers. Study records keep D29-D31. The public repo gets the same guard (no effect at M=40000).

## D32 — 2026-12-06: CPU reruns did not exercise the guard; rerun on GPU
The 4 PREREG_N5b reruns ran on CPU; the guard never bound (n_inadmissible 0 everywhere). The M=15000 cells
recovered (80.67 / 79.93 / 80.45) because the fp32 Gram was accumulated on CPU instead of cuda:0 (the original arm),
not because of the rule. To keep the arm single-device and test the rule, the 3 cells are rerun on cuda:0 with
the guard, plus a guard-off control (o0 s1) to check that the GPU collapse is repeatable. CPU reruns kept in
`results/raw_n5b_cpu/`. The M=10000 curve cell (78.815, identical to the original) is unaffected.

## D33 — 2026-12-06: memory work authorized
User: beating TS-ACL's ~525 MiB matters, TRACE's 9 MiB is not a goal. Authorized (1) lift regeneration from seed,
not retained (engineering, bit-identical; public repo, with the PREREG_N5b guard), and (2) the N9 block-ensemble
pilot (`experiments/specs/n9_block_ensemble.md`): B in {4x7500, 8x5000} vs single M=15000 at <= 441 MiB, WISDM +
GrabMyo o0-4 s0, adopt if >= +0.3 pt on both. Gates: implementation, independent review, dry-run, then launch.

## D34 — 2026-12-06: PREREG_N5b guard insufficient (pending user)
GPU reruns (cuda:0): guard-off control wisdm_o0_s1 reproduces 43.239 bit-identically (collapse is deterministic on
GPU). With the guard, the last-task pick moves idx 0 -> 5 only; A_T s1/s2/s4 = 48.42 / 46.46 / 44.11 (healthy ~80,
idx 23-24). The stable-form RSS at n/d ~ 0.97 is ~1000x too small (fp32 cancellation), so no RSS floor is reliable.
Pre-registered N5b values: WISDM o0 mean ~59.7 (was 55.9); WISDM H2 still TIE. Options put to user: (1) avoid the
final-task band by design (4x7500 ensemble or single M with final n/M outside [0.8,1.25]); (2) in-band analytic
zero-identity, rerun ~21 WISDM cells; (3) report M=15000 as is.

## D35 — 2026-12-06: user chose option 1 (avoid the final-task band by design)
Design rule: width per ridge head keeps every dataset's final-task rows/m outside [0.8, 1.25], state <= 525 MiB.
N9 pilot arms now 4x7500, 3x9000, 2x11000 (8x5000 dropped). REVIEW-N9 APPROVE (no blockers). Launch after a
launcher-only edit and dry-run. Adopt rule in the spec (WISDM >= 80.52 and GrabMyo >= 89.8, seed-0 5-order means).

## D36 — 2026-12-06: N9 pilot stopped by its adopt rule; memory point = M=15000 (PREREG_N5 + N5b)
N9 seed-0 5-order means (WISDM / GrabMyo / state): 4x7500 78.42 / 89.85 / 444 MiB; 3x9000 79.44 / 90.00 / 477;
2x11000 80.19 / 90.22 / 475. Best arm misses WISDM >= 80.52 -> not adopted. Wider single heads win at equal memory.
Final M=15000 verdicts with the pre-registered N5b values substituted (wisdm o0 s1/s2/s4 GPU 48.42/46.46/44.11):
HAR 95.77 [95.11, 96.44] WIN; UWave 97.86 [97.75, 97.97] WIN; DailySports 99.47 [99.39, 99.55] WIN;
WISDM 76.37 [64.77, 87.98] TIE; GrabMyo 90.30 [89.38, 91.23] WIN; mean 91.96 [89.44, 94.47]: WIN vs TRACE 88.85,
WIN vs TS-ACL 84.61 at 441 MiB (<= 525). Headline result stays N4 M=40000 (93.40, WIN 5/5).

## D37 — 2026-12-06: main result = smallest-memory configuration winning on all five datasets
User: focus on a method that clears the CI vs TRACE on every dataset with the least memory; that is the main paper
result. Band rule + N5 curve leave M in {18500, 20000}. PREREG_N10 committed: WISDM seed-0 pilot at M=18500 picks
M* (CI low >= 80.52 -> 18500, else 20000), then a 125-run confirmatory arm. M=40000 (N4) becomes the accuracy
ceiling; M=15000 stays the memory-matched comparison vs TS-ACL.

## D38 — 2026-12-06: PREREG_N10 Step 1 -> M* = 18500
WISDM seed-0 pilot at M=18500: 81.66 / 82.17 / 82.69 / 81.90 / 81.56, mean 82.00, CI [81.43, 82.56] (low >= 80.52).
Per the pre-registered rule M* = 18500. Step 2 (125-run confirmatory arm) launched; the 5 pilot cells are reused.

## D39 — 2026-12-06: public-vs-study M=40000 gap explained (solver route)
`experiments/reports/e2e40k_diff.md`: WISDM o0 s0 M=40000 public primal (CPU) 83.906 vs study dual (cuda:0) 83.132.
Branch G and fusion are bit-identical; branch R differs: dual and primal evaluate GCV differently in fp32, and the
dual path picks a lambda 1-17 grid steps higher at tasks 1-8. Same route matches across codebase and device
(M=10000: 0.05 pt). The N4 M=40000 table is dual-route-locked; the public primal code cannot reproduce it.
All N5/N10 results (primal) are reproducible by the public code. Recommendation to user: the paper uses
primal-route results only (main N10 M=18500, memory-matched M=15000, curve 2.5k-20k) and drops the dual M=40000 table.

## D40 — 2026-12-06: paper uses primal-route results only (user agreed)
The dual-route N4 M=40000 table (93.40) is dropped from the paper and the public repo. Main = N10 M=18500;
memory-matched = N5 M=15000; curve = N5 2.5k-20k. Open consequence: the ablations (K=1 N6, G-input N7, fusion /
w-sensitivity) were run at dual M=40000 and need primal reruns at M=18500 (proposal after N10).

## D41 — 2026-12-09: N10 confirmatory verdicts (main paper result, M=18500)
PREREG_N10, 125 runs (`results/raw_n10/m18500/`), primal, guard n5b, lift regenerated. Final A_T, 95% CI t(df=4):
HAR 95.78 [95.13, 96.44], UWave 97.87 [97.80, 97.94], DailySports 99.50 [99.42, 99.59], WISDM 81.37 [80.70, 82.03],
GrabMyo 90.49 [89.51, 91.46]: H1 WIN on all five vs TRACE. H2: 5-dataset mean 93.00 [92.73, 93.27], WIN vs TRACE
88.85 and TS-ACL 84.61. Retained state (mib_total_state) 656-666 MiB (above TS-ACL ~525; M=15000 at 441 MiB stays the
memory-matched point). Wall-clock times not reported (shared node, concurrent load). Paper placeholders filled.

## D42 — 2026-12-10: N11 main-width analyses at M=18500; paper ablations move to the main width
N11 (`PREREG_N11.md`) re-analyses the frozen N10 scores at the main width; test data is used for evaluation only.
(a) w sweep: sanity 125/125 exact; 5-mean peaks 93.02 at w=0.70 vs 93.00 at the frozen w=0.75, >= 92.40 on
[0.50, 0.80]; w=0 89.96, w=1 84.45. w stays 0.75 (not re-selected on test). (b) Branch-G ablations, 125 runs per
arm, alignment check 5/5: K=1 87.61 [87.26, 87.96] (below TRACE), no whitening 92.74, x_w only 92.58, raw x only
92.50, rank fusion 89.27 [88.97, 89.56]; every arm hurts on the 5-dataset mean (paired CI excludes 0). Same
substance as the M=40000 rows, so no disagreement to report and no method change. (c) Per-class diagnostic: branch G
carries GrabMyo (G >= +5 pt on 14/16 classes), branch R carries WISDM (R >= +5 pt on 14/18); fusion sits >= 2 pt
below the better head on HAR c0, WISDM c6/c7, GrabMyo c0/c4/c9 — reported descriptively. Consequences: paper
ablation and w tables are now at M=18500 (commit 55d7814); M=40000 rows are labelled superseded. Process notes: the
N11b grid was launched by the review agent (reviewer overstep; within the authorized analysis, no new decision
authority exercised); the N11 ID clashed with another session's Speech Commands work, which was renamed N13.

## D43 — 2026-12-10: N12 verdicts at M=5000 (low-memory variant, 125/125 runs)
`PREREG_N12.md`: H1 PASS — mean 91.38 [91.04, 91.73], +2.53 vs TRACE 88.85, +6.77 vs TS-ACL 84.61. H2 4/5 —
HAR 95.62, UWave 97.81, DailySports 99.27, GrabMyo 89.19 WIN; WISDM 75.01, -5.01 LOSS (the pre-declared likely
loss). Retained state 50.0-58.5 MiB (vs 656-666 at M=18500, TS-ACL 525). Post-hoc branch decomposition: branch G is
exactly width-independent; branch R drives the WISDM loss (R-only 73.58 at M=5000 vs 81.76 at M=18500, so no fusion
weight recovers 80.02). Consequences: M=18500 stays the main result; the low-memory variant is reported as 4/5 with
WISDM below TRACE; no tuning at M=5000 without user authorization. Recording caveats (documented in the report):
`results/raw_n12/m5000/*/metrics.json` says `exp_id = "n5"` (ledger `results.jsonl` says `n12`, which is
authoritative); `git_hash` is not uniform across the 125 runs (numeric effect none — seed 0 is bit-identical to the
old N5 M=5000 cells); results.jsonl holds 124/125 lines for each N11b recomputation arm (the `har_o0_s0`
alignment-check cell was not appended; content coverage complete).
