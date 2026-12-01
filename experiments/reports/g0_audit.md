# G0 — read-only audit: branch-R retained state (exemplar-free) + N5 feasibility

Audited: `src/n4_run.py`, `src/x26_{run,br,bg,rocket,rules}.py`, `src/x25_{heads,feats}.py`,
`src/n4_gpu.py`, `src/featcache.py`, `src/head.py`, `src/n2_method.py`, `src/n2_pca.py` refs,
`src/x14_heads.py`, `src/x21_feats.py`, `src/x2_probe.py`, `src/x13_minirocket.py`,
`src/features.py`, `src/x9_gcv.py`, and one run record `results/raw_n4/grabmyo_o0_s0/metrics.json`.
No code edited, nothing run.

## Q1 — arrays branch R keeps alive between task t and t+1
- `mem.G` (M+1 x M+1 = 40001 x 40001 fp32, host) — the recursive Gram state, 6103.8 MiB (`src/x25_heads.py:143`; updated chunk-wise `src/x26_br.py:177-181`).
- `mem.phi` (n_fit x 40001 fp32, device) — lifted rows of **all** tasks, pre-lifted upfront before the task loop (`src/x25_heads.py:140-141`; filled `src/x26_br.py:230-233`); alive the whole run (GrabMyo: 28888 x 40001 = ~4404 MiB).
- `mem.labels` (n_fit int64), filled per task (`src/x25_heads.py:142`; `src/x26_br.py:172`); scalars `n_samples`/`n_seen`, `lambdas`, `gcv_diags` (`src/x25_heads.py:144-147`).
- `test_phi` — per-task lifted test rows alive during the scoring loop (`src/x26_br.py:234`, freed `:280`).
- Lift matrix `R` (20622 x 40000 fp32 = 3148 MiB) is freed **before** the task loop (`src/x26_br.py:238`; `src/x25_heads.py:176-180`).

## Q2 — does solve/GCV at task t read tasks < t? YES, from memory
- `Phi = self.phi[:n]` (`src/x25_heads.py:211`) — lifted rows of all seen tasks; `K = Phi @ Phi.T` (`:216`); `eigh` (`:218`); `Y` from `labels_seen()` (`:221-222`); `Gv = U^T Y` (`:223`); `curves = gcv_curves_gv(...)` (`:225`).
- GCV residual: `rss = rss0 + sum Gv^2 lam^2/(s+lam)^2` (`src/x25_heads.py:99-103`); hat-trace complement: `gap = sum lam/(s+lam)`, `df = n - gap` (`:104,109`); `gcv = n*rss/gap^2` (`:110`). Same reads in N4's GrabMyo memory-safe solve (`src/n4_gpu.py:147,151-158,178-184`).
- Stated openly: "solve reads `Phi` and the labels only" (`src/x26_br.py:160-166`).
- Disk: on cache hit the whole fit F2 block (all tasks) is loaded once at run start from `$X25_CACHE_ROOT` (`src/x26_br.py:107-111`) and lifted upfront; nothing re-read per task. VAL rows scored are task-0-class rows only (`src/x26_run.py:108-118`). Test rows never enter any fit.
- Mitigating algebra: the same GCV/solve values are functions of the retained (G, C) — "B_ik^2 / s_i = Gv_ik^2" (`src/x25_heads.py:79-84`), primal route "from the recursive sufficient statistics, with no stored data" (`src/x9_gcv.py:5-18`), `primal_weights` from state alone (`src/x25_heads.py:264-270`). The `phi` reads are a route choice, not a method necessity.

## Q3 — branch G
- Per-class GMM heads only: weights/means/chols/logdets per class, fitted once at class arrival, never updated (assert `src/n2_method.py:330`; fit `:325-350`; EM `src/x14_heads.py:699-748`), plus frozen (mean, std, PCA-64 V) (`src/x26_bg.py:61,131`; `src/n2_method.py:422-426`). Nothing else. (Projected fit block Z is alive during the run as a batch shortcut, `src/x26_bg.py:98,119`.)

## Q4 — retained MiB
- Computed from the Gram ONLY: `state_mib = k*(m+1)^2*4` (`src/x25_heads.py:321-323`, called `src/x26_br.py:287-288`); R3 = B-G + B-R (`src/x26_run.py:213-214`).
- `results/raw_n4/grabmyo_o0_s0/metrics.json`: B-R 6103.82, B-G 8.44, R3 6112.26 MiB; m=40000, d_raw=20622, n_fit=28888.
- Per item (GrabMyo, M=40000): Gram 6103.8; C = X^T Y **not stored** (would be 4.9 MiB at 16 classes; recomputed per solve `src/x25_heads.py:221-233`); eigendecomposition not kept; B-R standardizer 2x20622 f64 = 0.3; MiniRocket biases ~0.1; labels 0.2; lift weights 20622x40000 fp32 = 3148 MiB (needed at deployment to lift new samples; freed mid-run, **not counted**); final W 4.9; B-G 8.44 (whitening W,mu ~0.003 MiB also not counted, `src/n2_method.py:422-426`); phi buffer transient 4404 MiB. Reported incremental-state total 6112.3 MiB; a full deployment-exemplar-free total (Gram + C + standardizer + lift R + B-G + W) ≈ 9270 MiB.

## Q5 — shared statistics: all task-0-only or data-free; no leakage found
- B-R standardizer: task-0 fit rows (`src/x26_br.py:65-70`; `src/head.py:23-31`; cache path rows0 `src/x26_br.py:106,120`).
- B-R MiniRocket params (combos/dilations/biases): task-0 rows, seed = run seed (`src/x26_br.py:129-130`; cache build `src/x25_feats.py:233-236`).
- Lift weights: data-free seeded Gaussian N(0,1/d) (`src/x25_heads.py:137` -> `src/x2_probe.py:103-110`).
- B-G whitening (ZCA): task-0 rows (`src/n2_method.py:108-115` -> `src/x21_feats.py:72-92`, guard `:42-53`); standardiser + PCA-64: task-0 (`src/n2_method.py:180-209`); MiniRocket MPV0 bias-free: task-0 (`src/x26_bg.py:55-56`).
- Fusion `w` / R1 branch: task-0 VAL only (`src/x26_run.py:196-204` -> `src/x26_rules.py:156-174`); `tau`: SD of s_R over task-0 fit rows (`src/x26_br.py:266-269`); GCV lambda: fit rows seen so far, never val/test (`src/x25_heads.py:205-227`).

## Q6 — N5 feasibility
- M is NOT a CLI/config flag of `src/n4_run.py` (args only `--stage/--dry-run/--job-file/--verbose`, `src/n4_run.py:788-795`). Hard-coded chain: `m_br = DRY_M if dry else brmod.BRANCH_M` (`src/x26_run.py:160`, `DRY_M :59`) -> `BRANCH_M = xh.LIFT_M_WIDE` (`src/x26_br.py:48`) -> `LIFT_M_WIDE = 40_000` (`src/x25_heads.py:52`, the minimal edit point; or pass `run_br(m=...)`, `src/x26_br.py:186`).
- Pre-lift features ARE cached and M-independent: F2 blocks per (dataset, order, seed, n_kernels) under `$X25_CACHE_ROOT` (default `/tmp/opencode/x25_cache`) (`src/x25_feats.py:56,115-119`; used `src/x26_br.py:96-123`, `cache_root` param `src/x26_br.py:187,193-194`). Only lift + Gram + eigh re-run per M. (A second cache, `cache/features/...` `src/featcache.py:196-199`, is not used by the N4 branches.)
- Output: `results/raw_n4/<dataset>_o<order>_s<seed>/{metrics.json,scores.npz}` (`src/n4_run.py:60,103-105`; write `src/x26_run.py:302-307`). Redirect: `N4_DIR/N4_DRY_DIR` globals (`src/n4_run.py:60-61`, injected `:219-222`) or `x26.RESULTS_DIR` (`src/x26_run.py:40`); `scores.npz` allows offline re-fusion of rules (`src/n4_run.py:520-576`).

## Q7 — input normalization
- Set in `x22_features.input_norm`: identity for `grabmyo` (`src/x22_features.py:44-45`), else `features.normalize_input` (`:47` -> `src/features.py:56-70`, table `:31-37`). Both branches call it (B-R `src/x26_br.py:125-126,142`; B-G `src/n2_method.py:97-105`). Note: official TSCIL maps grabmyo to LayerNorm (`src/features.py:36`); the identity override is the pre-registered, documented deviation (`src/x22_features.py:33-38`, `src/n2_method.py:6-7`).

## Q8 — determinism
- All seeded: lift R (`src/x2_probe.py:103-110`, run seed `src/x25_heads.py:115-117,137`); MiniRocket `random_state=seed` (`src/x13_minirocket.py:126-129`); GMM kmeans++ `seed + 1000*c` (`src/x14_heads.py:330,621,703`); splits `default_rng(seed)` (`src/featcache.py:93-94`, `src/x25_feats.py:88`); class orders `RandomState(1234+o)` (protocol). No unseeded RNG or set-iteration-order hazard found.
- GPU: TF32 off (`src/x26_run.py:141-142`); same-device reruns deterministic. BUT the fp32 eigensolver route differs by device and can flip near-tied GCV lambdas (documented CPU vs GPU up to ~0.7 A_T on WISDM, `src/x26_run.py:660-668`); N4's GrabMyo GPU solves use the scipy-`evr` CPU-eigh route (`src/n4_gpu.py:52-63,86-134`) while the reused `grabmyo_o0_s0` record is an x26 **CPU** run (`src/x26_run.py:54`; `src/n4_run.py:770-772`) — a device mix inside the GrabMyo cells.

VERDICT: UNCLEAR - the reported state is honestly one fp32 Gram (6103.8 MiB) and the GCV/solve are algebraically functions of the retained (G, C) (x25_heads.py:79-84, x9_gcv.py:5-18), but the implementation keeps a full lifted-row buffer `phi` of all past tasks alive across the whole run and reads it at every solve/lambda choice (x25_heads.py:140,211), so the claim is true of the method's math and reported state, not literally of the running code.
