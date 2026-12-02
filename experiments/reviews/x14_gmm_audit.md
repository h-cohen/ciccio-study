# x14 audit — H3-full-K16 / grabmyo / x4q3 / pca128

Claim under review (`x14 reports`, log line 80 and `experiments/results.jsonl`):

> `H3-full-K16 | grabmyo | x4q3 | pca128 | cov=full, K=16 | val 83.12 | test 82.74 | 21 MiB`

## Verification

- Run record: `results/raw_x14/grabmyo_x4q3_pca128_h3f_s0/metrics.json`
  (val 83.122247, test 82.740864, retained 21.314453 MiB, GPU ordinal 1,
  UUID d54a30ae…, git fc952308…). Same row in `experiments/results.jsonl`
  and in `experiments/logs/x14_gmyo_x4q3_pca.log` line 80.
- Independent re-fit (same cached x4q3 block, same task-0 rows, p=128,
  full/K=16, seed 0, max_iter=10) reproduced **val 83.122247 / test 82.740864 /
  21.314453 MiB** bit-for-bit. Claim is correct.

## (1) Data used for the PCA

`run_sweep` (`src/x14_heads.py:1167-1184`):

- `rows0 = task0_mask(y["fit"], dataset)` — the **fit split only**, rows whose
  label is in the first task of `preset_order(dataset)` (GrabMyo = classes
  0,1), so 3,611 rows.
- Standardiser fitted on `Pf[rows0]`, then `Projector(..., p).fit(Zf[rows0])`.
  `Projector.fit` calls `x13_heads.PCAProjector` (`torch.pca_lowrank`,
  `center=True`, q=p+10, niter=4, seed 0).
- No val or test rows, and no other classes' rows, enter the PCA.
- **Caveat upstream of x14:** the cached `x4q3` block itself was produced by
  `x4.probe_features`, which z-scores each raw block with
  `x1.standardize_all(Pf)` over **all fit rows of all classes**
  (`src/x4_grabmyo.py:217-222`). That statistic is inside the feature cache,
  before x14, and is *not* task-0 limited. MiniRocket's own `fit` sees all fit
  rows but only derives random kernels / shape metadata (no class statistics).
  So: x14 PCA and x14 standardisation are task-0-only; the upstream block
  z-score is all-fit-classes. This is a residual transductive leak that should
  be labelled in any incremental claim built on `x4q3`.

## (2) Feature standardisation statistics

- x14 standardiser: per-feature mean and population SD (`ddof=0`) of
  `Pf[rows0]` (task-0 fit rows), computed in float64, stored float32,
  `std < 1e-8 -> 1.0` (`x14_heads.py:108-126`), then applied unchanged to
  fit/val/test.
- Upstream `x4q3`: same recipe but over **all fit classes** (see caveat above).

## (3) Selection of p, K, covariance, regularisation

All hyperparameter selection is **VAL only** (`_select`, `x14_heads.py:1138-1151`;
the tie-break is deterministic on p/spec, never test).

- `p`: swept 128/256/512; for `grabmyo|x4q3|pca|h3f` the val accuracies were
  83.12 (p=128), 80.59 (256), 79.16 (512) -> p=128 selected.
- `K`: `GMM_K_GRID = (4, 16)`; at p=128, full: K=16 val 83.12 > K=4 val 74.28
  -> K=16 selected.
- Covariance: `h3f` (full) and `h3d` (diag) are separate swept families; full
  wins on val (diag p=128 K=16: val 62.53). The report surfaces both families.
- Regularisation (not tuned, not selected): full-covariance EM applies
  per-component **Ledoit-Wolf shrinkage** in every M-step
  (`xh._ledoit_wolf_from_moments`, then `(1-s)Σ + s·mean_eig·I`,
  `x14_heads.py:528-545`), an eigenvalue ridge `max(1e-8·tr/p, 1e-10)`, and a
  Cholesky jitter that starts at `1e-9·scale` and grows ×10. There is no
  `reg_covar` knob. Fixed EM settings: `max_iter=10`, `tol=5e-4`.
- p/K/cov are thus selected on VAL; regularisation and EM stopping are fixed
  a priori.

## (4) Any test use before reporting

Programmatically no: `_fit_and_eval` computes val and test, but `_select`
compares only `val_acc`; report grouping/rerun logic also keys on val.

Weak exposure: test accuracy **is computed and printed for every grid
candidate** during the sweep (`record()`) and stored in
`results/raw_x14/*/grid.jsonl` before selection finishes. Nothing consumes it
for selection, but the numbers are human-visible while the sweep runs. If the
protocol requires test to be untouched until after selection, this logging
practice should change.

## (5) Are per-class GMMs fitted only on that class's fit data?

Yes. `_fit_and_eval` fits class `c` on `Zf[y["fit"] == c]`
(`x14_heads.py:1086-1089`); `run_incremental` does the same with
`Zpf[y_fit == c]`. Inside `GMMHead`, k-means++ initialisation, the initial
covariance (`AdditiveStats` of the class rows) and all EM statistics use only
that class's rows. There is no pooled/shared statistic for H3 (unlike H2-mahal
or H1k, which do have a task-0 `fit_global`). Order invariance is covered by
`tests/test_x14.py` and by the new full-covariance test.

## (6) Memory accounting

Reported 21.314 MiB = `(head.state_bytes() + proj.state_bytes()) / 2**20`
(`x14_heads.py:1388`), with d=10,626, p=128, K=16, C=16:

| component | elements | MiB |
|---|---|---|
| GMM weights+means+Cholesky, per class `K·(1+p+p²)` | 4,227,328 | 16.126 |
| PCA basis `V` (`d×p`) | 1,360,128 | 5.188 |
| **reported total** | | **21.314** |

Omitted from the reported number (all small, fp32):

- x14 standardiser mean+std: `2d` = 85,008 B = 0.081 MiB
- PCA centring mean: `d` = 42,504 B = 0.041 MiB
- so a strict "PCA + standardisation + GMM params" state is ~21.436 MiB;
- the upstream `x4q3` feature cache itself (1.8 GB on disk, ~2.45 GB as
  float64 in RAM at load) is not counted;
- GPU runtime copies (`GMMHead._gpu` keeps weights/means/Cholesky in VRAM) and
  the torch caching-allocator overhead are not counted.

The 21 MiB figure is therefore correct for "head + projection" but
under-counts the frozen preprocessing state by ~0.12 MiB.

## Verdict

The reported row is reproducible, the PCA/standardiser are fitted on task-0
fit rows (within x14), p/K are VAL-selected, per-class GMMs are class-local,
and test is not used by any selection code. Two qualifications: (a) the
upstream x4q3 block standardisation uses all fit classes; (b) test metrics are
materialised/logged for every grid candidate even though selection is
val-only.
