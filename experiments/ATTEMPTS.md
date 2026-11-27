# Algorithmic attempts: random-kernel (ROCKET-family) features for time-series class-incremental learning

Status as of 2026-11-27. All numbers are test accuracy (%) unless stated. "Offline" = all classes fit jointly
(upper bound, not a continual method). "Incremental" = TSCIL class-incremental protocol. Single-seed results are
fast signals, not final.

## 1. Problem and setting

- Task: time-series class-incremental learning (TSCIL). Classes arrive 2 per task; after each task the model must
  classify all seen classes without task identity and without storing raw past samples (exemplar-free).
- Benchmark: TSCIL (Qiao et al., KDD 2024) data, preprocessing and splits; protocol of TRACE (arXiv 2610.35727):
  all classes streamed, 2 per task (HAR 3 tasks, UWave 4, DailySports 9, WISDM 9, GrabMyo 8), 5 class orders
  (np.random.RandomState(1234+o).permutation) x 5 seeds; dev split 80/10/10 per class (fit / early-stop / val);
  official test set for evaluation only. Final accuracy = TSCIL A_T (mean over tasks of task-test accuracy at the end).
- Input normalization (TSCIL, per-sample, non-fitted): LayerNorm over channels (HAR, DailySports, GrabMyo),
  InstanceNorm over time (UWave), none (WISDM).
- Data facts: GrabMyo = 16 forearm/wrist EMG gestures, 28 channels x 128 steps, ~36k train windows, SAME subjects in
  train and test (subject overlap). WISDM = 18 phone-accelerometer activities, 3 x 200, ~18k train windows.
- Hardware: 40-core CPU node (shared), 6 usable RTX 2080 Ti (11 GB).

## 2. Reference numbers (verified against the TRACE paper, Table 2 / Table 4)

| Method | HAR | UWave | DailySports | WISDM | GrabMyo | 5-mean | Retained memory |
|---|---|---|---|---|---|---|---|
| TRACE (frozen task-0-trained CNN on raw+rFFT input, per-class autoencoders) | 90.06 | 93.22 | 98.52 | 80.02 | 82.46 | 88.85 | ~9 MiB |
| TS-ACL (task-1-trained CNN + 8k random ReLU expansion + recursive ridge) | 89.81 | 93.83 | 97.41 | 80.22 | 61.80 | 84.61 | ~525 MiB |
| Offline joint-trained CNN | 92.06 | 95.02 | 98.50 | 85.83 | 87.73 | 91.83 | - |
| TRACE with random, never-trained CNN (N=0) | 89.55 | 92.79 | 98.69 | - | 73.82 | - | - |

Key fact about TRACE: a 4-block 1D CNN (+ temporary linear head) is trained by SGD on task-0 data only (2 classes),
then frozen; each class then gets a small autoencoder (d->128->20->128->d, ~0.59 MiB) trained on that class;
predict argmin reconstruction error. The task-0 training is worth +8.6 pt on GrabMyo (73.82 -> 82.46).
TS-ACL is not ROCKET-based; TRACE cites ROCKET/MiniRocket only as related work.
Offline CNN anchor reproduced with the TSCIL code: UWave 96.42 +- 0.81 vs paper 96.6 +- 0.7.

## 3. Pre-registered check (N1) — decision STOP

Method C1: multivariate MiniRocket (aeon, 10k kernels, d=9996) fitted on task-0 fit data, frozen; per-feature
standardization from task-0; exact recursive ridge head (G = sum phi phi^T, C = sum phi y^T, W = (G + lambda I)^-1 C,
label dimension expands), lambda chosen on task-0 val from logspace(-3,4,15). Algebraically equal to joint ridge on
all data so far (tested to < 1e-6). Rules fixed before results: STRONG GO >= 88.85, GO > 84.61, STOP <= 84.61.

| Condition (25 runs/dataset) | HAR | UWave | DailySports | WISDM | GrabMyo | 5-mean |
|---|---|---|---|---|---|---|
| C1 MiniRocket fitted on task 0 (legit) | 95.89 | 94.93 | 98.58 | 65.77 | 56.17 | 82.27 [80.85, 83.68] -> STOP |
| C2 MiniRocket fitted on all tasks (oracle) | 96.19 | 95.06 | 98.59 | 67.43 | ~56 | - |
| C3 ROCKET random (data-free), 2 UWave runs only | - | ~96.5 | - | - | - | - |

C1 beats TRACE on HAR/UWave/DailySports with zero training; fails on WISDM and GrabMyo. C2 - C1 ("calibration
drift") <= 1.7 pt for the ridge head. Selected lambda often at the grid edge (1e4). Retained memory 382 MiB fp32.

## 4. Exploratory attempts (all after the decision; not part of it)

### 4.1 Head capacity: random ReLU lift + ridge (TS-ACL/RanPAC-style head on training-free features)
standardized features -> fixed Gaussian R (N(0,1/d)) -> ReLU -> exact ridge. Offline, seed 0:

| Lift width M | WISDM | GrabMyo |
|---|---|---|
| none | 70.55 | 58.21 |
| 10k | 74.79 | 70.50 |
| 20k | 77.45 | 73.28 |
| 40k | 80.04 | 75.92 |
| 80k | 81.49 | 78.00 |
| 160k | 85.40 (86.29 with PPV+MPV pooling) | 77.43-79.29 (78.70 PPV+MPV) |
| 320k | - | 81.25 |

Memory of an exact incremental head is M^2 (20k: ~1.5 GiB fp32; 160k: ~98 GiB) -> only ~20k-40k feasible.
No double-descent dip near M ~ n_fit. Orthogonal random features (40k) = no gain (75.81 vs 75.92).
Ensembles of K independent 20k lifts (averaged logits; each exact): memory K*M^2 instead of (K*M)^2.
GrabMyo 2/4/8 x 20k = 73.66 / 75.19 / 76.38; WISDM 8 x 20k = 84.15 (offline). Best accuracy per byte among ridge heads.

### 4.2 Input-side features (offline, seed 0)
- Envelope channels [x, |x|, moving-average(|x|, 8)] -> MiniRocket: WISDM 70.55 -> 79.94 (biggest single gain on WISDM);
  GrabMyo ~+1.3.
- Classic per-channel EMG features (log power, MAV, waveform length, zero crossings, FFT band powers): ~0.
- Channel-covariance log-map (28x28 SPD, matrix log, 406 features): GrabMyo +2 (63.8 -> 65.8); WISDM ~0.
- Dropping TSCIL LayerNorm (raw input) on GrabMyo: +4 (58.2 -> 62.5); per-channel z-score: same as raw.
- Derivative channels: 0. Spectral channels (log rFFT magnitude, band powers): negative (58.6 / 61.6).
- Bipolar adjacent-electrode differences + filter-bank covariance: ~ -3 to -4 vs best.
- Combined best recipe (MiniRocket on [x,|x|,env] + EMG + cov + 20k lift): GrabMyo 73.11, WISDM 81.23.
- Envelope + 20k lift on WISDM: 81.59 offline.

### 4.3 Feature extractor family (GrabMyo, raw input, offline seed 0)
| Extractor | Plain ridge | + extras + 20k lift |
|---|---|---|
| MiniRocket 10k (PPV) | 62.49 | 73.11 |
| ROCKET 10k, PPV only | 65.88 | - |
| ROCKET 10k, PPV+MAX | 65.68 | 74.78 (40k lift: 77.26) |
| ROCKET 10k, MAX only | 56.39 | - |
| MultiRocket default (~50k) + extras | 64.79 | 64.24 |
| Hydra (k=8, g=256, ~17k) + extras | 55.27 | 55.22 |
| Per-channel univariate MiniRocket | 61.84 | - |
| MiniRocket with PPV+MAX / PPV+MPV / all 4 poolings (GPU re-implementation) | 63.50 / 65.32 / 64.88 | 71.35 / 72.52 / 69.56 |
WISDM offline: MiniRocket ~71 > MultiRocket ~63 > Hydra ~50.5 (x1, before fixes).
Hypothesis "PPV discards amplitude; MAX restores it" was rejected (MAX adds nothing). ROCKET's random kernels beat
MiniRocket's fixed kernels by ~2-3 pt.

### 4.4 Lambda selection in the incremental setting (WISDM)
Recipe (envelope + EMG + cov + 20k lift + exact recursive ridge), incremental, 5 orders x seed 0:
- lambda chosen on task-0 val (2 classes): 77.43 (orders: 80.81 / 78.35 / 72.60 / 81.55 / 73.84) — very noisy.
- ORACLE lambda (val of all tasks): 81.70.
- NEW: per-task GCV computed exactly from the recursive sufficient statistics (G eigenvalues, B = U^T C, sum y y^T, n):
  RSS(l) = tr(S) - sum B^2 (2/(s+l) - s/(s+l)^2), df(l) = sum s/(s+l), GCV = n RSS / (n - df)^2; re-chosen after
  every task; no stored data. WISDM: 80.76 +- 0.85, 95% CI [79.71, 81.81] vs TRACE 80.02 -> statistical tie.
- Same GCV on GrabMyo: 72.45 / 72.55 (slightly worse than task-0 lambda, 73.4-73.8). Lambda is not GrabMyo's bottleneck.
Memory ~1.5 GiB (vs TRACE 9 MiB).

### 4.5 Kernel ceilings (offline GrabMyo; NOTE: on leaky features, see 4.8)
Exact kernel ridge on the x4q3 feature set: arc-cosine order-1 kernel (infinite-width limit of the ReLU lift) 82.86;
RBF 79.70. XGBoost (GPU) val ~0.81-0.82 (test pending).

### 4.6 Exemplar-free nonlinear per-class heads (each class fitted once when it arrives; never updated)
Projection: data-free Gaussian random projection vs PCA fitted on task-0 fit features.
| Head (GrabMyo offline s0, x4q3 features) | rnd-512 | PCA (best p) | Memory |
|---|---|---|---|
| QDA / LDA (single Gaussian per class) | 53 / 57 | 65.8 / 61.9 (p=1024) | 14-142 MiB |
| Class subspace residual (top-r PCA per class), r=64 | 59.3 | 65.1 | 23 MiB |
| Same on a 4k ReLU lift | 63.1 | 72.6 | 45 MiB |
| Sub-class prototypes (per-class k-means, Mahalanobis), k=64 | 62.8 | 71.6 (p=128) | 6 MiB |
| Per-class GMM, diagonal cov, K=16 | 52.3 | 64.3 | 11-22 MiB |
| Per-class GMM, full cov (Ledoit-Wolf EM), K=16 | 67.0 | 82.74 (p=128) | 21 MiB |
| Score fusion GMM + ridge-lift (weight on VAL) | - | 86.25-86.63 | ~1.5 GiB |
On WISDM these heads are weak (GMM 66-74; subspace 64-76) vs ridge recipes (~81-85 offline).
ROSA (Rocket Subspace Atlas: per-class k-means patches, each with centroid + top-r subspace + residual scale;
score = min over patches of normalized residual; random projection; soft-min and Parzen fallbacks):
GrabMyo 57.87, WISDM 66.91 (VAL-selected) -> failed; ran with random projection only.
Trees (as offline ceiling only; joint fit = replay, not legitimate): XGBoost GrabMyo val ~0.81-0.82.

### 4.7 Incremental per-class GMM (x17) — later found leaky
PCA + standardization from task-0, per-class GMM K=16 full, 5 orders seed 0: GrabMyo 82.21 +- 0.42 (tie with TRACE
82.46) at 21.4 MiB; WISDM 65.88. Audit: the cached x4q3 features had MiniRocket biases fitted on ALL classes' fit
data (an oracle/C2-style calibration) -> not a legitimate continual result.

### 4.8 Leak-free rerun (x18, in progress)
Same GMM head; every statistic from task-0 only.
- V2 MiniRocket fitted on task-0 fit rows only (per order): GrabMyo order 0 = 73.95 (PCA128), 72.33 (PCA256).
- V1 data-free ROCKET PPV + extras: 67.10 / 66.47.
Conclusion: the all-class MiniRocket bias calibration was worth ~8 pt to the GMM head (vs <= 1.7 pt for ridge).
Legit GMM ~= legit ridge recipes (~74) on GrabMyo, at ~21 MiB instead of ~1.5 GiB.
Open: all offline GrabMyo "ceilings" (4.5, 4.6) used leaky features; the ceiling on legitimate features is unknown.

### 4.9 In progress (x19)
(1) Kernel/GMM ceilings on legitimate features; (2) leak-free MiniRocket bias calibration: augmented task-0
quantiles, range-uniform biases, denser biases, unlabeled external-dataset quantiles; (3) per-class MLP
autoencoders (TRACE-style head) on rocket features.

## 5. Current best legitimate results (incremental, seed 0 unless stated)
| Dataset | Best training-free exemplar-free recipe | Result | TRACE | Memory |
|---|---|---|---|---|
| HAR / UWave / DailySports | C1 MiniRocket + recursive ridge (25 runs) | 95.89 / 94.93 / 98.58 | 90.06 / 93.22 / 98.52 | 382 MiB |
| WISDM | envelope+EMG+cov MiniRocket + 20k ReLU lift + recursive ridge + per-task GCV lambda | 80.76 +- 0.85 | 80.02 | ~1.5 GiB |
| GrabMyo | ridge-lift (task-0 lambda) or leak-free per-class GMM | ~73.6 / ~74 | 82.46 | 1.5 GiB / 21 MiB |

## 6. Lessons
1. Training-free random-kernel features + exact closed-form head is already at or above TRACE on 3/5 datasets.
2. The failures (WISDM, GrabMyo) need nonlinear head capacity; a linear head on finite random features needs
   M >= 160k (infeasible memory). Envelope channels and per-task GCV close WISDM to a tie.
3. GrabMyo classes are multi-modal (subjects); per-class full-covariance mixtures capture this, but only with
   features whose biases were calibrated on all classes. With task-0-only calibration everything tops at ~74-77.
   TRACE's +8.6 pt comes from SGD training of the feature extractor on task 0 (2 classes), which transfers to
   unseen gestures; MiniRocket's task-0 quantile calibration does not.
4. Pitfalls found: leaky cached features (all-class MiniRocket biases), a Gram-matrix bias-column bug in one GPU
   head (fixed), per-dataset differences in which projection (PCA vs random) helps, and noisy task-0 lambda.
5. GrabMyo has train/test subject overlap; both TRACE and any per-class density method benefit from it.

## 7. Open questions for a research agent
- Is there a legitimate (task-0-only or label-free) way to calibrate random-kernel features that recovers the ~8 pt
  gained by all-class calibration (e.g., augmentation-based quantiles, external unlabeled data, self-supervised
  selection of kernels on task 0)?
- Can a closed-form or once-per-class nonlinear head approach exact-kernel accuracy at MiB memory (e.g., Nystrom
  with task-0 landmarks, per-class mixtures of PPCA, class-conditional kernel mean embeddings)?
- Would learning only a light adapter on task 0 (TRACE-style) on top of rocket features keep most of the
  training-free appeal while closing GrabMyo?
- Relevant prior work: TS-ACL (2410.15954), TRACE (2610.35727), RanPAC (NeurIPS 2023), LoRanPAC (ICLR 2025),
  ACIL/GACL, KLDA (AAAI 2025), FeCAM (NeurIPS 2023, per-class covariance prototypes), HADA (TKDE 2026),
  ROCKET / MiniRocket / MultiRocket / Hydra.
