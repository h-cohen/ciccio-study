# Spec x21_trainfree_adapt — training-free, closed-form task-0 feature adaptation for GrabMyo (EXPLORATORY)

Constraint (user, 2026-11-27): stay TRAINING-FREE: no SGD / backprop anywhere. Allowed: closed-form statistics
(means, covariances, eigen/PCA, quantiles) computed on task-0 FIT rows only (or label-free fixed transforms).
Goal: recover GrabMyo transfer (legit training-free ~74; TRACE 82.46, its random-CNN 73.82) without training.

## Probes (all leak-free; every fitted statistic from task-0 fit rows of the current order only)
A ZCA spatial whitening: channel covariance of task-0 fit windows (28x28, shrinkage) -> W = Sigma^{-1/2};
  x_w = W x per time step; then MiniRocket (fitted on task-0 rows of x_w) and ROCKET (data-free) on [x_w, |x_w|, env].
  Label-free and classic for HD-EMG (removes cross-talk). Variant A2: whitening on [x, |x|] stacked.
B Riemannian tangent space at the task-0 reference: per-sample channel covariance (and in 4 FFT bands), mapped by
  log at the task-0 Frechet/log-Euclidean mean (instead of identity) -> upper triangle (406 per band).
C PCANet-style closed-form filters: extract all length-9 (and 15) multichannel patches from task-0 fit windows;
  filters = top-F principal components (F=32..64) per stage; stage-1 conv -> stage-2 PCA filters on stage-1 maps;
  pooling PPV at quantile biases from task-0 outputs + mean of positives; ~10k features.
D Wavelet scattering transform (fixed Morlet filters, training-free; e.g. kymatio Scattering1D, J in {3,4,5},
  Q in {1,4,8}) per channel on raw input (and on |x|), log(1+S), time-averaged -> features. (uv add kymatio.)
E Deep random features: 2-layer random conv net (layer 1 = ROCKET kernels on raw; keep the 256 most-variant
  (task-0, label-free) activation maps; layer 2 = random kernels on those maps; PPV/MPV pooling), data-free except
  the label-free variance ranking on task-0.
F Best two of A-E concatenated (choose on task-0 VAL only).

## Heads (both reported for every probe)
H-G per-class GMM, full covariance, K=16, PCA-128 fitted on task-0 fit rows (x17/x18 code).
H-R ridge on ReLU lift M=20000 with per-task GCV lambda (x9 code).
Optional H-F fusion of H-G and H-R with weight chosen on task-0 VAL (not all-class VAL).

## Protocol
Stage 1: GrabMyo, class order 0, seed 0, incremental (2 classes/task, A_T). Baselines on the same order:
legit MiniRocket-task0 GMM 73.95 (x18 V2), ROCKET GMM 67.10 (x18 V1), ridge-lift ~73.4.
Gate: order-0 final > 76 -> Stage 2 (orders 0-4, seed 0; then all 5 datasets if GrabMyo mean > 79).
Tests (tests/test_x21.py): every fitted statistic (whitening, Frechet mean, PCA filters, quantiles, variance ranking,
PCA, standardization) receives only task-0 rows (assert labels); no torch autograd / optimizer used (assert no
parameter has requires_grad=True / no optimizer instantiated); batch-vs-incremental equality of per-class heads.

## Output
experiments/reports/x21_report.md: probe | features | d | head | order | final A_T | avg inc | forgetting | MiB | time.
New code src/x21_*.py only; GPUs by UUID with < 500 MiB used.
