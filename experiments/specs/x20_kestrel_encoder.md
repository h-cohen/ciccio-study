# Spec x20_kestrel_encoder — KESTREL Phase 2: task-0 encoder-only probe on GrabMyo (EXPLORATORY)

Brief: KESTREL (user, 2026-11-27). Departs from "training-free": a compact encoder is trained by SGD on task-0 data
only (as TRACE), then frozen. Not part of the pre-registered decision.

## Question
Does a compact task-0-trained encoder (supervised + self-supervised) recover TRACE's transfer on GrabMyo, where
training-free legitimate recipes reach ~74 (TRACE random-CNN 73.82; TRACE 82.46)?

## Protocol (strict task-0-only)
GrabMyo, TSCIL data/splits, identity input norm (raw, which beat LayerNorm for our features; also try TSCIL LayerNorm
as an input variant chosen on task-0 VAL), class orders o = 0..4 (RandomState(1234+o)), 2 classes/task.
Everything fitted from task-0 FIT rows of that order only: encoder weights, any normalization, augmentation tuning,
early stopping (task-0 early-stop split), standardization of embeddings, lambda (variant A). Encoder frozen after task 0.

## Encoder
Input variants (choose on task-0 VAL): I1 [x, |x|, MA(|x|,8)]; I2 TRACE-style [x, |rFFT(x)| resampled to L].
Backbone: 4 dilated residual 1D-conv blocks (dilation 1,2,4,8), width 64, kernel 5, BatchNorm, GELU, global average
pooling + multi-scale GAP concat over blocks (as TRACE), embedding 128 (projection head for SSL discarded).
Params < 2 MiB. Loss: L = CE(2 task-0 classes) + lambda_ssl * NT-Xent (two augmented views per window, temperature
0.2, other batch windows as negatives), lambda_ssl in {0, 0.5, 1} (0 = supervised-only control).
Augmentations (applied to training only): Gaussian noise, amplitude scaling (log-uniform 0.5-2 per channel), time
masking (up to 15%), channel dropout (p=0.1), time warp (+-10%), random shift (circular, up to 10%).
Optimizer AdamW lr 1e-3, wd 1e-4, batch 256, <= 100 epochs, early stop on task-0 early-stop split (patience 10).
Seeds: torch/numpy/python seeded with the run seed.

## Head
Frozen embedding (and its multi-scale concat) -> standardize with task-0 stats -> exact recursive ridge
(src/head.py RecursiveRidge or GPU equivalent), label expansion.
Lambda: A) task-0 VAL from logspace(-3,7,21), frozen; B) per-task GCV from sufficient statistics (x9).
Also (cheap): + ReLU lift M=8000 before ridge (GCV), to test whether the embedding needs a nonlinear head.

## Runs
Stage 1: order 0, seed 0, grid {I1, I2} x lambda_ssl {0, 0.5, 1}; select input + lambda_ssl on task-0 VAL ONLY.
Stage 2: selected config, orders 0-4, seed 0 (then seeds 1-4 if mean > 78). Report per run: final A_T, pooled acc,
avg incremental acc, forgetting, encoder MiB, head MiB, train time.
Comparisons: TRACE 82.46; TRACE random-CNN 73.82; legit training-free ridge-lift ~73.6; leak-free GMM ~74.

## Tests
tests/test_x20.py: (1) encoder training and every normalization/statistic receive only task-0 rows (assert labels);
(2) encoder parameters unchanged after task 0 (hash before/after the incremental loop); (3) recursive ridge == joint.

## Output
experiments/reports/x20_report.md (one row per run). New code src/x20_*.py; one GPU per process by UUID (< 500 MiB used).
