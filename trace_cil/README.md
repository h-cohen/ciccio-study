# `trace_cil` — TRACE on TSCIL

TRACE: *Memory-Efficient Time Series Class-Incremental Learning via
Temporal-Spectral Reconstruction* (arXiv:2610.35727v1, Mao et al.).
Replay-free TSCIL: a frozen temporal-spectral CNN plus one deterministic
bottleneck autoencoder per class; a query is assigned to the class whose AE
reconstructs its feature worst (smallest MSE).

## Official code, not a reimplementation

The authors' Apache-2.0 reference release is vendored **verbatim** in
`third_party/TRACE/` (no edits):

- repo: <https://github.com/Inferior1107/TRACE-Memory-Efficient-Time-Series-Class-Incremental-Learning-via-Temporal-Spectral-Reconstruction>
- commit: `aac881512e7c3be04a2f9aace23416ffd59d8be7` ("Initial release of TRACE", 2026-11-05)
- files (21): `trace_cil/{models,learner,data,metrics,cli}.py`, `train.py`,
  `predict.py`, `tools/convert_processed.py`, `tests/test_trace.py`,
  `configs/*.json`, `pyproject.toml`, `requirements.txt`, `README.md`,
  `.gitignore`, `LICENSE`, `NOTICE`
- every file's SHA256 is pinned in `tests/test_trace_cil.py`; build artifacts
  (`__pycache__/`, `.pytest_cache/`) are not tracked.

This package is the TSCIL adapter around it:

| module | role |
| --- | --- |
| `trace_cil/official.py` | loads the vendored release from disk as a private package (`_trace_official`); re-exports `TRACE`, `TraceConfig`, `Task`, `FeatureAE`, `continual_metrics`; resolves the input-normalization profile (our `trace_cil/configs/` first, then the release's `configs/`); no edits to upstream code |
| `trace_cil/tscil.py` | TSCIL datasets/orders (`src/tscil_data.py`), local `.npy` datasets, per-class 80/10/10 splits, `(N, L, C)` layout, `build_tasks_from_arrays` |
| `trace_cil/benchmark_metrics.py` | `final_acc` / `avg_inc_acc` / `forgetting` with the main repo's formulas |
| `trace_cil/memory.py` | retained-state MiB (backbone + task-0 stats + class AEs) |
| `trace_cil/run.py` | CLI: fit the stream, evaluate official test split after every task, write `metrics.json`/`model.pt` and the ledger row |
| `trace_cil/summarize.py` | read-only table over `runs/*/metrics.json` |

Deltas against the upstream CLI (all documented, none scientific):

1. **Seeded runs.** Upstream draws the development partition *and* the class
   order from an unseeded `np.random.default_rng()`; here the order is the
   benchmark draw `RandomState(1234+order).permutation(C)` and each class's
   partition is `default_rng([1234+order, seed, label])`, with torch seeded by
   `1000*(1234+order)+seed`. Same 80/10/10 rule, reproducible instead of random.
2. **TSCIL glue.** Upstream reads one NPZ; here datasets are named
   (`har`, `uwave`, `dailysports`, `wisdm`, `grabmyo`, `speech_logmel`).
   HAR/UWave pool their shipped `x_val` development split, exactly as upstream's
   `load_development` does for an NPZ that carries `x_val`; `--dev-pool
   train_only` switches that off (see below).
3. **Evaluation** runs one forward pass per stage over the whole official test
   split and computes task-equal accuracies by masking rows afterwards, which
   is identical to upstream's per-task `predict(mask)` calls.
4. **Memory accounting** added (upstream has none).
5. **Metrics.** Upstream's task-equal `average_incremental_accuracy` and
   `final_forgetting` are reported unchanged as `upstream_metrics`; the ledger's
   top-level `final_acc`/`avg_inc_acc`/`forgetting` use the main repository's
   formulas so TRACE and the MiniRocket/ridge rows share one schema.
6. **Dataset registration** happens outside the vendored tree: a profile in
   `trace_cil/configs/` plus `build_tasks_from_arrays`, no upstream edit.

## Metrics

| key | formula | source |
| --- | --- | --- |
| `final_acc` | mean of the final stage's per-task accuracy | `src/x9_gcv.py:592`, `src/x25_heads.py:424-438` |
| `avg_inc_acc` | mean over stages of accuracy **pooled over samples** of the tasks seen so far | `src/x9_gcv.py:534,592` |
| `forgetting` | mean over tasks `j` of `max_{t in j..T-2} A[t][j] - A[T-1][j]` (maximum stops at the penultimate row, so an improving task can be negative) | `src/x9_gcv.py:561-564`, `src/x25_heads.py:431` |
| `upstream_metrics.A_T` | upstream `final_average_accuracy` = `final_acc` | release `metrics.py` |
| `upstream_metrics.avg_incremental` | mean of the per-stage **task-equal** accuracies | release `metrics.py` |
| `upstream_metrics.forgetting` | `final_forgetting`, maximum over `j..T-1` (forced `>= 0`) | release `metrics.py` |

`avg_inc_acc` and upstream's `avg_incremental` differ by up to 0.32 pt on the
stored runs (e.g. `har_o3`: 94.30 pooled vs 93.98 task-equal); `forgetting`
coincided on all 13 stored runs but is a different maximum. Rows written before
this change were recomputed from their stored accuracy matrices and per-stage
pooled accuracies (`runs/*/metrics.json`), so both blocks are available for all
13.

## Development pool (`--dev-pool`)

| value | pool | use |
| --- | --- | --- |
| `official` (default) | `x_train` ∪ shipped `x_val` (HAR 7352, UWave 896), as the release's `load_development` | reproducing TRACE as published |
| `train_only` | `x_train` only (HAR 6616, UWave 806) | apples-to-apples vs the MiniRocket/ridge runs of this repo (`src/featcache.py`) |

DailySports/WISDM/GrabMyo and `speech_logmel` ship no validation split, so the
two settings are identical for them. **The asymmetry matters for comparisons:**
`official` gives TRACE ~11% more fitting data on HAR and UWave. State the pool
next to any head-to-head number; the ledger records it as `params.dev_pool`.

## Usage

```bash
python -m trace_cil.run --dataset har --order 0 --seed 0 --out-dir runs/har_o0_s0 \
    [--device cuda|cpu] [--dev-pool official|train_only] \
    [--record-results --exp-id trace_val [--run-id ID]]
```

Outputs `metrics.json` (accuracy matrix, `benchmark_metrics`,
`upstream_metrics`, MiB, per-stage detail), `model.pt` (upstream checkpoint) and,
with `--record-results`, one line in `experiments/results.jsonl`.
`--dry-run` = one task, 1 CNN epoch, 2 AE epochs, no ledger row;
`--max-tasks N` truncates the stream (smoke tests).
`--config` accepts `TraceConfig` overrides as JSON.

## Adding a dataset

Nothing in the learner is dataset-specific, and nothing in `third_party/` needs
to change:

1. Put `x_train.npy`/`y_train.npy`/`x_test.npy`/`y_test.npy` under
   `data/processed/<name>/`, as `(N, C, L)` arrays in the canonical label space
   `0..C-1`.
2. Add a profile `trace_cil/configs/<name>.json` with
   `{"input_normalization": ..., "dropout": ...}` (same keys as the release's
   `configs/*.json`).
3. Register one line in `trace_cil.tscil.ARRAY_DATASETS`
   (`n_classes`, `classes_per_task`, `task_sizes`, `length`, `channels`).

Programmatic use, e.g. in-memory arrays:

```python
from trace_cil.run import run_stream, make_config
from trace_cil.tscil import build_tasks_from_arrays
tasks, info = build_tasks_from_arrays(X_pool, y_pool, X_test, y_test, order, seed,
                                      classes_per_task=2, name="my_data")
outcome = run_stream(tasks, X_test, y_test, n_channels, make_config(profile), "cuda")
```

`build_tasks_from_arrays` applies the release's rule (per-class 80% fit + 10%
merged into fit + 10% early stop, seeded) and the benchmark task layout: chunks
of `classes_per_task` classes, with a trailing remainder merged into the last
task (35 classes → 16 tasks of 2 + 1 of 3). The test arrays are validated but
never used to build a task or a statistic.

### Registered outside the release: `speech_logmel`

Speech Commands v0.02 (N13 arrays) rendered by the data-free log-mel frontend in
`data/processed/speech_logmel/meta.json` (`splm-logmel-v1`: 16 kHz, n_fft 400,
hop 160, 40 slaney mel bands, 101 frames; no tuning on test). 35 classes,
94824 pool samples, 11005 official-test samples, no official validation split,
so the pool is `x_train` and `--dev-pool` has no effect. Class order
`RandomState(1234+o).permutation(35)`, 2 classes per task with the last task
holding 3 (17 tasks); task class sets equal `split_o0_s0.json`. The generic
profile `trace_cil/configs/speech_logmel.json` is `{"input_normalization":
"layer", "dropout": 0.0}` — that is the release's `TraceConfig` default and
identical to `configs/har.json` (channel-mixing layer norm per time step, no
dropout); it was **not** selected by looking at test accuracy.

## Hyperparameters and where they come from

`P` = paper (arXiv:2610.35727v1), `C` = authors' released code/config
(a hyperparameter the paper does not state), `O` = our choice (neither).

| Hyperparameter | Value | Source |
| --- | --- | --- |
| Input = signal ‖ \|rFFT\| (orthonormal, per channel, along time) | `(L+⌊L/2⌋+1)` time steps | P §3.2 Eq. 2 |
| Input normalization | HAR/DailySports/GrabMyo/speech_logmel: LayerNorm over channels per position (no affine); UWave: InstanceNorm1d over time per channel (no affine); WISDM: identity | P §3.2 (per dataset), C `configs/*.json` |
| CNN blocks | 4 × {Conv1d k=5, ReLU, channel-LayerNorm, MaxPool2, Dropout} | P §3.2, §3.4 |
| Conv padding | 2 ("same" before pooling) | C (`models.py`); not stated in P |
| Channel widths | 64, 128, 256, 128 | P §3.2, §3.4 |
| Dropout | 0.0 HAR/UWave/speech_logmel; 0.3 DailySports/WISDM/GrabMyo | C `configs/*.json`; P only says tuned on development data (§4.1) |
| Features | GAP of every block, concatenated → 576-d | P §3.2 Eq. 3; 576 = §3.4 |
| Task-0 supervision | cross-entropy on a temporary linear head over the last block (128-d), checkpoint on the early-stop split, head discarded | P §3.2, Algorithm 1 |
| CNN optimizer / schedule | Adam, lr 1e-3, OneCycleLR (max_lr = 1e-3), batch 64, ≤100 epochs | C; O (not in P) |
| CNN early stopping | patience 5 on early-stop CE loss | C; O |
| Gradient clipping | global norm 1.0 (CNN and AE) | C; O |
| Feature standardization | per-coordinate mean and population std from task-0 *fitting* features only, `max(s,1e-3)` | P §3.2 Eq. 4 |
| AE per class | `d→128→r=20→128→d`, ReLU, deterministic (no sampling, no KL), 153,428 params = 0.5853 MiB FP32 | P §3.3–3.4 |
| AE loss | `0.5·Σ(h−D(E(h)))²` per sample, mean over batch | P §3.3 Eq. 5 |
| AE optimizer | Adam, lr 1e-3, batch 32, ≤500 epochs | C; O |
| AE early stopping | patience 20 on the class's early-stop reconstruction loss; best checkpoint restored, then frozen | P §3.3/Algorithm 1 (rule), C (patience/epochs) |
| Prediction | `argmin_k (1/d)‖h−A_k(h)‖²`, FP32 forward, FP64 accumulation | P §3.3 Eq. 6; FP64 accumulation from C |
| Split | each class of the development pool: 80 % fit + 10 % merged into fit, 10 % early stop | P §4.1 |
| Stream | 2 classes/task, all classes, orders `RandomState(1234+o)`, o=0..4, seeds 0..4 | P §4.1; benchmark protocol |
| Metric | `final_acc` (upstream `A_T`); 95 % CI t(df=4) over 5 order means | P §4.1; main-repo schema |
| Retained memory | backbone + task-0 statistics + one AE per seen class, native (FP32) dtype | P §4.1, Table 2 |

Not stated anywhere and therefore not invented: weight init (upstream defaults:
PyTorch conv defaults, Xavier-uniform for the temporary head), AE data shuffling
order (torch global RNG), and the exact early-stop tie-breaking (`<`, so the
first best epoch wins). The `speech_logmel` profile is likewise not tuned.

## Validation

`experiments/reports/trace_impl.md`; ledger rows `exp_id=trace_val`,
`run_id=<dataset>_o<O>_s<S>` in `experiments/results.jsonl`.
Tests: `tests/test_trace_cil.py` (SHA256-pinned vendored tree, split/order glue,
metric formulas, ledger schema, dataset-agnostic builder, speech registration).
