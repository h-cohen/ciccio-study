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
- files: `trace_cil/{models,learner,data,metrics,cli}.py`, `configs/*.json`, `LICENSE`, `NOTICE`

This package is the TSCIL adapter around it:

| module | role |
| --- | --- |
| `trace_cil/official.py` | loads the vendored release from disk as a private package (`_trace_official`); re-exports `TRACE`, `TraceConfig`, `Task`, `FeatureAE`, `continual_metrics`; no edits to upstream code |
| `trace_cil/tscil.py` | TSCIL datasets/orders (`src/tscil_data.py`), per-class 80/10/10 splits, `(N, L, C)` layout |
| `trace_cil/memory.py` | retained-state MiB (backbone + task-0 stats + class AEs) |
| `trace_cil/run.py` | CLI: fit the stream, evaluate official test split after every task, write `metrics.json`/`model.pt` and the ledger row |

Deltas against the upstream CLI (all documented, none scientific):

1. **Seeded runs.** Upstream draws the development partition *and* the class
   order from an unseeded `np.random.default_rng()`; here the order is the
   benchmark draw `RandomState(1234+order).permutation(C)` and each class's
   partition is `default_rng([1234+order, seed, label])`, with torch seeded by
   `1000*(1234+order)+seed`. Same 80/10/10 rule, reproducible instead of random.
2. **TSCIL glue.** Upstream reads one NPZ; here datasets are named
   (`har`, `uwave`, `dailysports`, `wisdm`, `grabmyo`) and HAR/UWave pool their
   shipped `x_val` development split, exactly as upstream's
   `load_development` does for an NPZ that carries `x_val`.
3. **Evaluation** runs one forward pass per stage over the whole official test
   split and computes task-equal accuracies by masking rows afterwards, which
   is identical to upstream's per-task `predict(mask)` calls. Both task-equal
   `A_T` (upstream metric) and sample-pooled accuracy are reported.
4. **Memory accounting** added (upstream has none).

## Usage

```bash
python -m trace_cil.run --dataset har --order 0 --seed 0 --out-dir runs/har_o0_s0 \
    [--device cuda|cpu] [--record-results --exp-id trace_val]
```

Outputs `metrics.json` (accuracy matrix, `A_T`, avg incremental, forgetting,
MiB, per-stage detail), `model.pt` (upstream checkpoint) and, with
`--record-results`, one line in `experiments/results.jsonl`.
`--dry-run` = one task, 1 CNN epoch, 2 AE epochs, no ledger row.
`--config` accepts `TraceConfig` overrides as JSON. Programmatic use:
`from trace_cil.run import run_stream`; `from trace_cil.tscil import build_tasks`.

Adding a dataset = registering `(N, L, C)` arrays plus a label vector and
calling `run_stream`; nothing in the learner is dataset-specific.

## Hyperparameters and where they come from

`P` = paper (arXiv:2610.35727v1), `C` = authors' released code/config
(a hyperparameter the paper does not state), `O` = our choice (neither).

| Hyperparameter | Value | Source |
| --- | --- | --- |
| Input = signal ‖ \|rFFT\| (orthonormal, per channel, along time) | `(L+⌊L/2⌋+1)` time steps | P §3.2 Eq. 2 |
| Input normalization | HAR/DailySports/GrabMyo: LayerNorm over channels per position (no affine); UWave: InstanceNorm1d over time per channel (no affine); WISDM: identity | P §3.2 (per dataset), C `configs/*.json` |
| CNN blocks | 4 × {Conv1d k=5, ReLU, channel-LayerNorm, MaxPool2, Dropout} | P §3.2, §3.4 |
| Conv padding | 2 ("same" before pooling) | C (`models.py`); not stated in P |
| Channel widths | 64, 128, 256, 128 | P §3.2, §3.4 |
| Dropout | 0.0 HAR/UWave; 0.3 DailySports/WISDM/GrabMyo | C `configs/*.json`; P only says tuned on development data (§4.1) |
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
| Metric | `A_T` = task-equal final test accuracy; 95 % CI t(df=4) over 5 order means | P §4.1 |
| Retained memory | backbone + task-0 statistics + one AE per seen class, native (FP32) dtype | P §4.1, Table 2 |

Not stated anywhere and therefore not invented: weight init (upstream defaults:
PyTorch conv defaults, Xavier-uniform for the temporary head), AE data shuffling
order (torch global RNG), and the exact early-stop tie-breaking (`<`, so the
first best epoch wins).

## Validation

`experiments/reports/trace_impl.md`; ledger rows `exp_id=trace_val`,
`run_id=<dataset>_o<O>_s<S>` in `experiments/results.jsonl`.
Tests: `tests/test_trace_cil.py`.
