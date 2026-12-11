# TRACE implementation + validation (D45, branch `trace-impl`)

**Official code, vendored — not a reimplementation.** Authors' Apache-2.0 release `Inferior1107/TRACE-Memory-Efficient-Time-Series-Class-Incremental-Learning-via-Temporal-Spectral-Reconstruction` @ commit `aac8815` ("Initial release of TRACE", 2026-11-05), vendored verbatim in `third_party/TRACE/` (LICENSE/NOTICE kept, upstream 14 tests pass against it). `trace_cil/` is the TSCIL adapter: it loads the vendored package from disk under a private module name (no upstream edits) and adds datasets/orders/splits/evaluation/memory. Deltas vs the release CLI: benchmark order `RandomState(1234+o)`, seeded per-class partitions and torch init (upstream draws both unseeded), named datasets, one test-set forward pass per stage (identical to upstream's masked `predict`), MiB accounting.
**Hyperparameters the paper does not state** (taken from the release, flagged `C`/`O` in `trace_cil/README.md`): CNN Adam lr 1e-3 + OneCycle, batch 64, ≤100 epochs, patience 5; AE Adam lr 1e-3, batch 32, ≤500 epochs, patience 20; grad-norm clip 1.0; conv padding 2; dropout 0.0 (HAR/UWave) / 0.3 (other three); init = torch/Xavier defaults. Paper-stated: k=5, widths 64/128/256/128, GAP of 4 blocks → 576-d, signal‖rFFT magnitude, mean/pop-std with eps 1e-3, AE 128-20-128, 0.5·ΣMSE loss, argmin dimension-averaged MSE.

Step 1 (order 0, seed 0) — all within 3 pt, MiB within 0.01:

| dataset | A_T | published | Δ | MiB | published | wall |
|---|---|---|---|---|---|---|
| HAR | 92.96 | 90.06 | +2.90 | 4.94 | 4.94 | 154 s |
| UWave | 93.62 | 93.22 | +0.40 | 6.10 | 6.10 | 91 s |
| DailySports | 98.47 | 98.52 | −0.05 | 12.01 | 12.01 | 211 s |
| WISDM | 81.61 | 80.02 | +1.59 | 11.96 | 11.96 | 482 s |
| GrabMyo | 80.61 | 82.46 | −1.85 | 10.82 | 10.82 | 1261 s |

Step 2 (orders 0–4, seed 0): **HAR 90.81 ± 1.82 (95% CI ±2.26) vs 90.06, Δ+0.75**; **UWave 93.22 ± 0.73 (±0.91) vs 93.22, Δ0.00**. Five-dataset macro A_T 88.94 vs 88.85; macro retained 9.16 vs 9.17 MiB. Solo wall time ~2–4 min (HAR), ~1 min (UWave); repeat HAR o0 s0 reproduced matrix and A_T bitwise on GPU.
**Tests:** 11 pytest in `tests/test_trace_cil.py` (shapes/augment/AE 153,428 params, one AE per class frozen, task-0-stats provenance, toy-stream A_T>90, seed determinism, MiB breakdown, order/split glue, profiles) pass; vendored upstream tests 14/14.
**Files:** `trace_cil/{official,tscil,memory,run,summarize}.py`, `trace_cil/README.md` (full hyperparameter/section table), `third_party/TRACE/`, `tests/test_trace_cil.py`, `experiments/results.jsonl` (13 rows, `exp_id=trace_val`), `runs/trace_val/<dataset>_o<O>_s<S>/` (metrics + 91 MB of checkpoints, deletable).
**Open issues:** only one seed for the DailySports/WISDM/GrabMyo runs and one seed per order in step 2, so the CI is wider than the published 25-run panels (HAR ±2.26 vs ±0.58); HAR sits ~+0.8 pt high, plausibly because the development pool includes the official `x_val` (7352 vs 6616 samples, as the release's loader does) plus order/seed luck; GrabMyo −1.85 pt and slowest (21 min, per-class AE fitting on ~2.3k samples).
