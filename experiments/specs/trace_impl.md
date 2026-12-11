# trace_impl — reusable TRACE implementation, validated on TSCIL (D45)

## Decision this informs
Whether our TRACE implementation is trustworthy enough to be the baseline in SPLM (speech log-mel) and in later studies.
No paper claim of its own; validation numbers are reported as "TRACE (our implementation)" next to the published ones.

## What to build (branch `trace-impl`, worktree /mnt5/home/hadar/projects/minirocket-trace)
- Official code first: search for the TRACE authors' code (arXiv 2610.35727). If public and licensed, vendor under `third_party/TRACE/`
  with a thin adapter. Otherwise a faithful reimplementation from the paper.
- Standalone package `trace_cil/` (no dependence on CICCIO modules except the shared TSCIL data/protocol helpers in `src/tscil_data.py`):
  `python -m trace_cil.run --dataset <name> --order O --seed S --out-dir DIR [--device cuda|cpu] [--record-results --exp-id ID]`.
  Dataset-agnostic: any (N, C, L) float32 arrays with labels and the TSCIL split/order helpers; adding a dataset = registering arrays.
- Method per paper (state each hyperparameter + paper section in `trace_cil/README.md`): 4-block 1D CNN (kernel 5; widths 64,128,256,128;
  norm, max-pool, dropout), input = signal ++ rFFT magnitude, multi-scale GAP concat (576-d), trained on task 0 with a temporary linear head
  (early stopping on the early-stop split), then frozen; task-0 standardization; per-class AE d-128-20-128-d trained per class when it arrives;
  predict argmin dimension-averaged reconstruction MSE. Retained memory MiB reported as TRACE does (backbone + AEs + stats).
- Protocol: TSCIL, 2 classes/task, orders RandomState(1234+o), per-class 80/10/10, official test only; final A_T, avg inc, forgetting.
- Seeds explicit; deterministic where torch allows.

## Validation (acceptance)
1. Five TSCIL datasets, order 0 seed 0: each within 3 pt of the published TRACE mean (HAR 90.06, UWave 93.22, DailySports 98.52,
   WISDM 80.02, GrabMyo 82.46); retained MiB within 25% of ~9.17 MiB macro average.
2. If (1) passes: UWave and HAR orders 0-4 seed 0, mean within 2 pt of published.
3. If any dataset misses: one focused investigation round (hyperparameter source re-check only, no tuning to the target), then report.
Rows: exp_id `trace_val`, run_ids `<dataset>_o<O>_s<S>`.

## Constraints
No tuning toward published numbers beyond matching the paper's stated settings. GPUs by UUID; broken PCI 0000:61:00.0 and 0000:B2:00.0;
do not touch running N13 jobs (pids in the main repo `experiments/pids/`). Scratch under /mnt5/home/hadar/trace_scratch. RAM >= 30 GB free before
starting a run. No background monitors left running. Report `experiments/reports/trace_impl.md` (<=20 lines).
