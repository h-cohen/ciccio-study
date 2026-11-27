# Spec x3_wide_lift — wider random ReLU lift (EXPLORATORY)

Follows x2: on WISDM seed 0, MiniRocket -> random ReLU lift -> ridge gave 70.55 (no lift) ->
74.79 (M=10k) -> 77.45 (M=20k). Test whether wider lifts keep improving, and the lift on GrabMyo.

## Protocol
Identical to x2_probe (offline joint fit, lambda on val, extended grid logspace(-3, 7, 21), seed 0),
reusing src/x2_probe.py / src/x1_offline.py by import. New code only in src/x3_wide_lift.py.

## Runs (in this order)
1. grabmyo: P1 lift M=20000 on TSCIL-normalized input (LayerNorm).
2. grabmyo: same with identity input normalization.
3. wisdm: M=40000, M=80000.
4. grabmyo: M=40000 (using whichever input norm won in 1-2 on VAL accuracy).
For M > n_fit use the dual (n x n kernel) solve; for M <= n_fit primal. Both are exactly equal to
ridge on the lifted features (test this on tiny data).

## Memory note (record, do not optimise)
An incremental (recursive) deployment needs the primal M x M Gram: report its size in MiB for fp32 for
each M.

## Output
results/raw_x3/...; experiments/reports/x3_report.md (<= 25 lines), updated after each run:
dataset | input norm | M | val acc | test acc | lambda (edge flag) | time | primal G MiB fp32.
Max 16 threads.
