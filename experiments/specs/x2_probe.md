# Spec x2_probe — fast-signal probes to close the WISDM / GrabMyo gap (EXPLORATORY)

Not part of the pre-registered decision. Goal set by the user: find a rocket-style, analytic
(exact closed-form, recursively updatable) method that is competitive on WISDM and GrabMyo
(TRACE 80.02 / 82.46; Offline CNN 85.83 / 87.73).

## Protocol (fast signal)
Same as x1_offline: offline joint fit on all fit data (closed-form heads are order-invariant, so this
equals the end state of an exact recursive update up to the standardization statistics), lambda on val,
standard + extended grid logspace(-3, 7, 21), report test accuracy. Seed 0 only. WISDM and GrabMyo.
Reuse src/x1_offline.py; new code in src/x2_probe.py, tests/test_x2.py. Do not modify other src files.
Max 8 threads.

## Probes (each vs the baseline P0 = x1 F1: MiniRocket 10k on TSCIL-normalized input)
- P1 RanPAC-style nonlinear lift: standardized MiniRocket features -> fixed random Gaussian matrix
  R (d x M, entries N(0, 1/d), seeded) -> ReLU -> ridge. M in {10000, 20000}; if d' > 25k use the dual form.
- P2 Derivative channels: MiniRocket on concat of [x, first difference of x (pad 1)] along channels.
- P3 Input normalization variants: (a) identity (no per-sample norm); (b) per-channel z-score with
  statistics from all fit data.
- P4 GrabMyo only, EMG envelopes: add channels |x| and a moving-average (window 8) of |x|, MiniRocket on
  [x, |x|, env]. Apply on WISDM too as a check.
- P5 Bigger bank: MiniRocket with 30k kernels (d ~ 30k) using the dual (n x n) solve if cheaper.
- P6 Best two of P1-P5 combined (implementer picks by val accuracy only, never test).

## Output
results/raw_x2/<dataset>_<probe>_s0/metrics.json; experiments/reports/x2_report.md (<= 30 lines):
table dataset | probe | d | val acc | test acc | lambda | time; mark grid-edge lambdas.
Order of execution: P1, P3, P4, P2, P5, P6 (cheapest signal first); write the report incrementally after
each probe so partial results are readable.
