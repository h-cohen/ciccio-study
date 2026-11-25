# Research log — N1 fast-signal check

- 2026-11-25: PREREG.md committed before any experiment. Commit hash: b71f530.
- Novelty check (experiments/reports/lit_report.md): no paper found evaluating MiniRocket/ROCKET + closed-form head on TSCIL (PRIOR_WORK_ON_TSCIL: no). Coverage caveat: Semantic Scholar rate-limited, Google Scholar bot-blocked; arXiv + Crossref used. Nearest: arXiv 2609.29194 (MiniRocket + RLS, anomaly detection, not CIL).
- TRACE (arXiv 2610.35727v1) Table 2 / Table 4 numbers verified: all brief values match exactly. No discrepancy.
- Protocol note 1: TRACE merges the validation 10% back into training for final fitting. Our PREREG fits the head on the 80% fit split only (stricter, less data). Kept as primary; deviation logged here.
- Protocol note 2: TSCIL "input normalization" is per-sample (LayerNorm HAR/DailySports/GrabMyo, InstanceNorm UWave, identity WISDM). We apply the same per-sample normalization (non-affine) to inputs before MiniRocket.
- refs.bib: all 12 references verified (paper/refs.bib).
- Sanity anchor: TSCIL Offline CNN UWave (BN, IN, 5 runs, CPU) = 96.42 +- 0.81 vs paper 96.6 +- 0.7 -> REPRODUCED (experiments/reports/anchor_report.md). Data pipeline matches benchmark.
- Impl done (experiments/reports/impl_report.md): 40 tests pass, 15 dry-runs pass. Timing C1 o0 s0: UWave 94.87, HAR 95.44, GrabMyo 57.31 (LR/LDA on same features 52-60 -> feature-limited, not head bug). Selected lambda = 1e4 = grid max on UWave and GrabMyo; prereg grid kept fixed for the decision. Memory d=9996: 381.7 MiB fp32 / 763.3 MiB fp64.
