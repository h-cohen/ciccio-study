# Literature report — 2026-11-25
Coverage: arXiv API (title/abstract metadata), Crossref, direct arXiv paper fetches. Semantic Scholar API rate-limited (HTTP 429), DBLP/Google Scholar bot-blocked, built-in web search unavailable — noted as a coverage caveat. Cross-checked against TRACE's own related-work survey (Oct 2026, arXiv 2610.35727).

## 1. Novelty check: MiniRocket/ROCKET + closed-form or ridge head in class-incremental time-series learning

- 'MiniRocket class-incremental': arXiv metadata search "MiniRocket"+"incremental" = 0 hits; "MiniRocket"+"continual" = 2 hits:
  - "Continuous Online Fault Detection for Mobile Robots via Adaptive Edge Models" (arXiv 2609.29194, 2026): MiniRocket student + RLS online adaptation for anomaly detection. Not class-incremental classification, no ridge/ACIL head, not on TSCIL benchmark.
  - "Exploring Hierarchical Classification Performance for Time Series Data..." (arXiv 2402.05275, 2024): flat/hierarchical TSC with MiniRocket features. Not continual learning.
- 'ROCKET continual learning': "ROCKET"+"class-incremental" = 0, "ROCKET"+"continual learning" = 0 arXiv metadata hits. Adjacent non-CIL ROCKET work: DROCKS (arXiv 2504.17617, 2025, decentralized FL), S-Rocket (arXiv 2203.03445, 2022, kernel selection). Neither is CIL.
- 'random convolutional kernels continual learning time series': 0 arXiv metadata hits.
- 'analytic continual learning ROCKET': 0 hits combining both. Analytic/closed-form CL line: ACIL (NeurIPS 2022, arXiv 2205.14922) and GACL (arXiv 2403.15706) — vision, ridge-style recursive least squares, no ROCKET features. RanPAC (NeurIPS 2023, arXiv 2307.02251) and LoRanPAC (ICLR 2025, arXiv 2410.00645) — random-projection/ridge CL over pre-trained ViTs, images only, no ROCKET, no TSCIL.
- TSCIL landscape (ti:"class-incremental"+abs:"time series", arXiv): Qiao et al. benchmark (arXiv 2402.12035, KDD 2024); TS-ACL (arXiv 2410.15954): closed-form ACL on the 5 TSCIL datasets, but frozen CNN/pre-trained features, NOT ROCKET kernels; AnchorInv (arXiv 2412.13714, AAAI 2025); PTMs-TSCIL (arXiv 2503.07153, 2025); TRACE (arXiv 2610.35727, 2026): frozen CNN + per-class AEs, not ROCKET; TypiCore (arXiv 2607.17632, 2026, active CIL); García-Santaclara et al. (arXiv 2606.03292, 2026, rehearsal, statistical+deep features); HADA (IEEE TKDE 38(12):8237–8249, 2026): analytic TSCIL, non-ROCKET features; KLDA (AAAI 2025, arXiv 2412.15571): RBF+random-Fourier kernel LDA CIL, vision/text originally; evaluated on TSCIL only as a baseline inside TRACE's tables.
- Verdict: no found paper evaluates MiniRocket/ROCKET random convolutional features with a closed-form/ridge analytic head in class-incremental time-series learning, and none does so on the TSCIL benchmark of Qiao et al. (KDD 2024). TRACE's survey (latest, Oct 2026) lists no such work either.
PRIOR_WORK_ON_TSCIL: no

## 2. TRACE verification (arXiv 2610.35727v1, submitted 26 Oct 2026; Mao, Zhang, Ye, Peng, Shi, Tang, Wang, Dou, Dong, Yu; ZJU/NTU/Ant Group)

Paper found and fetched (abs + full HTML v1). Table 2 (final test accuracy after all tasks, mean over 5 class orders x 5 seeds = 25 runs):

- TRACE: HAR 90.06±1.10, UWave 93.22±0.58, DailySports 98.52±0.26, WISDM 80.02±2.34, GrabMyo 82.46±0.90; 5-dataset mean 88.85 (Figure 1: 88.8538). Memory: 4.94/6.10/12.01/11.96/10.82 MiB, mean 9.17 MiB. -> matches claims (90.06, 93.22, 98.52, 80.02, 82.46, 88.85, ~9 MiB).
- TS-ACL: 89.81, 93.83, 97.41, 80.22, 61.80; mean 84.61. Memory: 525.23/525.34/526.00/525.95/525.86 MiB, mean 525.68. -> matches claims (~525 MiB).
- Offline (joint): 92.06±1.30, 95.02±0.93, 98.50±0.52, 85.83±2.37, 87.73±1.61; mean 91.83. -> matches.
- N=0 never-trained frozen CNN + per-class AEs (Table 4): HAR 89.55±0.70, UWave 92.79±0.59, DailySports 98.69±0.21, GrabMyo 73.82±0.58. -> matches all four claimed values. (Table 4 reports no WISDM column; claim also omits WISDM.)
- Discrepancies vs claimed values: NONE. Every claimed number matches the paper exactly.

Protocol (Section 4.1 + Table 1):
- Datasets: HAR (6 classes), UWave (8), DailySports (18), WISDM (18), GrabMyo (16); 2 new classes per task, all classes streamed -> tasks per dataset: 3, 4, 9, 9, 8. NOTE: original TSCIL benchmark had 3, 4, 6, 6, 5 tasks; TRACE streams ALL classes, so DailySports/WISDM/GrabMyo task horizons differ from the original benchmark splits.
- 5 class orders x 5 seeds = 25 runs per dataset; results averaged over seeds within an order; 95% CI over the 5 order-level means (t, df=4).
- Per-class dev split: 80% train / 10% early-stopping / 10% validation; hyperparameters tuned on dev data and frozen; validation merged back into training for final fitting; official test sets used only for evaluation.
- Uses the Qiao et al. (KDD 2024) unified framework and its per-dataset input normalization (LayerNorm HAR/DailySports/GrabMyo, InstanceNorm UWave, identity WISDM), standard 4-block 1D CNN backbone.
- CI/forgetting metric: NOT reported. Paper reports final accuracy + retained memory only; forgetting is shown only qualitatively via per-class accuracy change (e.g., GrabMyo old-class decline 7.17 pp for TRACE vs 95.73 pp for GR). No CI/forgetting numeric metric as in the TSCIL benchmark paper.

## 3. BibTeX verification (written to paper/refs.bib; all VERIFIED, none invented)

- Qiao et al., KDD 2024, "Class-incremental Learning for Time Series: Benchmark and Evaluation" — VERIFIED: https://arxiv.org/abs/2402.12035 , DOI 10.1145/3637528.3671581 (Crossref; KDD '24, pp. 5613–5624).
- TS-ACL, arXiv 2410.15954, "TS-ACL: Closed-Form Solution for Time Series-oriented Continual Learning" — VERIFIED: https://arxiv.org/abs/2410.15954 (v3, Apr 2025; Li, Fan, Lai, Lv, Xu, Tang, Liu, Song, Yue, Liu, Zhuang).
- TRACE, arXiv 2610.35727 — VERIFIED: https://arxiv.org/abs/2610.35727 .
- HADA, "HADA: Heteroscedastic-Aware Analytical Dynamic Adaptation for Time Series Class-Incremental Learning", IEEE TKDE 38(12):8237–8249, 2026 — VERIFIED: https://doi.org/10.1109/TKDE.2026.3730166 (DOI resolved with full citation; author first names only initials available).
- KLDA, Momeni, Mazumder, Liu, "Continual Learning Using a Kernel-Based Method Over Foundation Models", AAAI 2025, 39:19528–19536 — VERIFIED: https://arxiv.org/abs/2412.15571 , DOI 10.1609/aaai.v39i18.34150 (Crossref).
- RanPAC, McDonnell et al., NeurIPS 2023 — VERIFIED: https://arxiv.org/abs/2307.02251 .
- LoRanPAC, Peng, Elenter, Agterberg, Ribeiro, Vidal, ICLR 2025 — VERIFIED: https://arxiv.org/abs/2410.00645 (arXiv comment: "accepted to ICLR 2025").
- ACIL, Zhuang et al., NeurIPS 2022 — VERIFIED: https://arxiv.org/abs/2205.14922 ("ACIL: Analytic Class-Incremental Learning with Absolute Memorization and Privacy Protection").
- GACL, Zhuang et al. — VERIFIED: https://arxiv.org/abs/2403.15706 ("GACL: Exemplar-Free Generalized Analytic Continual Learning", 2024; no published venue listed on arXiv, cited as preprint).
- ROCKET, Dempster, Petitjean, Webb, DMKD 34(5):1454–1495, 2020 — VERIFIED: https://arxiv.org/abs/1910.13051 , DOI 10.1007/s10618-020-00701-z.
- MiniRocket, Dempster, Schmidt, Webb, KDD '21, pp. 248–257 — VERIFIED: https://arxiv.org/abs/2012.08791 , DOI 10.1145/3447548.3467231 (Crossref).
- MultiRocket, Tan, Dempster, Bergmeir, Webb, DMKD 36(5):1623–1646, 2022 — VERIFIED: https://arxiv.org/abs/2102.00457 , DOI 10.1007/s10618-022-00844-1 (Crossref; NB: arXiv id is 2102.00457, not 2102.00422).
- NOT_FOUND: none of the 12 entries.
