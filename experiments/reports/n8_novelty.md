# N8 novelty check: FD/RFD sketch of analytic-CIL Gram state (2026-12-01)
Sources fetched: arXiv abs/pdf/html. Fetch tool summarizes; PDFs for RFD, Shi-Phillips, LoRanPAC, 2611.23040 were read as text locally.

## 1. TRACE (arXiv 2610.35727; Mao, Zhang, Ye, Peng, Shi, Tang, Wang, Dou, Dong, Yu)
Title: "TRACE: Memory-Efficient Time Series Class-Incremental Learning via Temporal-Spectral Reconstruction".
- Intro: "maintaining such massive covariance matrices demands hundreds of megabytes of persistent memory"
- Related work: "high-dimensional analytical heads incur dense-matrix storage costs"
- Sec 4.2: analytical methods (KLDA, TS-ACL) "can introduce substantial retained memory overhead, exceeding 400 MiB for some evaluated configurations"
- Abstract: "reducing mean retained memory by approximately 98.26% compared with TS-ACL, the strongest evaluated analytical baseline"; 9.17 vs 525.68 MiB (Table 2; per-dataset 525.2-526.0).
- Quotes are fetch-tool fragments, not checked against raw PDF text. UNVERIFIED verbatim to the character. TRACE never mentions sketching/low-rank of the Gram; the critique is stated but not answered by a compressed analytic baseline.
- TS-ACL: arXiv 2410.15954 (Fan/Li et al.; v3 "TS-ACL: Closed-Form Solution for Time Series-oriented Continual Learning", 2025).

## 2. Prior compression of the autocorrelation/Gram in analytic CL
- LoRanPAC (Peng et al., ICLR 2025, arXiv 2410.00645). Compresses: incremental truncated SVD of random-ReLU lifted features; stores J_t=YH^T, U~, Sigma~ (rank k_t), not H H^T. Quote: "O(2Ec_t + Ek_t + k_t^2) memory". Bounds: Thm 1 (training MSE) and Thm 2 (test error), both in terms of truncated-eigenvalue ratio gamma_t and accumulated error a_t, NOT a weight-error bound of the (Delta/lambda)||w|| type. Exemplar-free: implied (summary statistics only), not claimed explicitly. It is the closest "low-rank random-feature analytic CL with theory".
- RanPAC (McDonnell et al., NeurIPS 2023, arXiv 2307.02251): keeps full G and C (uncompressed).
- CoRe-ACL, "Variance Restoration over Covariance Rank: Memory-Budgeted Analytic Continual Learning", arXiv 2611.23040 (Nov 2026; authors Voss, Nomand, Hale, Reyes; provenance/venue UNVERIFIED, names look pseudonymous). Compresses: rank-q streaming factor + exact diagonal, Woodbury solve; reports -90.7% persistent state, within 0.09 pt of dense, frozen ViT-B/16. Its related work and tables already list FD and RFD as baselines ("Frequent Directions (FD)", "Robust FD (RFD)") and cite Shi-Phillips for "streaming ridge sketches bound regression suboptimality". Abstract/visible text: no weight-error bound for CoRe-ACL; exemplar-free yes ("exemplar-free class-incremental learning"). Pre-empts "FD/RFD on analytic CIL memory" as an idea (images, not time series).
- SPARCL (arXiv 2608.21307, Aug 2026; v2 withdrawn): core/residual split of autocorrelation; no approximation bound; abstract only read.
- Related, not Gram-ridge CIL: SketchOGD (arXiv 2305.16424, FD-like sketch of gradients for OGD); Sketchy (NeurIPS 2023, arXiv 2302.03764, FD preconditioners); Continual learning via online leverage score sampling (arXiv 1908.00355). No Nystrom/randomized-SVD analytic-CIL paper found (search only; not exhaustive).

## 3. FD / RFD / ridge statements (confirmed from PDF text)
- Ghashami, Liberty, Phillips, Woodruff, "Frequent Directions: Simple and Deterministic Matrix Sketching", SIAM J. Comput. 2016, arXiv 1501.01711. Abstract: "||A^TA - B^TB||_2 <= ||A - A_k||_F^2/(l-k), for any k < l". Also A^TA - B^TB is PSD (RFD paper Lemma 4).
- Luo, Chen, Zhang, Li, Zhang, "Robust Frequent Directions with Application in Online Learning", JMLR 20(45):1-41, 2019, arXiv 1705.05067. Thm 3: "||A^TA - (B^TB + alpha I)||_2 <= (1/(2(m-k))) ||A - [A]_k||_F^2" (half the FD bound; alpha accumulates half the shrinkage deltas). Thm 4: kappa(B^TB+alpha I) <= kappa(FD) and <= kappa(M) for M=A^TA+alpha0 I. Thm 5: regret bound for RFD-SON. No ridge-weight bound there.
- Shi & Phillips, "A Deterministic Streaming Sketch for Ridge Regression", AISTATS 2021, arXiv 2002.02013. Lemma 1 (verbatim): "||x^_gamma - x_gamma|| <= (||A^TA - C^TC||_2 / (lambda_min(C^TC)+gamma)) ||x_gamma||". Thm 4 (FD) and Thm 5 (RFD variant): if l >= ||A-A_k||_F^2/(gamma eps) + k (RFD: with 2 gamma eps) then "||x^_gamma - x_gamma|| <= eps ||x_gamma||". Also: "|<x^_gamma,a'> - <x_gamma,a'>| <= eps ||x_gamma|| ||a'||" for any a', and bounds on ||A'x^-A'x|| for matrices A'.
=> The bound ||w^-w|| <= (Delta/lambda)||w|| with Delta = the FD/RFD covariance error is already Lemma 1 (with lambda_min>=0 dropped) plus the FD/RFD theorem. Only difference: they bound with a priori Delta (from ||A-A_k||_F^2, needs data) or the sketch's own shrinkage; the a-posteriori Delta from retained state (sum of shrinkage values) is implicit in FD's proof (sum of sigma_m^2 deltas, RFD Appendix D) but not stated as a computable certificate there. Multi-output C=Phi^TY (matrix W) is a column-wise extension; trivial.

## 4. Certified prediction agreement
No paper found that gives a margin-based "prediction unchanged" certificate from an FD sketch. But Shi-Phillips already give the per-sample score error |<x^,a>-<x,a>| <= eps||x||||a||; a class-argmax-unchanged condition (margin > 2 eps ||W||_op ||a|| style) is a direct two-line corollary. Searches (margin + sketch + ridge) returned only poisoning/robust-certification and Wang-Gittens-Mahoney sketched RR (objective error, not predictions). Absence of evidence only; UNVERIFIED as complete.

## 5. Verdict
(a) FD/RFD sketch of analytic-CIL memory: NOT novel in principle. CoRe-ACL (2611.23040) already benchmarks FD and RFD for analytic CL memory budgets (vision); LoRanPAC already low-ranks it. Novel only as time-series/TRACE-protocol instantiation with 40k random ReLU features.
(b) Bound (Delta/lambda)||w||: NOT novel; it is Shi-Phillips Lemma 1 / Thm 4-5 (AISTATS 2021). Cite as theirs; ours is an adaptation to C=Phi^TY multi-output and to continual task order (FD mergeability/streaming is inherent).
(c) Certified-agreement rate: plausibly new as a named, retained-state-computable metric; the math is a corollary of Shi-Phillips' per-point bound. Frame as a diagnostic, not a theorem.
Reviewer will cite: Shi-Phillips 2021, Luo et al. 2019, Ghashami 2016, LoRanPAC (ICLR 2025), CoRe-ACL 2611.23040, SketchOGD. Honest claim: first accuracy-vs-memory study of FD/RFD-sketched analytic head for time-series CIL + certified-agreement diagnostic.
