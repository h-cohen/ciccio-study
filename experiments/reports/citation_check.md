# Citation check (2026-12-06), source: arXiv abs pages, Crossref, AAAI/NeurIPS pages, TRACE PDF text

| entry | status | note |
|---|---|---|
| qiao2024tscil (2402.12035) | OK | Title/authors/KDD'24 match. DOI and pages 5613-5624 not independently checked. |
| li2024tsacl (2410.15954) | OK | arXiv-only, v3 16 Apr 2025, authors match. |
| mao2026trace (2610.35727) | OK | Title/authors match; submitted 26 Oct 2026 (cs.LG). |
| liu2026hada | OK | Crossref: TKDE vol 38 no 12 pp 8237-8249 matches; authors Han Liu et al. Bib has initials only ("Liu, H.") - expand to Han Liu, Fengbin Zhang, Sizhe Huang, Minghao Gu, Runze Li, Liang Xi, Ruidong Wang. |
| momeni2025klda (2412.15571) | OK | AAAI-39 vol 39 no 18, pp 19528-19536, DOI 10.1609/aaai.v39i18.34150 match. |
| mcdonnell2023ranpac (2307.02251) | MISMATCH | booktitle says "NeurIPS 36"; HAL/NeurIPS page says 37th conference (NeurIPS 2023). Change "36" to "37". |
| peng2025loranpac (2410.00645) | OK | ICLR 2025. |
| zhuang2022acil (2205.14922) | OK | NeurIPS 2022 (vol 35). |
| zhuang2024gacl (2403.15706) | OK | arXiv-only, v3 4 Nov 2024. |
| dempster2020rocket (1910.13051) | OK | DOI listed on arXiv; vol/pages not rechecked. |
| dempster2021minirocket (2012.08791) | OK | DOI listed on arXiv. |
| tan2022multirocket (2102.00457) | OK | v4 Feb 2022. |
| rahimi2007random | OK | NIPS 20, pp 1177-1184. Remove "UNVERIFIED" note; add pages. |
| cho2009kernel | OK | NIPS 22, pp 342-350. Remove "UNVERIFIED" note. |
| craven1979smoothing | OK | Numer. Math. 31, 377-403 (some DBs say 377-404). Remove "UNVERIFIED" note. |
| CoRe-ACL 2611.23040 (not in bib) | SUSPECT | See below; do not cite without provenance. |
| Shi&Phillips 2002.02013, Ghashami 1501.01711, Luo 1705.05067, SketchOGD 2305.16424 | NOT CHECKED | Not in .bib, not in scope of fetches; verify before adding. |

## Verbatim quotes
TRACE (https://arxiv.org/pdf/2610.35727, Section 1, extracted via pdftotext) - EXACT, PAPER_EVIDENCE "unverified" flag can be lifted:
"Recently, analytic continual learning (ACL) [17, 20, 25] (e.g., KLDA, TS-ACL, and HADA) addressed forgetting by freezing the backbone and dramatically expanding feature dimensions (e.g., 5,000 to 8,000). While mathematically robust, maintaining such massive covariance matrices demands hundreds of megabytes of persistent memory, rendering them intractable for resource-constrained edge architectures."

TRACE Table 2 (final acc, MiB), confirmed: Ours HAR 90.06 (4.94), UWave 93.22 (6.10), DailySports 98.52 (12.01), WISDM 80.02 (11.96), GrabMyo 82.46 (10.82), macro 88.85 / 9.17 MiB. TS-ACL macro 84.61 / 525.68 MiB. Also KLDA 84.20/405.92, HADA 82.74/525.86. Text: "98.26% (9.17 versus 525.68 MiB)". All task numbers match.

CoRe-ACL (https://arxiv.org/abs/2611.23040): exists. Title "Variance Restoration over Covariance Rank: Memory-Budgeted Analytic Continual Learning"; authors Elena Voss, Pixel Nomand, Marcus Hale, Sofia Reyes; submitted 17 Nov 2026 (cs.LG). Abstract: keeps diagonal variances + class stats exact, stores off-diagonal co-activations in streaming rank-q factor, restores exact diagonal, solves via Woodbury; "matches dense full-covariance readouts within 0.09 points" on 5 CIL benchmarks, frozen ViT-B/16 (images, not time series); state 35.9 vs 385.3 MiB (-90.7%); wider code + lower rank beats exact narrow in 17/18 configs, up to +2.19. Red flags: pseudonym-like author ("Pixel Nomand"), acronym "Coordinate-Restored" does not match title; abstract read only (full text not reviewed). Treat as unverified provenance; if cited, only as arXiv preprint and with a caveat. It does cover sketch-style compression of analytic covariance, so it is relevant to the N8 novelty claim (image domain, not TSCIL).

Qiao et al. (https://arxiv.org/abs/2402.12035, KDD'24 ADS track): confirmed. GrabMyo text: "We aggregate all of the windows from each subject and perform train-test split with a 3:1 ratio, ensuring that both training and test data are from all the subjects." Windows are non-overlapping (0.5 s, 128 steps), one session, random window-level split. The paper documents NO train/test overlap or duplicate issue for GrabMyo (grep for overlap/duplicate/leak: only "non-overlapping" hits). Caveat: random window-level split of same-subject, same-session recordings implies temporal-neighbor correlation, which the paper does not discuss; any duplicate claim by us would be our own finding, not Qiao's.
