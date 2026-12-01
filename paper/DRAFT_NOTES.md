# Draft notes (paper/)

Method name: RKF (Random-Kernel Fusion); alternative MiraF-style name "MiRaF" in a comment in main.tex. Draft compiles (12 pages, pdflatex, no pgfplots/hyperref available; figures are stubs).
Obsolete, not \input: tab_n4.tex, tab_drift.tex.

## [NEEDS INPUT]
1. N5 memory curve (sec_memory.tex, subsection + Fig. memcurve stub) - M in {2.5k,5k,10k,20k}.
2. GrabMyo subject-overlap primary source (sec_limitations.tex). Internal source: experiments/ATTEMPTS.md sec.1 data facts.
3. Figure stubs: overview diagram (sec_method), w-sensitivity plot (sec_ablation; data in tab_wsens.tex).
4. Unspecified details written generically (verify against code/spec before submission): EMG feature definition, lift weight variance, ridge-lambda grid (not stated), MiniRocket 10k kernels for G (from n6/n7 reports), dataset table (Dev/Test N) copied from the old skeleton, unverified against data_report.md.

## UNVERIFIED citations (note field in refs.bib)
- rahimi2007random, cho2009kernel, craven1979smoothing: written from memory, no DOIs/URLs.
- Carried over, verified 2026-11-25 per old bib header: qiao2024tscil, li2024tsacl, mao2026trace, liu2026hada, momeni2025klda, mcdonnell2023ranpac, peng2025loranpac, zhuang2022acil, zhuang2024gacl, dempster2020rocket, dempster2021minirocket, tan2022multirocket. PAPER_EVIDENCE.md still lists RanPAC/LoRanPAC/ACIL/GACL/KLDA/HADA as [NEEDS INPUT]-unverified; treat as to be re-checked.

## Source inconsistencies
- Memory: run records report branch-R 6103.8 MiB (full square fp32); paper uses packed triangle 3052 MiB per D22/task brief. 6103.8 = 2x3052 (verified: 40001^2*4 B = 6104 MiB; packed 3052 MiB).
- PREREG_N4/n4_report: w "chosen on task-0 VAL"; paper states only "fixed hyperparameter 0.75" per D10 ruling. All 125 runs froze 0.75 by tie-break.
- n4_report open item: branch-R task-0 VAL near chance (undiagnosed); not in paper.
- n4_report: 16 x26 pre-prereg runs (o1-4 s0) influence on R3 choice is [NEEDS INPUT] in the report; PAPER_EVIDENCE says closed by user (D10). Paper mentions only the 5 reused o0s0 runs.
- sec_setup claims 8 of 125 runs on CPU (n4_report run notes) - kept as compute note.

## Number -> source map
| Number(s) | Location in paper | Source |
|---|---|---|
| R3 A_T mean/SD/CI per dataset, 5-mean 93.40 [93.07,93.73] SD 0.26, deltas | tab_main, abstract, results | n4_report.md "Per dataset", "Five-dataset mean" |
| TRACE 90.06/93.22/98.52/80.02/82.46, mean 88.85; TS-ACL 89.81/93.83/97.41/80.22/61.80, mean 84.61 | tab_main, sec_setup | experiments/ATTEMPTS.md sec.2 (verified vs TRACE Tab 2/4); verify_tsacl_trace.md (84.61 mean) |
| avg inc, forgetting, time | tab_incr, sec_setup | n4_report.md "incremental metrics, memory, runtime" |
| time 2.1-8.1 min, 4.3 h (15601 s), 124-488 s means, 8/125 CPU | sec_setup, limitations | n4_report.md same section + Run notes |
| 24-run mean 93.39, <=0.03 change | sec_setup, results | n4_report.md "Robustness" |
| seeds 1-4: 93.37 [93.03,93.71] | results | n4_posthoc.md section C |
| branch-only G/R/R3 table, 90.77, 84.45, -1.05, -0.62, 6.4 pt | tab_branch, results | n4_report.md "Supplementary", n4_posthoc.md A (w=0,1) |
| K=1 row, 88.28 [87.89,88.67], G-only 73.43 | tab_ablation, ablation | n6_report.md per-dataset + 5-mean |
| Input ablations 92.93/93.13/93.02 + CIs, per-dataset | tab_ablation, ablation | n7_report.md per-dataset (AB/A/B) + 5-mean |
| Rank fusion 86.49, per-dataset, -6.91, -16.68, -11.23 | tab_ablation, ablation | n4_posthoc.md section B |
| w table, >=92.93 on [0.50,0.80], peak 93.44 @0.70, GrabMyo argmax 0.85 | tab_wsens, ablation | n4_posthoc.md section A |
| Memory 3052 MiB packed (= (M+1)(M+2)/2 x 4 B), lift 3148 MiB, G 1.4-9.5 MiB | sec_memory, tab_memory | PAPER_EVIDENCE.md memory rows/boundaries (D22); n4_report.md MiB G |
| TRACE ~9 MiB (9.17), TS-ACL ~525 MiB | sec_setup, memory | verify_tsacl_trace.md sec.3 |
| ~300x TRACE, ~6x TS-ACL | sec_memory | derived: 3052/9.17=333, 3052/525=5.8 |
| Protocol (orders, splits, tasks 3/4/9/9/8) | sec_setup | PREREG_N4.md; ATTEMPTS.md |
| Dataset table | sec_setup | old skeleton sec_setup.tex (unchanged) |
| ~37 GB RAM per GrabMyo run | limitations | CLAUDE.md compute note |
