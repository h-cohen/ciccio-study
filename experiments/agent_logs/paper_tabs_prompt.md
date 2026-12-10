Objective: regenerate paper table/figure files at M=18,500 from existing reports. NO new experiments, no changes to src/.
Sources: experiments/reports/n11_ablation.md, n11_wsens.md/.csv, n12_report.md, n11_perclass.md, results/raw_n10/m18500 (full-method per-dataset means).
Write (paper/ only; keep the existing LaTeX tabular style, \method macro, same column layout as the current files):
1. paper/tab_ablation.tex: rows Full (M=18,500: HAR 95.78, UWave 97.87, DSports 99.50, WISDM 81.37, GrabMyo 90.49, mean 93.00 [92.73, 93.27]), K=1, raw x only, no whitening, x_w only, rank fusion (now WITH 5-mean CI), TRACE row. Per-dataset mean A_T + 5-mean [95% CI] from n11_ablation.md. Update the source comment line.
2. paper/tab_wsens.tex: w sensitivity at M=18,500 from n11_wsens.md (all 21 w values, bold w=0.75 row, same format).
3. paper/fig_wsens.png: regenerate the w-sensitivity figure (same layout as current) with the 18.5k data; use or adapt the existing plotting script in scripts/ (find it with ls scripts | grep -i wsens; edit/copy it into scripts/make_fig_wsens_18500.py if needed).
4. paper/tab_lowmem.tex: tabular for N12 (M=5,000, 125 runs): rows = datasets + 5-mean; columns: M=5,000 mean A_T [95% CI], retained MiB (exact, per dataset), TRACE, TS-ACL if per dataset available (else only TRACE), paired delta vs TRACE.
5. paper/fig_perclass.pdf: check it is legible at figure* width 0.9\textwidth, fonts >= 7pt; if not, regenerate via scripts/n11_analysis.py options only.
6. Then build the paper with the existing TeX environment used earlier (TEXINPUTS=/tmp/opencode/deps2027: TEXMFHOME=/tmp/opencode/texmf; see experiments/agent_logs/icml_build*.log for the exact command) ONLY to confirm the four tables compile (the main.tex edits are mine; a build error from missing refs is fine). Report any overfull boxes in the new tables.
Forbidden: paper/*.tex other than tab_*.tex, refs.bib, src/, results/raw_*. Stage nothing, commit nothing.
Report (<=15 lines): files written, any number you could not source.
