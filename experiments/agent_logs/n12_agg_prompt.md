Objective: aggregate N12 (M=5,000, 125 runs in results/raw_n12/m5000/*/metrics.json) and the N11c per-class diagnostic.
Read PREREG_N12.md and PREREG_N11.md (decision rules), experiments/specs/n11_n12.md, experiments/reports/n11_perclass.md.
Tasks:
1. Write experiments/reports/n12_report.md: per-dataset mean A_T, SD, 95% CI (t df=4 over 5 order-level means), five-dataset mean + CI, paired comparison to TRACE per dataset (TRACE HAR 90.06, UWave 93.22, DailySports 98.52, WISDM 80.02, GrabMyo 82.46, mean 88.85), retained MiB (state exactly), each PREREG_N12 decision rule evaluated with PASS/FAIL. Report outcomes faithfully, including losses (WISDM expected LOSS, band risk on HAR/DailySports).
2. Check n11_perclass.md is complete for GrabMyo and WISDM; if the per-class figure paper/fig_perclass.pdf exists, state what it shows (G-only vs R-only per-class accuracy, which head wins on which classes). If anything is missing, produce it using existing scripts/n11_analysis.py only.
3. Check results.jsonl has one line per N12 run (125) and per N11b arm run; report counts only.
Allowed files: experiments/reports/*, scripts/n11_analysis.py (read/run), paper/fig_perclass.*. Forbidden: src/, other scripts edits, paper/*.tex, results/raw_n10.
Report (<=20 lines): key numbers, rule outcomes, gaps.
