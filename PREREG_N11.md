# Pre-registration N11: main-width (M=18,500) re-analysis of w-sensitivity, branch-G ablations and per-class head diagnostic

Written 2026-12-09 before any N11 analysis, after a reviewer-style critique (ablations and w-sensitivity existed only at
M=40,000). User-authorized. Descriptive analyses on the existing N10 runs; no change to the main method or to w=0.75.

## Inputs (reused, not re-run)
`results/raw_n10/m18500/<dataset>_o<o>_s<s>/scores.npz` (125 runs, per-task test scores of branch G `G_t*` and branch R
`R_t*`, labels). Branch R is independent of branch G, so R scores are reused for every N11 arm (same argument as N6/N7).

## N11a: fusion-weight sensitivity at M=18,500
Re-fuse the stored final-task scores with w in {0, 0.05, ..., 1.0} using the paper's z-score rule. Report per-dataset and
5-dataset mean A_T (25 runs per dataset, 95% CI as in the paper). Sanity: w=0.75 must reproduce the N10 A_T per run
(|diff| <= 0.01 pt). The paper's w stays 0.75 whatever the curve shows. Reported whatever the outcome.

## N11b: branch-G ablations at M=18,500
Arms (everything else identical to N10, R scores reused, w=0.75): K=1 (one full-covariance Gaussian per class);
G inputs: no whitening, x_w only, raw x only (as in N7); rank fusion (re-fusion of stored scores).
Alignment check before any arm: recomputing branch G with the main settings (K=32, full input stack) on one run per
dataset must reproduce the stored `G_t*` scores and N10 A_T (|diff| <= 0.01 pt). If the check fails, stop and report.
125 runs per arm (rank fusion: re-fusion only). Report per dataset, 5-dataset mean, 95% CI (t, df=4 over order means),
and the paired difference to the full method. Verdict language: an ablation "hurts" a dataset if the paired mean difference
is negative with the 95% CI of the paired order-level differences excluding 0; otherwise "no detectable effect".

## N11c: per-class head diagnostic ("when each head fails")
From the stored final-task scores of the 125 N10 runs: per-class final accuracy of G-only (w=1), R-only (w=0) and fused
(w=0.75), averaged over the 25 runs of a dataset (class identity = original label); list for each dataset the classes where
G beats R by >= 5 pt, where R beats G by >= 5 pt, and where fused is below the better head by >= 2 pt. Output: a table in
`experiments/reports/n11_report.md` and a figure `paper/fig_perclass.pdf` (per-class accuracy, G vs R vs fused, one panel per
dataset). No decision rule; descriptive.

## Test-data note
All N11 analyses use the official test scores of already-completed N10 runs and are reported as analyses of the method, not
as selection of any parameter.

## Stop rule / budget
CPU only for N11a/c (seconds). N11b recomputes branch G (<= 125 runs x 4 arms; G is cheap, GrabMyo largest). Stop and report if
the alignment check fails or an arm fails twice.
