# Research brief

## Problem and motivation
Time-series class-incremental learning (TSCIL): classes arrive 2 per task; after each task the model classifies all
seen classes without task identity and without storing past samples (exemplar-free). Current SOTA (TRACE, TS-ACL)
train a CNN feature extractor on the first task(s). Random-kernel transforms (ROCKET family) need no training and
closed-form heads (exact recursive ridge, per-class density models) cannot forget. Question: is a fully
training-free pipeline competitive?

## Research gap / related work to verify
- Novelty check 2026-11-25 (`experiments/reports/lit_report.md`): no paper found evaluating ROCKET/MiniRocket +
  closed-form head on TSCIL. Coverage caveat: Semantic Scholar rate-limited, Google Scholar blocked; arXiv + Crossref
  only. Nearest: arXiv 2609.29194 (MiniRocket + RLS, anomaly detection, not CIL). Re-check before submission.
- TS-ACL and TRACE verified NOT ROCKET-based (`experiments/reports/verify_tsacl_trace.md`). Our ridge head is
  TS-ACL/RanPAC-style (random ReLU lift + recursive ridge); novelty must come from the training-free backbone,
  per-task GCV lambda, bias-free whitened pooling + per-class GMM, and the dual-head fusion.

## Research question
Can training-free, exemplar-free random-kernel features with closed-form, forgetting-free heads match or beat TRACE
(88.85 five-dataset mean) on the TSCIL benchmark under TRACE's protocol?

## Hypotheses
- H1 (N1, tested, rejected for plain MiniRocket + ridge): 5-dataset mean > 84.61 (TS-ACL). Result 82.27 -> STOP.
- H2 (N2, confirmed on GrabMyo): whitened bias-free MiniRocket MPV0 + per-class full-cov GMM beats TRACE on GrabMyo.
- H3 (N3, confirmed on WISDM): task-0 MiniRocket PPV+MPV + 40k ReLU lift + exact recursive ridge with per-task GCV
  lambda beats TRACE on WISDM.
- H4 (N4, running): one fixed fusion (R3) of the two heads beats TRACE per dataset and on the 5-dataset mean.

## Expected contribution (provisional; do not treat as established)
A training-free, exemplar-free TSCIL method that matches/beats TRACE on all five datasets; exact per-task GCV lambda
from sufficient statistics; evidence that per-class mixtures on bias-free whitened random features fix EMG (GrabMyo).
Memory (~6.1 GiB ridge state) is a known weakness vs TRACE (~9 MiB).

## Scope / non-goals
In: the 5 TSCIL datasets, TRACE protocol, training-free closed-form methods. Out: SGD/backprop encoders (user ruling),
TabPFN (user ruling), stored exemplars, test-set tuning. Trees/joint fits only as offline ceilings.

## Data and constraints
TSCIL data (`scripts/download_tscil_data.sh`, `data/`): HAR (3 tasks), UWave (4), DailySports (9), WISDM (9),
GrabMyo (8). GrabMyo: 28 EMG channels x 128 steps, ~36k train windows, train/test share subjects. WISDM: 3 x 200,
18 classes. Compute: shared 40-core / 251 GB node + RTX 2080 Ti GPUs. Memory accepted by the user for now.

## Evaluation protocol (initial)
2 classes/task; class orders RandomState(1234+o), o=0..4, x seeds 0..4 (25 runs/dataset); per-class 80/10/10
fit/early-stop/val; official test only for evaluation; metric final TSCIL `A_T`; also avg incremental acc,
forgetting, retained MiB, time; 95% CI t(df=4) over 5 order-level means. Deviation from TRACE: our heads fit on the
80% fit split only (TRACE merges the 10% val back) — stricter.

## Known risks / alternative explanations
- Leakage through all-class feature calibration (happened once: x17). Every statistic must be task-0 only.
- GrabMyo subject overlap between train/test favours per-class density models (also benefits TRACE).
- Exploration runs reused inside confirmatory means (disclosed in each PREREG); selection on order 0 is optimistic.
- Fusion weight chosen on task-0 VAL while the ridge branch is near chance there (see RESEARCH_STATE).
- Large memory of the ridge branch.

## Current phase and milestone definition
Phase: N4 confirmatory (125 runs). Milestone: N4 report per `PREREG_N4.md` decision rules.

## Key literature / sources (verified links/DOIs; avoid unverified citations)
- 12 references verified in `paper/refs.bib` (2026-11-25).
- TRACE: arXiv 2610.35727v1 (Table 2/4 numbers verified). TS-ACL: arXiv 2410.15954.
- Others named in `experiments/ATTEMPTS.md` §7 (RanPAC, LoRanPAC, ACIL/GACL, KLDA, FeCAM, HADA, ROCKET family):
  verification status [NEEDS INPUT] unless present in `paper/refs.bib`.
