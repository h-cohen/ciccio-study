# N12 — low-memory confirmatory run at M = 5,000 (125 runs)

Pre-registration: `PREREG_N12.md` (written 2026-12-09, before any N12 run). Method: N10 provenance
(rule R3, primal solver, `--g-input n4`, `--lambda-guard n5b`, w = 0.75) with the MiniRocket lift width
M = 5,000 as the only change. Grid 5 datasets x orders 0-4 (`RandomState(1234+o)`) x seeds 0-4 = 125 runs;
final TSCIL `A_T` on the official test split. Generated 2026-12-10.

## Per-dataset results

SD(ord) = SD of the five order-level means (25 runs each); the 95 % CI is t (df = 4) over those five means.
SD(run) = SD over the 25 individual runs (reference only, not the CI basis). `diff` = N12 mean - TRACE.

| dataset | mean A_T | SD(ord) | SD(run) | 95 % CI (t, df=4) | TRACE | diff | 95 % CI of paired diff | verdict |
|---|---|---|---|---|---|---|---|---|
| HAR | 95.622 | 0.516 | 0.607 | [94.981, 96.263] | 90.06 | +5.562 | [+4.921, +6.203] | WIN |
| UWave | 97.811 | 0.047 | 0.146 | [97.753, 97.869] | 93.22 | +4.591 | [+4.533, +4.649] | WIN |
| DailySports | 99.270 | 0.151 | 0.157 | [99.082, 99.458] | 98.52 | +0.750 | [+0.562, +0.938] | WIN |
| WISDM | 75.012 | 0.975 | 1.012 | [73.802, 76.223] | 80.02 | **-5.008** | [-6.218, -3.797] | **LOSS** |
| GrabMyo | 89.187 | 0.799 | 0.789 | [88.195, 90.180] | 82.46 | +6.727 | [+5.735, +7.720] | WIN |

**Five-dataset mean: 91.381**, SD(ord) 0.277, 95 % CI **[91.036, 91.725]** (per-order means
91.062, 91.561, 91.523, 91.656, 91.102).

Paired to the references: vs TRACE 88.85 **+2.531** [+2.186, +2.875]; vs TS-ACL 84.61 **+6.771** [+6.426, +7.115].

## Retained state and memory (exact, mean over the 25 runs of the dataset; the value is identical to <0.002 MiB across runs)

| dataset | retained task state (MiB) | of which lift Gram, packed fp32 (MiB) | total deployment incl. lift weights (MiB) | peak RSS (GiB) |
|---|---|---|---|---|
| HAR | 51.832 | 47.712 | 435.381 | 3.8-4.1 |
| UWave | 49.996 | 47.712 | 431.885 | 3.2 |
| DailySports | 57.233 | 47.712 | 465.158 | 4.8-4.9 |
| WISDM | 58.478 | 47.712 | 440.367 | 5.9 |
| GrabMyo | 57.302 | 47.712 | 450.636 | 15.4 |

Retained state is **50.0-58.5 MiB** (PREREG expected ~58 MiB), versus 656-666 MiB at M = 18,500 and
TS-ACL 525 MiB. The deployment figure is dominated by the 383.5 MiB of stored MiniRocket lift weights
(not task state, and not below TRACE's ~9 MiB); it is reported so the two numbers are not conflated.
GrabMyo peak RSS fell to 15.4 GiB (M = 18,500 branch-R runs needed ~37 GB).

## PREREG_N12 decision rules

- **H1 (5-dataset mean vs references), WIN if CI lower bound > reference.** vs TS-ACL 84.61:
  CI [91.036, 91.725] > 84.61 -> **PASS (WIN)**. vs TRACE 88.85: CI [91.036, 91.725] > 88.85 ->
  **PASS (WIN)**.
- **H2 (per dataset vs TRACE).** HAR +5.562 [+4.921, +6.203] **PASS (WIN)**; UWave +4.591
  [+4.533, +4.649] **PASS (WIN)**; DailySports +0.750 [+0.562, +0.938] **PASS (WIN)**; WISDM -5.008
  [-6.218, -3.797] **FAIL (LOSS)**; GrabMyo +6.727 [+5.735, +7.720] **PASS (WIN)**. Overall 4/5,
  the mean still wins; the low-memory variant is **not** 5/5.
- **Stated expectation (not a test): WISDM is the most likely LOSS.** Confirmed: WISDM is the only
  loss, -5.01 pt, and it is the one dataset whose CI lies entirely below TRACE.
- **Stated band risk (not a test).** Final-fit rows / M = 1.06 (HAR, 5,291 rows) and 1.04 (DailySports,
  5,184 rows) are inside the interpolation band [0.8, 1.25]. The n5b guard flagged `guard_band = True`
  on 25/25 HAR and 25/25 DailySports final fits (75/225 DailySports fits overall), but no fallback was
  triggered and lambda stayed in [178, 1,000] (HAR) and [100, 178] (DailySports). No collapse: HAR 95.62,
  DailySports 99.27. The band risk materialised as a diagnostic flag only.
- **Stop rule / budget.** <= 125 runs planned; exactly 125 completed, 0 failures, 0 retries needed.

## Cost of the low-memory width, and where it comes from

M = 5,000 vs M = 18,500 (N10, same provenance): mean 91.38 vs 93.00 (-1.62); HAR -0.16, UWave -0.06,
DailySports -0.23, GrabMyo -1.30, **WISDM -6.36**. The memory reduction is ~11-13x on retained state;
the price is concentrated almost entirely in WISDM.

Post-hoc branch decomposition from the stored N12 scores (same re-fusion code as N11a; descriptive,
no choice is made): branch G is **exactly width-independent** (per-run G-only `A_T` at M = 5,000 equals
the M = 18,500 value to 5e-7 pt over all 125 runs, because G consumes only the raw/standardized inputs),
while branch R degrades with the narrower lift: R-only mean drop -2.95 pt, worst single run -10.6.

| dataset | G-only (w=1) | R-only (w=0) | fused (w=0.75) | R drop vs M=18,500 |
|---|---|---|---|---|
| HAR | 82.40 | 96.69 | 95.62 | -0.14 |
| UWave | 94.09 | 97.71 | 97.81 | -0.08 |
| DailySports | 96.07 | 99.29 | 99.27 | -0.24 |
| WISDM | 59.52 | 73.58 | 75.01 | **-8.18** |
| GrabMyo | 90.17 | 67.82 | 89.19 | -6.10 |

So the WISDM loss is a branch-R ceiling problem: at M = 5,000 the R-only ceiling there is 73.58,
below TRACE 80.02, and fusion (which adds G at the frozen w = 0.75) reaches only 75.01; no weighting
could recover the reference. GrabMyo loses 6.10 pt of R but its G branch (90.17) carries the fusion,
so it still wins. This also explains why HAR and DailySports hold their interpolation-band accuracy:
their R branches are hardly affected at this width.

## Provenance and consistency checks

- Seed-0 cells reproduce the pre-existing N5 curve at M = 5,000 (git a01b21f) **bit-identically**:
  max |diff| = 0.0 pt over the 25 pairs (HAR 95.28, UWave 97.80, DailySports 99.23, WISDM 75.21,
  GrabMyo 89.34). Reuse was not relied on; all 125 cells were run fresh (PREREG allowed seed-0 reuse).
- The 125 runs were produced across four working-tree states (git hashes 85798a66 x2, 9c03f3dc x2,
  1986fc3e x21 - all WISDM - and 92367dc x100), because unrelated N13/paper commits landed while the
  WISDM block was running. `src/x26_bg.py`, `x26_br.py`, `x26_rules.py` changed in 92367dc; the
  bit-identical seed-0 agreement above shows the change was numerically neutral for this path, but the
  per-run `git_hash` field is not uniform.
- `results/raw_n12/m5000/*/metrics.json` records `exp_id = "n5"` (method tag) while the ledger
  `experiments/results.jsonl` records `exp_id = "n12"` for all 125 lines. The ledger is the authority;
  the mismatch is a recording detail, not a method difference.
- One extra ledger line `n12_dry` (notes "dry_run") is a smoke test, not part of the 125.

## N11c per-class diagnostic — completeness check

`experiments/reports/n11_perclass.md` (M = 18,500 stored scores) is complete: 6 HAR, 8 UWave,
18 DailySports, 18 WISDM and 16 GrabMyo classes, i.e. every class of every dataset, each with test rows,
G-only, R-only and fused accuracy plus the three PREREG threshold lists. Nothing is missing, so
`scripts/n11_analysis.py` was not re-run.

`paper/fig_perclass.pdf` exists (1 page, 5 panels in a 2x3 grid + legend) and shows per-class final
accuracy, G-only (blue) vs R-only (orange) vs fused (green), one panel per dataset:
- **GrabMyo**: G-only wins on 14/16 classes by >= 5 pt (only classes 10 and 11 are close); R-only is
  clearly weaker throughout (e.g. class 1: 87.7 vs 54.2). Fused sits near G, slightly below the better
  head on classes 0, 4, 9.
- **WISDM**: the reverse - R-only wins on 14/18 classes by >= 5 pt; G-only collapses on classes 3-11
  and 15-17 (e.g. class 9: 30.4 vs 69.4). Fused is close to R, and is >= 2 pt below the better head on
  classes 6 and 7.
- HAR: R-only dominates classes 0, 1, 3, 4; UWave and DailySports are near-saturated with small
  R-only edges. GrabMyo and WISDM are the two complementary extremes (G-carried vs R-carried), which is
  why the width reduction hurts exactly the one dataset where the lift branch carries the fusion.

## Ledger (`experiments/results.jsonl`) counts

- N12: **125/125** lines with `exp_id = "n12"`, one per grid cell, no duplicates; plus 1 line
  `n12_dry` (a smoke run, notes "dry_run", not part of the confirmatory 125). 0 failures.
- N11b arms: `n11_rank` **125/125** (re-fusion only); `n11_K1`, `n11_A`, `n11_B`, `n11_AB`
  **124/125 each**. In every recomputation arm exactly one cell is absent, `har_o0_s0`. That cell is
  the one the PREREG runs first as the per-dataset alignment check, so its arm result was most likely
  never appended separately. Content coverage is complete; 4 ledger lines are missing (621 vs 625).

## Gaps / open items

- WISDM at M = 5,000 is a genuine, pre-declared LOSS; no tuning was attempted and none should be
  without user authorization.
- N10's 5/5 WIN does not transfer to the low-memory width; the paper must state the low-memory variant
  as 4/5 with WISDM below TRACE.
- `n11_report.md` (the filename named in PREREG_N11 for the N11c table) does not exist; the table lives
  in `n11_perclass.md` (and `n11_ablation.md` / `n11_wsens.md` for N11b/N11a). Content-wise complete,
  filename-wise a deviation from the PREREG wording.
