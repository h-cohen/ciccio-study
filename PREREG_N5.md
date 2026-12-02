# Pre-registration N5: memory scaling of the N4 method (lift width M)

Status: DRAFT — written 2026-11-30, revised 2026-12-01 (M = 15 000), before any N5 run. Not valid until committed.
Commit after code review r2 APPROVE.

## Decision this informs
Whether the paper can claim an advantage over TS-ACL at equal or lower retained memory, and how much accuracy the
N4 method keeps as branch-R memory shrinks. N4 (`PREREG_N4.md`, M = 40 000, ~6.1 GiB) stays the headline result.

## Method (identical to N4 except M)
- N4 rule R3 as in `PREREG_N4.md` with branch G exactly as N4 (`--g-input n4`; user ruling D21 overrides the N7
  AB adoption: whitened [x_w, |x|, MA(|x|,8)] input, K = 32, PCA-64);
  branch R unchanged except the ReLU lift width M and the state-only primal solver (`src/n5_primal.py`);
  fusion `f(c) = w z(s_G)(c) + (1 - w) z(s_R)(c)` with the hyperparameter **w = 0.75 fixed** for all datasets
  and all M (no selection step).
- Lift weights are a fixed random draw (seeded); every shared statistic from task-0 data only or data-free.
- Retained memory reported per run: branch-R state (Gram as packed upper triangle fp32, (M+1)(M+2)/2 entries, + C,
  counts, standardizer, MiniRocket params) + branch-G state, in MiB. Data-free lift weights reported separately.

## Arms
- **Confirmatory: M = 15 000** (packed Gram 429.2 MiB; chosen a priori as the largest round M whose retained state is
  memory-matched to TS-ACL ~525 MiB; user ruling 2026-12-01). 5 datasets x orders 0-4 (`RandomState(1234+o)`) x
  seeds 0-4 = 125 runs. No exploration run exists at M = 15 000; all 125 runs are fresh. Dev checks at M = 10 000 /
  40 000 order 0 seed 0 (E1, E1b, E2) are excluded from every mean.
- **Exploratory (curve points, disclosed, no verdict): M in {2 500, 5 000, 10 000, 20 000}**, 5 datasets x orders
  0-4 x seed 0 = 25 runs per M. N4 provides M = 40 000.

## Evaluation
Final TSCIL `A_T` on the official test split; avg inc, forgetting, retained MiB, wall-clock. Mean +- SD over runs;
95 % CI = t (df = 4) over the 5 order-level means. 5-dataset mean: mean over datasets per order, CI over the 5
order-level values.

## Decision rules (confirmatory arm M = 15 000)
- **H1 (primary):** 5-dataset mean vs TS-ACL 84.61 (~525 MiB). WIN if CI lower bound > 84.61 and mean retained
  state <= 525 MiB; TIE if the CI contains 84.61; LOSS otherwise.
- **H2 (secondary):** per dataset vs TRACE (HAR 90.06, UWave 93.22, DailySports 98.52, WISDM 80.02, GrabMyo 82.46)
  and 5-dataset mean vs TRACE 88.85; same WIN/TIE/LOSS rule.
- Results are reported whatever the outcome; a LOSS does not trigger a new method search without user authorization.

## Stop rule / budget
- Pipeline check (runs alongside the sweep; if it fails, the sweep is stopped and the results voided): the N5 code with `--solver dual --m 40000 --g-input n4` reproduces N4 `wisdm_o0_s0`
  R3 83.13 +- 0.05.
- Budget: primal solve cost grows ~M^3 per task; estimated 0.5-3 h/run at M = 15 000 (GrabMyo/WISDM/DailySports
  longest), ~4 days wall for all 225 runs on the shared node. Stop and report if a run fails twice.
