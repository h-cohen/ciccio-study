# Spec N9 — block-diagonal ridge ensemble at equal memory (user authorized 2026-12-06, D33)

## Decision it informs
Can branch R reach higher accuracy at the same retained memory as M=15000 (packed Gram 429 MiB, total state
~441 MiB, below TS-ACL's ~525 MiB) by splitting the lift into B independent ridge heads of width M/B? If yes, a
confirmatory pre-registration replaces M=15000 as the memory-matched paper point. If no, M=15000 stays.

## Method change (branch R only; branch G, fusion, features, guard unchanged)
B independent lifts R_b ~ N(0, 1/d), width m = M_b, distinct data-free seeds; each has its own exact recursive ridge
state (packed fp32 Gram + C + counts) and its own GCV lambda per task (PREREG_N5b guard on). Branch-R score
s_R = mean_b s_R,b (raw ridge scores, same targets). Fusion w z(s_G) + (1-w) z(s_R), w = 0.75 as in N4/N5.
Retained state = sum of B packed Grams + B C matrices + counts.

## Arms (pilot, exploratory, disclosed; seed 0, orders 0-4, WISDM + GrabMyo = the M-sensitive datasets)
Design rule (D35, a priori): block width m is chosen so that every dataset's final-task rows/m lies outside the
interpolation band [0.8, 1.25] (fit rows: HAR ~5.3k, UWave ~0.65k, DailySports ~5.2k, WISDM ~14.5k, GrabMyo ~28.9k),
and total retained state <= 525 MiB. Feasible m: 6.6k-11.6k. (8x5000 dropped: HAR/DailySports final task in band.)
- E-4x7500: B=4, m=7500 (~430 MiB)
- E-3x9000: B=3, m=9000 (~464 MiB)
- E-2x11000: B=2, m=11000 (~462 MiB)
- Reference: single M=15000 seed 0 from N5 records (WISDM o0 s0 is healthy, 79.72) and TRACE.
30 runs.

## Adopt rule (fixed before running)
Pick the arm with the highest WISDM+GrabMyo mean (seed 0, 5 orders). Adopt it for a confirmatory pre-registration
(PREREG_N9: all 5 datasets x orders 0-4 x seeds 0-4, user approval first) if its WISDM 5-order mean >= 80.52
(TRACE + 0.5) and its GrabMyo 5-order mean >= 89.8 (single M=15000 seed 0, 90.30, minus 0.5). Otherwise stop and
report; the paper memory point then falls back to the pre-registered M=15000 result.

## Stop rule / budget
Implementation + one independent review + dry-run before launch. Cost per run <= ~half a single M=15000 run
(eigh cost B (M/B)^3). Stop and report if a run fails twice.

## Also in this step (engineering, no science change): lift regeneration
The random lift matrix is data-free; it is regenerated from its seed when a task arrives and freed afterwards, so
it is not retained between tasks. Must be bit-identical to the current results. Applied in the public repo.
