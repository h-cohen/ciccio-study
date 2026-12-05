# N5B-DIAG — GCV lambda-rule near n ~ M (D29, spec Phase 1, diagnostic only) — 2026-12-05

Replay check: `gcv_diags` stores only the CHOSEN grid point per task (no per-lambda curves, no spectrum), so full curves need a replay. `scripts/n5b_diag.py` (scan|records|replay|dry) is validated end-to-end on the one recorded CPU run (dry, har o0 s0, M=400): lambda_idx [20,15,16] reproduced 3/3, chosen diagnostics bit-exact, R scores to 6e-8 (fp32 storage), fused A_T 93.2175 = recorded.
The M=15000 replay itself is compute-blocked today: fp64 eigh of the packed state measured 570 s at d=4000 (nice 10, load 78/40; the running sweep owns the memory bandwidth), i.e. 2-8 h per decomposition at d=15001 — the 5-cell "last-task" replay alone exceeds the 3 h CPU budget ~10x. [NEEDS INPUT] rerun when the node frees (~2-3 h) or authorize a GPU window. No test accuracy per lambda was computed anywhere (records + chosen-lambda predictions only).

## WISDM o0 s0-s4, m15000, last task (records; n=14542, d=15001, n/M=0.969)

| cell | idx | lam | n-df | rss | rss/n | gcv | rss0 path | A_T |
|---|---|---|---|---|---|---|---|---|
| s0 | 24 | 1e3 | 10115 | 3858 | 0.27 | 0.548 | zero-identity (no dup all run) | 79.72 |
| s1 | 0 | 1e-3 | 92.4 | 1.46e-3 | 1.0e-7 | 2.5e-3 | x9-stable (dup t5) | 43.24 |
| s2 | 0 | 1e-3 | 112.3 | 1.39e-3 | 9.6e-8 | 1.6e-3 | x9-stable (dup t5) | 38.36 |
| s3 | 23 | 562 | 9115 | 2936 | 0.20 | 0.514 | x9-stable (dup t5) | 79.61 |
| s4 | 0 | 1e-3 | 110.2 | 1.22e-3 | 8.4e-8 | 1.5e-3 | x9-stable (dup t5) | 38.41 |

Artefact, not a genuine minimum: (i) the same cells at t7 (n/M=0.863) chose idx 23 with a real residual (rss 2341-2346); at t8 the x9-stable difference base n - sum B^2/s collapses to the fp32 noise floor (rss/n ~ 1e-7, cond ~1e14 at n~M — the failure mode documented on the task-6 repro in `src/n5_primal.py`); (ii) n-df = (n-rank) + ~65 directions below the grid edge 1e-3 (92.4-28 = 64.4 etc.), i.e. round-off directions; (iii) GCV_edge = n*noise/(~100)^2 ~ 2e-3 vs interior ~0.5.
The t5 duplicate guard (1 row) flips these cells off the protected zero-identity path exactly at n~M; s3 ran the same path but its edge GCV stayed above the interior min (quantifying its idx-0 point needs the replay). The degenerate shape (df->n, RSS->0) also exists harmlessly at t0 in every cell (idx 0, n-df ~ 7e-3, n/M <= 0.11): the defect is band-specific, not shape-specific.

## Edge scan (all complete records; grid edges idx 0 = 1e-3, 40 = 1e7; band n/M in [0.8, 1.25])

681 edge tasks, ALL at the low edge (never idx 40). N4 M=40000: 252 (dailysports 120, uwave 89, har 23, wisdm 20), max n/M 0.163, none in band -> a band-conditioned rule leaves the N4 headline arm untouched. N5: 429 (m15000: ds 152, uwave 100, har 50, wisdm 30; m2500 11, m5000 29, m10000 55, m20000 1 so far), every non-band pick at n/M <= 0.488; the 31 late (t>=5) non-band picks are dailysports, A_T 99.4-99.6 (harmless).
In band exactly 4: wisdm_o0_s1/s2/s4 m15000 t8 (A_T 43.24/38.36/38.41) and wisdm_o4_s0 m10000 t5 (n/M 0.969, same signature: idx 0, rss 1.6e-3, n-df 121, x9-stable/dup), which recovered at t6 (n>d) and finished 78.82 within siblings' 78.63-79.22 — a mid-run band edge-pick is transient; the m15000 collapse is fatal only because the edge lands on the FINAL task.

HYPOTHESIS CONFIRMED (record level; per-lambda curves pending the deferred replay): the idx-0 minimum is a numerical artefact — the dup-guard-switched x9-stable difference form's RSS_0 hits the fp32 noise floor as n -> M (df -> n, n-df ~ 100) and the argmin falls on the grid edge; it fires only in the n/M ~ [0.8, 1.25] band, never at M=40000.
Phase-2 footprint on records: band-exclusion amends exactly the 4 band cells; an n-df >= tau*n grid cut at tau=0.25/0.5 would also move 185/359 healthy interior picks (incl. every t1-t4 pick of wisdm s0-s4) and is unchecked against N4 (no df stored) — it fails "leave every M=40000 choice unchanged" as it stands.

Artifacts: `scripts/n5b_diag.py`; `results/raw_n5b_diag/{scan_edges,records_wisdm_o0,replay_dry_har_o0_s0_m400_all}.json`; logs `experiments/logs/n5b_*.log`.
