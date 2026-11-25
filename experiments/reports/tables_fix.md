# tables_fix — review minors n1_main_r1

- make_tables: primary `final_acc_mean` (TSCIL A_T macro) and new `pooled_final_acc_mean` (acc_per_task[-1]) columns; tab_main adds a "C1 pooled" column.
- SD labels explicit: `final_acc_sd_runs` (over 25 runs, dataset rows) and `final_acc_sd_orders` (over 5 order-level means, also added for datasets; used for the 5-dataset mean).
- reference_numbers: added `TRACE_N0_FINAL` (HAR 89.55, UWave 92.79, DailySports 98.69, GrabMyo 73.82; WISDM absent) and `TRACE_N0_MEAN` 88.71 (mean of the 4 reported); tab_main has a TRACE N=0 column.
- New `results/agg/decision.csv`: overall C1 5-dataset mean, 95% CI, thresholds 88.85/84.61, STRONG_GO/GO/STOP by point estimate, `borderline` when a threshold falls inside the CI; per-dataset C2-C1 gap + >2 flag, C3-C1 gap, C1 vs N=0.
- make_tables tolerates missing conditions/datasets and NaN pooled values.
- tests/test_n1.py: hard-coded task counts 3/4/9/9/8 and uwave order-0 order [2,1,6,0,4,5,3,7].
- New tests/test_make_tables.py: synthetic raw fixture (dry runs are skipped by design, so existing dry outputs cannot drive aggregation) covering pooled/SD columns, decision + borderline, missing data, N=0 values.
- `uv run pytest -q tests/test_n1.py tests/test_make_tables.py` -> 24 passed; full `uv run pytest -q` -> 51 passed.
- src/ untouched; no commit made.
