# Review n1_main round 1 — code vs spec n1_main / PREREG

VERDICT: APPROVE

Checked and correct: recursive G/C update + label expansion (tested); eigh W(lambda) for all lambdas;
standardization frozen on task-0 fit (std<1e-8->1) + bias column; lambda legit = task-0 val only, oracle =
all-task val with final head, test never used for choice; fit/early/val/test disjoint; C1 task-0 fit, C2
union of fits (oracle), C3 data-free (tested noise-vs-real); class order RandomState(1234+o).permutation(C);
2 classes/task, tasks 3/4/9/9/8; acc_per_task pooled, acc_matrix, final_acc = benchmark A_T (data_report L58),
avg_forgetting per spec; per-sample norms match torch refs; seeding; memory accounting verified (G d'^2, C
d'xK, 2d stats, all fitted aeon arrays, fp32/f64); make_tables CI t df=4 over 5 order-level means and 5-dataset
CI from order-level 5-dataset means; reference numbers match lit_report §2; tex from CSV only.

Issues:
1. minor, src/run_n1.py:282 — final_acc (A_T macro) differs from acc_per_task[-1] (pooled) on imbalanced
   test sets (HAR 420-537/class); record/name both so the TRACE comparison is unambiguous.
2. minor, tests/test_n1.py:38-45 — order/task-count tests self-referential; hard-code 3/4/9/9/8 and
   RandomState(1234+o) expectations.
3. minor, scripts/make_tables.py:117 — 5-dataset-mean SD is over order-level means, dataset rows' SD over
   25 runs; label or unify.
4. minor, scripts/reference_numbers.py — PREREG informational N=0 numbers (89.55/92.79/98.69/73.82) missing.

Checks: uv run pytest -q -> 40 passed; uv lock --check -> clean; --dry-run uwave C1 -> PASS (final_acc 92.35,
in the 85-97 band).
