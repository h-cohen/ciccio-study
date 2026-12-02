# N5 duplicate audit (pre-lift F2 fit rows, full N5 grid)

Generated 2026-12-02 00:03 by `scripts/n5_dup_audit.py`. Read-only diagnostic, no model fitting:
the run's own feature path (`src.x26_br.features`, F2, MiniRocket
parameters and standardiser fitted on the task-0 fit rows only) is
read from the x25 cache when present, otherwise built in memory with
the same code. Scan space: the **full fit set** of a cell (all tasks
together, i.e. cross-task duplicates included).

- cells: 125 (dataset x order 0-4 x seed 0-4), fit rows scanned: 1363650
- *exact dup rows*: rows bitwise equal to an earlier row.
- *proportional rows*: rows whose unit-norm vector, rounded to 1e-6,
  equals an earlier row's (the N5-RANK guard key: exact duplicates and
  positive multiples; a superset of the exact duplicates).
- *conflict groups*: groups with >1 row whose labels differ.
- *guard rows*: per-task count of `n5_primal.duplicate_row_count`,
  i.e. what actually sets the sticky `rank_deficient_evidence` (the
  guard is within-task; the columns to its left are cross-task too).

| dataset | runs | fit rows | exact dup rows | proportional rows | zero rows | conflict groups (exact / prop) | runs w/ any dup | runs w/ guard hit | guard dup rows |
|---|---|---|---|---|---|---|---|---|---|
| har | 25 | 132275 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 |
| uwave | 25 | 16025 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 |
| dailysports | 25 | 129600 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 |
| wisdm | 25 | 363550 | 89 | 89 | 0 | 25 / 25 | 25 | 21 | 30 |
| grabmyo | 25 | 722200 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 |

Total conflicting groups (full fit set, proportional key): **25**.

## Cells with duplicates / proportional / zero rows

| cell | n rows | exact dup | proportional | zero | conflict groups (exact / prop) | guard rows per task |
|---|---|---|---|---|---|---|
| wisdm o0 s0 | 14542 | 2 | 2 | 0 | 1 / 1 | [0, 0, 0, 0, 0, 0, 0, 0, 0] |
| wisdm o0 s1 | 14542 | 4 | 4 | 0 | 1 / 1 | [0, 0, 0, 0, 0, 1, 0, 0, 0] |
| wisdm o0 s2 | 14542 | 4 | 4 | 0 | 1 / 1 | [0, 0, 0, 0, 0, 1, 0, 1, 0] |
| wisdm o0 s3 | 14542 | 5 | 5 | 0 | 1 / 1 | [0, 0, 0, 0, 0, 1, 0, 1, 0] |
| wisdm o0 s4 | 14542 | 3 | 3 | 0 | 1 / 1 | [0, 0, 0, 0, 0, 1, 0, 1, 0] |
| wisdm o1 s0 | 14542 | 3 | 3 | 0 | 1 / 1 | [1, 1, 0, 0, 0, 0, 0, 0, 0] |
| wisdm o1 s1 | 14542 | 4 | 4 | 0 | 1 / 1 | [1, 0, 0, 0, 0, 0, 0, 0, 0] |
| wisdm o1 s2 | 14542 | 3 | 3 | 0 | 1 / 1 | [0, 0, 0, 0, 0, 0, 0, 0, 0] |
| wisdm o1 s3 | 14542 | 5 | 5 | 0 | 1 / 1 | [1, 1, 0, 0, 0, 0, 0, 0, 0] |
| wisdm o1 s4 | 14542 | 4 | 4 | 0 | 1 / 1 | [1, 1, 0, 0, 0, 0, 0, 0, 0] |
| wisdm o2 s0 | 14542 | 3 | 3 | 0 | 1 / 1 | [1, 0, 0, 0, 0, 0, 0, 0, 0] |
| wisdm o2 s1 | 14542 | 5 | 5 | 0 | 1 / 1 | [1, 0, 0, 0, 0, 0, 0, 0, 0] |
| wisdm o2 s2 | 14542 | 2 | 2 | 0 | 1 / 1 | [0, 0, 0, 0, 0, 0, 0, 0, 0] |
| wisdm o2 s3 | 14542 | 4 | 4 | 0 | 1 / 1 | [1, 0, 0, 0, 0, 0, 0, 0, 0] |
| wisdm o2 s4 | 14542 | 1 | 1 | 0 | 1 / 1 | [0, 0, 0, 0, 0, 0, 0, 0, 0] |
| wisdm o3 s0 | 14542 | 3 | 3 | 0 | 1 / 1 | [0, 0, 1, 0, 0, 0, 0, 0, 0] |
| wisdm o3 s1 | 14542 | 5 | 5 | 0 | 1 / 1 | [0, 0, 2, 0, 0, 0, 0, 0, 0] |
| wisdm o3 s2 | 14542 | 4 | 4 | 0 | 1 / 1 | [0, 0, 1, 0, 0, 0, 0, 0, 0] |
| wisdm o3 s3 | 14542 | 2 | 2 | 0 | 1 / 1 | [0, 0, 1, 0, 0, 0, 0, 0, 0] |
| wisdm o3 s4 | 14542 | 4 | 4 | 0 | 1 / 1 | [0, 0, 1, 0, 0, 0, 0, 0, 0] |
| wisdm o4 s0 | 14542 | 3 | 3 | 0 | 1 / 1 | [0, 0, 0, 1, 0, 0, 0, 0, 0] |
| wisdm o4 s1 | 14542 | 4 | 4 | 0 | 1 / 1 | [0, 0, 0, 0, 0, 0, 0, 1, 0] |
| wisdm o4 s2 | 14542 | 5 | 5 | 0 | 1 / 1 | [0, 0, 0, 1, 0, 0, 0, 1, 0] |
| wisdm o4 s3 | 14542 | 5 | 5 | 0 | 1 / 1 | [0, 0, 0, 1, 0, 0, 0, 1, 0] |
| wisdm o4 s4 | 14542 | 2 | 2 | 0 | 1 / 1 | [0, 0, 0, 0, 0, 0, 0, 1, 0] |

## Reading

25 of 125 cells contain duplicate/proportional rows; 21 of them
trip the N5-RANK data guard, which is *within-task*: a cell whose
duplicates are always in different tasks keeps the interpolating
identity (4 cell(s) here). A cell that trips the guard uses
the x9 stable GCV form (`rss0` from the difference) from that task on,
i.e. the pre-N5-FIX lambda path for the rest of the run.
