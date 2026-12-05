# Pre-registration N5b: lambda-rule round-off guard near n ~ d (amends PREREG_N5)

Committed before any rerun. Decisions D29-D31; spec `experiments/specs/n5b_lambda_rule.md`; evidence
`experiments/reports/n5b_diag.md`, `experiments/reports/n5b_footprint.md`.

## Rule change (the only change to the N5 method)
GCV lambda selection, every task: if n / d is in [0.8, 1.25] (n = rows seen, d = M + 1), a grid point lambda is
inadmissible when RSS(lambda) / ||Y||_F^2 < 1e-5 (fp32 round-off level of the stable difference form). GCV takes its
minimum over the admissible grid; tie rule unchanged (smallest lambda). If no point is admissible, the original rule
applies (logged). No test data is used. Everything else is identical to PREREG_N5.

## Why it is safe to rerun only some cells
Removing grid points can only change a task whose chosen point is itself removed. From the records
(`n5b_footprint.md`): in band, chosen points with ratio < 1e-5 occur only in WISDM o0 s1/s2/s4 at M=15000 (final task)
and WISDM o4 s0 at M=10000 (task 5); the smallest in-band healthy ratio is 2.29e-5. N4 (M=40000) has no task with
n/d > 0.163, so the main result is unchanged.

## Runs
Rerun under the amended rule: M=15000 wisdm_o0_s1, wisdm_o0_s2, wisdm_o0_s4 (confirmatory) and M=10000 wisdm_o4_s0
(curve). All other N5 cells are reused unchanged. Acceptance check: each rerun logs, per task, whether the guard bound;
it must bind only at the tasks listed above (else stop and report).

## Analysis
Same as PREREG_N5 (H1 vs TS-ACL 84.61 with <= 525 MiB; H2 per dataset and mean vs TRACE; t(df=4) CI over order means),
on the 125 M=15000 cells with the 3 reruns substituted. The pre-amendment verdicts (D29) stay in the study records.
