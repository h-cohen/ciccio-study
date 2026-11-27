# Spec x9_gcv — exemplar-free lambda re-selection by exact GCV (EXPLORATORY)

Evidence (x6, WISDM incremental, seed 0): task-0-val lambda gives 80.81/78.35/72.60/81.55; ORACLE lambda
(val of all tasks) gives 80.81/83.46/82.08/81.55. Lambda chosen on 2 classes over-regularises the 18-class
head in some orders. Fix that needs no stored data: after each task, choose lambda by generalized
cross-validation computed exactly from the recursive sufficient statistics.

## GCV from sufficient statistics
Maintain (already) G = sum phi phi^T (M x M), C = sum phi y^T (M x K), plus S = sum y y^T (K x K; for one-hot
it is diag(class counts)) and n. With eigendecomposition G = U diag(s) U^T and B = U^T C:
- W(lambda) = U diag(1/(s+lambda)) B
- RSS(lambda) = tr(S) - 2 tr(W^T C) + tr(W^T G W) = tr(S) - sum_i sum_k B_ik^2 (2/(s_i+lambda) - s_i/(s_i+lambda)^2)
- df(lambda) = sum_i s_i / (s_i + lambda)
- GCV(lambda) = n * RSS(lambda) / (n - df(lambda))^2
Choose lambda = argmin GCV over logspace(-3, 7, 41) after EVERY task (lambda may change between tasks;
the head after task t is still exactly joint ridge on all data seen so far at that lambda, so no
parameter overwriting / forgetting is introduced). Uses fit data statistics only; no val, no test.

## Runs
Method identical to x6 (EnvCov-Lift, M=20000, input norm chosen on task-0 val as in x6) except lambda
by GCV. WISDM orders 0-4 seed 0, then GrabMyo orders 0-4 seed 0. Additionally (cheap, informational):
C1 head (n1_main MiniRocket-task0 features) with GCV lambda on WISDM and GrabMyo, orders 0-4 seed 0.
Unit test: GCV RSS and df from statistics equal direct computation on tiny data; argmin matches a
brute-force GCV.

## Code / output
New file src/x9_gcv.py (reuse src/x6_incremental.py by import; do not modify existing files). Max 8
threads, one run at a time. experiments/reports/x9_report.md updated after each run: dataset | method |
order | per-task lambdas | final acc | avg inc acc | forgetting; per-dataset means vs x6, C1, TRACE.
