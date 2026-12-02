# x8_width_curve — ReLU lift width curve (EXPLORATORY); spec experiments/specs/x8_width_curve.md; GrabMyo s0, x4 Q3 features; dual ridge, float64; lambda on val over logspace(-6,7,27); test reporting only; `*` = grid edge.
| M | variant | lambda (edge) | val acc | test acc | time |
|---|---|---|---|---|---|
| ∞ | arc-cosine (exact) | 0.001 | 83.51 | 82.86 | 40.2m |
| 10000 | ReLU lift | 1000 | 70.40 | 70.50 | 33.9m |
| 20000 | ReLU lift | 1000 | 72.88 | 73.28 | 33.0m |
| 40000 | ReLU lift | 1000 | 75.91 | 75.92 | 34.1m |
| 80000 | ReLU lift | 1000 | 78.39 | 78.00 | 1.01h |
| 160000 | ReLU lift | 3162 | 79.79 | 79.29 | 51.7m |
| 320000 | ReLU lift | 1 | 81.47 | 81.25 | 1.38h |
| 40000 | ReLU ORF | 316.2 | 75.91 | 75.81 | 47.0m |

d=10626, n_fit=28888, n_val=3632, n_test=12040.
Lift widths share one Gaussian R column prefix; ORF uses orthogonal d x d blocks scaled to unit row norm.
