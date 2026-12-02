# x7_kernel_ceiling — exact kernel ridge ceilings (EXPLORATORY); spec experiments/specs/x7_kernel_ceiling.md; seed 0; float64; dual ridge, lambda on val over logspace(-3,7,21); test reporting only; `*` = grid edge.
| dataset | kernel | g | lambda | val acc | test acc | time |
|---|---|---|---|---|---|---|
| grabmyo | K1 arc-cosine | — | 0.001* | 83.51 | 82.86 | 1627s |
| grabmyo | K2 RBF | 0.25 | 0.001* | 79.98 | 79.70 | 1680s |
