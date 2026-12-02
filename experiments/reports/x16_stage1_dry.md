# x16_rosa — Stage 1 (offline, seed 0) DRY RUN

Spec: `experiments/specs/x16_rosa.md`. Offline per-class 80/10/10 dev split (x1 split), GrabMyo then WISDM, seed 0. Features are cached raw F-R (ROCKET PPV-only on [x, |x|, env] + x4 Q3 covariance log-map) and F-M (MiniRocket, biases fitted on task-0 fit rows + covariance); scaling a = task-0 fit standardisation, b = data-free (PPV-0.5)/0.5 and covariance /sqrt(cov_dim); shared projection R ~ N(0, 1/p) seeded, z = R phi. Hyperparameters chosen on VAL only; test reported, never selected. MiB = atlas state k(p+pr+1) fp32 per class (plus ridge state for +R); R MiB = the p x d projection, regenerable from its seed. `*` marks the VAL-best config per dataset.

Stage 0 (x14 ingredients, best VAL seen in the x14 logs): H1 class-subspace residual 59.61, H2 prototypes 71.23 (GrabMyo).

| sel | dataset | features | scaling | p | k | r | variant | val | test | MiB | R MiB | time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|  | grabmyo | F-M | a | 32 | 2 | 2 | ROSA | 20.25 | 20.50 | 0.01 | 0.12 | 3s |
|  | grabmyo | F-R | a | 32 | 2 | 2 | ROSA | 6.50 | 7.30 | 0.01 | 0.10 | 3s |
| * | grabmyo | F-R | b | 32 | 2 | 2 | ROSA | 23.00 | 23.90 | 0.01 | 0.10 | 2s |

VAL-selected (grabmyo): ROSA, features F-R, scaling b, p=32, k=2, r=2 -> val 23.00, test 23.90, retained 0.01 MiB (+R 0.10 MiB).

