# x11_rocket — original ROCKET (PPV + MAX) on GrabMyo (EXPLORATORY)
Protocol: offline, GrabMyo, seed 0, identity input norm, per-class 80/10/10 split, aeon Rocket(normalise=False, n_kernels=10000) -> 20000 features; lambda on val over logspace(-6,7,27); test reporting only.  One process, 16 threads.  Verified aeon column order (installed aeon source, aeon/transformations/collection/convolution_based/_rocket.py::_apply_kernels): `_X[i, a3] = _ppv; _X[i, a3 + 1] = _max`, i.e. even columns (0, 2, 4, ...) are PPV in [0, 1] and odd columns (1, 3, 5, ...) are MAX. (The class docstring's 'first ... max' wording contradicts the code; the code and a [0, 1] range check confirm PPV-even.) K2 therefore uses columns 0::2 for PPV-only and 1::2 for MAX-only.
Baselines (same split, test): MiniRocket+extras Head A 65.83, lift20k 73.11; TRACE 82.46.  K5 runs only if K4 val > 73.11.  time = run wall time (K1/K3 include their ROCKET transform; K2 shares the K1 transform and K4/K5 share the K3 transform).

| run | features | d | head | val | test | lambda (edge) | time |
|---|---|---|---|---|---|---|---|
| K1 | ROCKET PPV+MAX (raw x) | 20000 | A | 65.86 | 65.68 | 3162 | 3083s |
| K2-PPV | ROCKET PPV only (raw x) | 10000 | A | 65.89 | 65.88 | 3162 | 2293s |
| K2-MAX | ROCKET MAX only (raw x) | 10000 | A | 56.50 | 56.39 | 1e+04 | 2152s |
| K3 | ROCKET PPV+MAX on [x,|x|,env] + EMG/cov extras | 20630 | A | 67.54 | 67.97 | 3162 | 5256s |
| K4 | K3 features -> ReLU lift M=20000 | 20000 | B | 75.08 | 74.78 | 3162 | 2286s |
| K5a | K3 features -> ReLU lift M=40000 | 40000 | B | 76.82 | 77.26 | 3162 | 5628s |
| K5b | MiniRocket 10000 + ROCKET-MAX + extras -> ReLU lift M=20000 | 20000 | B | 73.10 | 73.01 | 3162 | 2779s |
