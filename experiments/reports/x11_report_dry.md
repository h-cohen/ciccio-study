# x11_rocket — original ROCKET (PPV + MAX) on GrabMyo (EXPLORATORY)
Protocol: offline, GrabMyo, seed 0, identity input norm, per-class 80/10/10 split, aeon Rocket(normalise=False, n_kernels=10000) -> 20000 features; lambda on val over logspace(-6,7,27); test reporting only.  One process, 16 threads.  Verified aeon column order (installed aeon source, aeon/transformations/collection/convolution_based/_rocket.py::_apply_kernels): `_X[i, a3] = _ppv; _X[i, a3 + 1] = _max`, i.e. even columns (0, 2, 4, ...) are PPV in [0, 1] and odd columns (1, 3, 5, ...) are MAX. (The class docstring's 'first ... max' wording contradicts the code; the code and a [0, 1] range check confirm PPV-even.) K2 therefore uses columns 0::2 for PPV-only and 1::2 for MAX-only.
Baselines (same split, test): MiniRocket+extras Head A 65.83, lift20k 73.11; TRACE 82.46.  K5 runs only if K4 val > 73.11.  time = run wall time (K1/K3 include their ROCKET transform; K2 shares the K1 transform and K4/K5 share the K3 transform).

| run | features | d | head | val | test | lambda (edge) | time |
|---|---|---|---|---|---|---|---|
| K1 | ROCKET PPV+MAX (raw x) | 400 | A | 43.33 | 43.25 | 316.2 | 4s |
| K2-PPV | ROCKET PPV only (raw x) | 200 | A | 37.33 | 38.00 | 316.2 | 0s |
| K2-MAX | ROCKET MAX only (raw x) | 200 | A | 41.67 | 36.50 | 1000 | 0s |
| K3 | ROCKET PPV+MAX on [x,|x|,env] + EMG/cov extras | 1030 | A | 43.67 | 43.50 | 1000 | 2s |
| K4 | K3 features -> ReLU lift M=400 | 400 | B | 37.00 | 35.50 | 1000 | 0s |
| K5a | K3 features -> ReLU lift M=600 | 600 | B | 40.00 | 38.50 | 3162 | 1s |
| K5b | MiniRocket 200 + ROCKET-MAX + extras -> ReLU lift M=400 | 400 | B | 36.67 | 36.00 | 1000 | 2s |
| K1 | ROCKET PPV+MAX (raw x) | 400 | A | 43.33 | 43.25 | 316.2 | 5s |
| K2-PPV | ROCKET PPV only (raw x) | 200 | A | 37.33 | 38.00 | 316.2 | 0s |
| K2-MAX | ROCKET MAX only (raw x) | 200 | A | 41.67 | 36.50 | 1000 | 0s |
| K3 | ROCKET PPV+MAX on [x,|x|,env] + EMG/cov extras | 1030 | A | 43.67 | 43.50 | 1000 | 2s |
| K4 | K3 features -> ReLU lift M=400 | 400 | B | 37.00 | 35.50 | 1000 | 0s |
| K5a | K3 features -> ReLU lift M=600 | 600 | B | 40.00 | 38.50 | 3162 | 1s |
| K5b | MiniRocket 200 + ROCKET-MAX + extras -> ReLU lift M=400 | 400 | B | 36.67 | 36.00 | 1000 | 2s |
