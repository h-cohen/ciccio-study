# x13_novel — training-free analytic recipes (GrabMyo first, then WISDM; seed 0, 80/10/10 split, lambda on val logspace(-6,7,27), test reporting only).
| probe | dataset | features | pooling | head | d | val | test | lambda | mem MiB | time |
|---|---|---|---|---|---|---|---|---|---|---|
| N1 | grabmyo | base | ppv+max+mpv+lspv | lift20k | 39984 | 69.03 | 69.56 | 1e+04 | 1526 | 315s |
| N1 | grabmyo | base | ppv+max+mpv+lspv | ridge | 39984 | 64.56 | 64.88 | 3.16e+04 | 6099 | 182s |
| N1 | grabmyo | base | ppv+max | lift20k | 19992 | 71.53 | 71.35 | 3.16e+03 | 1526 | 128s |
| N1 | grabmyo | base | ppv+max | ridge | 19992 | 62.94 | 63.50 | 3.16e+03 | 1525 | 125s |
| N1 | grabmyo | base | ppv+mpv | lift20k | 19992 | 71.97 | 72.52 | 3.16e+03 | 1526 | 191s |
| N1 | grabmyo | base | ppv+mpv | ridge | 19992 | 64.12 | 65.32 | 1e+04 | 1525 | 114s |
| N1 | grabmyo | base | ppv | lift20k | 9996 | 70.51 | 70.43 | 3.16e+03 | 1526 | 58s |
| N1 | grabmyo | base | ppv | ridge | 9996 | 62.56 | 63.75 | 3.16e+03 | 381 | 56s |
| N2 | grabmyo | spec+bandpower | ppv+max | lift20k | 20216 | 61.51 | 61.53 | 3.16e+04 | 1526 | 79s | (pre-fix, invalid)
| N2 | grabmyo | spec+bandpower | ppv+max | lift20k | 20216 | 61.32 | 61.59 | 3.16e+04 | 1526 | 233s | (post-fix rerun)
| N2 | grabmyo | spec+bandpower | ppv+max | ridge | 20216 | 58.43 | 58.55 | 3.16e+04 | 1559 | 134s |
| N3 | grabmyo | spat+fbcov | ppv+max | lift20k | 21616 | 69.22 | 69.30 | 1e+04 | 1526 | 88s | (pre-fix, invalid)
| N3 | grabmyo | spat+fbcov | ppv+max | lift20k | 21616 | 69.52 | 69.61 | 1e+04 | 1526 | 78s | (post-fix rerun)
| N3 | grabmyo | spat+fbcov | ppv+max | ridge | 21616 | 64.87 | 64.48 | 1e+04 | 1783 | 128s |
| N4 | grabmyo | base | ppv+max | ens2x20k | 19992 | 73.40 | 73.66 | 3.16e+03 | 3052 | 264s |
| N4 | grabmyo | base | ppv+max | ens4x20k | 19992 | 74.56 | 75.19 | 1e+03 | 6104 | 414s |
| N4 | grabmyo | base | ppv+max | ens8x20k | 19992 | 76.07 | 76.38 | 1e+03 | 12208 | 457s |
| N4 | grabmyo | base | ppv+max | width160k | 19992 | 78.30 | 77.43 | 1e+04 | 3183 | 329s |
| N4 | grabmyo | base | ppv+max | width40k | 19992 | 73.57 | 73.80 | 1e+04 | 3183 | 135s |
| N4 | grabmyo | base | ppv+max | width80k | 19992 | 75.41 | 75.26 | 1e+04 | 3183 | 252s |
| N5 | grabmyo | base | ppv+max | lda1024 | 19992 | 61.18 | 61.85 | n/a | 142 | 342s |
| N5 | grabmyo | base | ppv+max | lda256 | 19992 | 57.98 | 58.71 | n/a | 24 | 133s |
| N5 | grabmyo | base | ppv+max | lda512 | 19992 | 59.47 | 59.95 | n/a | 55 | 232s |
| N5 | grabmyo | base | ppv+max | qda1024 | 19992 | 33.89 | 34.98 | n/a | 142 | 412s |
| N5 | grabmyo | base | ppv+max | qda256 | 19992 | 58.29 | 58.94 | n/a | 24 | 58s |
| N5 | grabmyo | base | ppv+max | qda512 | 19992 | 52.12 | 53.88 | n/a | 55 | 252s |
| N6 | grabmyo | base | ppv+mpv | width160k | 19992 | 79.27 | 78.70 | 1e+04 | 3183 | 624s |
| N6 | grabmyo | desc+bandpower+fbcov | ppv+max | width160k | 21840 | 76.13 | 76.27 | 1e+04 | 3183 | 396s |
| N6 | grabmyo | desc+fbcov | ppv+max | lift20k | 21616 | 69.93 | 70.19 | 1e+04 | 1526 | 181s |
| W | wisdm | base | ppv+max | ens8x20k | 19992 | 84.01 | 84.15 | 316 | 12208 | 635s |
| W | wisdm | base | ppv+max | width160k | 19992 | 85.21 | 85.40 | 316 | 807 | 1393s |
| W | wisdm | base | ppv+mpv | width160k | 19992 | 85.37 | 86.29 | 31.6 | 807 | 386s |
| W | wisdm | desc+bandpower+fbcov | ppv+max | width160k | 20040 | 85.21 | 85.17 | 1 | 807 | 307s |
| W | wisdm | desc+fbcov | ppv+max | width160k | 20016 | 84.93 | 85.38 | 1e+03 | 807 | 1393s |

mem MiB = fp32 retained state for an incremental deployment (ridge: (d+1)^2; lift: (M+1)^2; ensemble: K(M+1)^2; width: n_fit^2; qda/lda: d*p + C(p^2+p)); peak VRAM is in metrics.json. `*` = lambda at grid edge.
Features: base = [x,|x|,env] conv channels; spec = +log rFFT mag channels +8-band log powers; spat = +bipolar 0-15/16-27 channels +4-band filter-bank cov (406/band); desc = base conv + descriptor blocks only. Bars: GrabMyo 73.11 (TRACE 82.46), WISDM 81.59 (TRACE 80.02).
Findings (GrabMyo, val-selected; N2/N3/N5 use the first-pass ppv+max winner): amplitude poolings help every head (ridge ppv 62.56 -> all-four 64.56; lift ppv 70.51 -> ppv+mpv 71.97); N2 spectral and N3 spatial channels HURT (-10.2 / -2.0 val at 20k) and the N6 descriptor combination is below base (76.13); K-lift ensembles never beat one lift of the same K*20k width (73.40 vs 73.57, 74.56 vs 75.41, 76.07 vs 78.30 val); N5 peaks at LDA-1024 (61.18). Best: base ppv+mpv with a single 160k lift (79.27 val / 78.70 test), WISDM 85.37 val / 86.29 test vs the 81.59 bar; the exact arc-cos kernel (82.86 GrabMyo) is still unreached.
Infra: x12 arc-cos acceptance PASS (82.87 vs 82.86 +-0.3); N1 PPV block == aeon MiniRocket with max|diff| = 0.0 (bit-exact, univariate and 28-channel, real and synthetic data); N5 class statistics == batch statistics and order-invariant; lift/width heads match a float64 normal-equation reference; tests/test_x13.py 16/16 pass. Ridge uses float32 Cholesky for d > n/2 (lambda < ~1e-3 is jitter-floored, recorded in checks.chol_jitter_abs).
