# x12_gpu — GPU fast path for offline probes (EXPLORATORY infrastructure); spec experiments/specs/x12_gpu.md
Env: isolated uv project `gpu/` (own pyproject + uv.lock + .venv): torch 2.5.1+cu121 (sm_75), numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.1, aeon 1.6.0, numba 0.68.1; repo `src` imported from the repo root. Root env untouched: `uv lock --check` OK, `uv run pytest -q` = 152 passed (the only failures, 13, are in the untracked tests/test_x13.py of a parallel workstream; no tracked test fails). No existing src file modified.
New files: `src/featcache.py` (named sets x4q3, x4q1, x2p4, x10b, rocket, rocket_env -> float32 .npy under `cache/` + manifest with config/seed/shapes/git hash), `src/gpu_ridge.py`, `src/gpu_probe.py`, `gpu/pyproject.toml`+`uv.lock`, `cache/.gitignore`. CLI: `uv run --project gpu python -m src.gpu_probe --dataset grabmyo --features x4q3 --head {ridge,lift,arccos} --M 20000 --gpu <id> --seed 0`.
GPUs: physical GPU 2 only (RTX 2080 Ti, 11 GB), one process at a time, nvidia-smi gate (refuses > 500 MiB used); GPUs 0/1/4/6/7 idle, 3/5 driver-broken.
Acceptance (GrabMyo, seed 0, same per-class 80/10/10 split; test reporting only):

| run | head | d | val | test | CPU ref | Δ | lambda |
|---|---|---|---|---|---|---|---|
| x4 Q4 | lift M=20000 | 20000 | 72.77 | 73.15 | 73.11 | +0.04 | 1e4 |
| x7 K1 | arc-cos | 10626 | 83.51 | 82.87 | 82.86 | +0.01 | 1e-3* |
| x4 Q3 | ridge | 10626 | 66.19 | 65.83 | 65.83 | 0.00 | 1e4 |

Both acceptance checks PASS (tolerance ±0.3); `*` = lambda on the grid edge (as on CPU).
Wall time per step, CPU -> GPU (s): lift: features+standardize 156.8+12.8 -> 3.9+19.3 (cached features), lift 0 -> 5.6 (stats+gram), gram+eigh 1017.5 -> 3.2+15.6, solve/eval 33.8 -> 2.9; head 1223.5 -> 33.9 (36x).
arc-cos: shared inner products + kernel build 89.6+51.2 -> 70.4 (fp64 inner products, fp32 storage), eigh 1472.1 -> 21 Cholesky 18.9, grid/test 13.6 -> 0.4; head 1626.5 -> 89.5 (18x). Total incl. cache load + standardization: 119.9 s.
Precision: fp64 eigh needs 12.8 GiB (d'=20001) and fp32 eigh 13.3 GiB (n=28888), both > 11 GiB, so fp32 eigh with recorded checks (lift: min/max eig 56/1.3e8, factorisation residual 4.7e-7, submatrix fp32-vs-fp64 rel 1.1e-6); arc-cos uses the documented per-lambda fp32 Cholesky fallback (system residual 3.6e-4). Cached Q3 features match the x7 float64 cache to 5e-8 relative.
