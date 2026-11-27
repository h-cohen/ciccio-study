# Spec x12_gpu — GPU fast path for offline probes (EXPLORATORY infrastructure)

Goal: cut probe turnaround from hours to minutes. User allowed GPU use (2026-11-26). Usable GPUs:
0, 1, 2, 4, 6, 7 (RTX 2080 Ti, 11 GB; GPUs 3 and 5 report driver errors). One GPU per process.
Check free memory (nvidia-smi -i <id>) before use; never use a GPU with > 500 MiB used.

## Components (new files only; do not modify existing src files)
1. Environment: add a CUDA-enabled PyTorch for sm_75 via uv (e.g. an optional extra `gpu` with the
   PyTorch CUDA 12.x wheel index configured in pyproject per uv docs). Do not break the CPU env used by
   running jobs: verify `uv lock --check` and that `uv run pytest -q` still passes; if switching torch
   would disturb running jobs, use a separate uv project in gpu/ with its own pyproject + lock, importing
   repo src via PYTHONPATH.
2. Feature cache: src/featcache.py — compute a named feature set (x4 Q3 MiniRocket+extras; x10b MR+extras;
   ROCKET PPV+MAX; envelope variants) once per (dataset, seed, split) and store float32 .npy under
   cache/ (gitignored) with a JSON manifest (config, seed, shapes, git hash).
3. GPU solver: src/gpu_ridge.py — standardize -> optional ReLU lift (fp32 matmul on GPU, chunked) ->
   ridge for all lambdas: primal eigh when d' <= n, dual (n x n Gram) eigh otherwise; eigh in float64 on
   GPU if it fits, else float32 with a documented check; accuracy for all lambdas; lambda on val.
   Also exact arc-cosine kernel ridge (dual) on GPU.
4. CLI: uv run python -m src.gpu_probe --dataset grabmyo --features <name> --head {ridge,lift,arccos}
   --M 20000 --gpu <id> --seed 0.

## Acceptance (must pass before any new probe)
Reproduce on GPU, same seed/split: x4 Q4 GrabMyo lift 20k = 73.11 (+-0.3) and x7 GrabMyo arc-cos = 82.86
(+-0.3). Report wall time per step vs the CPU runs (1224 s and 1627 s).

## Output
experiments/reports/x12_report.md (<= 20 lines): env changes, GPUs used, acceptance numbers, timings.
