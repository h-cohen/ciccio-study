# Sub-agent task: N5B-GPU — rerun the 3 PREREG_N5b cells on the SAME device as the original arm

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. `cd` there first.
Do it YOURSELF: no delegation, no automations. Bounded commands; never wait idle on a run.
Context: the CPU reruns in `results/raw_n5b/m15000/` did not exercise the guard (device change, not rule). The
original arm ran with `--device cuda:0` (fp32 Gram accumulated on GPU, eigh on CPU). The confirmatory rerun must
match that device. The N5 sweep may still be running (M=20000): do not touch it.

## Do
1. Find the GPU the original WISDM M=15000 cells used (`device: cuda:0` in their metrics.json; map by UUID — one
   card breaks `nvidia-smi` indexing, use `nvidia-smi --query-gpu=uuid,... --id=<uuid>` or torch). Check its free
   memory; if the sweep occupies it, use another healthy 2080 Ti only if the original used the same GPU model.
2. Move the CPU reruns aside: `mv results/raw_n5b/m15000 results/raw_n5b_cpu/m15000` (keep them; do not delete).
3. Launch, detached (`nohup`), `--device cuda:0` (the same CUDA device as the original), `--g-input n4`, primal,
   `--lambda-guard n5b`, out `results/raw_n5b/m15000/`: wisdm o0 s1, o0 s2, o0 s4. Sequential or parallel per GPU
   memory. PIDs -> `experiments/pids/n5b_gpu_<cell>.pid`.
4. Also, as a determinism control, launch the same command with `--lambda-guard none` for wisdm o0 s1 only, out
   `results/raw_n5b_ctrl/m15000/`. It should reproduce the original collapse (43.24) if GPU numerics are repeatable.
5. Verify progress after ~10 min, write status line, EXIT.

## Status line in `experiments/AGENT_STATUS.md`
`<time> | N5B-GPU | STATUS ok|failed | GPU uuid <...>; 3+1 runs pids <...> | NEXT orchestrator waits`
## Allowed
`mv` of `results/raw_n5b/m15000`; write `results/raw_n5b/`, `results/raw_n5b_ctrl/`, `experiments/logs/n5b_*`,
`experiments/pids/n5b_*`.
## Forbidden
Code edits; touching the running sweep or the GPU memory it uses; `rm`; `pkill`; git.
