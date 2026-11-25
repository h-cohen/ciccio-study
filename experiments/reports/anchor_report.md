# TSCIL Offline CNN sanity anchor — UWave (CPU), 2026-11-25

## Command
```sh
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
uv run --extra baseline python experiments/pids/_launch.py \
  # wrapper sets torch.set_num_threads(8) and runs third_party/TSCIL/main_config.py with:
  --data uwave --agent Offline --norm BN --input_norm IN \
  --batch_size 64 --epochs 100 --runs 5
```
Launched with `nohup` → `experiments/logs/anchor_uwave.log`, PID in `experiments/pids/anchor_uwave.pid`.
Data path: TSCIL expects `data/saved/UWave`; symlinked `third_party/TSCIL/data/saved` → `data/processed`.
Runtime ~7 min. Results from `result.pkl` (`acc_array_test`) in
`third_party/TSCIL/result/exp/debug/CNN_uwave/Offline_BN_Nov-25-19-44-11/`.

## Per-run test accuracy (%)
| run 0 | run 1 | run 2 | run 3 | run 4 |
|---|---|---|---|---|
| 96.01 | 97.04 | 96.96 | 96.90 | 95.17 |

**Mean ± SD: 96.42 ± 0.81** (SD over 5 runs, ddof=1).

## Verdict
REPRODUCED — mean 96.42 is within 2 pt of the paper reference 96.6 ± 0.7 (Qiao et al.,
Offline UWave BN); also consistent with TRACE's offline UWave (95.02). CPU-only, 8 threads.
