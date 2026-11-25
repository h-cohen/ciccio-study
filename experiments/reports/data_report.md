# TSCIL benchmark — code, data and protocol (discovery report)

Status: **OK**. Official repo cloned, all five datasets downloaded and loaded. Loader + tests pass.
Repo: <https://github.com/zqiao11/TSCIL>, commit `5a8aee4` (2026-04-16), Apache-2.0.
Paper: Qiao et al., *Class-incremental Learning for Time Series: Benchmark and Evaluation*, KDD 2024
(arXiv:2402.12035). Local paths: code `third_party/TSCIL/`, data `data/processed/<Dataset>/`
(pickles), archives `data/raw/zips/`, `data/saved/*` symlinks (the code expects `./data/saved`).
Data source: Google Drive folder linked in `TSCIL/README.md` "Setup" (processed `.pkl`; no need to
re-run their raw-data scripts). Download is scripted in `scripts/download_tscil_data.sh`.
## 1. Arrays and splits (exact, from the benchmark pickles)

| dataset | C×L | train N | val N | test N | classes | tasks (all / val / exp) |
|---|---|---|---|---|---|---|
| har | 9×128 | 6616 | 736 | 2947 | 6 | 3 / 3 / 3 |
| uwave | 3×315 | 806 | 90 | 3582 | 8 | 4 / 4 / 4 |
| dailysports | 45×125 | 6480 | – | 2160 | 18 | 9 / 3 / 6 |
| wisdm | 3×200 | 18184 | – | 6062 | 18 | 9 / 3 / 6 |
| grabmyo | 28×128 | 36120 | – | 12040 | 16 | 8 / 3 / 5 |

`load_dataset(name)` returns float32 `(N, C, L)` + int64 labels (canonical `0..C-1`), transposed from
the pickles' `(N, L, C)`. Per-class train counts: HAR 894–1270, UWave 93–115, DSA 360, WISDM 934–1079,
GRABMyo 2257/2258; test: DSA 120, GRABMyo 752/753, WISDM 311–360.

Exact per-dataset test N equals `len(x_test.pkl)`. `x_train.pkl` is the pre-early-stop pool; the "val"
column exists only for HAR/UWave (`x_val.pkl`, a 10% slice of the official TRAIN split,
`train_test_split(test_size=0.1, random_state=0)`).
## 2. Preprocessing (from `third_party/TSCIL/data/*.py`)

| dataset | source → processing | split |
|---|---|---|
| har | UCI HAR raw inertial signals, 9 channels (total acc, body acc, body gyro × xyz), L=128, no resampling; labels 1..6 → 0..5 | official test 2947; official train 7352 → 6616 train + 736 val (`random_state=0`) |
| uwave | UEA `UWaveGestureLibraryAll` X/Y/Z ARFF, L=315, 3 channels; labels 1..8 → 0..7 | official TEST 3582; TRAIN 896 → 806 + 90 val (`random_state=0`) |
| dailysports | UCI Daily & Sports: 45 channels, L=125, one file per 60 segments; activity 16 discarded → 18 classes (label shift for 17–19); no resampling | no official split → 75/25 stratified, `random_state=0` (6480/2160) |
| wisdm | WISDM 1.1 phone accelerometer, 20 Hz, 51 subjects (IDs 1600–1650), 3 channels; sliding window 200 / stride 200 (`tsai.SlidingWindow`, zero pad); classes A..S minus N = 18 | 75/25 stratified, `random_state=0` (18184/6062) |
| grabmyo | PhysioNet GRABMyo session 1, 43 subjects × 7 trials × 16 gestures (rest dropped); forearm+wrist = 28 channels; resample 10240 → 1280 (2048→256 Hz); window 128 / stride 128 | 75/25 stratified, `random_state=0` (36120/12040) |

DSA/GrabMyo/WISDM contain no subject-held-out split: all subjects appear in train and test
(deliberate, see paper §4.1).
## 3. Class order and task stream

- **Random per run, not fixed.** `utils/stream.py::get_cls_order` (L181–188) draws
  `np.random.shuffle(np.arange(C))` after `seed_fixer(args.seed + run)` (`utils/utils.py` L99–107);
  default seed 1234, runs 0–4 (`experiment/tune_config.py`). Equivalent:
  `np.random.RandomState(1234 + run).permutation(C)`. Reproduced by `tscil_data.class_order`.
- Fixed lists exist only for `--fix_order` (`utils/setup_elements.py` L87–94, default False):
  har `[0..5]`, uwave `[0,2,1,3,4,6,5,7]`, dailysports/wisdm `[0..17]`, grabmyo `[0..15]`.
- Exact example orders (seed 1234): uwave run0 `[2,1,6,0,4,5,3,7]`, run1 `[0,1,5,4,7,6,2,3]`,
  run2 `[2,6,0,5,4,1,7,3]`, run3 `[5,0,6,7,2,4,1,3]`, run4 `[1,0,3,7,2,5,6,4]`;
  har run0 `[2,1,5,0,4,3]`. DSA and WISDM (both C=18) get identical orders from the same seed.
- All datasets use **2 classes per task** (`n_classes_per_task = C // n_tasks`, L85).
- `IncrementalTaskStream` (L19–33): `val` = first 3 tasks (HAR/UWave: all tasks); `exp` = remaining
  tasks and, crucially, **the exp stream only sees `order[n_tasks_val*2:]`, relabelled from 0**. Run 0:
  DSA 12 classes 4320/1440, WISDM 12 classes 12032/4010, GrabMyo 10 classes 22575/7525 (5 tasks);
  HAR/UWave exp = full sequence. Verified against their own `setup_offline` (arrays and labels equal).
- Task data split: `make_valid_from_train(cut=0.9)` (L132–152) shuffles each class with
  `torch.randperm` and keeps 90/10 for train/early-stop; the benchmark test set is never used for
  training or stopping. HAR/UWave additionally use `x_val.pkl` as the val-stream test set (L55–57).
- Metrics (`utils/metrics.py`): `A_T` = mean over tasks of task-test accuracy at the end; average
  forgetting; `A_cur` = mean diagonal. Paper Offline: HAR 93.9±0.6 (BN) / 92.5±0.8 (LN); UWave
  96.6±0.7 / 94.7±0.7.
## 4. Input normalization (important)

- Paper protocol: **no fitted z-score**. A *non-trainable, per-sample* norm layer sits before the
  encoder (`models/base.py` L14–19): InstanceNorm over time for UWave, LayerNorm over channels for
  HAR/DSA/GrabMyo, none for WISDM (paper §4.2.2). Nothing is estimated from the data.
- A z-score path exists only for `agent=Offline` and only if `--input_norm ZScore`
  (`experiment/exp.py` L24–29): per-channel mean/std over the whole offline training array, applied to
  train/val/test. That is not used for the reported CIL results.
- **Our project's protocol differs:** PREREG's task-0-fitted feature standardization is a fitted
  statistic, whereas TSCIL normalizes each sample independently. Decide explicitly whether MiniRocket
  sees raw channels (TSCIL-like) or task-0 z-scored channels; document it as a deviation if kept.
## 5. Loader and tests

`src/tscil_data.py`: `load_dataset(name)`, `load_val_set(name)`, `class_order(name, run, seed)`,
`preset_order`, `task_classes(name, order, split)`, `zscore_fit/apply`; shape/dtype/NaN/label
assertions, `TSCIL_DATA_ROOT` override. `tests/test_data.py` checks exact shapes, class counts,
label counts, order determinism/splits: `uv run pytest -q` → **13 passed**.
## 6. Offline CNN baseline on CPU

Machine has no usable GPU (`nvidia-smi` driver error); torch sees CPU only. Measured with their CNN
(4 conv blocks, 128 dims, batch 64, fwd+bwd, 20 threads): UWave 51 ms/batch → 0.67 s/epoch → **~1.1 min
for 100 epochs**; HAR 26 ms/batch → 2.7 s/epoch → **~4.5 min for 100 epochs** (val eval adds ~10–30%).
A 1-epoch smoke run of the official script completed in 3.6 s incl. data load. So **yes: either dataset
is comfortably under 1 hour** (5 runs still < 35 min). Exact command (not yet run in full):

```sh
CUDA_VISIBLE_DEVICES="" PYTHONPATH=third_party/TSCIL \
uv run --extra baseline python third_party/TSCIL/main_config.py \
  --data uwave --agent Offline --norm BN --input_norm IN --runs 1 --batch_size 64 --epochs 100
# HAR: --data har --input_norm LN
```

`uv sync --extra baseline` installs CPU torch/torchvision plus `tsai` (their data scripts import it),
matplotlib/seaborn/numba/psutil; tsai 0.2.17 needs `pytz` and `ipython` (pinned in the extra).
Caveats: `main_config.py` defaults `--batch_size 32` (paper uses 64) and `--patience 20`; it redirects
stdout through a Logger whose `flush()` is a no-op, so `log.txt` may stay empty — read `result.pkl`
(it records `acc_array_test`, accuracy after the single joint training).
## 7. Blockers / discrepancies

- None blocking. Paper Table 1 lists DSA 6840/2280 but the shipped pickles (18 classes, activity 16
  dropped) contain 6480/2160 — the table appears to include the discarded class. Use 6480/2160.
- The Drive folder also holds unrelated datasets (`mmfi_*`, 3.7 GB); only the five zips are needed.
- `main_config.py`'s `--agent` choices list has a missing comma (`ER_Sub` + `Mnemonics`); harmless here.
- Reproduction command above uses `main_config.py`, not `main_tune.py` (Ray Tune, GPU); the paper's
  Offline numbers come from the tuned path, so expect small deviations from a single untuned run.
