# TRACE

**Temporal-Spectral Reconstruction for Adaptive Class Expansion**

Code for *TRACE: Memory-Efficient Time Series Class-Incremental Learning via
Temporal-Spectral Reconstruction*.

TRACE learns a shared representation on the initial task, freezes it, and fits
one independent autoencoder per incoming class. Recognition compares feature
reconstruction errors across every seen class. Historical samples are not
retained or replayed by the learner.

The CLI loads arrays and constructs tasks in memory. Replay-free storage refers
to retained learner state; the dataset-loading pipeline is not a streaming
data service.

## Installation

Python 3.10 or newer is required. Install PyTorch for your CPU or CUDA environment,
then install the package from this directory:

```bash
python -m pip install -e .
```

The CPU checks have been run with Python 3.10, PyTorch 1.13.1 and NumPy 1.23.5.

## Quick start

Run the small synthetic two-task engineering example:

```bash
python train.py --demo --output runs/demo
python -m unittest discover -s tests -v
```

The demo uses reduced training budgets. Its accuracies are not benchmark results.
Training outputs a compact inference checkpoint (`model.pt`) and an evaluation
report (`metrics.json`). Output directories must not already exist.

## Data

Provide a local NPZ archive containing the following arrays:

| Key | Shape | Meaning |
| --- | --- | --- |
| `x_train` | `[N, L, C]` | Development training sequences |
| `y_train` | `[N]` | Integer class labels |
| `x_val`, `y_val` | Same layout | Optional development validation pool |
| `x_test`, `y_test` | Same layout | Official held-out evaluation samples |

Sequences must be finite, real-valued, fixed-length arrays. Use zero-based or
other integer class labels consistently across splits. Each development class
needs at least ten samples. The input must be long enough to support four
pooling blocks after temporal-spectral concatenation (at least ten time steps).
Both development and test must cover the same classes.

If validation archives exist, they are pooled with development training data.
A fresh class-stratified 80/10/10 development split is created: the first and
last partitions are merged for fixed-hyperparameter fitting, and the middle
10% selects the stopping epoch. Test arrays are loaded separately by the
evaluation observer after fitting and never passed to the learner.

For processed data from the [TSCIL framework](https://github.com/zqiao11/TSCIL),
convert one dataset directory containing `x_train.pkl`, `state_train.pkl`,
`x_test.pkl`, `state_test.pkl`, and optional validation counterparts:

```bash
python tools/convert_processed.py --source datasets/HAR_inertial --output data/har.npz
```

Only use pickle files from sources you trust. This converter changes the storage
format; it does not download data or implement raw-sensor preprocessing. Dataset
files and trained weights are not distributed with this package.

## Train

```bash
python train.py --data data/har.npz --config configs/har.json --output runs/har --device cuda
```

Dataset profiles are provided for HAR, UWave, DailySports, WISDM and GrabMyo.
They select the paper's input normalization and dropout settings. Other model
and training defaults are defined in `TraceConfig`; override them in a JSON
configuration file when using your own data.

The default stream uses two new classes per task and a fresh class permutation.
To choose your own arrival order, provide a JSON list of all development class
labels using `--class-order path/to/order.json`. No historical benchmark
partitions, arrival lists or initialization identities are bundled. For exact
control of data partitions, construct `Task` objects through the Python API.

## Method

1. Concatenate each channel's raw signal with the magnitude of its orthonormal
   real FFT along the time axis, then apply the configured input normalization.
2. Supervise a four-block CNN on the initial task using a temporary linear head.
   Blocks use kernel size 5, ReLU, channel LayerNorm, MaxPool2 and dropout. Their
   widths are 64, 128, 256 and 128; pooled block outputs form 576-D features.
3. Restore the best early-stop CNN and discard the head. Fit feature means and
   population standard deviations using only initial-task fitting features,
   clamp deviations at 0.001, and freeze the mapping permanently.
4. Fit each incoming class with an independent `576 -> 128 -> 20 -> 128 -> 576`
   autoencoder. Minimize half the summed squared reconstruction error, restore
   its best early-stop checkpoint, and freeze it permanently.
5. Predict the seen class with the smallest dimension-averaged reconstruction
   error. Evaluation uses FP32 forward passes and FP64 error accumulation.

CNN training uses Adam, learning rate 0.001, OneCycle scheduling, batch size 64,
up to 100 epochs and early-stop patience 5. AE training uses Adam, learning rate
0.001, batch size 32, up to 500 epochs and patience 20. Both clip gradient norm
at 1. Each default AE has 153,428 parameters, approximately 0.5853 MiB in FP32.

Frozen historical score functions stay unchanged as classes arrive. Prediction
can still change when newly added classes compete for the same query.

This is a standalone implementation of the method. Random initialization and
new development partitions mean a run is not a byte-for-byte reconstruction of
a historical evaluation panel. The package contains no comparison algorithms
or previously recorded research results.

## Python API

```python
from trace_cil import TRACE, TraceConfig
from trace_cil.data import Task

learner = TRACE(input_channels=9, config=TraceConfig(), device="cpu")
learner.fit_task(Task(x_fit, y_fit, x_early, y_early))
# Repeat fit_task with each new task's arrays; old data are not needed.
labels = learner.predict(x_query)
learner.save("model.pt")
restored = TRACE.load("model.pt")
```

`score(x_query)` returns positive reconstruction MSE columns and their class
labels. A checkpoint contains only model parameters, frozen statistics, class
labels and the model configuration. It excludes training data, optimizer state
and the temporary classification head.

For command-line inference, save queries as an NPZ archive with an `x` array:

```bash
python predict.py --checkpoint runs/har/model.pt --data data/queries.npz --output runs/predictions.npz
```

The output contains `prediction`, `scores` and `classes`; score columns follow
the saved `classes` order and lower scores are better.

## Evaluation

Every stage evaluates each previously seen task against all seen-class AEs.
`metrics.json` includes the lower-triangular task accuracy matrix, final
task-equal accuracy, average incremental accuracy, old/current task accuracy,
forgetting and backward transfer. Accuracies are percentages; differences are
percentage points. Single-task forgetting and backward transfer are zero.

## License and provenance

Distributed under the Apache License, Version 2.0. The shared CNN architecture
and normalization code are adapted from TSCIL; attribution and modification
details are retained in [NOTICE](NOTICE). See [LICENSE](LICENSE).
