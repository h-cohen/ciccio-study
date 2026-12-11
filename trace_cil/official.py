"""Thin adapter that loads the authors' vendored TRACE reference release.

The reference implementation is vendored verbatim under ``third_party/TRACE``
(Apache-2.0, commit ``aac8815``).  It is *not* installed and *not* placed on
``sys.path``; it is loaded here from its files under the private package name
``_trace_official`` so that it cannot shadow this package (the upstream package
is also called ``trace_cil``).

Nothing in this module modifies the upstream code.  Everything TSCIL-specific
(data loading, class orders, splits, evaluation, memory accounting) lives in
``trace_cil.tscil`` and ``trace_cil.run``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

VENDOR_DIR = Path(__file__).resolve().parents[1] / "third_party" / "TRACE"
OFFICIAL_REPO = (
    "https://github.com/Inferior1107/"
    "TRACE-Memory-Efficient-Time-Series-Class-Incremental-Learning-"
    "via-Temporal-Spectral-Reconstruction"
)
OFFICIAL_COMMIT = "aac881512e7c3be04a2f9aace23416ffd59d8be7"

_PKG_NAME = "_trace_official"


def _load_upstream():
    if _PKG_NAME in sys.modules:
        return sys.modules[_PKG_NAME]
    pkg_dir = VENDOR_DIR / "trace_cil"
    if not (pkg_dir / "__init__.py").is_file():
        raise FileNotFoundError(
            f"vendored TRACE release missing at {pkg_dir}; see trace_cil/README.md"
        )
    spec = importlib.util.spec_from_file_location(
        _PKG_NAME, pkg_dir / "__init__.py", submodule_search_locations=[str(pkg_dir)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[_PKG_NAME] = module  # register before executing relative imports
    spec.loader.exec_module(module)
    # ``metrics`` is not imported by the upstream package __init__; load the
    # remaining submodules explicitly so all of them are available.
    for name in ("data", "models", "learner", "metrics", "cli"):
        importlib.import_module(f"{_PKG_NAME}.{name}")
    return module


_upstream = _load_upstream()

TRACE = _upstream.TRACE
TraceConfig = _upstream.TraceConfig

# Upstream submodules are reachable as ``_trace_official.<name>``.
models = sys.modules[f"{_PKG_NAME}.models"]
data = sys.modules[f"{_PKG_NAME}.data"]
metrics = sys.modules[f"{_PKG_NAME}.metrics"]
Task = data.Task
FeatureAE = models.FeatureAE
TemporalSpectralCNN = models.TemporalSpectralCNN
continual_metrics = metrics.continual_metrics

# Per-dataset input normalization / dropout profiles.
# ``CONFIG_DIR`` is the release's own directory (read-only); datasets that are
# not part of the release supply a profile in ``trace_cil/configs/`` instead, so
# adding a dataset never touches the vendored tree.
CONFIG_DIR = VENDOR_DIR / "configs"
LOCAL_CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def dataset_config(name: str) -> dict:
    """Return the input-normalization/dropout profile for ``name``.

    Resolution order: ``trace_cil/configs/<name>.json`` (our datasets), then the
    release's ``configs/<name>.json`` (the five benchmark datasets).  Keeping the
    local directory outside ``third_party/`` is what makes a new dataset a
    registration instead of an edit of the vendored code.
    """
    import json

    for directory in (LOCAL_CONFIG_DIR, CONFIG_DIR):
        path = directory / f"{name}.json"
        if path.is_file():
            return json.loads(path.read_text())
    raise FileNotFoundError(
        f"no TRACE profile for dataset {name!r}: looked in {LOCAL_CONFIG_DIR} and {CONFIG_DIR}"
    )


def source_note() -> str:
    return f"official TRACE ({OFFICIAL_REPO}, {OFFICIAL_COMMIT[:7]})"


__all__ = [
    "TRACE",
    "TraceConfig",
    "Task",
    "FeatureAE",
    "TemporalSpectralCNN",
    "continual_metrics",
    "dataset_config",
    "source_note",
    "VENDOR_DIR",
    "OFFICIAL_REPO",
    "OFFICIAL_COMMIT",
    "CONFIG_DIR",
    "LOCAL_CONFIG_DIR",
]
