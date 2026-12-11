"""TRACE — Temporal-Spectral Reconstruction for Adaptive Class Expansion.

Reusable TSCIL implementation: the authors' Apache-2.0 reference release
(``third_party/TRACE``, commit ``aac8815``) plus the TSCIL data/protocol glue
needed to reproduce the published benchmark numbers.

    python -m trace_cil.run --dataset har --order 0 --seed 0 --out-dir runs/har_o0_s0
"""

from __future__ import annotations

from .official import OFFICIAL_COMMIT, OFFICIAL_REPO, TRACE, Task, TraceConfig

__all__ = ["TRACE", "TraceConfig", "Task", "OFFICIAL_REPO", "OFFICIAL_COMMIT"]
