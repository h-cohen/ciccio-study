"""Retained-state accounting, reported the way TRACE reports it (paper §4.1, Table 2).

Retained state = everything the learner keeps between tasks, in native data
types: frozen CNN parameters, frozen task-0 feature statistics, and one
autoencoder per seen class.  Optimizers, the temporary head and any arrays are
discarded after each stage and are therefore not counted (paper §3.4, Algorithm 1
line 14).

Reference values (paper Table 2, 576-d, FP32): 153,428 AE parameters =
0.5853 MiB per class; a 3-channel CNN + 8 AEs = 6.10 MiB (UWave).
"""

from __future__ import annotations

MiB = 1024.0 ** 2


def _tensor_mib(t) -> float:
    return float(t.numel() * t.element_size()) / MiB


def retained_state(model) -> dict:
    """Bytes/MiB of the frozen learner state, with a component breakdown."""
    backbone = sum(_tensor_mib(p) for p in model.backbone.parameters())
    backbone += sum(_tensor_mib(b) for n, b in model.backbone.named_buffers())
    stats = _tensor_mib(model.feature_mean) + _tensor_mib(model.feature_scale)
    aes = {}
    for label in model.classes:
        aes[str(label)] = sum(_tensor_mib(p) for p in model.class_models[str(label)].parameters())
    per_class = sum(aes.values()) / len(aes) if aes else 0.0
    total = backbone + stats + per_class_aes(aes)
    return {
        "total_mib": round(total, 4),
        "backbone_mib": round(backbone, 4),
        "statistics_mib": round(stats, 4),
        "autoencoders_mib": round(per_class_aes(aes), 4),
        "per_class_ae_mib": round(per_class, 4),
        "n_classes": len(aes),
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
    }


def per_class_aes(aes: dict) -> float:
    return float(sum(aes.values()))
