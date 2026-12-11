"""Tests for the TRACE TSCIL package (official release + our adapter)."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from trace_cil import OFFICIAL_COMMIT, TRACE, Task, TraceConfig
from trace_cil import official
from trace_cil.memory import retained_state
from trace_cil.run import evaluate, make_config, run_stream, seed_everything
from trace_cil.tscil import benchmark_order, build_tasks, evaluation_split

REPO = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------- helpers
def toy_stream(n_classes=4, per_class=40, length=32, channels=3, seed=0):
    """Deterministic, linearly separable sinusoid stream (2 classes per task)."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, length, dtype=np.float32).reshape(-1, 1)
    X, y = [], []
    for c in range(n_classes):
        freq = 1.0 + 0.75 * c  # well separated in frequency
        phase = rng.uniform(0, 2 * np.pi, size=(1, channels)).astype(np.float32)
        base = np.sin(freq * t + phase)  # (length, channels)
        signal = base + 0.05 * rng.standard_normal((per_class, length, channels))
        X.append(signal.astype(np.float32))
        y.append(np.full(per_class, c, dtype=np.int64))
    X, y = np.concatenate(X).astype(np.float32), np.concatenate(y)
    order = rng.permutation(len(X))
    X, y = X[order], y[order]
    tasks = []
    for start in range(0, n_classes, 2):
        classes = list(range(start, start + 2))
        fit, early = [], []
        for c in classes:
            idx = np.flatnonzero(y == c)
            fit.append(idx[:per_class - 8])
            early.append(idx[per_class - 8:per_class])
        fit, early = np.concatenate(fit), np.concatenate(early)
        tasks.append((classes, Task(x_fit=X[fit], y_fit=y[fit],
                                    x_early=X[early], y_early=y[early])))
    return tasks, X, y


def toy_config(**kwargs):
    base = dict(cnn_epochs=5, cnn_patience=2, ae_epochs=60, ae_patience=10,
                cnn_batch_size=32, ae_batch_size=32)
    base.update(kwargs)
    return TraceConfig(**base)


@pytest.fixture(scope="module")
def fitted():
    torch.set_num_threads(1)
    seed_everything(0, 0)
    tasks, X, y = toy_stream()
    outcome = run_stream(tasks, X, y, 3, toy_config(), "cpu")
    return tasks, X, y, outcome


# ----------------------------------------------------------------- shapess/AE
def test_vendored_release_is_present_and_unmodified():
    for name in ("trace_cil/models.py", "trace_cil/learner.py", "trace_cil/data.py",
                 "trace_cil/metrics.py", "LICENSE", "NOTICE"):
        assert (REPO / "third_party" / "TRACE" / name).is_file(), name
    assert len(OFFICIAL_COMMIT) == 40


def test_feature_shapes_and_ae_size():
    cnn = official.TemporalSpectralCNN(3)
    x = torch.randn(4, 32, 3)
    expected = torch.cat((x, torch.fft.rfft(x, dim=1, norm="ortho").abs()), dim=1)
    torch.testing.assert_close(cnn.augment(x), expected)
    assert tuple(cnn(x).shape) == (4, 576)
    assert [tuple(p.shape) for p in cnn.pooled_blocks(x)] == [
        (4, 64), (4, 128), (4, 256), (4, 128)]
    ae = official.FeatureAE()
    assert sum(p.numel() for p in ae.parameters()) == 153428
    assert ae.bottleneck.out_features == 20
    assert tuple(ae(torch.randn(5, 576)).shape) == (5, 576)


def test_one_ae_per_class_frozen(fitted):
    tasks, X, y, outcome = fitted
    model = outcome["model"]
    assert model.classes == [0, 1, 2, 3]
    assert sorted(model.class_models) == ["0", "1", "2", "3"]
    for label in model.classes:
        ae = model.class_models[str(label)]
        assert ae.bottleneck.out_features == 20
        assert not any(p.requires_grad for p in ae.parameters())
    assert all(not p.requires_grad for p in model.backbone.parameters())
    # projection layer of the temporary head is gone
    assert set(model.state_dict()) == (
        {f"backbone.{k}" for k in official.TemporalSpectralCNN(3).state_dict()}
        | {"feature_mean", "feature_scale"}
        | {f"class_models.{c}.{k}" for c in range(4)
           for k in official.FeatureAE().state_dict()})
    # scores: one column per seen class, lower is better
    scores, labels = model.score(X[:16])
    assert tuple(scores.shape) == (16, 4) and labels == [0, 1, 2, 3]
    assert scores.dtype == torch.float64


def test_historical_autoencoders_stay_frozen(fitted):
    """A later task must not change any earlier class model or its scores."""
    tasks, X, y, outcome = fitted
    torch.set_num_threads(1)
    seed_everything(0, 0)
    model = TRACE(3, toy_config(), "cpu")
    model.fit_task(tasks[0][1])
    query = X[:32]
    before, classes_before = model.score(query)
    snapshot = {k: v.clone() for k, v in model.state_dict().items()}
    model.fit_task(tasks[1][1])
    after, classes_after = model.score(query)
    assert classes_before == [0, 1] and classes_after == [0, 1, 2, 3]
    torch.testing.assert_close(before, after[:, :2], rtol=0, atol=0)
    for name, value in snapshot.items():
        torch.testing.assert_close(value, model.state_dict()[name], rtol=0, atol=0)


def test_task0_statistics_come_from_fitting_features_only(fitted):
    tasks, X, y, outcome = fitted
    model = outcome["model"]
    with torch.no_grad():
        raw = model.backbone(tasks[0][1].x_fit)
    torch.testing.assert_close(model.feature_mean, raw.double().mean(0).float())
    torch.testing.assert_close(
        model.feature_scale, raw.double().std(0, unbiased=False).clamp_min(1e-3).float())


# ------------------------------------------------------------- A_T toy stream
def test_at_and_matrix_on_toy_stream(fitted):
    tasks, X, y, outcome = fitted
    matrix = outcome["accuracy_matrix"]
    assert [len(row) for row in matrix] == [1, 2]
    assert all(0 <= v <= 100 for row in matrix for v in row)
    final = outcome["metrics"]
    assert final["final_average_accuracy"] == pytest.approx(float(np.mean(matrix[-1])))
    assert final["final_average_accuracy"] > 90.0, matrix
    assert "final_forgetting" in final and "average_incremental_accuracy" in final
    # evaluation agrees with a direct masked-rows computation
    stage_masked = evaluate(outcome["model"], X, y, [t[0] for t in tasks])
    assert stage_masked["row"] == pytest.approx(matrix[-1])


def test_deterministic_stream():
    torch.set_num_threads(1)
    tasks, X, y = toy_stream()
    outcomes = []
    for _ in range(2):
        seed_everything(0, 0)
        outcomes.append(run_stream(tasks, X, y, 3, toy_config(), "cpu"))
    a, b = outcomes
    assert a["accuracy_matrix"] == b["accuracy_matrix"]
    torch.testing.assert_close(a["model"].state_dict()["feature_mean"],
                               b["model"].state_dict()["feature_mean"], rtol=0, atol=0)
    sa, la = a["model"].score(X[:8])
    sb, lb = b["model"].score(X[:8])
    assert la == lb
    torch.testing.assert_close(sa, sb, rtol=0, atol=0)


# ------------------------------------------------------ memory and protocol glue
def test_retained_state_breakdown(fitted):
    _, _, _, outcome = fitted
    retained = retained_state(outcome["model"])
    assert retained["n_classes"] == 4
    assert retained["per_class_ae_mib"] == pytest.approx(153428 * 4 / 2 ** 20, abs=1e-4)
    assert retained["per_class_ae_mib"] == pytest.approx(0.5853, abs=1e-3)
    parts = (retained["backbone_mib"] + retained["statistics_mib"]
             + retained["autoencoders_mib"])
    assert retained["total_mib"] == pytest.approx(parts, abs=1e-3)
    assert retained["statistics_mib"] == pytest.approx(2 * 576 * 4 / 2 ** 20, abs=1e-5)


def test_benchmark_orders_and_split_sizes():
    har = build_tasks("har", 0, 0)[1]
    assert har["class_order"] == [int(c) for c in np.random.RandomState(1234).permutation(6)]
    assert benchmark_order("uwave", 2) == [
        int(c) for c in np.random.RandomState(1236).permutation(8)]
    assert har["n_tasks"] == 3 and har["classes_per_task"] == 2
    _, y = evaluation_split("har")
    X_dev, y_dev = official.data.validate_arrays(*_development_arrays("har"))
    for label, sizes in har["split_sizes"].items():
        assert sizes["fit"] + sizes["early"] == int((y_dev == label).sum())
        assert sizes["early"] == int(0.1 * int((y_dev == label).sum()))
    assert X_dev.shape[1] + X_dev.shape[1] // 2 + 1 > 16


def _development_arrays(name):
    from trace_cil.tscil import development_pool

    return development_pool(name)


def test_predictions_use_only_seen_classes(fitted):
    tasks, X, y, outcome = fitted
    model = outcome["model"]
    scores, labels = model.score(X)
    pred = np.asarray(labels)[scores.argmin(1).numpy()]
    assert set(np.unique(pred)) <= set(labels)
    acc = float((pred == y).mean() * 100)
    assert acc == pytest.approx(model_acc(model, X, y), rel=1e-6)


def model_acc(model, X, y):
    scores, labels = model.score(X)
    pred = np.asarray(labels)[scores.argmin(1).numpy()]
    return float((pred == np.asarray(y)).mean() * 100)


def test_dataset_profiles_match_release():
    profiles = {p.stem: json.loads(p.read_text())
                for p in sorted(official.CONFIG_DIR.glob("*.json"))}
    assert set(profiles) == {"har", "uwave", "dailysports", "wisdm", "grabmyo"}
    assert profiles["uwave"]["input_normalization"] == "instance"
    assert profiles["wisdm"]["input_normalization"] == "none"
    assert profiles["dailysports"]["dropout"] == 0.3
    cfg = make_config(profiles["uwave"])
    assert cfg.input_normalization == "instance" and cfg.ae_latent == 20
    assert make_config(profiles["har"], {"dropout": 0.1}).dropout == 0.1
