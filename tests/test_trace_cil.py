"""Tests for the TRACE TSCIL package (official release + our adapter)."""

import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch

from trace_cil import OFFICIAL_COMMIT, TRACE, Task, TraceConfig
from trace_cil import official
from trace_cil.benchmark_metrics import benchmark_metrics
from trace_cil.memory import retained_state
from trace_cil.run import _parse, build_record, evaluate, make_config, run_stream, seed_everything
from trace_cil.tscil import (DATASETS, benchmark_order, build_tasks,
                             build_tasks_from_arrays, development_pool,
                             evaluation_split, split_summary, task_sizes)

REPO = Path(__file__).resolve().parents[1]

# SHA256 of the 21 files of the authors' release at commit aac8815
# (``git ls-files`` of the vendored tree; build artifacts excluded).
VENDORED_SHA256 = {
    ".gitignore": "5d80b9dedbb328196057ff7c216116788c774727a7cf5bf398acb83841b122c5",
    "LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    "NOTICE": "e0836e0f8d20a9909038728537cf9cb4a30c24017e5fcb4643c5ed560b8e734f",
    "README.md": "f32b43b7e875d4d4e292ff655c2918e847421161b9aabc6bae733f932b31c5ac",
    "configs/dailysports.json": "eb9db88d61695feb4b7f6404a7bc5df1e7e0320d27b155281b06d5576aa021a9",
    "configs/grabmyo.json": "eb9db88d61695feb4b7f6404a7bc5df1e7e0320d27b155281b06d5576aa021a9",
    "configs/har.json": "f6139c1263c7e37c333d6cdff8ed53a061bb2e6caaa403dc3056f9a3b29efe5f",
    "configs/uwave.json": "6bf760df3b20ef44aea440057e4bd20e0da6b55e4afc704437de8f9ff8fb744f",
    "configs/wisdm.json": "4437b39694e8b251fc902d32c93249a235ceded3053d8f489dd9737b3c0ba9eb",
    "predict.py": "b2444ba107c47dee744ecb111072700037c2417178e33e350fb40441607bf93e",
    "pyproject.toml": "b667c68ad61c8e14e4697956e68fdc730ec34224d184abf04c5b97a0fd0f7579",
    "requirements.txt": "776bef6a7d3558000fbd2d280a77464b93d29b834e1e188b7db39e327c93cafb",
    "tests/test_trace.py": "2b3f5f629d215c37b52ae276fdf6b59cb4788ed30545fa02df440345e6ef6466",
    "tools/convert_processed.py": "4fbabf94896a1ea1cbd8c131c1e024c17614a83a72cc48b1e4086220651c7d6c",
    "trace_cil/__init__.py": "137967c56b07035ca7f447c9b1551c1ea67d362cfe64ec7d8eb2cbb1b562b5cc",
    "trace_cil/cli.py": "1676adea57538dcb89f8a266a994e580cb4b849370ceed0620465d5eaf950545",
    "trace_cil/data.py": "fdd07c0fd3666c6eda1b7dc6dc8e20fa23a07c656e92a5f44d422811dd36097b",
    "trace_cil/learner.py": "18d78521d2ddda23ffd47897c0efb95717172181a561b252265592a06fb8a462",
    "trace_cil/metrics.py": "11801130e196a1a217c7d1b32ac8a15fb8ca9973a8e2c53706bf159bc61bb1ec",
    "trace_cil/models.py": "bff9de9e10d7bda42c4bb7cc4c3568f073cc43469df715de36dfdfca8cb99dff",
    "train.py": "548ba1c65a42b202bfd417cc307c998e02e7ed21acaf46980f75c3e68c7750b0",
}
VENDORED_ARTIFACTS = ("__pycache__", ".pytest_cache")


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


# ----------------------------------------------------------------- provenance
def _vendored_files() -> set[str]:
    root = official.VENDOR_DIR
    return {p.relative_to(root).as_posix() for p in root.rglob("*")
            if p.is_file() and not set(p.relative_to(root).parts) & set(VENDORED_ARTIFACTS)}


def test_vendored_release_matches_pinned_sha256():
    """The vendored tree must be the release bytes, file for file."""
    root = official.VENDOR_DIR
    assert (root / "LICENSE").is_file() and len(OFFICIAL_COMMIT) == 40
    assert _vendored_files() == set(VENDORED_SHA256)
    for relative, digest in VENDORED_SHA256.items():
        actual = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        assert actual == digest, relative
    # provenance of the files, not just their count
    for name in ("trace_cil/learner.py", "trace_cil/models.py", "trace_cil/data.py",
                 "trace_cil/metrics.py", "trace_cil/cli.py", "configs/har.json"):
        assert name in VENDORED_SHA256
    assert len(VENDORED_SHA256) == 21


def test_vendored_build_artifacts_are_not_tracked():
    """``__pycache__``/``.pytest_cache`` must not be in the index (upstream ignores them)."""
    if not (REPO / ".git").exists() or not _git_available():
        pytest.skip("not a git checkout")
    result = subprocess.run(["git", "ls-files", "third_party/TRACE"],
                            cwd=REPO, capture_output=True, text=True, check=True)
    tracked = {line for line in result.stdout.splitlines() if line}
    assert tracked == {f"third_party/TRACE/{name}" for name in VENDORED_SHA256}


def _git_available() -> bool:
    return subprocess.run(["git", "--version"], capture_output=True).returncode == 0


# ----------------------------------------------------------------- shapes / AE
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


def test_benchmark_metrics_match_main_repo_formulas():
    """final_acc / avg_inc_acc / forgetting as ``src/x25_heads.py:424-438``."""
    matrix = [[90.0], [80.0, 70.0], [95.0, 60.0, 75.0]]  # task 0 improves over stage 1
    pooled = [90.0, 75.0, 80.0]
    m = benchmark_metrics(matrix, pooled)
    assert m["final_acc"] == pytest.approx((95.0 + 60.0 + 75.0) / 3)
    assert m["avg_inc_acc"] == pytest.approx(np.mean(pooled))
    # max over stages j..T-2 (penultimate row), so an improving task is negative
    assert m["per_task_forgetting"] == pytest.approx([-5.0, 10.0])
    assert m["forgetting"] == pytest.approx(2.5)
    # upstream's max runs through the final row and would give 0 + 10 -> 5
    assert official.continual_metrics(matrix)["final_forgetting"] == pytest.approx(5.0)
    # padded square input is accepted too and gives the same numbers
    padded = np.zeros((3, 3))
    for t, row in enumerate(matrix):
        padded[t, :t + 1] = row
    assert benchmark_metrics(padded, pooled)["forgetting"] == pytest.approx(2.5)


def test_run_stream_reports_both_metric_blocks(fitted):
    _, _, _, outcome = fitted
    bench = outcome["benchmark_metrics"]
    assert bench["final_acc"] == pytest.approx(
        outcome["metrics"]["final_average_accuracy"])
    assert bench["acc_per_task"] == [s["pooled_accuracy"] for s in outcome["stages"]]
    assert len(bench["per_task_forgetting"]) == len(outcome["accuracy_matrix"]) - 1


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
    return development_pool(name)


def test_dev_pool_option_is_explicit_and_reported():
    """``official`` pools x_val (release-faithful); ``train_only`` matches the baselines."""
    assert split_summary("har", 0, 0, "official")["development_samples"] == 7352
    assert split_summary("har", 0, 0, "train_only")["development_samples"] == 6616
    assert split_summary("uwave", 0, 0, "official")["development_samples"] == 896
    assert split_summary("uwave", 0, 0, "train_only")["development_samples"] == 806
    # datasets without a shipped validation split are identical under both
    for name in ("wisdm", "dailysports", "grabmyo", "speech_logmel"):
        a = split_summary(name, 0, 0, "official")["development_samples"]
        b = split_summary(name, 0, 0, "train_only")["development_samples"]
        assert a == b, name
    assert build_tasks("har", 0, 0, dev_pool="train_only")[1]["dev_pool"] == "train_only"
    with pytest.raises(ValueError, match="dev_pool"):
        development_pool("har", dev_pool="everything")


def test_ledger_row_uses_main_repo_schema():
    """``method`` + ``final_acc``/``avg_inc_acc``/``forgetting``; upstream block kept."""
    matrix = [[90.0], [80.0, 70.0], [95.0, 60.0, 75.0]]
    pooled = [90.0, 75.0, 80.0]
    outcome = {
        "accuracy_matrix": matrix,
        "metrics": official.continual_metrics(matrix),
        "benchmark_metrics": benchmark_metrics(matrix, pooled),
        "stages": [{"pooled_accuracy": value} for value in pooled],
        "retained": {"total_mib": 6.1, "backbone_mib": 1.4, "per_class_ae_mib": 0.5853},
    }
    info = dict(classes_per_task=2, task_sizes=[2, 2, 1], n_tasks=3, n_classes=5,
                class_order=[0, 1, 2, 3, 4], development_samples=100, dev_pool="official")
    row = build_record(dataset="speech_logmel", order=0, seed=0, info=info,
                       config=make_config(official.dataset_config("har")), device="cpu",
                       outcome=outcome, duration=1.23, exp_id="trace_val", notes="unit",
                       run_id="speech_logmel_trace_o0_s0")
    assert row["method"] == "trace" and row["run_id"] == "speech_logmel_trace_o0_s0"
    assert set(row["metrics"]) >= {"final_acc", "avg_inc_acc", "forgetting"}
    assert row["metrics"]["final_acc"] == pytest.approx(76.6667, abs=1e-4)
    assert row["metrics"]["avg_inc_acc"] == pytest.approx(81.6667, abs=1e-4)
    assert row["metrics"]["forgetting"] == pytest.approx(2.5)
    upstream = row["metrics"]["upstream_metrics"]
    assert set(upstream) == {"A_T", "avg_incremental", "forgetting", "backward_transfer",
                             "final_old_task_accuracy", "final_current_task_accuracy"}
    assert json.dumps(row, allow_nan=False)  # no NaN/inf anywhere


def test_existing_ledger_rows_follow_the_schema():
    """Every ``trace_val`` row is readable by the main-repo tables."""
    ledger = REPO / "experiments" / "results.jsonl"
    rows = [json.loads(line) for line in ledger.read_text().splitlines() if line.strip()]
    trace_rows = [row for row in rows if row.get("exp_id") == "trace_val"]
    assert len(trace_rows) >= 13
    for row in trace_rows:
        assert row["method"] == "trace", row["run_id"]
        metrics = row["metrics"]
        assert set(metrics) >= {"final_acc", "avg_inc_acc", "forgetting", "upstream_metrics"}
        assert isinstance(metrics["final_acc"], float)
        assert isinstance(metrics["avg_inc_acc"], float)
        assert isinstance(metrics["forgetting"], float)
        upstream = metrics["upstream_metrics"]
        # A_T and final_acc are the same statistic
        assert upstream["A_T"] == pytest.approx(metrics["final_acc"], abs=1e-3)
        assert row["params"]["dev_pool"] == "official"
        assert sum(row["params"]["task_sizes"]) == row["params"]["n_classes"]


def test_predictions_follow_the_reconstruction_rule(fitted):
    """Independent recomputation of ``argmin_k (1/d)||h - A_k(h)||^2``."""
    tasks, X, y, outcome = fitted
    model = outcome["model"]
    scores, labels = model.score(X)
    manual = _manual_scores(model, X)
    assert labels == [0, 1, 2, 3]
    assert np.allclose(manual, scores.numpy(), atol=1e-5)
    pred = np.asarray(labels)[scores.argmin(1).numpy()]
    assert (pred == np.asarray(labels)[manual.argmin(1)]).all()
    assert set(np.unique(pred)) <= set(labels)


def test_unseen_classes_are_never_predicted():
    """A model fitted on one task may only answer with its two seen labels."""
    torch.set_num_threads(1)
    tasks, X, y = toy_stream()
    seed_everything(0, 0)
    model = TRACE(3, toy_config(), "cpu")
    model.fit_task(tasks[0][1])
    scores, labels = model.score(X)  # queries from all four classes
    assert labels == [0, 1]
    assert tuple(scores.shape) == (len(X), 2)
    predicted = set(np.asarray(labels)[scores.argmin(1).numpy()].tolist())
    assert predicted == {0, 1}
    torch.testing.assert_close(torch.as_tensor(_manual_scores(model, X)),
                               scores, rtol=0, atol=1e-5)


def _manual_scores(model, X) -> np.ndarray:
    """MSE per seen class, recomputed from the frozen backbone/AEs in float64."""
    with torch.no_grad():
        raw = model.backbone(torch.as_tensor(np.asarray(X), dtype=torch.float32))
        z = (raw - model.feature_mean) / model.feature_scale
        columns = [((z.double() - model.class_models[str(label)](z).double()) ** 2).mean(-1)
                   for label in model.classes]
    return torch.stack(columns, dim=1).numpy()


# ------------------------------------------------- dataset-agnostic interface
def test_build_tasks_from_arrays_is_generic():
    """Unknown (N, L, C) arrays + a class order are enough to build a stream."""
    rng = np.random.default_rng(0)
    n_per_class, n_classes = 40, 5
    X = rng.standard_normal((n_per_class * n_classes, 24, 2)).astype(np.float32)
    y = np.repeat(np.arange(n_classes), n_per_class).astype(np.int64)
    order = [4, 0, 3, 1, 2]
    tasks, info = build_tasks_from_arrays(X, y, X[:10], y[:10], order, seed=0,
                                          classes_per_task=2, name="toy5")
    # 5 = 2 + 2 + 1: the trailing remainder is merged, never a 1-class task
    assert [classes for classes, _ in tasks] == [[4, 0], [3, 1, 2]]
    assert info["task_sizes"] == [2, 3] and info["n_tasks"] == 2
    assert info["n_classes"] == 5 and info["development_samples"] == len(y)
    for classes, task in tasks:
        assert len(task.x_fit) == len(task.y_fit) > 0
        assert set(task.y_fit.tolist()) == set(classes)
        assert set(task.y_early.tolist()) == set(classes)
        assert task.x_fit.shape[1:] == (24, 2)
    # explicit sizes are honoured; a bad order or sizes are rejected
    _, info = build_tasks_from_arrays(X, y, X[:10], y[:10], order, 0,
                                      task_sizes=[3, 2], order_idx=1)
    assert info["task_sizes"] == [3, 2] and info["order"] == 1
    with pytest.raises(ValueError, match="class order"):
        build_tasks_from_arrays(X, y, X[:10], y[:10], [0, 1, 2, 3, 3], 0)
    with pytest.raises(ValueError, match="task_sizes"):
        build_tasks_from_arrays(X, y, X[:10], y[:10], order, 0, task_sizes=[2, 2])
    # a test class missing from the pool is rejected
    with pytest.raises(ValueError, match="absent"):
        build_tasks_from_arrays(X, y, X[:10], np.array([0, 1, 2, 3, 4, 7, 0, 1, 2, 3]), order, 0)


def test_speech_logmel_registration_matches_split_file():
    tasks, info = build_tasks("speech_logmel", 0, 0)
    root = REPO / "data" / "processed" / "speech_logmel"
    meta = json.loads((root / "meta.json").read_text())
    split = json.loads((root / "split_o0_s0.json").read_text())
    assert info["n_classes"] == 35 and info["n_tasks"] == 17
    assert info["task_sizes"] == meta["task_sizes"] == [2] * 16 + [3]
    assert info["class_order"] == [int(c) for c in np.random.RandomState(1234).permutation(35)]
    assert info["class_order"] == split["order"]
    assert [list(classes) for classes, _ in tasks] == split["tasks"]
    # development pool = x_train only (the dataset ships no official validation split)
    X_pool, y_pool = development_pool("speech_logmel")
    assert X_pool.shape == (meta["n_pool"], meta["length"], meta["channels"])
    assert info["development_samples"] == meta["n_pool"]
    assert development_pool("speech_logmel", "train_only")[0].shape == X_pool.shape
    X_test, y_test = evaluation_split("speech_logmel")
    assert X_test.shape == (meta["n_test"], meta["length"], meta["channels"])
    assert set(np.unique(y_test)) == set(np.unique(y_pool))
    # TRACE's per-class rule: 80% fit + 10% merged + 10% early stop
    for label, sizes in info["split_sizes"].items():
        total = int((y_pool == label).sum())
        assert sizes["fit"] + sizes["early"] == total
        assert sizes["early"] == int(0.1 * total)
    for classes, task in tasks:
        assert sorted(set(task.y_fit.tolist())) == sorted(classes)
        assert sorted(set(task.y_early.tolist())) == sorted(classes)


def test_config_injection_lives_outside_vendored_tree():
    local = official.LOCAL_CONFIG_DIR
    assert local == REPO / "trace_cil" / "configs"
    assert official.VENDOR_DIR not in local.parents
    profile = official.dataset_config("speech_logmel")
    assert profile == json.loads((local / "speech_logmel.json").read_text())
    assert profile == {"input_normalization": "layer", "dropout": 0.0}
    cfg = make_config(profile)
    assert cfg.input_normalization == "layer" and cfg.dropout == 0.0
    # the five benchmark datasets keep using the release's own profiles
    for name in ("har", "uwave", "dailysports", "wisdm", "grabmyo"):
        assert official.dataset_config(name) == json.loads(
            (official.CONFIG_DIR / f"{name}.json").read_text())
    with pytest.raises(FileNotFoundError):
        official.dataset_config("not_a_dataset")


def test_cli_surface():
    assert "speech_logmel" in DATASETS and DATASETS["speech_logmel"]["n_classes"] == 35
    assert task_sizes("speech_logmel") == [2] * 16 + [3]
    args = _parse(["--dataset", "speech_logmel", "--out-dir", "runs/x"])
    assert args.dev_pool == "official" and args.dataset == "speech_logmel"
    assert args.run_id is None
    assert _parse(["--dataset", "har", "--out-dir", "runs/x", "--dev-pool", "train_only",
                   "--record-results", "--exp-id", "splm",
                   "--run-id", "speech_logmel_trace_o0_s0"]).run_id == "speech_logmel_trace_o0_s0"
    with pytest.raises(SystemExit):
        _parse(["--dataset", "har", "--out-dir", "runs/x", "--dev-pool", "both"])
    with pytest.raises(SystemExit):
        _parse(["--dataset", "not-a-dataset", "--out-dir", "runs/x"])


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
