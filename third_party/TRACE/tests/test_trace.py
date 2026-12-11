"""Behavioral checks for the public TRACE implementation."""

import importlib.util
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest

import numpy as np
import torch


class PackageTests(unittest.TestCase):
    def test_standalone_package_exists(self):
        self.assertIsNotNone(importlib.util.find_spec("trace_cil"))


class TraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec("trace_cil") is None:
            raise unittest.SkipTest("The standalone TRACE package does not exist yet")
        from trace_cil import TRACE, TraceConfig
        cls.TRACE = TRACE
        cls.Config = TraceConfig
        torch.set_num_threads(1)

    def task(self, classes):
        from trace_cil.data import Task
        x, y = [], []
        for c in classes:
            values = torch.randn(8, 32, 3) + c * .2
            x.append(values)
            y.append(torch.full((8,), c, dtype=torch.long))
        x, y = torch.cat(x), torch.cat(y)
        validation = torch.arange(len(y)) % 4 == 0
        return Task(x[~validation], y[~validation], x[validation], y[validation])

    def config(self, **kwargs):
        return self.Config(cnn_epochs=1, cnn_patience=1, ae_epochs=2,
                           ae_patience=1, **kwargs)

    def test_temporal_spectral_features_and_ae_size(self):
        from trace_cil.models import FeatureAE, TemporalSpectralCNN
        ae = FeatureAE()
        self.assertEqual(sum(p.numel() for p in ae.parameters()), 153428)
        cnn = TemporalSpectralCNN(3)
        x = torch.randn(2, 32, 3)
        expected = torch.cat((x, torch.fft.rfft(x, dim=1, norm="ortho").abs()), dim=1)
        torch.testing.assert_close(cnn.augment(x), expected)
        self.assertEqual(tuple(cnn(x).shape), (2, 576))

    def test_backbone_normalizer_and_old_scores_stay_frozen(self):
        learner = self.TRACE(3, self.config())
        first = self.task((4, 7))
        learner.fit_task(first)
        query = torch.randn(5, 32, 3)
        scores, labels = learner.score(query)
        state = {k: v.clone() for k, v in learner.state_dict().items()}
        learner.fit_task(self.task((10, 12)))
        expanded, expanded_labels = learner.score(query)
        self.assertEqual(labels, [4, 7])
        self.assertEqual(expanded_labels, [4, 7, 10, 12])
        torch.testing.assert_close(scores, expanded[:, :2], rtol=0, atol=0)
        for name, tensor in state.items():
            torch.testing.assert_close(tensor, learner.state_dict()[name], rtol=0, atol=0)
        self.assertTrue(all(not p.requires_grad for p in learner.parameters()))
        with torch.no_grad():
            raw = learner.backbone(first.x_fit)
        torch.testing.assert_close(learner.feature_mean, raw.double().mean(0).float())
        torch.testing.assert_close(learner.feature_scale,
                                  raw.double().std(0, unbiased=False).clamp_min(.001).float())
        self.assertEqual(set(learner.__dict__) & {"x_fit", "optimizer", "head", "history_data"}, set())

    def test_checkpoint_roundtrip_and_expansion(self):
        learner = self.TRACE(3, self.config())
        learner.fit_task(self.task((0, 1)))
        query = torch.randn(3, 32, 3)
        expected, labels = learner.score(query)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            learner.save(path)
            restored = self.TRACE.load(path)
            actual, actual_labels = restored.score(query)
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
            self.assertEqual(labels, actual_labels)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(set(payload), {"format_version", "input_channels", "config", "classes", "state_dict"})
            restored.fit_task(self.task((2, 3)))
            self.assertEqual(restored.score(query)[1], [0, 1, 2, 3])

    def test_repeated_classes_and_nonfinite_input_rejected(self):
        learner = self.TRACE(3, self.config())
        with self.assertRaises(RuntimeError):
            learner.score(torch.zeros(1, 32, 3))
        learner.fit_task(self.task((0, 1)))
        before = {k: v.clone() for k, v in learner.state_dict().items()}
        with self.assertRaises(ValueError):
            learner.fit_task(self.task((1, 2)))
        with self.assertRaises(ValueError):
            learner.score(torch.full((1, 32, 3), float("nan")))
        for name, value in before.items():
            torch.testing.assert_close(value, learner.state_dict()[name], rtol=0, atol=0)

    def test_all_normalization_profiles(self):
        for profile in ("layer", "instance", "none"):
            model = self.TRACE(3, self.config(input_normalization=profile))
            model.fit_task(self.task((0, 1)))
            self.assertEqual(tuple(model.predict(torch.randn(2, 32, 3)).shape), (2,))

    def test_cnn_early_stop_loss_weights_samples(self):
        from torch.utils.data import DataLoader, TensorDataset
        learner = self.TRACE(3, self.config())
        head = torch.nn.Linear(128, 2)
        with torch.no_grad():
            head.weight.zero_()
            head.bias.copy_(torch.tensor([2., -2.]))
        x, y = torch.randn(5, 32, 3), torch.tensor([0, 0, 0, 0, 1])
        loader = DataLoader(TensorDataset(x, y), batch_size=2)
        expected = float(torch.nn.functional.cross_entropy(head.bias.expand(5, -1), y))
        self.assertTrue(hasattr(learner, "_classification_loss"))
        self.assertAlmostEqual(learner._classification_loss(head, loader), expected, places=6)

    def test_query_fft_is_batched(self):
        from trace_cil.models import TemporalSpectralCNN
        calls = []
        class TrackedCNN(TemporalSpectralCNN):
            def augment(self, x):
                calls.append(len(x))
                return super().augment(x)
        learner = self.TRACE(3, self.config(cnn_batch_size=2))
        learner.fit_task(self.task((0, 1)))
        original = learner.backbone
        learner.backbone = TrackedCNN(3)
        learner.backbone.load_state_dict(original.state_dict())
        learner.backbone.eval().requires_grad_(False)
        learner.score(torch.randn(9, 32, 3))
        self.assertLessEqual(max(calls), 2)
        self.assertEqual(sum(calls), 9)

    def test_float32_overflow_rejected(self):
        from trace_cil.data import validate_arrays
        with self.assertRaises(ValueError):
            validate_arrays(np.full((10, 32, 3), 1e300), np.zeros(10, dtype=np.int64))

    def test_training_data_are_separate_from_evaluation(self):
        from trace_cil.data import build_tasks, load_development, load_evaluation
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.npz"
            x = np.arange(40 * 32 * 3, dtype=np.float32).reshape(40, 32, 3)
            y = np.repeat([0, 1], 20)
            # The evaluation tensor is deliberately invalid; fitting must not access it.
            np.savez(path, x_train=x, y_train=y, x_test=np.array([np.nan]), y_test=[0])
            fit_x, fit_y = load_development(path)
            tasks = build_tasks(fit_x, fit_y, classes_per_task=2, class_order=[1, 0])
            self.assertEqual(len(tasks), 1)
            task = tasks[0]
            self.assertEqual((len(task.y_fit), len(task.y_early)), (36, 4))
            train_rows = set(task.x_fit[:, 0, 0].tolist())
            validation_rows = set(task.x_early[:, 0, 0].tolist())
            self.assertFalse(train_rows & validation_rows)
            self.assertEqual(len(train_rows | validation_rows), len(x))
            with self.assertRaises(ValueError):
                load_evaluation(path)

    def test_invalid_labels_and_missing_early_stop_class_rejected(self):
        from trace_cil.data import Task, build_tasks
        with self.assertRaises(ValueError):
            build_tasks(np.ones((20, 32, 3)), np.full(20, .5))
        first = self.task((0, 1))
        broken = Task(first.x_fit, first.y_fit, first.x_early[:2], first.y_early[:2])
        learner = self.TRACE(3, self.config())
        with self.assertRaises(ValueError):
            learner.fit_task(broken)

    def test_metrics_handle_single_task_and_known_trajectory(self):
        from trace_cil.metrics import continual_metrics
        result = continual_metrics([[90], [70, 80]])
        self.assertEqual(result["final_average_accuracy"], 75)
        self.assertEqual(result["final_forgetting"], 20)
        self.assertEqual(result["backward_transfer"], -20)
        self.assertEqual(continual_metrics([[75]])["final_forgetting"], 0)
        with self.assertRaises(ValueError):
            continual_metrics([[90], [70]])


class CLITests(unittest.TestCase):
    def test_demo_training_and_prediction(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "run"
            result = subprocess.run([sys.executable, str(root / "train.py"), "--demo",
                                     "--output", str(output)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = json.loads((output / "metrics.json").read_text())
            self.assertEqual([len(row) for row in report["accuracy_matrix"]], [1, 2])
            self.assertTrue(report["demo"])
            self.assertEqual(set(p.name for p in output.iterdir()), {"model.pt", "metrics.json"})
            queries = Path(folder) / "queries.npz"
            np.savez(queries, x=np.ones((3, 32, 3), dtype=np.float32))
            destination = Path(folder) / "predictions.npz"
            result = subprocess.run([sys.executable, str(root / "predict.py"),
                                     "--checkpoint", str(output / "model.pt"),
                                     "--data", str(queries), "--output", str(destination)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with np.load(destination, allow_pickle=False) as predictions:
                self.assertEqual(predictions["scores"].shape, (3, 4))
                np.testing.assert_array_equal(predictions["prediction"],
                    predictions["classes"][predictions["scores"].argmin(1)])

    def test_processed_conversion_and_npz_training(self):
        import pickle
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "processed"
            source.mkdir()
            for split, count in (("train", 20), ("test", 3)):
                x = np.random.default_rng().normal(size=(4 * count, 32, 3)).astype(np.float32)
                y = np.repeat(np.arange(4), count)
                for name, value in ((f"x_{split}", x), (f"state_{split}", y)):
                    with (source / f"{name}.pkl").open("wb") as handle:
                        pickle.dump(value, handle)
            archive = Path(folder) / "dataset.npz"
            result = subprocess.run([sys.executable, str(root / "tools/convert_processed.py"),
                                     "--source", str(source), "--output", str(archive)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            config = Path(folder) / "config.json"
            config.write_text(json.dumps({"cnn_epochs": 1, "ae_epochs": 1}))
            output = Path(folder) / "run"
            result = subprocess.run([sys.executable, str(root / "train.py"), "--data", str(archive),
                                     "--config", str(config), "--output", str(output)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = json.loads((output / "metrics.json").read_text())
            self.assertFalse(report["demo"])
            self.assertEqual(len(report["accuracy_matrix"]), 2)


if __name__ == "__main__":
    unittest.main()
