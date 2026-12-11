"""Initial-task CNN supervision followed by independent class AE fitting."""

from dataclasses import asdict, dataclass
import copy
import json
import math
from pathlib import Path

# Initialize the array runtime before PyTorch on MKL-based installations.
from .data import Task

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .models import FeatureAE, TemporalSpectralCNN


@dataclass(frozen=True)
class TraceConfig:
    input_normalization: str = "layer"
    dropout: float = 0.
    cnn_epochs: int = 100
    cnn_patience: int = 5
    cnn_batch_size: int = 64
    cnn_lr: float = .001
    ae_epochs: int = 500
    ae_patience: int = 20
    ae_batch_size: int = 32
    ae_lr: float = .001
    ae_hidden: int = 128
    ae_latent: int = 20
    feature_epsilon: float = .001
    score_batch_size: int = 32

    def __post_init__(self):
        for name in ("cnn_epochs", "cnn_patience", "cnn_batch_size", "ae_epochs",
                     "ae_patience", "ae_batch_size", "ae_hidden", "ae_latent", "score_batch_size"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for value in (self.cnn_lr, self.ae_lr, self.feature_epsilon):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Learning rates and feature epsilon must be positive and finite")
        if not math.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.input_normalization not in {"layer", "instance", "none"}:
            raise ValueError("Unknown input normalization")


def _loader(x, y=None, batch_size=32, shuffle=False):
    return DataLoader(TensorDataset(x) if y is None else TensorDataset(x, y),
                      batch_size=batch_size, shuffle=shuffle, num_workers=0)


class TRACE(nn.Module):
    """Replay-free learner. Only backbone, statistics and class AEs are retained."""

    def __init__(self, input_channels, config=None, device="cpu"):
        super().__init__()
        self.config = config or TraceConfig()
        self.input_channels = input_channels
        self.backbone = TemporalSpectralCNN(input_channels, self.config.input_normalization,
                                            self.config.dropout)
        self.class_models = nn.ModuleDict()
        self.register_buffer("feature_mean", torch.zeros(576))
        self.register_buffer("feature_scale", torch.ones(576))
        self.classes = []
        self._initialized = False
        self.to(device)

    @property
    def device(self):
        return self.feature_mean.device

    def train(self, mode=True):
        super().train(mode)
        if self._initialized:
            self.backbone.eval()
        self.class_models.eval()
        return self

    @torch.no_grad()
    def _classification_loss(self, head, loader):
        self.backbone.eval()
        total, count = 0., 0
        for x, y in loader:
            logits = head(self.backbone.pooled_blocks(x.to(self.device))[-1])
            total += float(nn.functional.cross_entropy(logits, y.to(self.device), reduction="sum"))
            count += len(y)
        return total / count

    def _train_backbone(self, task, labels):
        config = self.config
        head = nn.Linear(128, len(labels)).to(self.device)
        nn.init.xavier_uniform_(head.weight)
        label_map = {label: i for i, label in enumerate(labels)}
        fit_y = torch.tensor([label_map[k] for k in task.y_fit.tolist()])
        early_y = torch.tensor([label_map[k] for k in task.y_early.tolist()])
        fit = _loader(task.x_fit, fit_y, config.cnn_batch_size, shuffle=True)
        early = _loader(task.x_early, early_y, config.cnn_batch_size)
        parameters = list(self.backbone.parameters()) + list(head.parameters())
        optimizer = torch.optim.Adam(parameters, lr=config.cnn_lr)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=config.cnn_lr, steps_per_epoch=len(fit), epochs=config.cnn_epochs)
        best, best_state, stale, best_epoch = float("inf"), None, 0, 0
        for epoch in range(config.cnn_epochs):
            self.backbone.train()
            for x, y in fit:
                optimizer.zero_grad()
                logits = head(self.backbone.pooled_blocks(x.to(self.device))[-1])
                loss = nn.functional.cross_entropy(logits, y.to(self.device))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite CNN loss")
                loss.backward()
                nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
            validation = self._classification_loss(head, early)
            if not math.isfinite(validation):
                raise FloatingPointError("Nonfinite CNN early-stop loss")
            if validation < best:
                best, best_state, stale, best_epoch = validation, copy.deepcopy(self.backbone.state_dict()), 0, epoch + 1
            else:
                stale += 1
                if stale >= config.cnn_patience:
                    break
        self.backbone.load_state_dict(best_state)
        self.backbone.eval().requires_grad_(False)
        self._initialized = True
        # The head, optimizer and scheduler are local and are discarded here.
        return {"epochs": epoch + 1, "best_epoch": best_epoch, "early_stop_loss": best}

    @torch.no_grad()
    def _raw_features(self, x):
        self.backbone.eval()
        return torch.cat([self.backbone(batch.to(self.device)).cpu()
                          for (batch,) in _loader(x, batch_size=self.config.cnn_batch_size)])

    def _standardize(self, features):
        return (features - self.feature_mean.cpu()) / self.feature_scale.cpu()

    def _fit_ae(self, fit, early):
        config = self.config
        model = FeatureAE(hidden=config.ae_hidden, latent=config.ae_latent).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.ae_lr)
        loader = _loader(fit, batch_size=config.ae_batch_size, shuffle=True)
        best, best_state, stale, best_epoch = float("inf"), None, 0, 0
        for epoch in range(config.ae_epochs):
            model.train()
            for (batch,) in loader:
                batch = batch.to(self.device)
                optimizer.zero_grad()
                loss = .5 * (batch - model(batch)).square().sum(-1).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite AE loss")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            model.eval()
            validation = 0.
            with torch.no_grad():
                for (batch,) in _loader(early, batch_size=config.ae_batch_size):
                    batch = batch.to(self.device)
                    validation += float(.5 * (batch - model(batch)).square().sum())
            validation /= len(early)
            if not math.isfinite(validation):
                raise FloatingPointError("Nonfinite AE early-stop loss")
            if validation < best:
                best, best_state, stale, best_epoch = validation, copy.deepcopy(model.state_dict()), 0, epoch + 1
            else:
                stale += 1
                if stale >= config.ae_patience:
                    break
        model.load_state_dict(best_state)
        model.eval().requires_grad_(False)
        return model, {"epochs": epoch + 1, "best_epoch": best_epoch, "early_stop_loss": best}

    def fit_task(self, task: Task):
        """Fit new classes using only the current fitting and early-stop arrays."""
        task.validate()
        labels = sorted(set(task.y_fit.tolist()))
        if set(labels) & set(self.classes):
            raise ValueError("A task must contain only previously unseen classes")
        if task.x_fit.shape[2] != self.input_channels:
            raise ValueError("Input channel count differs from the backbone")
        report = {"classes": labels}
        if not self._initialized:
            report["cnn"] = self._train_backbone(task, labels)
            raw = self._raw_features(task.x_fit)
            self.feature_mean.copy_(raw.double().mean(0).to(self.feature_mean))
            self.feature_scale.copy_(raw.double().std(0, unbiased=False).clamp_min(
                self.config.feature_epsilon).to(self.feature_scale))
        else:
            raw = self._raw_features(task.x_fit)
        fit = self._standardize(raw)
        early = self._standardize(self._raw_features(task.x_early))
        new_models, report["autoencoders"] = {}, {}
        for label in labels:
            model, details = self._fit_ae(fit[task.y_fit == label], early[task.y_early == label])
            new_models[str(label)] = model
            report["autoencoders"][str(label)] = details
        self.class_models.update(new_models)
        self.classes.extend(labels)
        self.eval()
        return report

    @torch.no_grad()
    def score(self, x):
        """Return CPU float64 MSE columns and their original class labels."""
        if not self.classes:
            raise RuntimeError("Fit at least one task before scoring")
        x = torch.as_tensor(x, dtype=torch.float32, device="cpu")
        # Validate the entire query before scoring individual batches.
        self.backbone.validate(x)
        self.eval()
        features = self._standardize(self._raw_features(x))
        rows = []
        for (batch,) in _loader(features, batch_size=self.config.score_batch_size):
            batch = batch.to(self.device)
            columns = [(batch.double() - self.class_models[str(label)](batch).double()).square().mean(-1)
                       for label in self.classes]
            rows.append(torch.stack(columns, dim=1).cpu())
        scores = torch.cat(rows)
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Nonfinite reconstruction scores")
        return scores, list(self.classes)

    @torch.no_grad()
    def predict(self, x):
        scores, labels = self.score(x)
        return torch.tensor(labels)[scores.argmin(1)]

    def save(self, path):
        if not self.classes:
            raise RuntimeError("Cannot save an unfitted learner")
        payload = {"format_version": 1, "input_channels": self.input_channels,
                   "config": json.dumps(asdict(self.config)), "classes": list(self.classes),
                   "state_dict": {name: value.detach().cpu() for name, value in self.state_dict().items()}}
        torch.save(payload, Path(path))

    @classmethod
    def load(cls, path, device="cpu"):
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if payload.get("format_version") != 1:
            raise ValueError("Unsupported checkpoint format")
        model = cls(payload["input_channels"], TraceConfig(**json.loads(payload["config"])), device)
        labels = payload["classes"]
        if (not labels or len(labels) != len(set(labels))
                or any(not isinstance(k, int) or isinstance(k, bool) for k in labels)):
            raise ValueError("Invalid checkpoint classes")
        for label in labels:
            model.class_models[str(label)] = FeatureAE(
                hidden=model.config.ae_hidden, latent=model.config.ae_latent).to(device)
        model.load_state_dict(payload["state_dict"], strict=True)
        if (not all(torch.isfinite(v).all() for v in model.state_dict().values())
                or (model.feature_scale <= 0).any()):
            raise ValueError("Invalid checkpoint parameters")
        model.classes, model._initialized = labels, True
        return model.eval().requires_grad_(False)
