"""Temporal-spectral CNN and deterministic class autoencoder.

The CNN blocks and channel normalization are adapted from the TSCIL
framework. See NOTICE for attribution and modification details.
"""

import torch
from torch import nn


class Transpose(nn.Module):
    def forward(self, x):
        return x.transpose(1, 2)


class ChannelLayerNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layer = nn.Sequential(Transpose(), nn.LayerNorm(channels), Transpose())

    def forward(self, x):
        return self.layer(x)


class TemporalSpectralCNN(nn.Module):
    """Four pooled convolutional blocks, with a 576-D multi-scale output."""

    feature_dim = 576

    def __init__(self, input_channels, input_normalization="layer", dropout=0.):
        super().__init__()
        if input_channels < 1:
            raise ValueError("input_channels must be positive")
        if input_normalization not in {"layer", "instance", "none"}:
            raise ValueError("Unknown input normalization")
        self.input_channels = input_channels
        self.input_normalization = input_normalization
        if input_normalization == "layer":
            self.input_norm = nn.LayerNorm(input_channels, elementwise_affine=False)
        elif input_normalization == "instance":
            self.input_norm = nn.InstanceNorm1d(input_channels, affine=False)
        else:
            self.input_norm = nn.Identity()
        widths = (input_channels, 64, 128, 256, 128)
        self.stacks = nn.ModuleList([
            nn.Sequential(nn.Conv1d(incoming, outgoing, 5, padding=2), nn.ReLU(),
                          ChannelLayerNorm(outgoing), nn.MaxPool1d(2), nn.Dropout(dropout))
            for incoming, outgoing in zip(widths[:-1], widths[1:])
        ])

    def validate(self, x):
        if (x.ndim != 3 or x.shape[0] == 0 or x.shape[2] != self.input_channels
                or not x.is_floating_point() or not torch.isfinite(x).all()):
            raise ValueError("Expected nonempty finite [samples, time, channels] input")
        if x.shape[1] + x.shape[1] // 2 + 1 < 16:
            raise ValueError("The augmented time axis must support four pooling blocks")

    def augment(self, x):
        self.validate(x)
        spectrum = torch.fft.rfft(x, dim=1, norm="ortho").abs()
        return torch.cat((x, spectrum), dim=1)

    def pooled_blocks(self, x):
        x = self.augment(x)
        if self.input_normalization == "instance":
            x = self.input_norm(x.transpose(1, 2)).transpose(1, 2)
        else:
            x = self.input_norm(x)
        x = x.transpose(1, 2)
        pooled = []
        for block in self.stacks:
            x = block(x)
            pooled.append(x.mean(-1))
        return pooled

    def forward(self, x):
        return torch.cat(self.pooled_blocks(x), dim=1)


class FeatureAE(nn.Module):
    """A deterministic d -> hidden -> latent -> hidden -> d autoencoder."""

    def __init__(self, dimension=576, hidden=128, latent=20):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(dimension, hidden), nn.ReLU())
        self.bottleneck = nn.Linear(hidden, latent)
        self.decoder = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(),
                                     nn.Linear(hidden, dimension))

    def forward(self, features):
        return self.decoder(self.bottleneck(self.encoder(features)))
