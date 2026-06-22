"""Encoder and projection head used for self supervised pretraining.

The encoder is a small convolutional network that maps a 3 channel PathMNIST
tile (28x28) to a fixed length feature vector. It is deliberately compact so
that pretraining and probing both run quickly on CPU.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SmallEncoder(nn.Module):
    """A compact CNN encoder for 28x28 RGB pathology tiles.

    Parameters
    ----------
    in_channels:
        Number of input image channels. PathMNIST tiles have 3.
    feature_dim:
        Dimension of the output feature embedding.
    """

    def __init__(self, in_channels: int = 3, feature_dim: int = 128) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 28 -> 14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14 -> 7
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),  # 7 -> 1
        )
        self.proj = nn.Linear(128, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        h = torch.flatten(h, 1)
        return self.proj(h)


class ProjectionHead(nn.Module):
    """Two layer MLP head used only during contrastive pretraining.

    Following common SimCLR practice the head is discarded after pretraining
    and the probe is fit on the encoder features directly.
    """

    def __init__(self, feature_dim: int = 128, hidden_dim: int = 128, out_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
