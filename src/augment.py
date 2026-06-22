"""Augmentations that produce two correlated views of a pathology tile.

The contrastive objective needs two stochastic views of the same image. We use
simple, cheap, tensor level transforms so that nothing depends on PIL or heavy
torchvision pipelines and everything stays fast on CPU.
"""

from __future__ import annotations

import torch


def _random_flip(x: torch.Tensor) -> torch.Tensor:
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=[-1])
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=[-2])
    return x


def _random_rot90(x: torch.Tensor) -> torch.Tensor:
    k = int(torch.randint(0, 4, (1,)).item())
    if k:
        x = torch.rot90(x, k, dims=[-2, -1])
    return x


def _color_jitter(x: torch.Tensor, strength: float = 0.3) -> torch.Tensor:
    # Per channel brightness and contrast jitter, clamped to valid range.
    bright = 1.0 + (torch.rand(x.shape[-3], 1, 1) - 0.5) * 2 * strength
    contrast = 1.0 + (torch.rand(x.shape[-3], 1, 1) - 0.5) * 2 * strength
    mean = x.mean(dim=[-2, -1], keepdim=True)
    x = (x - mean) * contrast + mean
    x = x * bright
    return x.clamp(0.0, 1.0)


def augment_view(x: torch.Tensor) -> torch.Tensor:
    """Apply one stochastic augmentation chain to a single CHW image tensor."""
    x = _random_flip(x)
    x = _random_rot90(x)
    x = _color_jitter(x)
    return x


def two_views(batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build two augmented views of a NCHW batch.

    Each image is augmented independently per view, so the two returned batches
    are correlated through identity but differ through the random transforms.
    """
    view_a = torch.stack([augment_view(img) for img in batch])
    view_b = torch.stack([augment_view(img) for img in batch])
    return view_a, view_b
