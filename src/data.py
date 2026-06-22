"""PathMNIST loading helpers.

These wrap the MedMNIST ``PathMNIST`` dataset and convert it into plain float
tensors in [0, 1]. A synthetic fallback is provided so that the unit tests can
run without any network access.
"""

from __future__ import annotations

import numpy as np
import torch


def to_tensor(images: np.ndarray, labels: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert HWC uint8 image stacks and label columns to float/long tensors.

    Parameters
    ----------
    images:
        Array of shape (N, H, W, C) with uint8 values in [0, 255].
    labels:
        Array of shape (N, 1) or (N,) with integer class indices.
    """
    x = torch.from_numpy(images.astype(np.float32) / 255.0)
    if x.ndim == 4:
        x = x.permute(0, 3, 1, 2).contiguous()  # NHWC -> NCHW
    y = torch.from_numpy(np.asarray(labels).reshape(-1).astype(np.int64))
    return x, y


def load_pathmnist_split(split: str = "train", n: int | None = None):
    """Load a PathMNIST split as (images_tensor, labels_tensor).

    Requires the MedMNIST data file, which downloads on first use. Tests use the
    synthetic generator instead so they never hit the network.
    """
    from medmnist import PathMNIST

    ds = PathMNIST(split=split, download=True)
    images = ds.imgs
    labels = ds.labels
    if n is not None:
        images = images[:n]
        labels = labels[:n]
    return to_tensor(images, labels)


def make_synthetic_pathology(
    n_per_class: int = 40,
    n_classes: int = 4,
    image_size: int = 28,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a small synthetic tissue like dataset for tests.

    Each class has a distinct mean color plus structured spatial gradients and
    noise. The classes are linearly separable in pixel space only weakly, so a
    trained encoder should be able to improve over random features.
    """
    g = torch.Generator().manual_seed(seed)
    images = []
    labels = []
    base_colors = torch.rand(n_classes, 3, generator=g)
    for c in range(n_classes):
        color = base_colors[c].view(3, 1, 1)
        # A per class spatial pattern (oriented gradient) gives texture cues.
        yy = torch.linspace(0, 1, image_size).view(1, image_size, 1)
        xx = torch.linspace(0, 1, image_size).view(1, 1, image_size)
        pattern = torch.sin((c + 1) * 3.14159 * (xx + yy))
        for _ in range(n_per_class):
            noise = 0.15 * torch.randn(3, image_size, image_size, generator=g)
            img = color + 0.25 * pattern + noise
            images.append(img.clamp(0.0, 1.0))
            labels.append(c)
    x = torch.stack(images)
    y = torch.tensor(labels, dtype=torch.int64)
    perm = torch.randperm(x.shape[0], generator=g)
    return x[perm], y[perm]
