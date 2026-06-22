"""Linear probing on top of frozen encoder features.

We extract encoder embeddings for a labeled split, then fit a logistic
regression classifier. This measures how linearly separable the learned
representation is, which is the standard way to evaluate self supervised
encoders.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression


@torch.no_grad()
def extract_features(encoder: nn.Module, images: torch.Tensor, batch_size: int = 64) -> np.ndarray:
    """Run the encoder over images and return a (N, feature_dim) numpy array."""
    encoder.eval()
    feats = []
    for start in range(0, images.shape[0], batch_size):
        batch = images[start : start + batch_size]
        feats.append(encoder(batch).cpu().numpy())
    return np.concatenate(feats, axis=0)


def linear_probe_accuracy(
    train_feats: np.ndarray,
    train_labels: np.ndarray,
    test_feats: np.ndarray,
    test_labels: np.ndarray,
    max_iter: int = 1000,
    seed: int = 0,
) -> float:
    """Fit logistic regression on train features and report test accuracy."""
    clf = LogisticRegression(max_iter=max_iter, random_state=seed)
    clf.fit(train_feats, train_labels)
    preds = clf.predict(test_feats)
    return float((preds == test_labels).mean())
