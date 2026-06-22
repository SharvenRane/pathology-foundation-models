import numpy as np
import torch

from src.augment import two_views
from src.data import make_synthetic_pathology
from src.model import ProjectionHead, SmallEncoder
from src.probe import extract_features, linear_probe_accuracy
from src.ssl import pretrain_step


def _split(x, y, frac=0.6):
    n_train = int(x.shape[0] * frac)
    return x[:n_train], y[:n_train], x[n_train:], y[n_train:]


def test_pretrained_features_beat_random_features():
    torch.manual_seed(0)
    np.random.seed(0)

    n_classes = 4
    images, labels = make_synthetic_pathology(
        n_per_class=80, n_classes=n_classes, seed=1
    )
    train_x, train_y, test_x, test_y = _split(images, labels)

    # Random (untrained) encoder baseline.
    random_encoder = SmallEncoder(in_channels=3, feature_dim=64)
    rand_tr = extract_features(random_encoder, train_x)
    rand_te = extract_features(random_encoder, test_x)
    random_acc = linear_probe_accuracy(
        rand_tr, train_y.numpy(), rand_te, test_y.numpy()
    )

    # Self supervised pretraining of a fresh encoder.
    encoder = SmallEncoder(in_channels=3, feature_dim=64)
    head = ProjectionHead(feature_dim=64, hidden_dim=64, out_dim=32)
    opt = torch.optim.Adam(
        list(encoder.parameters()) + list(head.parameters()), lr=1e-3
    )
    for _ in range(150):
        idx = torch.randint(0, train_x.shape[0], (32,))
        va, vb = two_views(train_x[idx])
        pretrain_step(encoder, head, opt, va, vb)

    ssl_tr = extract_features(encoder, train_x)
    ssl_te = extract_features(encoder, test_x)
    ssl_acc = linear_probe_accuracy(
        ssl_tr, train_y.numpy(), ssl_te, test_y.numpy()
    )

    # Sanity: both beat chance, and SSL strictly beats the random encoder.
    chance = 1.0 / n_classes
    assert ssl_acc > chance
    assert ssl_acc > random_acc, (
        f"ssl_acc={ssl_acc:.3f} did not beat random_acc={random_acc:.3f}"
    )
