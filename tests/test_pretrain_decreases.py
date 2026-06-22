import torch

from src.augment import two_views
from src.data import make_synthetic_pathology
from src.model import ProjectionHead, SmallEncoder
from src.ssl import pretrain_step


def test_pretraining_loss_decreases():
    torch.manual_seed(0)
    images, _ = make_synthetic_pathology(n_per_class=40, n_classes=4, seed=0)

    encoder = SmallEncoder(in_channels=3, feature_dim=64)
    head = ProjectionHead(feature_dim=64, hidden_dim=64, out_dim=32)
    opt = torch.optim.Adam(
        list(encoder.parameters()) + list(head.parameters()), lr=1e-3
    )

    losses = []
    steps = 60
    batch_size = 32
    for _ in range(steps):
        idx = torch.randint(0, images.shape[0], (batch_size,))
        va, vb = two_views(images[idx])
        losses.append(pretrain_step(encoder, head, opt, va, vb))

    # Average of the last few steps should be clearly below the first few.
    early = sum(losses[:5]) / 5
    late = sum(losses[-5:]) / 5
    assert late < early, f"loss did not decrease: early={early:.4f} late={late:.4f}"
    # Demand a real reduction, not just noise.
    assert late < early - 0.1
