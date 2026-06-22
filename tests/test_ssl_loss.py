import torch

from src.ssl import nt_xent_loss


def test_loss_is_positive_scalar():
    z_a = torch.randn(4, 16)
    z_b = torch.randn(4, 16)
    loss = nt_xent_loss(z_a, z_b)
    assert loss.ndim == 0
    assert loss.item() > 0.0
    assert torch.isfinite(loss)


def test_aligned_views_give_lower_loss_than_random():
    torch.manual_seed(0)
    # Aligned: the two views are nearly identical, so positives dominate.
    base = torch.randn(8, 16)
    z_a = base
    z_b = base + 0.01 * torch.randn(8, 16)
    aligned = nt_xent_loss(z_a, z_b).item()

    # Random: views are unrelated.
    rand = nt_xent_loss(torch.randn(8, 16), torch.randn(8, 16)).item()

    assert aligned < rand


def test_loss_scale_invariant_to_normalization():
    # Loss operates on normalized features, so scaling inputs should not change it.
    torch.manual_seed(1)
    z_a = torch.randn(5, 8)
    z_b = torch.randn(5, 8)
    base = nt_xent_loss(z_a, z_b).item()
    scaled = nt_xent_loss(z_a * 10.0, z_b * 10.0).item()
    assert abs(base - scaled) < 1e-4
