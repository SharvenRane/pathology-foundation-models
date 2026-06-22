import torch

from src.augment import augment_view, two_views


def test_augment_preserves_shape_and_range():
    x = torch.rand(3, 28, 28)
    out = augment_view(x)
    assert out.shape == x.shape
    assert out.min() >= 0.0
    assert out.max() <= 1.0


def test_two_views_differ():
    torch.manual_seed(0)
    batch = torch.rand(8, 3, 28, 28)
    va, vb = two_views(batch)
    assert va.shape == batch.shape
    assert vb.shape == batch.shape
    # The two stochastic views should not be identical on average.
    assert not torch.allclose(va, vb)
