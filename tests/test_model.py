import torch

from src.model import ProjectionHead, SmallEncoder


def test_encoder_output_shape():
    enc = SmallEncoder(in_channels=3, feature_dim=128)
    x = torch.rand(5, 3, 28, 28)
    out = enc(x)
    assert out.shape == (5, 128)
    assert torch.isfinite(out).all()


def test_projection_head_shape():
    head = ProjectionHead(feature_dim=128, hidden_dim=64, out_dim=32)
    x = torch.rand(7, 128)
    out = head(x)
    assert out.shape == (7, 32)


def test_encoder_is_deterministic_in_eval():
    enc = SmallEncoder()
    enc.eval()
    x = torch.rand(3, 3, 28, 28)
    with torch.no_grad():
        a = enc(x)
        b = enc(x)
    assert torch.allclose(a, b)
