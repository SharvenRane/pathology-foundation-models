"""NT-Xent (SimCLR) contrastive loss and a one step pretraining helper."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def nt_xent_loss(z_a: torch.Tensor, z_b: torch.Tensor, temperature: float = 0.5) -> torch.Tensor:
    """Normalized temperature scaled cross entropy loss.

    Parameters
    ----------
    z_a, z_b:
        Projection outputs for the two views, each of shape (N, D). Row i of
        ``z_a`` and row i of ``z_b`` form a positive pair; every other sample in
        the batch is treated as a negative.
    temperature:
        Softmax temperature.
    """
    n = z_a.shape[0]
    z = torch.cat([z_a, z_b], dim=0)  # (2N, D)
    z = F.normalize(z, dim=1)

    sim = z @ z.t() / temperature  # (2N, 2N)

    # Mask out self similarity on the diagonal.
    self_mask = torch.eye(2 * n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, float("-inf"))

    # For row i in [0, n), the positive is i + n, and vice versa.
    targets = torch.arange(2 * n, device=z.device)
    targets = (targets + n) % (2 * n)

    return F.cross_entropy(sim, targets)


def pretrain_step(
    encoder: nn.Module,
    head: nn.Module,
    optimizer: torch.optim.Optimizer,
    view_a: torch.Tensor,
    view_b: torch.Tensor,
    temperature: float = 0.5,
) -> float:
    """Run a single contrastive optimization step and return the scalar loss."""
    encoder.train()
    head.train()
    optimizer.zero_grad()

    z_a = head(encoder(view_a))
    z_b = head(encoder(view_b))
    loss = nt_xent_loss(z_a, z_b, temperature=temperature)

    loss.backward()
    optimizer.step()
    return float(loss.detach())
