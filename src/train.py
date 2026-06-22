"""End to end script: SSL pretrain on PathMNIST, then linear probe.

Run with the project venv:

    python -m src.train --pretrain-steps 200 --n-train 4000

It will download a small PathMNIST subset on first use, pretrain the encoder
with the contrastive objective, then fit a linear probe and print accuracy.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from .augment import two_views
from .data import load_pathmnist_split
from .model import ProjectionHead, SmallEncoder
from .probe import extract_features, linear_probe_accuracy
from .ssl import pretrain_step


def run(pretrain_steps: int, n_train: int, n_probe: int, batch_size: int, seed: int) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_x, _ = load_pathmnist_split("train", n=n_train)
    probe_x, probe_y = load_pathmnist_split("train", n=n_probe)
    test_x, test_y = load_pathmnist_split("test", n=n_probe)

    encoder = SmallEncoder(in_channels=3, feature_dim=128)
    head = ProjectionHead(feature_dim=128)
    opt = torch.optim.Adam(list(encoder.parameters()) + list(head.parameters()), lr=1e-3)

    losses = []
    for step in range(pretrain_steps):
        idx = torch.randint(0, train_x.shape[0], (batch_size,))
        va, vb = two_views(train_x[idx])
        loss = pretrain_step(encoder, head, opt, va, vb)
        losses.append(loss)
        if (step + 1) % 25 == 0:
            print(f"step {step + 1}/{pretrain_steps} loss {loss:.4f}")

    tr_feats = extract_features(encoder, probe_x)
    te_feats = extract_features(encoder, test_x)
    acc = linear_probe_accuracy(tr_feats, probe_y.numpy(), te_feats, test_y.numpy())

    return {
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "probe_accuracy": acc,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pretrain-steps", type=int, default=200)
    p.add_argument("--n-train", type=int, default=4000)
    p.add_argument("--n-probe", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    result = run(
        pretrain_steps=args.pretrain_steps,
        n_train=args.n_train,
        n_probe=args.n_probe,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    print(f"first loss : {result['first_loss']:.4f}")
    print(f"last loss  : {result['last_loss']:.4f}")
    print(f"probe acc  : {result['probe_accuracy']:.4f}")


if __name__ == "__main__":
    main()
