"""Small residual CNN policy network (PyTorch)."""

import torch
import torch.nn as nn

from app.neural.encoding import N_PLANES, POLICY_SIZE


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
        self.c2, self.b2 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)

    def forward(self, x):
        y = torch.relu(self.b1(self.c1(x)))
        return torch.relu(x + self.b2(self.c2(y)))


class ResNetPolicy(nn.Module):
    """18x8x8 planes -> logits over POLICY_SIZE moves (mask illegal moves outside)."""

    def __init__(self, channels: int = 64, blocks: int = 6):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(N_PLANES, channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(channels), nn.ReLU())
        self.tower = nn.Sequential(*[Block(channels) for _ in range(blocks)])
        self.head = nn.Sequential(nn.Conv2d(channels, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(),
                                  nn.Flatten(), nn.Linear(32 * 64, POLICY_SIZE))
        self.config = {"channels": channels, "blocks": blocks}

    def forward(self, x):
        return self.head(self.tower(self.stem(x)))
