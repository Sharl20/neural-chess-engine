"""Value head estimating the expected game outcome for the side to move."""

from __future__ import annotations

import torch
from torch import nn


class ValueHead(nn.Module):
    """Return one scalar in [-1, 1] for each input position."""

    def __init__(self, channels: int = 64, hidden_dim: int = 128) -> None:
        super().__init__()
        if channels <= 0 or hidden_dim <= 0:
            raise ValueError("channels and hidden_dim must be positive")

        self.conv = nn.Conv2d(channels, 1, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(1)
        self.relu = nn.ReLU(inplace=True)
        self.fc1 = nn.Linear(8 * 8, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
        self.tanh = nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn(self.conv(x)))
        x = x.flatten(start_dim=1)
        x = self.relu(self.fc1(x))
        return self.tanh(self.fc2(x))
