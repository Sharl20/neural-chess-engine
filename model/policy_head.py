"""Policy head mapping a chess position to 4,672 action logits."""

from __future__ import annotations

import torch
from torch import nn


class PolicyHead(nn.Module):
    """Produce logits ordered as source_square * 73 + move_plane.

    The spatial order is row-major from rank 8 to rank 1, matching the
    project move encoder's source-square indexing.
    """

    def __init__(self, channels: int = 64, move_planes: int = 73) -> None:
        super().__init__()
        if channels <= 0 or move_planes != 73:
            raise ValueError("channels must be positive and move_planes must be 73")
        self.move_planes = move_planes
        self.projection = nn.Conv2d(channels, move_planes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.projection(x)  # (batch, 73, 8, 8)
        # Put the 73 move planes last so each square owns a contiguous block.
        logits = logits.permute(0, 2, 3, 1).contiguous()
        return logits.view(logits.shape[0], 64 * self.move_planes)
