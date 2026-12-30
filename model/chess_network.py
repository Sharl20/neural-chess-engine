"""AlphaZero-inspired residual CNN with policy and value heads."""

from __future__ import annotations

import torch
from torch import nn

from .policy_head import PolicyHead
from .residual_block import ResidualBlock
from .value_head import ValueHead


class ChessNetwork(nn.Module):
    """Small policy/value network for an 18-plane chess representation.

    Args:
        input_channels: Number of input board planes. Must match board_encoder.
        channels: Width of the convolutional trunk.
        num_residual_blocks: Number of residual blocks in the trunk.
        value_hidden_dim: Hidden dimension in the value head.

    Returns:
        policy_logits: Tensor of shape (batch, 4672). These are raw logits;
            apply a legal-action mask and softmax in the search/training code.
        value: Tensor of shape (batch, 1), bounded to [-1, 1].

    This is a compact experimental architecture, not a reproduction of the
    original AlphaZero network or its training scale.
    """

    def __init__(
        self,
        input_channels: int = 18,
        channels: int = 64,
        num_residual_blocks: int = 4,
        value_hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        if input_channels != 18:
            raise ValueError("input_channels must be 18 for the current board encoder")
        if channels <= 0:
            raise ValueError("channels must be positive")
        if num_residual_blocks < 1:
            raise ValueError("num_residual_blocks must be at least 1")

        self.input_channels = input_channels
        self.channels = channels

        self.stem = nn.Sequential(
            nn.Conv2d(
                input_channels, channels, kernel_size=3, stride=1, padding=1, bias=False
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.residual_tower = nn.Sequential(
            *[ResidualBlock(channels) for _ in range(num_residual_blocks)]
        )
        self.policy_head = PolicyHead(channels=channels, move_planes=73)
        self.value_head = ValueHead(channels=channels, hidden_dim=value_hidden_dim)

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(
                    module.weight, a=0.0, nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        # Special initialization for the final value layer.
        # This prevents Tanh saturation at initialization.

        nn.init.xavier_uniform_(
            self.value_head.fc2.weight,
            gain=0.01
        )

        nn.init.zeros_(self.value_head.fc2.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError(
                f"Expected a 4D input (batch, 18, 8, 8), got shape {tuple(x.shape)}"
            )
        expected = (self.input_channels, 8, 8)
        if tuple(x.shape[1:]) != expected:
            raise ValueError(
                f"Expected input shape (batch, {expected[0]}, 8, 8), "
                f"got {tuple(x.shape)}"
            )
        if not torch.is_floating_point(x):
            raise TypeError("Input tensor must use a floating-point dtype")

        features = self.stem(x)
        features = self.residual_tower(features)
        policy_logits = self.policy_head(features)
        value = self.value_head(features)
        return policy_logits, value
