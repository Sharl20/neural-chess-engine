"""Loss functions for AlphaZero-style policy/value learning."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def policy_value_loss(
    policy_logits: torch.Tensor,
    value_predictions: torch.Tensor,
    policy_targets: torch.Tensor,
    value_targets: torch.Tensor,
    *,
    policy_weight: float = 1.0,
    value_weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Compute soft-target policy cross-entropy and value mean-squared error.

    Policy targets are MCTS visit distributions, not one-hot move labels.
    A small normalization step handles float16 replay-buffer round-off.
    L2 regularization is intentionally handled by optimizer weight_decay.
    """
    if policy_logits.ndim != 2 or policy_logits.shape[1] != 4672:
        raise ValueError("policy_logits must have shape (batch, 4672)")
    if policy_targets.shape != policy_logits.shape:
        raise ValueError("policy_targets must match policy_logits shape")
    if value_predictions.shape not in ((policy_logits.shape[0],), (policy_logits.shape[0], 1)):
        raise ValueError("value_predictions must have shape (batch,) or (batch, 1)")
    if value_targets.shape not in ((policy_logits.shape[0],), (policy_logits.shape[0], 1)):
        raise ValueError("value_targets must have shape (batch,) or (batch, 1)")
    if policy_weight < 0 or value_weight < 0:
        raise ValueError("loss weights must be non-negative")

    targets = policy_targets.float()
    if not torch.isfinite(targets).all() or torch.any(targets < 0):
        raise ValueError("policy_targets must be finite and non-negative")
    row_sums = targets.sum(dim=1, keepdim=True)
    if torch.any(row_sums <= 0):
        raise ValueError("each policy target must have positive probability mass")
    targets = targets / row_sums

    value_targets = value_targets.float().reshape(-1)
    value_predictions = value_predictions.float().reshape(-1)
    if not torch.isfinite(value_targets).all() or torch.any(value_targets.abs() > 1.0):
        raise ValueError("value_targets must be finite and in [-1, 1]")

    log_probabilities = F.log_softmax(policy_logits.float(), dim=1)
    policy_loss = -(targets * log_probabilities).sum(dim=1).mean()
    value_loss = F.mse_loss(value_predictions, value_targets)
    total_loss = policy_weight * policy_loss + value_weight * value_loss

    return {
        "total": total_loss,
        "policy": policy_loss,
        "value": value_loss,
    }
