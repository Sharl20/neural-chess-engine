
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
    value_valid: torch.Tensor | None = None,
    policy_weight: float = 1.0,
    value_weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Compute policy cross-entropy and masked value MSE.

    Policy targets are MCTS visit distributions.
    Value loss ignores samples where value_valid is False.
    """

    # --------------------------------------------------
    # 1. Validate input shapes
    # --------------------------------------------------

    if policy_logits.ndim != 2 or policy_logits.shape[1] != 4672:
        raise ValueError("policy_logits must have shape (batch, 4672)")

    batch_size = policy_logits.shape[0]

    if policy_targets.shape != policy_logits.shape:
        raise ValueError("policy_targets must match policy_logits shape")

    if value_predictions.shape not in (
        (batch_size,),
        (batch_size, 1),
    ):
        raise ValueError(
            "value_predictions must have shape (batch,) or (batch, 1)"
        )

    if value_targets.shape not in (
        (batch_size,),
        (batch_size, 1),
    ):
        raise ValueError(
            "value_targets must have shape (batch,) or (batch, 1)"
        )

    if policy_weight < 0 or value_weight < 0:
        raise ValueError("loss weights must be non-negative")

    # --------------------------------------------------
    # 2. Validate and normalize policy targets
    # --------------------------------------------------

    targets = policy_targets.float()

    if not torch.isfinite(targets).all():
        raise ValueError("policy_targets contains NaN or infinite values")

    if torch.any(targets < 0):
        raise ValueError("policy_targets must be non-negative")

    row_sums = targets.sum(dim=1, keepdim=True)

    if torch.any(row_sums <= 0):
        raise ValueError(
            "each policy target must have positive probability mass"
        )

    targets = targets / row_sums

    # --------------------------------------------------
    # 3. Prepare value predictions and targets
    # --------------------------------------------------

    value_targets = value_targets.float().reshape(-1)
    value_predictions = value_predictions.float().reshape(-1)

    if not torch.isfinite(value_targets).all():
        raise ValueError("value_targets contains NaN or infinite values")

    if torch.any(value_targets.abs() > 1.0):
        raise ValueError("value_targets must be in [-1, 1]")

    # --------------------------------------------------
    # 4. Create value validity mask
    # --------------------------------------------------

    if value_valid is None:
        valid_mask = torch.ones(
            batch_size,
            dtype=torch.bool,
            device=value_predictions.device,
        )
    else:
        if value_valid.shape not in (
            (batch_size,),
            (batch_size, 1),
        ):
            raise ValueError(
                "value_valid must have shape (batch,) or (batch, 1)"
            )

        if value_valid.dtype != torch.bool:
            raise ValueError("value_valid must have boolean dtype")

        valid_mask = value_valid.reshape(-1).to(
            device=value_predictions.device
        )

    # --------------------------------------------------
    # 5. Calculate policy loss
    # --------------------------------------------------

    log_probabilities = F.log_softmax(
        policy_logits.float(),
        dim=1,
    )

    policy_loss = -(
        targets * log_probabilities
    ).sum(dim=1).mean()

    # --------------------------------------------------
    # 6. Calculate masked value loss
    # --------------------------------------------------

    if valid_mask.any():
        value_loss = F.mse_loss(
            value_predictions[valid_mask],
            value_targets[valid_mask],
        )
    else:
        # Keep a differentiable zero if the whole batch
        # contains only truncated games.
        value_loss = value_predictions.sum() * 0.0

    # --------------------------------------------------
    # 7. Combine losses
    # --------------------------------------------------

    total_loss = (
        policy_weight * policy_loss
        + value_weight * value_loss
    )

    return {
        "total": total_loss,
        "policy": policy_loss,
        "value": value_loss,
    }
