
"""One-step trainer for policy/value chess networks."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from .losses import policy_value_loss


class Trainer:
    """Perform training updates from self-play replay batches.

    Policy learning uses MCTS visit distributions.
    Value learning uses only samples with valid final game outcomes.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        device: Optional[str | torch.device] = None,
        policy_weight: float = 1.0,
        value_weight: float = 1.0,
        grad_clip_norm: Optional[float] = 1.0,
    ) -> None:

        if policy_weight < 0 or value_weight < 0:
            raise ValueError("loss weights must be non-negative")

        if grad_clip_norm is not None and grad_clip_norm <= 0:
            raise ValueError("grad_clip_norm must be positive or None")

        self.model = model
        self.optimizer = optimizer

        if device is None:
            first_parameter = next(model.parameters(), None)
            inferred_device = (
                first_parameter.device
                if first_parameter is not None
                else "cpu"
            )
        else:
            inferred_device = device

        self.device = torch.device(inferred_device)

        self.model.to(self.device)

        self.policy_weight = float(policy_weight)
        self.value_weight = float(value_weight)
        self.grad_clip_norm = grad_clip_norm

    def train_step(
        self,
        batch: dict[str, np.ndarray | torch.Tensor],
    ) -> dict[str, float]:
        """Run one optimizer update and return training metrics."""

        # --------------------------------------------------
        # 1. Validate required batch fields
        # --------------------------------------------------

        required = {"states", "policies", "values"}

        if not required.issubset(batch):
            raise ValueError(
                f"batch must contain keys: {sorted(required)}"
            )

        # --------------------------------------------------
        # 2. Convert data to PyTorch tensors
        # --------------------------------------------------

        states = torch.as_tensor(
            batch["states"],
            dtype=torch.float32,
            device=self.device,
        )

        policies = torch.as_tensor(
            batch["policies"],
            dtype=torch.float32,
            device=self.device,
        )

        values = torch.as_tensor(
            batch["values"],
            dtype=torch.float32,
            device=self.device,
        )

        # --------------------------------------------------
        # 3. Validate tensor shapes
        # --------------------------------------------------

        if states.ndim != 4 or tuple(states.shape[1:]) != (18, 8, 8):
            raise ValueError(
                "states must have shape (batch, 18, 8, 8)"
            )

        batch_size = states.shape[0]

        if batch_size < 1:
            raise ValueError("batch must not be empty")

        if policies.shape != (batch_size, 4672):
            raise ValueError(
                "policies must have shape (batch, 4672)"
            )

        if values.shape not in (
            (batch_size,),
            (batch_size, 1),
        ):
            raise ValueError(
                "values must have shape (batch,) or (batch, 1)"
            )

        # --------------------------------------------------
        # 4. Read value validity mask
        # --------------------------------------------------

        # ReplayBuffer provides this field.
        # If it is absent, manually created batches are
        # treated as having valid value targets.

        if "value_valid" in batch:
            value_valid = torch.as_tensor(
                batch["value_valid"],
                device=self.device,
            )

            if value_valid.dtype != torch.bool:
                raise ValueError(
                    "value_valid must contain boolean values"
                )

            if value_valid.shape not in (
                (batch_size,),
                (batch_size, 1),
            ):
                raise ValueError(
                    "value_valid must have shape (batch,) "
                    "or (batch, 1)"
                )

            value_valid = value_valid.reshape(-1)

        else:
            value_valid = torch.ones(
                batch_size,
                dtype=torch.bool,
                device=self.device,
            )

        # --------------------------------------------------
        # 5. Forward pass
        # --------------------------------------------------

        self.model.train()

        self.optimizer.zero_grad(set_to_none=True)

        policy_logits, value_predictions = self.model(states)

        # --------------------------------------------------
        # 6. Calculate policy and value losses
        # --------------------------------------------------

        losses = policy_value_loss(
            policy_logits=policy_logits,
            value_predictions=value_predictions,
            policy_targets=policies,
            value_targets=values,
            value_valid=value_valid,
            policy_weight=self.policy_weight,
            value_weight=self.value_weight,
        )

        # --------------------------------------------------
        # 7. Backpropagation
        # --------------------------------------------------

        losses["total"].backward()

        # --------------------------------------------------
        # 8. Gradient clipping
        # --------------------------------------------------

        if self.grad_clip_norm is not None:

            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.grad_clip_norm,
            )

        else:

            norms = [
                parameter.grad.detach().norm(2)
                for parameter in self.model.parameters()
                if parameter.grad is not None
            ]

            if norms:
                grad_norm = torch.norm(
                    torch.stack(norms),
                    2,
                )
            else:
                grad_norm = torch.tensor(
                    0.0,
                    device=self.device,
                )

        # --------------------------------------------------
        # 9. Check gradients before optimizer update
        # --------------------------------------------------

        if not torch.isfinite(grad_norm):

            self.optimizer.zero_grad(set_to_none=True)

            raise FloatingPointError(
                "Non-finite gradient norm; optimizer step was cancelled"
            )

        # --------------------------------------------------
        # 10. Update model parameters
        # --------------------------------------------------

        self.optimizer.step()

        # --------------------------------------------------
        # 11. Return metrics
        # --------------------------------------------------

        return {
            "loss": float(
                losses["total"].detach().cpu().item()
            ),
            "policy_loss": float(
                losses["policy"].detach().cpu().item()
            ),
            "value_loss": float(
                losses["value"].detach().cpu().item()
            ),
            "grad_norm": float(
                grad_norm.detach().cpu().item()
            ),
        }

    def train_from_buffer(
        self,
        replay_buffer,
        batch_size: int,
    ) -> dict[str, float]:
        """Sample a minibatch from ReplayBuffer and train the model."""

        batch = replay_buffer.sample_batch(batch_size)

        return self.train_step(batch)
