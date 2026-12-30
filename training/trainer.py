"""One-step trainer for policy/value chess networks."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from .losses import policy_value_loss


class Trainer:
    """Perform supervised updates from MCTS policy and self-play outcomes.

    The policy target is the MCTS visit distribution. The value target is the
    final game outcome from the sampled position's side-to-move perspective.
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
            inferred_device = first_parameter.device if first_parameter is not None else "cpu"
        else:
            inferred_device = device
        self.device = torch.device(inferred_device)
        self.model.to(self.device)
        self.policy_weight = float(policy_weight)
        self.value_weight = float(value_weight)
        self.grad_clip_norm = grad_clip_norm

    def train_step(self, batch: dict[str, np.ndarray | torch.Tensor]) -> dict[str, float]:
        """Run one optimizer update and return scalar metrics."""
        required = {"states", "policies", "values"}
        if not required.issubset(batch):
            raise ValueError(f"batch must contain keys: {sorted(required)}")

        states = torch.as_tensor(batch["states"], dtype=torch.float32, device=self.device)
        policies = torch.as_tensor(batch["policies"], dtype=torch.float32, device=self.device)
        values = torch.as_tensor(batch["values"], dtype=torch.float32, device=self.device)

        if states.ndim != 4 or tuple(states.shape[1:]) != (18, 8, 8):
            raise ValueError("states must have shape (batch, 18, 8, 8)")
        if policies.shape != (states.shape[0], 4672):
            raise ValueError("policies must have shape (batch, 4672)")
        if values.shape not in ((states.shape[0],), (states.shape[0], 1)):
            raise ValueError("values must have shape (batch,) or (batch, 1)")

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        policy_logits, value_predictions = self.model(states)
        losses = policy_value_loss(
            policy_logits,
            value_predictions,
            policies,
            values,
            policy_weight=self.policy_weight,
            value_weight=self.value_weight,
        )
        losses["total"].backward()

        if self.grad_clip_norm is not None:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.grad_clip_norm
            )
        else:
            norms = [
                parameter.grad.detach().norm(2)
                for parameter in self.model.parameters()
                if parameter.grad is not None
            ]
            grad_norm = torch.norm(torch.stack(norms), 2) if norms else torch.tensor(0.0)

        if not torch.isfinite(grad_norm):
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("Non-finite gradient norm; optimizer step was cancelled")

        self.optimizer.step()

        return {
            "loss": float(losses["total"].detach().cpu().item()),
            "policy_loss": float(losses["policy"].detach().cpu().item()),
            "value_loss": float(losses["value"].detach().cpu().item()),
            "grad_norm": float(grad_norm.detach().cpu().item()),
        }

    def train_from_buffer(self, replay_buffer, batch_size: int) -> dict[str, float]:
        """Sample a minibatch from ReplayBuffer and perform one update."""
        batch = replay_buffer.sample_batch(batch_size)
        return self.train_step(batch)
