import numpy as np
import pytest
import torch
from torch import nn

from environment.move_encoder import ACTION_SIZE
from selfplay.game_runner import TrainingSample
from selfplay.replay_buffer import ReplayBuffer
from training.losses import policy_value_loss
from training.trainer import Trainer


class TinyPolicyValueNet(nn.Module):
    """Tiny trainable test double; avoids allocating the full CNN in unit tests."""

    def __init__(self):
        super().__init__()
        self.policy_logits = nn.Parameter(torch.zeros(ACTION_SIZE))
        self.value_logit = nn.Parameter(torch.zeros(1))

    def forward(self, states):
        batch_size = states.shape[0]
        logits = self.policy_logits.unsqueeze(0).expand(batch_size, -1)
        value = torch.tanh(self.value_logit).view(1, 1).expand(batch_size, 1)
        return logits, value


def make_batch(batch_size=2):
    policies = np.zeros((batch_size, ACTION_SIZE), dtype=np.float32)
    policies[:, 100] = 1.0
    return {
        "states": np.zeros((batch_size, 18, 8, 8), dtype=np.float32),
        "policies": policies,
        "values": np.asarray([1.0, -1.0][:batch_size], dtype=np.float32),
    }


def test_policy_value_loss_is_finite():
    logits = torch.zeros(2, ACTION_SIZE, requires_grad=True)
    predictions = torch.zeros(2, 1, requires_grad=True)
    targets = torch.zeros(2, ACTION_SIZE)
    targets[:, 10] = 1.0
    values = torch.tensor([1.0, -1.0])

    losses = policy_value_loss(logits, predictions, targets, values)
    assert torch.isfinite(losses["total"])
    assert torch.isfinite(losses["policy"])
    assert torch.isfinite(losses["value"])
    losses["total"].backward()
    assert logits.grad is not None
    assert predictions.grad is not None


def test_policy_value_loss_rejects_invalid_policy_target():
    logits = torch.zeros(1, ACTION_SIZE)
    predictions = torch.zeros(1, 1)
    targets = torch.zeros(1, ACTION_SIZE)
    with pytest.raises(ValueError, match="positive probability mass"):
        policy_value_loss(logits, predictions, targets, torch.zeros(1))


def test_trainer_performs_optimizer_step():
    model = TinyPolicyValueNet()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    trainer = Trainer(model, optimizer, device="cpu")
    before = model.policy_logits.detach().clone()

    metrics = trainer.train_step(make_batch())

    assert set(metrics) == {"loss", "policy_loss", "value_loss", "grad_norm"}
    assert all(np.isfinite(value) for value in metrics.values())
    assert not torch.equal(before, model.policy_logits.detach())


def test_trainer_can_train_from_replay_buffer():
    buffer = ReplayBuffer(capacity=4, seed=1)
    for _ in range(2):
        policy = np.zeros(ACTION_SIZE, dtype=np.float32)
        policy[20] = 1.0
        buffer.add(TrainingSample(np.zeros((18, 8, 8)), policy, 0.0))

    model = TinyPolicyValueNet()
    trainer = Trainer(model, torch.optim.Adam(model.parameters(), lr=1e-3))
    metrics = trainer.train_from_buffer(buffer, batch_size=2)
    assert np.isfinite(metrics["loss"])
