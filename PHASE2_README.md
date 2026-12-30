# Phase 2: Neural Network

This folder adds an AlphaZero-inspired residual CNN with two heads:

- Policy head: 4,672 raw action logits, ordered as `source_square * 73 + move_plane`.
- Value head: one scalar in `[-1, 1]` from the side-to-move perspective.

Architecture defaults: 18 input planes, 64 channels, 4 residual blocks, 128 value hidden units.

## Add to repository

Copy the `model/` folder into the repository root and add `tests/test_model.py` to the existing `tests/` folder.

## Test on Kaggle

```python
!pip install -r requirements.txt
!python -m pytest -v
```

## Run a GPU smoke test

```python
import torch
from model import ChessNetwork

assert torch.cuda.is_available()
device = torch.device("cuda")
model = ChessNetwork().to(device)
board_batch = torch.randn(32, 18, 8, 8, device=device)

model.eval()
with torch.inference_mode():
    policy_logits, values = model(board_batch)

print("Policy:", policy_logits.shape)  # (32, 4672)
print("Value:", values.shape)          # (32, 1)
print("Device:", policy_logits.device)
```

Important: policy output is raw logits, not probabilities. Legal move masking and softmax will be implemented in MCTS / action-selection code. The network has random initialization and has not yet learned chess.
