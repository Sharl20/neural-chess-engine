# Phase 3 — Monte Carlo Tree Search (MCTS)

This folder adds an AlphaZero-inspired PUCT search implementation that is compatible with the repository's existing:

- `environment/chess_env.py`
- `environment/board_encoder.py`
- `environment/move_encoder.py`
- `model/ChessNetwork`

## Files

- `search/mcts_node.py`: tree node, legal child expansion, Dirichlet root noise.
- `search/puct.py`: PUCT scoring and child selection.
- `search/mcts.py`: search loop, terminal outcomes, alternating-sign backup, visit-policy target, and PyTorch evaluator adapter.
- `tests/test_mcts.py`: deterministic unit tests using a lightweight fake evaluator.

## Copy into the repository

Copy the `search/` directory into the repository root. Copy `tests/test_mcts.py` into the existing `tests/` directory. Do not replace existing tests.

## Run tests

```bash
python -m pytest -v
```

## Run MCTS with a random/untrained project network

```python
import chess
import torch

from model import ChessNetwork
from search.mcts import MCTS, TorchNetworkEvaluator

# Use CUDA when available; CPU also works for small tests.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ChessNetwork().to(device)
model.eval()

evaluator = TorchNetworkEvaluator(model, device=device)
mcts = MCTS(evaluator, c_puct=1.5, seed=42)

board = chess.Board()
result = mcts.search(
    board,
    num_simulations=32,
    temperature=1.0,
    add_root_noise=True,
)

print("Selected move:", board.san(result.move))
print("Root value:", result.root_value)
print("Visit policy shape:", result.visit_policy.shape)
print("Policy sum:", float(result.visit_policy.sum()))
print("Visit counts:", result.visit_counts)
```

## Important conventions

1. The evaluator's value is from the perspective of the side to move in the evaluated board.
2. Each node stores its mean value from its own side-to-move perspective. PUCT therefore uses `-child.mean_value` from the parent perspective.
3. Terminal checkmates are valued as `-1` for the checkmated side to move; draws are `0`.
4. The policy output is raw logits over 4,672 actions. MCTS masks illegal actions before softmax.
5. `visit_policy` is a 4,672-wide distribution aligned with `move_encoder.py`. With temperature 1, it is proportional to root visit counts; with temperature 0, it is one-hot for the most-visited move.
6. Dirichlet noise is optional and should normally be enabled for self-play exploration, but disabled for deterministic evaluation.
7. This is a compact educational implementation. It uses a single-process search loop and is not yet optimized for batched GPU inference or parallel self-play.

## Current limitations / next improvements

- Add FEN/history-aware state inputs before claiming full AlphaZero input parity.
- Add batched neural-network inference to reduce GPU overhead.
- Add virtual loss / parallel workers only after validating single-threaded search.
- Add a dedicated game runner and self-play data format in the next phase.
