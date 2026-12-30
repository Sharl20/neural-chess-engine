# Neural Chess Engine

An educational research project that trains a chess-playing neural network from random initialization using an **AlphaZero-inspired** Reinforcement Learning pipeline.

The long-term goal is to learn chess through self-play rather than using human game move labels or Stockfish evaluations as training targets.

> **Project status:** Phase 1 — Chess Environment and state/action encoding.
>
> **Budget:** Zero-cost workflow. Development and small experiments are designed for local CPU/GPU or free cloud notebook resources. Free GPU availability and quotas are not guaranteed.

## Roadmap

1. Chess Environment — legal moves, game state, history, castling, en passant, promotion, and terminal states.
2. Neural Network — residual CNN with policy and value heads.
3. Monte Carlo Tree Search — PUCT selection, expansion, evaluation, and backup.
4. Self-Play — generate games and collect search-policy targets and outcomes.
5. Reinforcement Learning — train policy and value heads from self-play data.
6. Evaluation — tournaments between checkpoints and external engine benchmarks.
7. Advanced experiments — larger networks, batched MCTS, and Gumbel-style search improvements.
8. Online demo — browser-playable interface using a trained checkpoint.

## Phase 1 structure

- `environment/chess_env.py`: safe wrapper around `python-chess`.
- `environment/board_encoder.py`: v1 canonical board tensor encoder.
- `environment/move_encoder.py`: 4,672-action move encoding and legal-action mask.
- `tests/`: rule and encoder tests.

### State representation (v1)

The board encoder returns a `float32` tensor with shape `(18, 8, 8)`:

- Channels 0–5: side-to-move pieces (P, N, B, R, Q, K).
- Channels 6–11: opponent pieces.
- Channels 12–15: castling rights.
- Channel 16: en-passant target square.
- Channel 17: normalized halfmove clock.

Black-to-move positions are mirrored vertically (ranks are flipped, files are preserved), so the player to move always advances toward increasing ranks. This preserves e-file and kingside/queenside semantics.

This is a compact project-specific v1 representation, **not** the full historical 119-plane input described in the original AlphaZero paper. Previous-position and repetition-history planes remain future work.

### Action representation (v1)

The move encoder uses 73 planes for each of 64 source squares:

- 56 queen-like moves (8 directions × 7 distances).
- 8 knight moves.
- 9 underpromotions (knight, bishop, rook × 3 file directions).

Total action space: `64 × 73 = 4,672`.

Queen promotion uses the normal one-step queen-like move plane and is inferred from the board when decoding. The action source-square indexing is aligned with the board tensor's top-to-bottom row-major layout. Always apply a legal-action mask before selecting or applying a model action.

## Requirements

- Python 3.10+
- NumPy
- python-chess
- pytest (tests)

## Setup

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run tests

```bash
python -m pytest
```

## Quick environment check

```python
import chess
from environment.chess_env import ChessEnv
from environment.board_encoder import encode_board
from environment.move_encoder import legal_action_mask

env = ChessEnv()
print(env)
print("Legal moves:", len(env.legal_moves()))

state = encode_board(env.board)
mask = legal_action_mask(env.board)

print("State shape:", state.shape)
print("Action mask shape:", mask.shape)
print("Legal actions:", int(mask.sum()))
```

Expected initial values:

- Legal moves: `20`
- State shape: `(18, 8, 8)`
- Action mask shape: `(4672,)`
- Legal actions: `20`

## Design principles

- The neural network will start with random weights.
- Self-play outcomes and MCTS search policies will provide training targets.
- Stockfish may later be used as an external evaluation benchmark, not as a source of labels for the core self-play training pipeline.
- Chess rules are delegated to `python-chess`; search and learned evaluation will be implemented by this project.
- Large checkpoints, replay buffers, and datasets must not be committed to Git.

## License

No license has been selected yet. Add a license before accepting external contributions or presenting the repository as open source.
