# Phase 4 — Self-Play and Policy/Value Training

This phase turns the MCTS search output into training data and adds the first policy/value optimization loop.

## Files

```text
selfplay/
├── __init__.py
├── game_runner.py
├── selfplay.py
└── replay_buffer.py

training/
├── __init__.py
├── losses.py
└── trainer.py

tests/
├── test_selfplay.py
└── test_training.py
```

## Data flow

For each position before a move:

1. Encode the board using `environment.board_encoder.encode_board`.
2. Run MCTS and collect its normalized 4,672-wide visit policy.
3. Store the state, policy, and player to move temporarily.
4. Finish the game using the same network for both colors.
5. Assign each stored position a value target from that position's side-to-move perspective: `+1` win, `0` draw, `-1` loss.
6. Add completed samples to the replay buffer.

A game that reaches `max_plies` is treated as a truncated draw so early self-play cannot run forever. Claimable draws recognized by `python-chess` are treated as draws.

## Replay buffer

`ReplayBuffer` is bounded (default capacity 20,000). It stores state and policy arrays as float16 to reduce memory use, then converts them to float32 when sampling. `save()` writes a compressed NPZ atomically; `load()` uses `allow_pickle=False`.

Do not commit replay-buffer files or model checkpoints to Git. Store them as Kaggle Notebook outputs or another persistent user-controlled location.

## Training objective

The trainer uses soft-target policy cross-entropy against MCTS visit distributions and MSE against final game outcomes:

`total_loss = policy_loss + value_loss`

The optimizer's `weight_decay` can be used for L2 regularization. This first version intentionally keeps training single-process and simple; batched inference, parallel self-play workers, AMP, and learning-rate schedules are future optimizations.

## Quick start in Kaggle

After uploading the Phase 4 files to the repository:

```python
!git pull origin main
!python -m pytest -v
```

Run a small smoke test:

```python
import torch
from model import ChessNetwork
from search.mcts import MCTS, TorchNetworkEvaluator
from selfplay import SelfPlayConfig, ReplayBuffer, run_self_play
from training import Trainer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ChessNetwork().to(device)
evaluator = TorchNetworkEvaluator(model, device=device)
mcts = MCTS(evaluator, seed=7)

buffer = ReplayBuffer(capacity=2_000, seed=7)
config = SelfPlayConfig(
    num_simulations=8,
    max_plies=40,
    temperature_moves=12,
    temperature_initial=1.0,
    temperature_after=0.1,
    add_root_noise=True,
)

games = run_self_play(mcts, num_games=2, config=config, replay_buffer=buffer)
print("Games:", len(games))
print("Samples:", len(buffer))
print("Results:", [game.result for game in games])

if len(buffer) >= 32:
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    trainer = Trainer(model, optimizer, device=device, grad_clip_norm=1.0)
    print(trainer.train_from_buffer(buffer, batch_size=32))

buffer.save("/kaggle/working/replay_buffer.npz")
```


## Important limitations

- This is a small experimental AlphaZero-inspired implementation, not an exact reproduction of AlphaZero.
- Both colors use the same current network. There is no opponent pool or best-model gating yet.
- The current board encoder is the project's 18-plane v1 representation, not the full historical 119-plane AlphaZero encoding.
- The current MCTS creates a fresh tree for each move; subtree reuse and batched neural inference are not implemented.
- Self-play data from an untrained network is weak. This phase only establishes a correct data-generation and training pipeline; strength improves only after many iterations and careful evaluation.
- The replay buffer is in-memory during a run. Save it at regular intervals and reload it in later sessions to avoid losing samples when free Kaggle sessions end.
