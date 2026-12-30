"""Orchestrate multiple self-play games and optionally fill a replay buffer."""

from __future__ import annotations

from typing import Optional

from search.mcts import MCTS

from .game_runner import SelfPlayConfig, SelfPlayGameResult, play_self_play_game
from .replay_buffer import ReplayBuffer


def run_self_play(
    mcts: MCTS,
    *,
    num_games: int,
    config: Optional[SelfPlayConfig] = None,
    replay_buffer: Optional[ReplayBuffer] = None,
) -> list[SelfPlayGameResult]:
    """Generate complete games using one shared MCTS evaluator.

    A single MCTS instance is reused, but each search starts a fresh root tree.
    If a replay buffer is supplied, all finished-game samples are appended to it.
    """
    if num_games < 1:
        raise ValueError("num_games must be at least 1")

    results: list[SelfPlayGameResult] = []
    for _ in range(num_games):
        game = play_self_play_game(mcts, config=config)
        results.append(game)
        if replay_buffer is not None:
            replay_buffer.extend(game.samples)

    return results
