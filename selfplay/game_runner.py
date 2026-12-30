"""Run one complete self-play game and create policy/value training samples."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import chess
import numpy as np

from environment.board_encoder import encode_board
from search.mcts import MCTS


@dataclass(frozen=True, slots=True)
class SelfPlayConfig:
    """Configuration for one self-play game.

    The defaults are deliberately small for free Kaggle GPU sessions.
    Increase simulations and max_plies only after measuring throughput.
    """

    num_simulations: int = 32
    max_plies: int = 200
    temperature_moves: int = 16
    temperature_initial: float = 1.0
    temperature_after: float = 0.1
    add_root_noise: bool = True

    def __post_init__(self) -> None:
        if self.num_simulations < 1:
            raise ValueError("num_simulations must be at least 1")
        if self.max_plies < 1:
            raise ValueError("max_plies must be at least 1")
        if self.temperature_moves < 0:
            raise ValueError("temperature_moves must be non-negative")
        if self.temperature_initial < 0 or self.temperature_after < 0:
            raise ValueError("temperatures must be non-negative")

    def temperature_for_ply(self, ply: int) -> float:
        """Return the sampling temperature for a zero-based ply index."""
        return (
            self.temperature_initial
            if ply < self.temperature_moves
            else self.temperature_after
        )


@dataclass(slots=True)
class TrainingSample:
    """One training example from the perspective of the player to move.

    state: float32 array shaped (18, 8, 8).
    policy: float32 array shaped (4672,), generated from MCTS visit counts.
    value: final outcome from this state's side-to-move perspective: -1, 0, +1.
    """

    state: np.ndarray
    policy: np.ndarray
    value: float
    value_valid: bool


@dataclass(slots=True)
class SelfPlayGameResult:
    """Summary and training samples produced by one self-play game."""

    samples: list[TrainingSample]
    result: str
    winner: Optional[chess.Color]
    plies: int
    termination: str
    moves_uci: tuple[str, ...]


def _outcome_value(winner: Optional[chess.Color], player_to_move: chess.Color) -> float:
    """Convert the game winner to a value for the sampled side to move."""
    if winner is None:
        return 0.0
    return 1.0 if winner == player_to_move else -1.0


def play_self_play_game(
    mcts: MCTS,
    config: Optional[SelfPlayConfig] = None,
    *,
    starting_fen: Optional[str] = None,
) -> SelfPlayGameResult:
    """Play White and Black using the same MCTS-guided neural network.

    Every recorded state stores:
      - the canonical board tensor,
      - the normalized MCTS visit policy,
      - the final game outcome from the player-to-move perspective.

    A game that reaches max_plies without a rules-based terminal result is
    treated as a truncated draw for training. The original board is never
    mutated by MCTS; this function owns and advances its own board.
    """
    if not isinstance(mcts, MCTS):
        raise TypeError("mcts must be an instance of search.mcts.MCTS")
    config = config or SelfPlayConfig()

    try:
        board = chess.Board(starting_fen) if starting_fen is not None else chess.Board()
    except ValueError as exc:
        raise ValueError(f"Invalid starting FEN: {starting_fen!r}") from exc

    if not board.is_valid():
        raise ValueError(f"Invalid starting position (status={board.status()})")
    if board.is_game_over(claim_draw=True):
        raise ValueError("starting position is already terminal")

    pending: list[tuple[np.ndarray, np.ndarray, chess.Color]] = []
    moves_uci: list[str] = []

    while not board.is_game_over(claim_draw=True) and len(moves_uci) < config.max_plies:
        ply = len(moves_uci)
        search_result = mcts.search(
            board,
            num_simulations=config.num_simulations,
            temperature=config.temperature_for_ply(ply),
            add_root_noise=config.add_root_noise,
        )

        if search_result.move not in board.legal_moves:
            raise RuntimeError(
                f"MCTS returned an illegal move: {search_result.move.uci()}"
            )

        state = encode_board(board).astype(np.float32, copy=True)
        policy = np.asarray(search_result.visit_policy, dtype=np.float32).reshape(-1)
        if policy.shape != (4672,):
            raise RuntimeError(
                f"MCTS policy must have shape (4672,), got {policy.shape}"
            )
        if not np.all(np.isfinite(policy)) or np.any(policy < 0):
            raise RuntimeError("MCTS policy contains invalid probabilities")
        policy_sum = float(policy.sum())
        if not np.isclose(policy_sum, 1.0, atol=1e-5):
            raise RuntimeError(f"MCTS policy must sum to 1, got {policy_sum}")

        pending.append((state, policy.copy(), board.turn))
        moves_uci.append(search_result.move.uci())
        board.push(search_result.move)

    outcome = board.outcome(claim_draw=True)
    value_valid = outcome is not None
    if outcome is None:
        # Maximum-ply safeguard: avoid infinite games in early self-play.
        winner = None
        result = "1/2-1/2"
        termination = "MAX_PLIES"
    else:
        winner = outcome.winner
        result = board.result(claim_draw=True)
        termination = outcome.termination.name

    samples = [
        TrainingSample(
            state=state,
            policy=policy,
            value=_outcome_value(winner, player_to_move),
            value_valid=value_valid,
        )
        for state, policy, player_to_move in pending
    ]

    return SelfPlayGameResult(
        samples=samples,
        result=result,
        winner=winner,
        plies=len(moves_uci),
        termination=termination,
        moves_uci=tuple(moves_uci),
    )
