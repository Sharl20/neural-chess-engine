"""Node data structure used by AlphaZero-style Monte Carlo Tree Search."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import chess
import numpy as np


@dataclass(slots=True)
class MCTSNode:
    """A position node in the search tree.

    ``value_sum / visit_count`` is always expressed from the perspective of
    the player to move at this node. Therefore, a parent evaluates an edge
    using the negative of the child's mean value.
    """

    prior: float = 1.0
    move: Optional[chess.Move] = None
    to_play: Optional[chess.Color] = None
    visit_count: int = 0
    value_sum: float = 0.0
    children: dict[chess.Move, "MCTSNode"] = field(default_factory=dict)
    expanded: bool = False

    @property
    def mean_value(self) -> float:
        """Mean value from the perspective of the player to move here."""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def expand(
        self,
        board: chess.Board,
        move_priors: dict[chess.Move, float],
    ) -> None:
        """Create one child for each legal move in ``board``.

        Priors must be non-negative and are normalized over the legal moves.
        Moves absent from ``move_priors`` receive zero prior; a uniform
        fallback is used if all supplied legal priors sum to zero.
        """
        if self.expanded:
            raise RuntimeError("A search node cannot be expanded more than once")

        legal_moves = list(board.legal_moves)
        self.to_play = board.turn
        if not legal_moves:
            self.children = {}
            self.expanded = True
            return

        raw_priors = []
        for move in legal_moves:
            prior = float(move_priors.get(move, 0.0))
            if not np.isfinite(prior) or prior < 0.0:
                raise ValueError("Move priors must be finite and non-negative")
            raw_priors.append(prior)

        total = sum(raw_priors)
        if total <= 0.0:
            normalized = [1.0 / len(legal_moves)] * len(legal_moves)
        else:
            normalized = [prior / total for prior in raw_priors]

        self.children = {
            move: MCTSNode(
                prior=prior,
                move=move,
                to_play=not board.turn,
            )
            for move, prior in zip(legal_moves, normalized)
        }
        self.expanded = True

    def add_noise(
        self,
        *,
        alpha: float,
        epsilon: float,
        rng,
    ) -> None:
        """Mix Dirichlet noise into root child priors in-place."""
        if not self.expanded:
            raise RuntimeError("Expand the node before adding root noise")
        if alpha <= 0.0:
            raise ValueError("Dirichlet alpha must be positive")
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("Noise epsilon must be in [0, 1]")
        if not self.children or epsilon == 0.0:
            return

        noise = rng.dirichlet([alpha] * len(self.children))
        for child, noise_prior in zip(self.children.values(), noise):
            child.prior = (
                (1.0 - epsilon) * child.prior + epsilon * float(noise_prior)
            )
