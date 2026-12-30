"""PUCT selection rule for AlphaZero-style Monte Carlo Tree Search."""

from __future__ import annotations

import math

from .mcts_node import MCTSNode


def puct_score(parent: MCTSNode, child: MCTSNode, c_puct: float = 1.5) -> float:
    """Calculate the PUCT score of a child from its parent's perspective.

    Q is negated because child values are stored from the child's
    side-to-move perspective, which is the opponent of the parent.

    The ``+ 1`` under the square root gives unvisited root children a useful
    exploration score before the root has received its first backup.
    """
    if c_puct < 0.0:
        raise ValueError("c_puct must be non-negative")

    q_value = -child.mean_value
    exploration = (
        c_puct
        * child.prior
        * math.sqrt(parent.visit_count + 1)
        / (1 + child.visit_count)
    )
    return q_value + exploration


def select_child(
    parent: MCTSNode,
    c_puct: float = 1.5,
) -> tuple[object, MCTSNode]:
    """Return the legal move and child with the highest PUCT score.

    Python dictionaries preserve insertion order, so ties are deterministic
    for a fixed legal-move ordering.
    """
    if not parent.expanded or not parent.children:
        raise ValueError("Cannot select a child from an unexpanded or terminal node")

    move, child = max(
        parent.children.items(),
        key=lambda item: puct_score(parent, item[1], c_puct),
    )
    return move, child
