"""AlphaZero-inspired MCTS using a policy/value neural-network evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Union

import chess
import numpy as np

from environment.chess_env import ChessEnv
from environment.move_encoder import ACTION_SIZE, legal_action_mask, move_to_action
from .mcts_node import MCTSNode
from .puct import select_child


Evaluator = Callable[[chess.Board], tuple[np.ndarray, float]]
BoardLike = Union[chess.Board, ChessEnv]


@dataclass(slots=True)
class MCTSResult:
    """Search output for one root position.

    Attributes:
        move: selected legal move.
        visit_policy: 4,672-wide target distribution, indexed exactly like
            ``environment.move_encoder``. It is suitable as a policy target
            for self-play training.
        visit_counts: visit count per root move in UCI notation.
        root_value: mean root value from the root side-to-move perspective.
        root: expanded search tree root, useful for diagnostics.
    """

    move: chess.Move
    visit_policy: np.ndarray
    visit_counts: dict[str, int]
    root_value: float
    root: MCTSNode


class TorchNetworkEvaluator:
    """Adapt the project's PyTorch ChessNetwork to the MCTS evaluator API.

    The network must return ``(policy_logits, value)`` with shapes
    ``(1, 4672)`` and ``(1, 1)``. Value is interpreted from the perspective
    of the player to move in ``board``.
    """

    def __init__(self, model, device: Optional[Union[str, "torch.device"]] = None):
        import torch

        self.torch = torch
        self.model = model
        if device is None:
            try:
                device = next(model.parameters()).device
            except StopIteration:
                device = torch.device("cpu")
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

    def __call__(self, board: chess.Board) -> tuple[np.ndarray, float]:
        from environment.board_encoder import encode_board

        state = self.torch.from_numpy(encode_board(board)).unsqueeze(0)
        state = state.to(device=self.device, dtype=self.torch.float32)

        self.model.eval()
        with self.torch.inference_mode():
            policy_logits, value = self.model(state)

        logits = policy_logits.squeeze(0).float().cpu().numpy()
        scalar_value = float(value.reshape(-1)[0].float().cpu().item())
        return logits, scalar_value


class MCTS:
    """PUCT Monte Carlo Tree Search guided by a policy/value evaluator.

    The evaluator receives a python-chess Board and returns:
        (policy_logits, value)

    ``value`` must be from the perspective of the side to move in that board
    and normally lies in [-1, 1]. The supplied TorchNetworkEvaluator adapts
    the repository's ChessNetwork automatically.
    """

    def __init__(
        self,
        evaluator: Evaluator,
        *,
        c_puct: float = 1.5,
        dirichlet_alpha: float = 0.3,
        dirichlet_epsilon: float = 0.25,
        seed: Optional[int] = None,
    ) -> None:
        if c_puct < 0.0:
            raise ValueError("c_puct must be non-negative")
        if dirichlet_alpha <= 0.0:
            raise ValueError("dirichlet_alpha must be positive")
        if not 0.0 <= dirichlet_epsilon <= 1.0:
            raise ValueError("dirichlet_epsilon must be in [0, 1]")

        self.evaluator = evaluator
        self.c_puct = float(c_puct)
        self.dirichlet_alpha = float(dirichlet_alpha)
        self.dirichlet_epsilon = float(dirichlet_epsilon)
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _extract_board(position: BoardLike) -> chess.Board:
        if isinstance(position, ChessEnv):
            return position.board
        if isinstance(position, chess.Board):
            return position.copy(stack=True)
        raise TypeError("position must be a chess.Board or ChessEnv")

    @staticmethod
    def _terminal_value(board: chess.Board) -> float:
        """Return terminal outcome from the current side-to-move perspective."""
        outcome = board.outcome(claim_draw=True)
        if outcome is None:
            raise ValueError("Cannot get a terminal value for an ongoing game")
        if outcome.winner is None:
            return 0.0
        return 1.0 if outcome.winner == board.turn else -1.0

    @staticmethod
    def _masked_softmax(logits: np.ndarray, board: chess.Board) -> dict[chess.Move, float]:
        """Convert 4,672 logits to a normalized prior over legal moves only."""
        logits = np.asarray(logits, dtype=np.float64).reshape(-1)
        if logits.shape != (ACTION_SIZE,):
            raise ValueError(
                f"Evaluator must return {ACTION_SIZE} policy logits; got {logits.shape}"
            )
        if not np.all(np.isfinite(logits)):
            raise ValueError("Policy logits contain NaN or infinite values")

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return {}

        mask = legal_action_mask(board)
        legal_actions = np.asarray(
            [move_to_action(move, board) for move in legal_moves],
            dtype=np.int64,
        )
        if not np.all(mask[legal_actions]):
            raise RuntimeError("Move encoder and legal-action mask are inconsistent")

        # Do not assume python-chess legal-move iteration order matches action
        # index order. Gather each move's logit using its explicit action ID.
        legal_logits = logits[legal_actions]
        shifted = legal_logits - np.max(legal_logits)
        exp_values = np.exp(shifted)
        denominator = float(exp_values.sum())

        if not np.isfinite(denominator) or denominator <= 0.0:
            probabilities = np.full(len(legal_moves), 1.0 / len(legal_moves))
        else:
            probabilities = exp_values / denominator

        priors = {
            move: float(probabilities[index])
            for index, move in enumerate(legal_moves)
        }
        return priors

    def _evaluate(self, board: chess.Board) -> tuple[dict[chess.Move, float], float]:
        logits, value = self.evaluator(board)
        value = float(value)
        if not np.isfinite(value):
            raise ValueError("Evaluator returned a non-finite value")
        if value < -1.0001 or value > 1.0001:
            raise ValueError(f"Evaluator value must be in [-1, 1]; got {value}")
        value = float(np.clip(value, -1.0, 1.0))
        return self._masked_softmax(logits, board), value

    def _backup(self, path: list[MCTSNode], leaf_value: float) -> None:
        """Back up values, alternating perspective at each parent edge."""
        value = float(leaf_value)
        for node in reversed(path):
            node.visit_count += 1
            node.value_sum += value
            value = -value

    def search(
        self,
        position: BoardLike,
        *,
        num_simulations: int = 64,
        temperature: float = 1.0,
        add_root_noise: bool = False,
    ) -> MCTSResult:
        """Run PUCT search and return a selected move plus visit policy.

        Args:
            position: python-chess Board or this repository's ChessEnv.
            num_simulations: Number of tree simulations; must be >= 1.
            temperature: 0 selects the most visited move deterministically;
                positive values sample from temperature-adjusted visit counts.
                Use 1.0 for self-play training targets.
            add_root_noise: Mix Dirichlet noise into root priors for self-play.
                Disable this for deterministic evaluation/tournaments.
        """
        if num_simulations < 1:
            raise ValueError("num_simulations must be at least 1")
        if temperature < 0.0:
            raise ValueError("temperature must be non-negative")

        root_board = self._extract_board(position)
        if root_board.is_game_over(claim_draw=True):
            raise ValueError("Cannot search a terminal chess position")

        root = MCTSNode(to_play=root_board.turn)
        root_priors, _root_network_value = self._evaluate(root_board)
        root.expand(root_board, root_priors)

        if add_root_noise and self.dirichlet_epsilon > 0.0:
            root.add_noise(
                alpha=self.dirichlet_alpha,
                epsilon=self.dirichlet_epsilon,
                rng=self.rng,
            )

        for _ in range(num_simulations):
            board = root_board.copy(stack=True)
            node = root
            path = [root]

            # Traverse the already expanded part of the tree.
            while node.expanded and node.children:
                move, child = select_child(node, self.c_puct)
                board.push(move)
                node = child
                path.append(node)

                if board.is_game_over(claim_draw=True):
                    break

            if board.is_game_over(claim_draw=True):
                leaf_value = self._terminal_value(board)
            else:
                # The selected leaf is new. Evaluate and expand it once.
                leaf_priors, leaf_value = self._evaluate(board)
                node.expand(board, leaf_priors)

            self._backup(path, leaf_value)

        visit_counts_by_move = {
            move: child.visit_count for move, child in root.children.items()
        }
        if not visit_counts_by_move:
            raise RuntimeError("Search produced no root children for a non-terminal position")

        moves = list(visit_counts_by_move)
        counts = np.asarray([visit_counts_by_move[move] for move in moves], dtype=np.float64)

        if temperature == 0.0:
            selected_index = int(np.argmax(counts))
            move_probabilities = np.zeros_like(counts)
            move_probabilities[selected_index] = 1.0
        else:
            positive = counts > 0
            weights = np.zeros_like(counts)
            weights[positive] = counts[positive] ** (1.0 / temperature)
            total = float(weights.sum())
            if total <= 0.0:
                weights = np.asarray([root.children[m].prior for m in moves], dtype=np.float64)
                total = float(weights.sum())
            move_probabilities = weights / total
            selected_index = int(self.rng.choice(len(moves), p=move_probabilities))

        visit_policy = np.zeros(ACTION_SIZE, dtype=np.float32)
        visit_counts: dict[str, int] = {}
        for move, probability, count in zip(moves, move_probabilities, counts):
            action = move_to_action(move, root_board)
            visit_policy[action] = float(probability)
            visit_counts[move.uci()] = int(count)

        return MCTSResult(
            move=moves[selected_index],
            visit_policy=visit_policy,
            visit_counts=visit_counts,
            root_value=root.mean_value,
            root=root,
        )
