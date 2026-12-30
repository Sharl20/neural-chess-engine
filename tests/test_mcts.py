import chess
import numpy as np
import pytest

from environment.chess_env import ChessEnv
from environment.move_encoder import ACTION_SIZE, legal_action_mask, move_to_action
from search.mcts import MCTS
from search.mcts_node import MCTSNode
from search.puct import puct_score, select_child


class UniformEvaluator:
    """Deterministic test evaluator with equal logits and a zero value."""

    def __init__(self, value=0.0):
        self.value = value
        self.calls = 0

    def __call__(self, board):
        self.calls += 1
        return np.zeros(ACTION_SIZE, dtype=np.float32), self.value


def test_mcts_returns_a_legal_move_and_normalized_policy():
    evaluator = UniformEvaluator()
    mcts = MCTS(evaluator, seed=7)
    board = chess.Board()

    result = mcts.search(board, num_simulations=12, temperature=1.0)

    assert result.move in board.legal_moves
    assert result.visit_policy.shape == (ACTION_SIZE,)
    assert np.isclose(result.visit_policy.sum(), 1.0)
    assert np.all(result.visit_policy[~legal_action_mask(board)] == 0.0)
    assert sum(result.visit_counts.values()) == 12


def test_search_does_not_mutate_input_board():
    evaluator = UniformEvaluator()
    mcts = MCTS(evaluator, seed=3)
    board = chess.Board()
    original_fen = board.fen()
    original_stack = list(board.move_stack)

    mcts.search(board, num_simulations=8)

    assert board.fen() == original_fen
    assert list(board.move_stack) == original_stack


def test_search_accepts_chess_environment():
    evaluator = UniformEvaluator()
    mcts = MCTS(evaluator, seed=4)
    env = ChessEnv()

    result = mcts.search(env, num_simulations=5, temperature=0.0)

    assert result.move in env.board.legal_moves
    assert np.isclose(result.visit_policy.sum(), 1.0)


def test_temperature_zero_is_deterministic_for_fixed_seed():
    board = chess.Board()
    first = MCTS(UniformEvaluator(), seed=11).search(
        board, num_simulations=10, temperature=0.0
    )
    second = MCTS(UniformEvaluator(), seed=11).search(
        board, num_simulations=10, temperature=0.0
    )
    assert first.move == second.move


def test_backup_alternates_player_perspective():
    evaluator = UniformEvaluator(value=0.4)
    result = MCTS(evaluator, seed=1).search(
        chess.Board(), num_simulations=1, temperature=0.0
    )

    # The leaf value is +0.4 for the player to move there; the root is the
    # opposite player, so its backed-up value must be -0.4.
    assert result.root.visit_count == 1
    assert result.root.mean_value == pytest.approx(-0.4)


def test_terminal_positions_are_rejected():
    board = chess.Board()
    for san in ("f3", "e5", "g4", "Qh4#"):
        board.push_san(san)

    with pytest.raises(ValueError, match="terminal"):
        MCTS(UniformEvaluator()).search(board, num_simulations=2)


def test_puct_prefers_higher_prior_when_values_and_visits_match():
    parent = MCTSNode(to_play=chess.WHITE, expanded=True, visit_count=10)
    low_prior_move = chess.Move.from_uci("e2e4")
    high_prior_move = chess.Move.from_uci("d2d4")
    parent.children = {
        low_prior_move: MCTSNode(prior=0.1, move=low_prior_move, to_play=chess.BLACK),
        high_prior_move: MCTSNode(prior=0.9, move=high_prior_move, to_play=chess.BLACK),
    }

    low_score = puct_score(parent, parent.children[low_prior_move])
    high_score = puct_score(parent, parent.children[high_prior_move])

    assert high_score > low_score
    selected_move, selected_child = select_child(parent)
    assert selected_move == high_prior_move
    assert selected_child is parent.children[high_prior_move]


def test_root_dirichlet_noise_preserves_normalized_priors():
    evaluator = UniformEvaluator()
    mcts = MCTS(evaluator, seed=123, dirichlet_alpha=0.3, dirichlet_epsilon=0.25)
    result = mcts.search(
        chess.Board(), num_simulations=5, add_root_noise=True
    )

    priors = [child.prior for child in result.root.children.values()]
    assert all(prior >= 0.0 for prior in priors)
    assert sum(priors) == pytest.approx(1.0)


def test_invalid_simulation_count_is_rejected():
    with pytest.raises(ValueError, match="at least 1"):
        MCTS(UniformEvaluator()).search(chess.Board(), num_simulations=0)


def test_policy_logits_are_matched_to_moves_by_action_index():
    board = chess.Board()
    logits = np.zeros(ACTION_SIZE, dtype=np.float32)
    preferred_move = chess.Move.from_uci("e2e4")
    preferred_action = move_to_action(preferred_move, board)
    logits[preferred_action] = 8.0

    priors = MCTS._masked_softmax(logits, board)

    assert max(priors, key=priors.get) == preferred_move
    assert sum(priors.values()) == pytest.approx(1.0)
