import chess
import numpy as np

from environment.board_encoder import BOARD_SHAPE, encode_board
from environment.move_encoder import (
    ACTION_SIZE,
    action_to_move,
    legal_action_mask,
    move_to_action,
)


def assert_all_legal_moves_round_trip(board: chess.Board) -> None:
    actions = set()
    for move in board.legal_moves:
        action = move_to_action(move, board)
        assert action not in actions, f"Action collision at {move.uci()}"
        actions.add(action)
        assert action_to_move(action, board) == move


def test_board_encoder_shape_dtype_and_values():
    encoded = encode_board(chess.Board())
    assert encoded.shape == BOARD_SHAPE == (18, 8, 8)
    assert encoded.dtype == np.float32
    assert set(np.unique(encoded)).issubset({0.0, 1.0})


def test_black_perspective_preserves_files_and_king_file():
    board = chess.Board()
    board.push_san("e4")
    encoded = encode_board(board)
    # Black's king on e8 is represented on e1 in the canonical view.
    assert encoded[5, 7, 4] == 1.0


def test_all_initial_legal_moves_round_trip():
    assert_all_legal_moves_round_trip(chess.Board())


def test_black_to_move_moves_round_trip():
    board = chess.Board()
    board.push_san("e4")  # Black is now to move.
    assert board.turn == chess.BLACK
    assert_all_legal_moves_round_trip(board)


def test_castling_moves_round_trip_for_both_sides():
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    assert_all_legal_moves_round_trip(board)
    board.push_san("O-O")
    assert_all_legal_moves_round_trip(board)


def test_en_passant_moves_round_trip():
    board = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 3")
    assert_all_legal_moves_round_trip(board)


def test_promotion_moves_round_trip():
    board = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    assert_all_legal_moves_round_trip(board)


def test_action_space_and_legal_mask():
    board = chess.Board()
    mask = legal_action_mask(board)
    assert mask.shape == (ACTION_SIZE,) == (4672,)
    assert mask.dtype == np.bool_
    assert int(mask.sum()) == board.legal_moves.count()


def test_underpromotion_actions_are_distinct():
    board = chess.Board("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    promotions = [
        move for move in board.legal_moves
        if move.from_square == chess.A7
        and move.to_square == chess.B8
        and move.promotion in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
    ]
    actions = {move_to_action(move, board) for move in promotions}
    assert len(actions) == 4
