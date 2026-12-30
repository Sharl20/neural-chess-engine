import chess
import pytest

from environment.chess_env import ChessEnv


def test_initial_position_has_20_legal_moves():
    env = ChessEnv()
    assert len(env.legal_moves()) == 20
    assert env.board.is_valid()
    assert env.turn == "white"


def test_push_san_and_pop_restore_position():
    env = ChessEnv()
    initial_fen = env.fen
    env.push_san("e4")
    assert env.turn == "black"
    assert env.board.fullmove_number == 1
    assert env.pop() == "e2e4"
    assert env.fen == initial_fen
    assert env.turn == "white"


def test_push_uci_rejects_illegal_move():
    with pytest.raises(ValueError):
        ChessEnv().push_uci("e2e5")


def test_castling_is_supported():
    env = ChessEnv("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    env.push_san("O-O")
    assert env.board.king(chess.WHITE) == chess.G1
    assert env.board.piece_at(chess.F1) == chess.Piece(chess.ROOK, chess.WHITE)


def test_en_passant_is_supported():
    env = ChessEnv("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 3")
    env.push_uci("e5d6")
    assert env.board.piece_at(chess.D6) == chess.Piece(chess.PAWN, chess.WHITE)
    assert env.board.piece_at(chess.D5) is None


def test_pawn_promotion_is_supported():
    env = ChessEnv("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    env.push_uci("a7a8q")
    assert env.board.piece_at(chess.A8) == chess.Piece(chess.QUEEN, chess.WHITE)


def test_checkmate_is_detected():
    env = ChessEnv()
    for san in ("f3", "e5", "g4", "Qh4#"):
        env.push_san(san)
    assert env.is_game_over()
    assert env.result() == "0-1"
    assert env.outcome().termination == chess.Termination.CHECKMATE


def test_public_board_is_a_copy():
    env = ChessEnv()
    external_board = env.board
    external_board.push_san("e4")
    assert env.turn == "white"
    assert len(env.move_stack) == 0


def test_reset_restores_standard_position():
    env = ChessEnv()
    env.push_san("e4")
    env.reset()
    expected = chess.Board()
    assert env.fen == expected.fen()
    assert env.legal_moves() == tuple(move.uci() for move in expected.legal_moves)
