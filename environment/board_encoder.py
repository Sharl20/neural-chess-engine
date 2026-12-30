"""Encode chess positions as NumPy tensors.

Version 1 uses an 18 x 8 x 8 representation from the side-to-move
perspective. It is a compact project-specific representation, not the full
119-plane historical representation used in the original AlphaZero paper.
Position-history features will be considered in a later phase.
"""

from __future__ import annotations

import chess
import numpy as np

BOARD_PLANES = 18
BOARD_SHAPE = (BOARD_PLANES, 8, 8)

# Channels 0..5 represent the side to move; 6..11 represent the opponent.
PIECE_CHANNELS = {
    chess.PAWN: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK: 3,
    chess.QUEEN: 4,
    chess.KING: 5,
}


def to_current_player_perspective(
    square: chess.Square,
    turn: chess.Color,
) -> chess.Square:
    """Flip ranks for Black while preserving files and king-/queen-side.

    This is a vertical mirror, not a 180-degree rotation. Keeping files
    unchanged ensures that e-file and kingside/queenside semantics remain
    consistent for both colors.
    """
    return square if turn == chess.WHITE else chess.square_mirror(square)


def encode_board(
    board: chess.Board,
    *,
    halfmove_clock_clip: int = 100,
) -> np.ndarray:
    """Convert a Board into a float32 tensor with shape ``(18, 8, 8)``.

    Channels:
        0..5:  side-to-move pieces (P, N, B, R, Q, K)
        6..11: opponent pieces
        12:    side-to-move kingside castling right
        13:    side-to-move queenside castling right
        14:    opponent kingside castling right
        15:    opponent queenside castling right
        16:    en-passant target square (one-hot)
        17:    normalized halfmove clock, repeated over the board

    The side to move always advances toward increasing ranks in the encoded
    view. Previous positions and repetition history are not represented yet.
    """
    if not isinstance(board, chess.Board):
        raise TypeError("board must be an instance of chess.Board")
    if halfmove_clock_clip <= 0:
        raise ValueError("halfmove_clock_clip must be a positive integer")

    encoded = np.zeros(BOARD_SHAPE, dtype=np.float32)
    turn = board.turn

    for square, piece in board.piece_map().items():
        view_square = to_current_player_perspective(square, turn)
        row = 7 - chess.square_rank(view_square)
        col = chess.square_file(view_square)
        color_offset = 0 if piece.color == turn else 6
        channel = color_offset + PIECE_CHANNELS[piece.piece_type]
        encoded[channel, row, col] = 1.0

    castling_values = (
        board.has_kingside_castling_rights(turn),
        board.has_queenside_castling_rights(turn),
        board.has_kingside_castling_rights(not turn),
        board.has_queenside_castling_rights(not turn),
    )
    for channel, enabled in enumerate(castling_values, start=12):
        if enabled:
            encoded[channel, :, :] = 1.0

    if board.ep_square is not None:
        ep_view_square = to_current_player_perspective(board.ep_square, turn)
        row = 7 - chess.square_rank(ep_view_square)
        col = chess.square_file(ep_view_square)
        encoded[16, row, col] = 1.0

    clock = min(board.halfmove_clock, halfmove_clock_clip) / float(halfmove_clock_clip)
    encoded[17, :, :] = clock
    return encoded
