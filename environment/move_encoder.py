"""Encode chess moves into an AlphaZero-style 4,672-action space.

The 73 planes per source square consist of:
    56 queen-like moves (8 directions x 7 distances)
     8 knight moves
     9 underpromotions (knight, bishop, rook x 3 file directions)

Queen promotion shares the ordinary one-step forward/capture action plane
and is inferred from the board when decoding. Always apply a legal-action
mask before selecting or applying a model action.
"""

from __future__ import annotations

import chess
import numpy as np

from .board_encoder import to_current_player_perspective

BOARD_SQUARES = 64
MOVE_PLANES = 73
ACTION_SIZE = BOARD_SQUARES * MOVE_PLANES

QUEEN_DIRECTIONS = (
    (0, 1), (1, 1), (1, 0), (1, -1),
    (0, -1), (-1, -1), (-1, 0), (-1, 1),
)
KNIGHT_DIRECTIONS = (
    (1, 2), (2, 1), (2, -1), (1, -2),
    (-1, -2), (-2, -1), (-2, 1), (-1, 2),
)
UNDERPROMOTION_PIECES = (chess.KNIGHT, chess.BISHOP, chess.ROOK)
UNDERPROMOTION_DIRECTIONS = (-1, 0, 1)


def _view_index(square: chess.Square) -> int:
    """Map a python-chess square to row-major tensor index (top to bottom)."""
    row = 7 - chess.square_rank(square)
    col = chess.square_file(square)
    return row * 8 + col


def _square_from_view_index(index: int) -> chess.Square:
    if not 0 <= index < 64:
        raise ValueError("Source square index must be in [0, 63]")
    row, col = divmod(index, 8)
    return chess.square(col, 7 - row)


def move_to_action(move: chess.Move, board: chess.Board) -> int:
    """Map a legal chess.Move to an integer in ``[0, 4671]``."""
    if not isinstance(board, chess.Board):
        raise TypeError("board must be an instance of chess.Board")
    if not isinstance(move, chess.Move):
        raise TypeError("move must be an instance of chess.Move")
    if move not in board.legal_moves:
        raise ValueError(f"Move is not legal in the supplied position: {move.uci()}")

    from_view = to_current_player_perspective(move.from_square, board.turn)
    to_view = to_current_player_perspective(move.to_square, board.turn)
    dx = chess.square_file(to_view) - chess.square_file(from_view)
    dy = chess.square_rank(to_view) - chess.square_rank(from_view)

    if move.promotion in UNDERPROMOTION_PIECES:
        if dy != 1 or dx not in UNDERPROMOTION_DIRECTIONS:
            raise ValueError(f"Unsupported underpromotion geometry: {move.uci()}")
        piece_index = UNDERPROMOTION_PIECES.index(move.promotion)
        direction_index = UNDERPROMOTION_DIRECTIONS.index(dx)
        plane = 64 + piece_index * 3 + direction_index
    else:
        distance = max(abs(dx), abs(dy))
        if distance == 0:
            raise ValueError("A move must change its square")

        direction_index = None
        for index, (dir_x, dir_y) in enumerate(QUEEN_DIRECTIONS):
            if dx == dir_x * distance and dy == dir_y * distance:
                direction_index = index
                break

        if direction_index is not None and 1 <= distance <= 7:
            plane = direction_index * 7 + (distance - 1)
        else:
            knight_index = None
            for index, (knight_x, knight_y) in enumerate(KNIGHT_DIRECTIONS):
                if (dx, dy) == (knight_x, knight_y):
                    knight_index = index
                    break
            if knight_index is None:
                raise ValueError(f"Move cannot be represented: {move.uci()}")
            plane = 56 + knight_index

    return _view_index(from_view) * MOVE_PLANES + plane


def action_to_move(action: int, board: chess.Board) -> chess.Move:
    """Decode action geometry for a board position.

    The returned move must still be checked against ``board.legal_moves``.
    Queen promotion is inferred when a pawn moves to the final rank.
    """
    if not isinstance(board, chess.Board):
        raise TypeError("board must be an instance of chess.Board")
    if not isinstance(action, (int, np.integer)):
        raise TypeError("action must be an integer")
    action = int(action)
    if not 0 <= action < ACTION_SIZE:
        raise ValueError(f"action must be between 0 and {ACTION_SIZE - 1}")

    from_index, plane = divmod(action, MOVE_PLANES)
    from_view = _square_from_view_index(from_index)
    from_file = chess.square_file(from_view)
    from_rank = chess.square_rank(from_view)

    promotion = None
    if plane < 56:
        direction_index, distance_offset = divmod(plane, 7)
        dir_x, dir_y = QUEEN_DIRECTIONS[direction_index]
        to_file = from_file + dir_x * (distance_offset + 1)
        to_rank = from_rank + dir_y * (distance_offset + 1)
    elif plane < 64:
        knight_x, knight_y = KNIGHT_DIRECTIONS[plane - 56]
        to_file = from_file + knight_x
        to_rank = from_rank + knight_y
    else:
        underpromotion_index = plane - 64
        piece_index, direction_index = divmod(underpromotion_index, 3)
        promotion = UNDERPROMOTION_PIECES[piece_index]
        to_file = from_file + UNDERPROMOTION_DIRECTIONS[direction_index]
        to_rank = from_rank + 1

    if not (0 <= to_file < 8 and 0 <= to_rank < 8):
        raise ValueError("Decoded move points outside the chess board")

    to_view = chess.square(to_file, to_rank)
    from_square = from_view
    to_square = to_view
    if board.turn == chess.BLACK:
        from_square = chess.square_mirror(from_square)
        to_square = chess.square_mirror(to_square)

    if promotion is None:
        moving_piece = board.piece_at(from_square)
        if (
            moving_piece is not None
            and moving_piece.piece_type == chess.PAWN
            and chess.square_rank(to_view) == 7
        ):
            promotion = chess.QUEEN

    return chess.Move(from_square, to_square, promotion=promotion)


def legal_action_mask(board: chess.Board) -> np.ndarray:
    """Return a boolean vector of shape ``(4672,)`` for legal actions."""
    mask = np.zeros(ACTION_SIZE, dtype=np.bool_)
    for move in board.legal_moves:
        mask[move_to_action(move, board)] = True
    return mask
