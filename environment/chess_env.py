"""A small, testable wrapper around python-chess.

The wrapper owns the game state and exposes legal move operations. It does
not contain a chess evaluation function or a chess engine.
"""

from __future__ import annotations

from typing import Optional

import chess


class ChessEnv:
    """Chess environment used later by self-play and search components.

    Args:
        fen: Optional starting position in Forsyth-Edwards Notation. If
            omitted, the standard initial position is used.

    Rules and legal move generation are delegated to python-chess. The
    public ``board`` property returns a copy so callers cannot accidentally
    mutate the environment's internal state. Move history is preserved.
    """

    def __init__(self, fen: Optional[str] = None) -> None:
        self._board = self._make_board(fen)

    @staticmethod
    def _make_board(fen: Optional[str]) -> chess.Board:
        try:
            board = chess.Board(fen) if fen is not None else chess.Board()
        except ValueError as exc:
            raise ValueError(f"Invalid FEN: {fen!r}") from exc

        if not board.is_valid():
            raise ValueError(
                "Invalid chess position. "
                f"python-chess status code: {board.status()}"
            )
        return board

    @property
    def board(self) -> chess.Board:
        """Return a copy of the current board, including its move history."""
        return self._board.copy(stack=True)

    @property
    def turn(self) -> str:
        """Return the side to move: ``'white'`` or ``'black'``."""
        return "white" if self._board.turn == chess.WHITE else "black"

    @property
    def fen(self) -> str:
        """Return the current position as FEN."""
        return self._board.fen()

    @property
    def move_stack(self) -> tuple[str, ...]:
        """Return played moves in UCI notation."""
        return tuple(move.uci() for move in self._board.move_stack)

    def reset(self, fen: Optional[str] = None) -> chess.Board:
        """Reset to the standard position or to a supplied valid FEN."""
        self._board = self._make_board(fen)
        return self.board

    def legal_moves(self) -> tuple[str, ...]:
        """Return all legal moves in UCI notation."""
        return tuple(move.uci() for move in self._board.legal_moves)

    def push(self, move: chess.Move) -> chess.Board:
        """Apply a legal python-chess Move and return the resulting board."""
        if not isinstance(move, chess.Move):
            raise TypeError("move must be an instance of chess.Move")
        if move not in self._board.legal_moves:
            raise ValueError(f"Illegal move in current position: {move.uci()}")
        self._board.push(move)
        return self.board

    def push_uci(self, uci: str) -> chess.Board:
        """Apply a move in UCI notation, e.g. ``e2e4`` or ``a7a8q``."""
        try:
            move = chess.Move.from_uci(uci)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid UCI move: {uci!r}") from exc
        return self.push(move)

    def push_san(self, san: str) -> chess.Board:
        """Apply a move in Standard Algebraic Notation, e.g. ``Nf3``."""
        try:
            move = self._board.parse_san(san)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid or illegal SAN move: {san!r}") from exc
        return self.push(move)

    def pop(self) -> str:
        """Undo the previous move and return it in UCI notation."""
        if not self._board.move_stack:
            raise IndexError("There are no moves to undo")
        return self._board.pop().uci()

    def is_game_over(self, claim_draw: bool = True) -> bool:
        """Return whether the game ended, optionally including draw claims."""
        return self._board.is_game_over(claim_draw=claim_draw)

    def outcome(self, claim_draw: bool = True) -> Optional[chess.Outcome]:
        """Return the game outcome, or None while the game is ongoing."""
        return self._board.outcome(claim_draw=claim_draw)

    def result(self, claim_draw: bool = True) -> str:
        """Return ``1-0``, ``0-1``, ``1/2-1/2``, or ``*``."""
        return self._board.result(claim_draw=claim_draw)

    def copy(self) -> "ChessEnv":
        """Create an independent environment copy, preserving move history."""
        clone = ChessEnv()
        clone._board = self._board.copy(stack=True)
        return clone

    def render(self) -> str:
        """Return a human-readable Unicode board."""
        return str(self._board)

    def __str__(self) -> str:
        return self.render()
