"""Stateless chess logic built on python-chess.

Every function takes a FEN string and returns plain data, so the API layer
stays thin and this module is easy to test.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import chess


class InvalidFenError(ValueError):
    """The supplied FEN could not be parsed or describes an impossible position."""


class IllegalMoveError(ValueError):
    """The requested move is not legal in the given position."""


@dataclass(frozen=True)
class GameStateData:
    fen: str
    turn: str  # "white" or "black"
    is_check: bool
    status: str  # "in_progress", "checkmate" or "draw"
    result: Optional[str]  # "1-0", "0-1", "1/2-1/2" or None
    termination: Optional[str]  # e.g. "checkmate", "stalemate", "insufficient_material"


@dataclass(frozen=True)
class AppliedMove:
    uci: str
    san: str
    state: GameStateData


def board_from_fen(fen: str) -> chess.Board:
    try:
        board = chess.Board(fen)
    except ValueError as exc:
        raise InvalidFenError(f"Invalid FEN: {exc}") from exc
    if not board.is_valid():
        raise InvalidFenError("FEN describes an illegal chess position.")
    return board


def describe_state(board: chess.Board) -> GameStateData:
    outcome = board.outcome()
    if outcome is None:
        status, result, termination = "in_progress", None, None
    else:
        termination = outcome.termination.name.lower()
        status = "checkmate" if outcome.termination == chess.Termination.CHECKMATE else "draw"
        result = outcome.result()
    return GameStateData(
        fen=board.fen(),
        turn="white" if board.turn == chess.WHITE else "black",
        is_check=board.is_check(),
        status=status,
        result=result,
        termination=termination,
    )


def new_game() -> GameStateData:
    return describe_state(chess.Board())


def list_legal_moves(fen: str) -> List[Dict[str, Optional[str]]]:
    board = board_from_fen(fen)
    moves = []
    for move in board.legal_moves:
        moves.append(
            {
                "uci": move.uci(),
                "san": board.san(move),
                "from_square": chess.square_name(move.from_square),
                "to_square": chess.square_name(move.to_square),
                "promotion": chess.piece_symbol(move.promotion) if move.promotion else None,
            }
        )
    return moves


def apply_move(
    fen: str,
    from_square: str,
    to_square: str,
    promotion: Optional[str] = None,
) -> AppliedMove:
    """Validate and apply a move. Raises IllegalMoveError if it is not legal."""
    board = board_from_fen(fen)

    try:
        from_sq = chess.parse_square(from_square.lower())
        to_sq = chess.parse_square(to_square.lower())
    except ValueError as exc:
        raise IllegalMoveError(f"Invalid square: {exc}") from exc

    promotion_type = None
    if promotion:
        promotion_type = chess.PIECE_SYMBOLS.index(promotion.lower())

    move = chess.Move(from_sq, to_sq, promotion=promotion_type)

    if move not in board.legal_moves:
        needs_promotion = promotion_type is None and (
            chess.Move(from_sq, to_sq, promotion=chess.QUEEN) in board.legal_moves
        )
        if needs_promotion:
            raise IllegalMoveError("Promotion piece required (q, r, b or n).")
        raise IllegalMoveError(f"Illegal move: {from_square}{to_square}.")

    san = board.san(move)
    board.push(move)
    return AppliedMove(uci=move.uci(), san=san, state=describe_state(board))
