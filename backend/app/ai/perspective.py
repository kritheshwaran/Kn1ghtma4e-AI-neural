"""White/Black perspective handling shared by training, prediction and evaluation.

All personalised models see the game from the side to move as if it were White.
Black positions are mirrored (python-chess `Board.mirror()`), and predicted moves
are mirrored back. Mirroring a square is its own inverse, so one function serves
both directions.
"""

import chess


def mirror_move(move: chess.Move) -> chess.Move:
    return chess.Move(
        chess.square_mirror(move.from_square),
        chess.square_mirror(move.to_square),
        promotion=move.promotion,
    )


def to_white_perspective(board: chess.Board) -> chess.Board:
    """Board as seen by the side to move, who is always White in the result."""
    return board.mirror() if board.turn == chess.BLACK else board


def move_to_white_perspective(move: chess.Move, turn: chess.Color) -> chess.Move:
    return mirror_move(move) if turn == chess.BLACK else move


def move_from_white_perspective(move: chess.Move, turn: chess.Color) -> chess.Move:
    return mirror_move(move) if turn == chess.BLACK else move
