"""Game-phase classification used by features and by evaluation reports.

The definition is deliberately simple and documented so results can be compared:

* opening    - fullmove number 10 or lower
* endgame    - otherwise, and total non-pawn material of BOTH sides is
               ENDGAME_MAX_MATERIAL or lower (N=B=3, R=5, Q=9; start = 62)
* middlegame - everything else
"""

import chess

OPENING_MAX_FULLMOVE = 10
ENDGAME_MAX_MATERIAL = 26

PHASES = ("opening", "middlegame", "endgame")

_VALUES = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def non_pawn_material(board: chess.Board) -> int:
    return sum(
        value * len(board.pieces(piece_type, color))
        for piece_type, value in _VALUES.items()
        for color in (chess.WHITE, chess.BLACK)
    )


def game_phase(board: chess.Board) -> str:
    if board.fullmove_number <= OPENING_MAX_FULLMOVE:
        return "opening"
    if non_pawn_material(board) <= ENDGAME_MAX_MATERIAL:
        return "endgame"
    return "middlegame"


def phase_index(board: chess.Board) -> int:
    return PHASES.index(game_phase(board))
