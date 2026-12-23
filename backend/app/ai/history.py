"""Game-history context (the last opponent move and your previous move).

FEN alone cannot say "the opponent just captured on e5" or "you moved this knight last
turn". Those facts strongly shape a player's next move (recaptures, repeating a piece).
History is OPTIONAL everywhere: models that do not use it ignore it, and a request that
does not supply it still works (the history features are simply absent).

All squares are stored in the NORMALISED (side-to-move = White) coordinate system, the
same one the ranker features use.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import chess

from app.ai.perspective import mirror_move


@dataclass(frozen=True)
class HistoryContext:
    opp_from: int
    opp_to: int
    opp_piece: int          # 0..5 (pawn..king)
    opp_captured: int       # -1 none, 0..5
    opp_check: bool
    own_from: int           # -1 when there is no previous move of yours
    own_to: int
    own_piece: int


Ply = Tuple[str, str]  # (FEN before the move, move in UCI)


def history_from_plies(plies: Sequence[Ply], turn: chess.Color) -> Optional[HistoryContext]:
    """`plies` = the most recent plies ending with the opponent's last move, oldest first
    (at most the last two are used: your previous move, then the opponent's reply).
    `turn` = colour of the side to move now (whose perspective is normalised)."""
    if not plies:
        return None
    try:
        opp_fen, opp_uci = plies[-1]
        board = chess.Board(opp_fen)
        move = chess.Move.from_uci(opp_uci)
        if move not in board.legal_moves:
            return None
        piece = board.piece_at(move.from_square)
        if board.is_en_passant(move):
            captured = chess.PAWN - 1
        elif board.is_capture(move):
            captured = board.piece_at(move.to_square).piece_type - 1
        else:
            captured = -1
        gives_check = board.gives_check(move)
        norm = (lambda m: mirror_move(m)) if turn == chess.BLACK else (lambda m: m)
        om = norm(move)
        own_from = own_to = own_piece = -1
        if len(plies) >= 2:
            own_fen, own_uci = plies[-2]
            own_board = chess.Board(own_fen)
            own_move = chess.Move.from_uci(own_uci)
            if own_move in own_board.legal_moves:
                nm = norm(own_move)
                own_from, own_to = nm.from_square, nm.to_square
                own_piece = own_board.piece_at(own_move.from_square).piece_type - 1
        return HistoryContext(om.from_square, om.to_square, piece.piece_type - 1, captured,
                              bool(gives_check), own_from, own_to, own_piece)
    except Exception:
        return None


def history_from_moves(current_fen: str, moves_uci: Sequence[str]) -> Optional[HistoryContext]:
    """Replay `moves_uci` from the standard start position. Returns None (history ignored)
    unless the replay ends exactly at `current_fen`'s position."""
    try:
        board = chess.Board()
        plies: List[Ply] = []
        for uci in moves_uci:
            move = chess.Move.from_uci(uci)
            if move not in board.legal_moves:
                return None
            plies.append((board.fen(), uci))
            board.push(move)
        target = chess.Board(current_fen)
        if board.board_fen() != target.board_fen() or board.turn != target.turn:
            return None
        return history_from_plies(plies[-2:], target.turn)
    except Exception:
        return None
