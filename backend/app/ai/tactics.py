"""Tactical evaluation layer for Krith 700.

This module never chooses a move on its own authority and never replaces the
personalized SGDClassifier. It answers one verifiable question about each legal
move: "what happens to the material balance if the opponent replies as well as
they can with captures (or mates)?"

Method (no hard-coded "never move the queen" style rules):

* Material is counted with standard values (P=1, N=B=3, R=5, Q=9).
* After a candidate move, a *quiescence search* explores every legal capture
  and promotion for both sides (and every legal evasion when in check). Either
  side may stop capturing ("stand pat"), so a defended piece is not given up and
  a poisoned capture is not taken.
* A move that checkmates scores +MATE_SCORE. A move after which the opponent has
  a checkmate in one scores -MATE_SCORE.
* Stalemate and insufficient material are scored as a draw (0), judged against
  the current material balance, so a drawing move is only attractive when behind.

All searches use python-chess legal move generation, so pins, checks and en
passant are handled by the rules library rather than by approximation.

Known limits (see docs): the search sees captures, promotions, checks and
mate-in-one. It does not see quiet tactics such as forks, skewers or
mate-in-two.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import chess

PIECE_VALUES: Dict[int, float] = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.0,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}

MATE_SCORE = 1000.0

# Search limits keep a single prediction fast and bounded.
QUIESCENCE_MAX_DEPTH = 8
NODE_BUDGET_PER_MOVE = 1200

# A move is "tactically acceptable" when it is within this many pawns of the
# best move found. 0.5 means any move that gives up a pawn or more compared with
# the best alternative is considered a tactical error.
DEFAULT_TOLERANCE = 0.5


# ---------------------------------------------------------------------------
# Material
# ---------------------------------------------------------------------------

def material(board: chess.Board, color: chess.Color) -> float:
    """Material of `color` minus material of the other side."""
    total = 0.0
    for piece_type, value in PIECE_VALUES.items():
        if value == 0.0:
            continue
        total += value * len(board.pieces(piece_type, color))
        total -= value * len(board.pieces(piece_type, not color))
    return total


# ---------------------------------------------------------------------------
# Quiescence search
# ---------------------------------------------------------------------------

def _capture_order_key(board: chess.Board, move: chess.Move) -> float:
    """Most valuable victim first, least valuable attacker first."""
    victim = board.piece_at(move.to_square)
    if board.is_en_passant(move):
        victim_value = PIECE_VALUES[chess.PAWN]
    else:
        victim_value = PIECE_VALUES[victim.piece_type] if victim else 0.0
    attacker = board.piece_at(move.from_square)
    attacker_value = PIECE_VALUES[attacker.piece_type] if attacker else 0.0
    promo_bonus = PIECE_VALUES.get(move.promotion, 0.0) if move.promotion else 0.0
    return -(victim_value + promo_bonus) * 100 + attacker_value


def _quiesce(
    board: chess.Board,
    alpha: float,
    beta: float,
    depth: int,
    budget: List[int],
) -> float:
    """Material score from the point of view of the side to move."""
    budget[0] -= 1
    stand_pat = material(board, board.turn)
    in_check = board.is_check()

    if depth <= 0 or budget[0] <= 0:
        return stand_pat

    if in_check:
        # Standing pat is not allowed when in check: every evasion is searched.
        moves = list(board.legal_moves)
        if not moves:
            return -MATE_SCORE
        best = -MATE_SCORE
    else:
        if stand_pat >= beta:
            return stand_pat
        alpha = max(alpha, stand_pat)
        best = stand_pat
        moves = [
            m for m in board.legal_moves
            if board.is_capture(m) or m.promotion
        ]
        if not moves:
            return stand_pat

    moves.sort(key=lambda m: _capture_order_key(board, m))

    for move in moves:
        board.push(move)
        score = -_quiesce(board, -beta, -alpha, depth - 1, budget)
        board.pop()

        if score > best:
            best = score
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break

    return best


# ---------------------------------------------------------------------------
# Move assessment
# ---------------------------------------------------------------------------

@dataclass
class MoveAssessment:
    """Verified tactical facts about one legal move."""

    move: chess.Move
    delta: float  # material change for the mover after best capture replies
    gives_check: bool = False
    is_checkmate: bool = False
    is_capture: bool = False
    allows_mate_in_one: bool = False
    is_draw: bool = False
    flags: List[str] = field(default_factory=list)


def assess_move(
    board: chess.Board,
    move: chess.Move,
    max_depth: int = QUIESCENCE_MAX_DEPTH,
    node_budget: int = NODE_BUDGET_PER_MOVE,
) -> MoveAssessment:
    """Assess `move` for the side to move. The board is left unchanged."""
    mover = board.turn
    base = material(board, mover)
    is_capture = board.is_capture(move)
    gives_check = board.gives_check(move)

    board.push(move)
    try:
        if board.is_checkmate():
            return MoveAssessment(
                move, MATE_SCORE, gives_check=True, is_checkmate=True,
                is_capture=is_capture, flags=["checkmate"],
            )

        if board.is_stalemate() or board.is_insufficient_material():
            return MoveAssessment(
                move, 0.0 - base, gives_check=gives_check, is_capture=is_capture,
                is_draw=True, flags=["draw"],
            )

        # Can the opponent checkmate immediately?
        for reply in list(board.legal_moves):
            board.push(reply)
            mated = board.is_checkmate()
            board.pop()
            if mated:
                return MoveAssessment(
                    move, -MATE_SCORE, gives_check=gives_check,
                    is_capture=is_capture, allows_mate_in_one=True,
                    flags=["allows_mate_in_one"],
                )

        budget = [node_budget]
        opponent_score = _quiesce(board, -MATE_SCORE, MATE_SCORE, max_depth, budget)
        delta = -opponent_score - base + 0.0  # + 0.0 turns -0.0 into 0.0
    finally:
        board.pop()

    flags: List[str] = []
    if gives_check:
        flags.append("check")
    if is_capture:
        flags.append("capture")
    return MoveAssessment(
        move, delta, gives_check=gives_check, is_capture=is_capture, flags=flags
    )


def assess_all_moves(board: chess.Board) -> Dict[chess.Move, MoveAssessment]:
    """Assess every legal move. Works on a copy so the caller's board is safe."""
    work = board.copy(stack=False)
    return {move: assess_move(work, move) for move in list(work.legal_moves)}


# ---------------------------------------------------------------------------
# Threat / hanging-piece detection
# ---------------------------------------------------------------------------

def capture_gain(board: chess.Board, move: chess.Move) -> float:
    """Material the mover nets from a capture, after the best recapture line."""
    work = board.copy(stack=False)
    return assess_move(work, move).delta


def find_hanging_pieces(board: chess.Board, color: chess.Color) -> List[dict]:
    """Pieces of `color` that the opponent can win material by capturing.

    A piece is *hanging* when some legal capture of it nets the opponent a
    positive material gain after the full recapture sequence. This is a
    verified result of the search above, not a count of attackers/defenders.
    Pieces that are attacked but adequately defended are not reported.

    The opponent is considered to be on move. If `color` is the side to move
    and it is in check, an empty list is returned (the evasion is forced).
    """
    work = board.copy(stack=False)

    if work.turn == color:
        if work.is_check():
            return []
        work.push(chess.Move.null())
    elif work.is_check():
        return []  # the opponent is in check; they are not free to capture

    hanging: List[dict] = []
    best_by_square: Dict[int, float] = {}
    for move in list(work.legal_moves):
        if not work.is_capture(move) or work.is_en_passant(move):
            continue
        target = work.piece_at(move.to_square)
        if target is None or target.color != color or target.piece_type == chess.KING:
            continue
        gain = capture_gain(work, move)
        if gain > 0 and gain > best_by_square.get(move.to_square, 0.0):
            best_by_square[move.to_square] = gain

    for square, gain in best_by_square.items():
        piece = work.piece_at(square)
        hanging.append(
            {
                "square": chess.square_name(square),
                "piece": piece.symbol(),
                "value": PIECE_VALUES[piece.piece_type],
                "material_loss": gain,
            }
        )
    hanging.sort(key=lambda item: (-item["material_loss"], item["square"]))
    return hanging


def find_free_captures(board: chess.Board) -> List[dict]:
    """Captures available to the side to move that win material outright."""
    work = board.copy(stack=False)
    results = []
    for move in list(work.legal_moves):
        if not work.is_capture(move):
            continue
        assessment = assess_move(work, move)
        if assessment.delta > 0:
            results.append(
                {"uci": move.uci(), "san": work.san(move), "gain": assessment.delta}
            )
    results.sort(key=lambda item: -item["gain"])
    return results


# ---------------------------------------------------------------------------
# Tie-break ordering when neither the model nor tactics prefer a move
# ---------------------------------------------------------------------------

def _centre_score(square: int) -> float:
    file_distance = abs(chess.square_file(square) - 3.5)
    rank_distance = abs(chess.square_rank(square) - 3.5)
    return 4.0 - (file_distance + rank_distance)


def fallback_preference(board: chess.Board, move: chess.Move) -> float:
    """Ordering score used ONLY to rank tactically equal moves the model never
    learned. It is never used to reject a move."""
    score = _centre_score(move.to_square) - _centre_score(move.from_square)
    piece = board.piece_at(move.from_square)
    if board.is_castling(move):
        score += 2.0
    if piece is not None and piece.piece_type == chess.KING and not board.is_castling(move):
        score -= 1.5
    if piece is not None and piece.piece_type in (chess.KNIGHT, chess.BISHOP):
        home_rank = 0 if piece.color == chess.WHITE else 7
        if chess.square_rank(move.from_square) == home_rank:
            score += 0.75  # development
    return score
