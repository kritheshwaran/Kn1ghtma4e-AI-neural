"""Features describing one candidate move in one position.

Why this exists
---------------
The original Krith 700 classifier gives every move string ("g1f3") its own class,
so it can only ever choose a move it saw in training, and it cannot transfer what
it learned about "knight development" from one square to another. Here a move is
described by *what it is* (piece, squares, capture, check, ...) and *what it
does* (is the destination attacked / defended, what does it attack, how far from
the kings), and a model learns which descriptions the player prefers. Any legal
move can then be scored, including moves never played before.

The safety features (attacked / defended / hanging) are *inputs the model may
learn to ignore or to disregard*. They are never used to reject a move, so a
player's blunders and sacrifices remain learnable.

Everything is computed in the mover's perspective: the board passed in must
already be normalised so the side to move is White (see perspective.py).
"""

from dataclasses import dataclass
from typing import List, Tuple

import chess

from app.ai.phase import phase_index

_VALUE = {
    chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
    chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0,
}

_BLOCKS = [
    ("from", 64), ("to", 64), ("piece", 6), ("captured", 6), ("promo", 4), ("flag", 5),
    ("piece_to", 6 * 64), ("piece_from", 6 * 64), ("piece_captured", 36),
    ("piece_dfile", 6 * 15), ("piece_drank", 6 * 15),
    ("safety", 4), ("piece_hang", 6), ("piece_from_attacked", 6),
    ("capture_defended", 1), ("trade", 5),
    ("phase_piece", 18), ("phase_flag", 15), ("phase_to_rank", 24), ("phase_to_file", 24),
    ("material_piece", 18), ("king_enemy", 8), ("king_own", 8),
    ("identity", 4096), ("identity_opening", 3 * 4096),
    ("attacks_count", 4), ("attacks_value", 5), ("in_check", 1),
]

OFFSET = {}
_running = 0
for _name, _size in _BLOCKS:
    OFFSET[_name] = _running
    _running += _size
FEATURE_SIZE = _running  # version 1 feature space (kept so existing rankers still load)

# Version 2 appends history features. They are only emitted when a HistoryContext is given.
_BLOCKS_V2 = [
    ("h_flag", 8), ("h_opp_piece_cand", 36), ("h_opp_capt_cand", 42),
    ("h_fullmove_piece", 48), ("h_dist_opp_to", 8), ("h_opp_cand_hash", 1 << 18),
]
for _name, _size in _BLOCKS_V2:
    OFFSET[_name] = _running
    _running += _size
FEATURE_SIZE_V2 = _running

FLAG_CAPTURE, FLAG_CHECK, FLAG_CASTLE_K, FLAG_CASTLE_Q, FLAG_EP = range(5)


@dataclass(frozen=True)
class PositionContext:
    phase: int
    material_bucket: int
    in_check: bool
    enemy_king: int
    own_king: int
    fullmove: int


def position_context(board: chess.Board) -> PositionContext:
    diff = 0
    for piece_type, value in _VALUE.items():
        diff += value * (
            len(board.pieces(piece_type, chess.WHITE)) - len(board.pieces(piece_type, chess.BLACK))
        )
    bucket = 0 if diff <= -2 else (1 if diff <= 1 else 2)
    return PositionContext(
        phase=phase_index(board),
        material_bucket=bucket,
        in_check=board.is_check(),
        enemy_king=board.king(chess.BLACK),
        own_king=board.king(chess.WHITE),
        fullmove=board.fullmove_number,
    )


def _cheb(a: int, b: int) -> int:
    return max(abs(chess.square_file(a) - chess.square_file(b)),
               abs(chess.square_rank(a) - chess.square_rank(b)))


def _trade_bucket(diff: int) -> int:
    if diff <= -4:
        return 0
    if diff < 0:
        return 1
    if diff == 0:
        return 2
    if diff < 4:
        return 3
    return 4


def candidate_features(board: chess.Board, move: chess.Move, ctx: PositionContext, hist=None) -> List[int]:
    """Feature indices (all value 1) for `move`. Board is White-to-move normalised."""
    piece = board.piece_at(move.from_square)
    pt = piece.piece_type - 1
    f, t = move.from_square, move.to_square

    is_ep = board.is_en_passant(move)
    is_capture = board.is_capture(move)
    if is_ep:
        victim = chess.PAWN
    elif is_capture:
        victim = board.piece_at(t).piece_type
    else:
        victim = None

    gives_check = board.gives_check(move)
    castle_k = board.is_kingside_castling(move)
    castle_q = board.is_queenside_castling(move)
    from_attacked = board.is_attacked_by(chess.BLACK, f)

    after = board.copy(stack=False)
    after.push(move)
    to_attacked = after.is_attacked_by(chess.BLACK, t)
    to_defended = after.is_attacked_by(chess.WHITE, t)
    hanging = to_attacked and not to_defended
    attacked_enemy = after.attacks(t) & after.occupied_co[chess.BLACK]
    n_attacked = min(len(attacked_enemy), 3)
    max_attacked_value = 0
    for sq in attacked_enemy:
        value = _VALUE[after.piece_type_at(sq)]
        max_attacked_value = max(max_attacked_value, value)
    value_bucket = 0 if not attacked_enemy else (
        1 if max_attacked_value <= 1 else 2 if max_attacked_value <= 3
        else 3 if max_attacked_value <= 5 else 4)

    idx: List[int] = []
    add = idx.append
    O = OFFSET
    ph = ctx.phase

    add(O["from"] + f)
    add(O["to"] + t)
    add(O["piece"] + pt)
    add(O["piece_to"] + pt * 64 + t)
    add(O["piece_from"] + pt * 64 + f)
    add(O["piece_dfile"] + pt * 15 + (chess.square_file(t) - chess.square_file(f) + 7))
    add(O["piece_drank"] + pt * 15 + (chess.square_rank(t) - chess.square_rank(f) + 7))

    flags = []
    if is_capture:
        flags.append(FLAG_CAPTURE)
        add(O["captured"] + victim - 1)
        add(O["piece_captured"] + pt * 6 + victim - 1)
        add(O["trade"] + _trade_bucket(_VALUE[victim] - _VALUE[piece.piece_type]))
        if to_defended:
            add(O["capture_defended"])
    if is_ep:
        flags.append(FLAG_EP)
    if gives_check:
        flags.append(FLAG_CHECK)
    if castle_k:
        flags.append(FLAG_CASTLE_K)
    if castle_q:
        flags.append(FLAG_CASTLE_Q)
    for flag in flags:
        add(O["flag"] + flag)
        add(O["phase_flag"] + ph * 5 + flag)

    if move.promotion:
        add(O["promo"] + move.promotion - 2)  # N=2 -> 0 ... Q=5 -> 3

    if to_attacked:
        add(O["safety"] + 0)
    if to_defended:
        add(O["safety"] + 1)
    if from_attacked:
        add(O["safety"] + 2)
        add(O["piece_from_attacked"] + pt)
    if after.is_attacked_by(chess.WHITE, f):
        add(O["safety"] + 3)
    if hanging:
        add(O["piece_hang"] + pt)

    add(O["phase_piece"] + ph * 6 + pt)
    add(O["phase_to_rank"] + ph * 8 + chess.square_rank(t))
    add(O["phase_to_file"] + ph * 8 + chess.square_file(t))
    add(O["material_piece"] + ctx.material_bucket * 6 + pt)

    add(O["king_enemy"] + _cheb(t, ctx.enemy_king))
    add(O["king_own"] + _cheb(t, ctx.own_king))

    add(O["identity"] + f * 64 + t)
    if ctx.fullmove <= 3:
        add(O["identity_opening"] + (ctx.fullmove - 1) * 4096 + f * 64 + t)

    add(O["attacks_count"] + n_attacked)
    add(O["attacks_value"] + value_bucket)
    if ctx.in_check:
        add(O["in_check"])

    if hist is not None:
        if t == hist.opp_to:
            add(O["h_flag"] + 0)
            if is_capture:
                add(O["h_flag"] + 1)
        if hist.opp_captured >= 0 and is_capture:
            add(O["h_flag"] + 2)
        if t != hist.opp_to and (after.attacks(t) >> hist.opp_to) & 1:
            add(O["h_flag"] + 3)
        if f == hist.own_to:
            add(O["h_flag"] + 4)
        if t == hist.own_from:
            add(O["h_flag"] + 5)
        if hist.opp_check:
            add(O["h_flag"] + 6)
        add(O["h_opp_piece_cand"] + hist.opp_piece * 6 + pt)
        add(O["h_opp_capt_cand"] + (hist.opp_captured + 1) * 6 + pt)
        add(O["h_fullmove_piece"] + min((ctx.fullmove - 1) // 4, 7) * 6 + pt)
        add(O["h_dist_opp_to"] + _cheb(t, hist.opp_to))
        if ctx.fullmove <= 8:
            key = (hist.opp_from * 64 + hist.opp_to) * 4096 + f * 64 + t
            add(O["h_opp_cand_hash"] + key % (1 << 18))
    return idx


def position_candidates(board: chess.Board, hist=None) -> Tuple[List[chess.Move], List[List[int]]]:
    """All legal moves of a White-to-move-normalised board and their features."""
    ctx = position_context(board)
    moves = list(board.legal_moves)
    return moves, [candidate_features(board, m, ctx, hist) for m in moves]
