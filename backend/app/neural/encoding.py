"""Board and move encoding for the neural model (numpy only - no PyTorch needed).

Everything is in the NORMALISED view: the side to move is always White (Black positions
are mirrored, exactly like the classifier and ranker do). 18 planes of 8x8:
  0-5   side-to-move pieces  P N B R Q K       6-11  opponent pieces
  12-13 side-to-move castling rights (king side, queen side)
  14-15 opponent castling rights
  16    en-passant target square               17    all ones (helps the convolutions at the edges)
Planes are stored bit-packed (18 x 8 bytes per position) so millions of positions fit in RAM.

Moves: index = from*64 + to (4096). Queen promotions use the same index (a pawn reaching the
last rank is always a promotion). Under-promotions use 4096 + (from_file*8 + to_file)*3 + k,
k = 0 knight, 1 bishop, 2 rook  ->  POLICY_SIZE = 4288.
"""

from typing import Dict, List, Tuple

import chess
import numpy as np

from app.ai.perspective import move_from_white_perspective, move_to_white_perspective, to_white_perspective

ENCODING_VERSION = "planes18_v1"
N_PLANES = 18
POLICY_SIZE = 4096 + 64 * 3
_UNDERPROMO = {chess.KNIGHT: 0, chess.BISHOP: 1, chess.ROOK: 2}
_PROMO_FROM_K = {0: chess.KNIGHT, 1: chess.BISHOP, 2: chess.ROOK}


def move_to_index(move: chess.Move) -> int:
    """Index of a move in the NORMALISED view."""
    if move.promotion in _UNDERPROMO:
        ff, tf = chess.square_file(move.from_square), chess.square_file(move.to_square)
        return 4096 + (ff * 8 + tf) * 3 + _UNDERPROMO[move.promotion]
    return move.from_square * 64 + move.to_square


def index_to_move(index: int, board: chess.Board) -> chess.Move:
    """Inverse of move_to_index for a legal move of `board` (normalised view)."""
    for move in board.legal_moves:
        if move_to_index(move) == index:
            return move
    raise ValueError(f"index {index} is not a legal move here")


def legal_index_map(board: chess.Board) -> Dict[int, chess.Move]:
    """{policy index: move} for every legal move of a normalised board."""
    return {move_to_index(m): m for m in board.legal_moves}


def planes_bitboards(board: chess.Board) -> np.ndarray:
    """(18, 8) uint8 bit-packed planes for a normalised (White-to-move) board."""
    out = np.zeros((N_PLANES, 8), dtype=np.uint8)

    def put(plane: int, mask: int):
        # bit i of `mask` = square i (rank-major). Store as 8 bytes, one per rank, bit f = file f.
        for rank in range(8):
            out[plane, rank] = (mask >> (rank * 8)) & 0xFF

    for pt in range(1, 7):
        put(pt - 1, int(board.pieces(pt, chess.WHITE)))
        put(5 + pt, int(board.pieces(pt, chess.BLACK)))
    flags = [board.has_kingside_castling_rights(chess.WHITE), board.has_queenside_castling_rights(chess.WHITE),
             board.has_kingside_castling_rights(chess.BLACK), board.has_queenside_castling_rights(chess.BLACK)]
    for i, flag in enumerate(flags):
        if flag:
            out[12 + i, :] = 0xFF
    if board.ep_square is not None:
        put(16, 1 << board.ep_square)
    out[17, :] = 0xFF
    return out


def unpack_planes(packed: np.ndarray) -> np.ndarray:
    """(B, 18, 8) uint8 -> (B, 18, 8, 8) float32 with [b, plane, rank, file]."""
    bits = np.unpackbits(packed[..., None], axis=-1, bitorder="little")   # (B,18,8 rank,8 file)
    return bits.astype(np.float32)


def encode_position(board: chess.Board, move: chess.Move) -> Tuple[np.ndarray, int]:
    """(packed planes, move index) of a REAL-perspective (board, move) pair."""
    color = board.turn
    return planes_bitboards(to_white_perspective(board)), move_to_index(move_to_white_perspective(move, color))


def real_move(index_move: chess.Move, color: chess.Color) -> chess.Move:
    return move_from_white_perspective(index_move, color)
