"""Simple non-learning baselines. They exist so we can tell whether a model learns
more than "play the moves you play most often" or "repeat what you played in this
exact position". Both only ever use TRAINING games and return legal moves only.
"""

from collections import Counter, defaultdict
from typing import Dict

import chess

from app.ai.perspective import (
    move_from_white_perspective,
    move_to_white_perspective,
    to_white_perspective,
)


def position_key(board: chess.Board) -> str:
    """White-perspective placement + castling + en passant (no move counters)."""
    return " ".join(to_white_perspective(board).fen().split(" ")[:4])


class MostCommonMovePolicy:
    """Probability proportional to how often each move (as White-perspective UCI) was
    played in training. Moves never played in training get probability 0, so a position
    where none of the legal moves was ever played has no prediction (counted as a miss)."""

    name = "baseline: most common move"

    def __init__(self, train_positions):
        self.freq = Counter(
            move_to_white_perspective(p.move, p.color).uci() for p in train_positions
        )

    def probabilities(self, board: chess.Board) -> Dict[chess.Move, float]:
        color = board.turn
        counts = {}
        for move in board.legal_moves:
            c = self.freq.get(move_to_white_perspective(move, color).uci(), 0)
            if c:
                counts[move] = c
        total = sum(counts.values())
        return {m: c / total for m, c in counts.items()} if total else {}


class PositionLookupPolicy:
    """Memorisation baseline: if this exact position (side-normalised) occurred in
    training, repeat the move(s) played there; otherwise fall back to most-common-move."""

    name = "baseline: exact-position memory"

    def __init__(self, train_positions):
        self.table = defaultdict(Counter)
        for p in train_positions:
            key = position_key(p.board)
            self.table[key][move_to_white_perspective(p.move, p.color).uci()] += 1
        self.fallback = MostCommonMovePolicy(train_positions)

    def probabilities(self, board: chess.Board) -> Dict[chess.Move, float]:
        seen = self.table.get(position_key(board))
        if seen:
            color = board.turn
            counts = {}
            for uci_w, c in seen.items():
                move = move_from_white_perspective(chess.Move.from_uci(uci_w), color)
                if move in board.legal_moves:
                    counts[move] = c
            total = sum(counts.values())
            if total:
                return {m: c / total for m, c in counts.items()}
        return self.fallback.probabilities(board)
