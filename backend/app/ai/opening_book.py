"""Opening book built ONLY from your training games.

For the first moves of a game people repeat themselves; an exact "what did I play in this
exact position" table captures that better than any network. The book blends with the base
model smoothly: weight = n / (n + k) where n = how often you reached this position, so a
position seen once barely moves the model and one seen many times mostly follows your
habit. Beyond `max_fullmove` (or in unseen positions) the base model decides alone.
It never filters or "corrects" a move and uses no engine.
"""

from collections import Counter, defaultdict
from typing import Dict

import chess

from app.ai.baselines import position_key
from app.ai.perspective import move_from_white_perspective, move_to_white_perspective


class OpeningBook:
    def __init__(self, train_positions=(), max_fullmove: int = 10):
        self.max_fullmove = max_fullmove
        self.table = defaultdict(Counter)
        for p in train_positions:
            if p.board.fullmove_number <= max_fullmove:
                self.table[position_key(p.board)][move_to_white_perspective(p.move, p.color).uci()] += 1

    def to_json(self, k: float = 2.0) -> dict:
        return {"max_fullmove": self.max_fullmove, "k": k,
                "table": {key: dict(c) for key, c in self.table.items()}}

    @classmethod
    def from_json(cls, data: dict) -> "OpeningBook":
        book = cls((), data["max_fullmove"])
        for key, counts in data["table"].items():
            book.table[key] = Counter(counts)
        book.k = data.get("k", 2.0)
        return book

    def lookup(self, board: chess.Board) -> Dict[chess.Move, int]:
        if board.fullmove_number > self.max_fullmove:
            return {}
        seen = self.table.get(position_key(board))
        if not seen:
            return {}
        color = board.turn
        out = {}
        for uci_w, c in seen.items():
            m = move_from_white_perspective(chess.Move.from_uci(uci_w), color)
            if m in board.legal_moves:
                out[m] = c
        return out


def blend(board: chess.Board, base: Dict[chess.Move, float], book: OpeningBook, k: float = 2.0):
    """Return (blended probabilities, book_hit)."""
    hits = book.lookup(board)
    n = sum(hits.values())
    if not n:
        return base, False
    w = n / (n + k)
    out = {m: (1 - w) * base.get(m, 0.0) for m in board.legal_moves}
    for m, c in hits.items():
        out[m] += w * c / n
    total = sum(out.values())
    return ({m: p / total for m, p in out.items()}, True) if total else (base, False)


class BookPolicy:
    """base policy + opening book. Same interface as the other policies."""

    def __init__(self, base, book: OpeningBook, k: float = 2.0, name: str = None):
        self.base, self.book, self.k = base, book, float(k)
        self.name = name or f"{getattr(base, 'name', 'model')} + opening book"
        self.uses_history = getattr(base, "uses_history", False)
        self.metadata = getattr(base, "metadata", {})

    def probabilities(self, board: chess.Board, history=None) -> Dict[chess.Move, float]:
        if self.uses_history and history is not None:
            base = self.base.probabilities(board, history)
        else:
            base = self.base.probabilities(board)
        return blend(board, base, self.book, self.k)[0]


def main(argv=None):
    """Build the opening-book file the server uses.
        python -m app.ai.opening_book --positions ..\\data\\processed\\krithesh_007_positions.jsonl `
            --split-file ..\\data\\processed\\splits_70_15_15.json --include-validation --out ..\\models\\krith_700\\opening_book.json
    Test games are never included."""
    import argparse, json
    from pathlib import Path
    from app.training import dataset, splits
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--positions", default=str(dataset.DEFAULT_POSITIONS_FILE))
    ap.add_argument("--split-file", default=str(splits.DEFAULT_SPLIT_FILE))
    ap.add_argument("--include-validation", action="store_true")
    ap.add_argument("--plies", type=int, default=10, help="book covers fullmoves 1..N")
    ap.add_argument("--k", type=float, default=2.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        raise SystemExit(f"Refusing to overwrite {a.out}")
    positions, _ = dataset.load_user_positions(a.positions)
    idx = splits.indices_for(positions, splits.load_split(a.split_file))
    use = idx["train"] + (idx["validation"] if a.include_validation else [])
    book = OpeningBook([positions[i] for i in use], a.plies)
    Path(a.out).write_text(json.dumps(book.to_json(a.k)))
    print(f"Book: {len(book.table)} positions from {len(use)} of your moves (test games excluded) -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
