"""Dataset loading for personalised models.

Reads the JSONL written by app.training.pgn_parser. The filtering rules are the
same as the original train_model.py: only the user's own moves are kept, and a
record is dropped only when it is *corrupt* (wrong colour, illegal move,
unparseable). Blunders, sacrifices and "bad" moves are never removed.

Game-level splitting: positions from one game never appear on both sides of a
split. The split reproduces the original training script exactly (same
GroupShuffleSplit settings on the same ordered list of valid user positions), so
the original model's training games and the held-out games are known.
"""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import chess
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_USERNAME = "krithesh_007"
DEFAULT_POSITIONS_FILE = (
    PROJECT_ROOT / "data" / "processed" / f"{DEFAULT_USERNAME}_positions.jsonl"
)

SPLIT_SEED = 42
SPLIT_TEST_SIZE = 0.20


@dataclass(frozen=True)
class UserPosition:
    game_id: int
    ply: int
    fen: str
    uci: str
    san: str
    color: chess.Color

    @property
    def board(self) -> chess.Board:
        return chess.Board(self.fen)

    @property
    def move(self) -> chess.Move:
        return chess.Move.from_uci(self.uci)


@dataclass
class LoadStats:
    total_records: int = 0
    opponent_records: int = 0
    invalid_records: int = 0
    first_errors: List[str] = None

    def __post_init__(self):
        if self.first_errors is None:
            self.first_errors = []


def _iter_records(path: Path):
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                yield line_number, line


def load_user_positions(path=DEFAULT_POSITIONS_FILE) -> Tuple[List[UserPosition], LoadStats]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Positions file not found: {path}")

    stats = LoadStats()
    positions: List[UserPosition] = []

    for line_number, line in _iter_records(path):
        stats.total_records += 1
        try:
            record = json.loads(line)
            if record.get("is_user_move") is not True:
                stats.opponent_records += 1
                continue

            fen = record["fen"]
            uci = record["move_uci"]
            user_color = record["user_color"]
            if user_color not in ("white", "black"):
                raise ValueError("Invalid user color")
            color = chess.WHITE if user_color == "white" else chess.BLACK

            board = chess.Board(fen)
            if board.turn != color:
                raise ValueError("FEN turn does not match user color")
            if chess.Move.from_uci(uci) not in board.legal_moves:
                raise ValueError("Illegal recorded move")

            positions.append(
                UserPosition(
                    game_id=int(record["game_id"]),
                    ply=int(record.get("ply", 0)),
                    fen=fen,
                    uci=uci,
                    san=record.get("move_san", ""),
                    color=color,
                )
            )
        except Exception as error:
            stats.invalid_records += 1
            if len(stats.first_errors) < 5:
                stats.first_errors.append(f"line {line_number}: {error}")

    return positions, stats


def split_by_game(
    positions: List[UserPosition],
    test_size: float = SPLIT_TEST_SIZE,
    seed: int = SPLIT_SEED,
) -> Tuple[List[int], List[int]]:
    """Indices of train and test positions, split so no game is on both sides."""
    groups = np.asarray([p.game_id for p in positions])
    if len(set(groups.tolist())) < 2:
        raise ValueError("At least two games are required for splitting.")
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(np.zeros(len(groups)), groups=groups))
    train_games = set(groups[train_idx].tolist())
    test_games = set(groups[test_idx].tolist())
    assert not (train_games & test_games), "game-level split leaked games"
    return train_idx.tolist(), test_idx.tolist()


def split_summary(positions, train_idx, test_idx) -> Dict[str, int]:
    def games(idx):
        return len({positions[i].game_id for i in idx})

    def colour(idx, c):
        return sum(1 for i in idx if positions[i].color == c)

    return {
        "train_games": games(train_idx),
        "test_games": games(test_idx),
        "train_positions": len(train_idx),
        "test_positions": len(test_idx),
        "train_white_positions": colour(train_idx, chess.WHITE),
        "train_black_positions": colour(train_idx, chess.BLACK),
        "test_white_positions": colour(test_idx, chess.WHITE),
        "test_black_positions": colour(test_idx, chess.BLACK),
    }


def load_games(path=DEFAULT_POSITIONS_FILE) -> Dict[int, List[dict]]:
    """All recorded plies (both players) per game, ordered by ply."""
    path = Path(path)
    games: Dict[int, List[dict]] = defaultdict(list)
    for _, line in _iter_records(path):
        record = json.loads(line)
        games[int(record["game_id"])].append(record)
    for records in games.values():
        records.sort(key=lambda r: r["ply"])
    return dict(games)


def opening_keys(games: Dict[int, List[dict]], plies: int = 4) -> Dict[int, str]:
    """Opening family label = first `plies` SAN moves of each game."""
    keys = {}
    for game_id, records in games.items():
        sans = [r.get("move_san", "?") for r in records[:plies]]
        keys[game_id] = " ".join(sans)
    return keys


def build_histories(positions: List[UserPosition], games: Dict[int, List[dict]]):
    """HistoryContext (opponent's last move + your previous move) for every position,
    keyed by (game_id, ply). Uses the recorded games; None where there is no previous move."""
    from app.ai.history import history_from_plies

    by_ply = {gid: {r["ply"]: r for r in recs} for gid, recs in games.items()}
    out = {}
    for p in positions:
        recs = by_ply.get(p.game_id, {})
        plies = []
        for k in (p.ply - 2, p.ply - 1):
            r = recs.get(k)
            if r is not None:
                plies.append((r["fen"], r["move_uci"]))
        # an own previous move is only meaningful when the opponent's last move exists too
        if len(plies) == 1 and (p.ply - 1) not in recs:
            plies = []
        out[(p.game_id, p.ply)] = history_from_plies(plies, p.color) if plies else None
    return out
