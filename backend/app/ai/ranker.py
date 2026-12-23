"""Move-ranking model for Krith 700 (experimental "ranker").

Scores every legal move with a linear model over `move_features`, then converts
the scores of the legal moves into probabilities with a softmax (a conditional
logit). Unlike the class-per-move SGDClassifier, it can rank moves it has never
seen played, so legal-move coverage is 100 percent.

The artifact is a joblib dict written by app.training.train_ranker. It is read
only here.
"""

from functools import lru_cache
from pathlib import Path
from typing import Dict

import chess
import joblib
import numpy as np
from scipy.sparse import csr_matrix

from app.ai import move_features as mf
from app.ai.perspective import move_from_white_perspective, to_white_perspective


class RankerLoadError(Exception):
    pass


def softmax(scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = scores / max(temperature, 1e-6)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class LinearScorer:
    """Plain linear scorer (used by the softmax-trained ranker). decision_function(X) = X @ w."""

    def __init__(self, weights):
        self.weights = np.asarray(weights, dtype=np.float64)

    def decision_function(self, X):
        return np.asarray(X @ self.weights).ravel()


def rows_to_csr(rows, width=None) -> csr_matrix:
    indptr = np.zeros(len(rows) + 1, dtype=np.int64)
    for i, r in enumerate(rows):
        indptr[i + 1] = indptr[i] + len(r)
    indices = np.fromiter((j for r in rows for j in r), dtype=np.int32, count=int(indptr[-1]))
    data = np.ones(len(indices), dtype=np.float64)
    return csr_matrix((data, indices, indptr), shape=(len(rows), width or mf.FEATURE_SIZE))


class Ranker:
    def __init__(self, model, temperature: float = 1.0, metadata: dict = None):
        self.model = model
        self.temperature = float(temperature)
        self.metadata = metadata or {}
        self.uses_history = bool(self.metadata.get("uses_history", False))
        self.width = mf.FEATURE_SIZE_V2 if self.uses_history else mf.FEATURE_SIZE

    def probabilities(self, board: chess.Board, history=None) -> Dict[chess.Move, float]:
        """Probability of every legal move (in the board's real perspective).
        `history` (a HistoryContext in normalised coordinates) is used only by models
        trained with history; others ignore it."""
        if board.is_game_over() and not any(True for _ in board.legal_moves):
            return {}
        turn = board.turn
        normalized = to_white_perspective(board)
        moves, rows = mf.position_candidates(normalized, history if self.uses_history else None)
        if not moves:
            return {}
        scores = self.model.decision_function(rows_to_csr(rows, self.width))
        probs = softmax(np.asarray(scores), self.temperature)
        return {
            move_from_white_perspective(m, turn): float(p) for m, p in zip(moves, probs)
        }


def load_ranker_file(path) -> Ranker:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Ranker model not found: {path}")
    try:
        artifact = joblib.load(path)
    except Exception as exc:
        raise RankerLoadError(f"Could not load {path.name}: {exc}") from exc
    if not isinstance(artifact, dict) or "model" not in artifact:
        raise RankerLoadError("Ranker artifact must be a dict with a 'model' entry.")
    expected = mf.FEATURE_SIZE_V2 if artifact.get("uses_history") else mf.FEATURE_SIZE
    if artifact.get("feature_size") != expected:
        raise RankerLoadError(
            f"Ranker was trained with {artifact.get('feature_size')} features but this code "
            f"produces {expected}. Retrain the ranker."
        )
    meta = {k: v for k, v in artifact.items() if k != "model"}
    return Ranker(artifact["model"], artifact.get("temperature", 1.0), meta)


@lru_cache(maxsize=4)
def _cached(path_str: str) -> Ranker:
    return load_ranker_file(path_str)


def load_ranker(path) -> Ranker:
    return _cached(str(path))


def clear_ranker_cache() -> None:
    _cached.cache_clear()
