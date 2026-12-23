"""Uniform "policy" wrappers so different Krith 700 models can be evaluated,
replayed and self-played through the same code.

A policy exposes `probabilities(board) -> {legal_move: probability}`. A move
missing from the result (or with probability 0) is a move the model has no
opinion on. The returned moves are always legal in `board`.
"""

from pathlib import Path
from typing import Dict, Protocol

import chess
import joblib

from app.ai import predictor
from app.ai.ranker import Ranker, load_ranker_file


class Policy(Protocol):
    name: str

    def probabilities(self, board: chess.Board) -> Dict[chess.Move, float]: ...


class ClassifierPolicy:
    """The original SGDClassifier (one class per move string)."""

    def __init__(self, path, name="classifier (original)"):
        self.name = name
        self.path = Path(path)
        artifact = joblib.load(self.path)
        self.model = artifact["model"] if isinstance(artifact, dict) else artifact
        self.metadata = {k: v for k, v in artifact.items() if k != "model"} if isinstance(artifact, dict) else {}

    @property
    def n_classes(self) -> int:
        return len(self.model.classes_)

    def probabilities(self, board: chess.Board) -> Dict[chess.Move, float]:
        return predictor.model_move_probabilities(board, model=self.model)


class RankerPolicy:
    """The experimental move-ranking model (covers every legal move)."""

    def __init__(self, path, name="ranker (experimental)"):
        self.name = name
        self.ranker: Ranker = load_ranker_file(path)
        self.metadata = self.ranker.metadata
        self.uses_history = self.ranker.uses_history

    def probabilities(self, board: chess.Board, history=None) -> Dict[chess.Move, float]:
        return self.ranker.probabilities(board, history)


def probabilities_with_history(policy, board: chess.Board, history=None):
    if history is not None and getattr(policy, "uses_history", False):
        return policy.probabilities(board, history)
    return policy.probabilities(board)


def top_move(policy, board: chess.Board, history=None):
    """Highest-probability learned legal move, or None when the policy has none."""
    probs = {m: p for m, p in probabilities_with_history(policy, board, history).items() if p > 0}
    if not probs:
        return None
    return sorted(probs, key=lambda m: (-probs[m], m.uci()))[0]
