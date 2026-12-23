import os

# Tests that assume the classic classifier must not pick up a ranker file that happens to exist in
# models/. Tests that want the ranker pass engine="ranker" or set the variable themselves.
os.environ.setdefault("KRITH_700_ENGINE", "classifier")
os.environ.setdefault("KRITH_700_BOOK", "off")

import numpy as np
import pytest

from app.ai import predictor


class StubModel:
    """Minimal stand-in for the SGDClassifier: fixed probabilities per move class.

    `preferences` maps a move in WHITE's perspective (the model's perspective)
    to a weight. Weights are normalised to probabilities.
    """

    def __init__(self, preferences):
        self.classes_ = np.array(list(preferences.keys()))
        weights = np.array(list(preferences.values()), dtype=float)
        self._proba = (weights / weights.sum()).reshape(1, -1)
        self.n_features_in_ = predictor.FEATURE_SIZE

    def predict_proba(self, features):
        assert features.shape == (1, predictor.FEATURE_SIZE)
        return self._proba


@pytest.fixture
def use_model(monkeypatch):
    """Install a StubModel as the predictor's model for one test."""

    def _install(preferences):
        monkeypatch.setattr(predictor, "load_model", lambda: StubModel(preferences))

    return _install


# ---------------------------------------------------------------------------
# Synthetic imitation world (NOT real data; see tests/synthetic.py)
# ---------------------------------------------------------------------------
import warnings
from types import SimpleNamespace

import joblib


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    """Synthetic games -> real pgn_parser -> split -> original-style classifier + ranker."""
    import synthetic
    from app.training import dataset, train_ranker

    warnings.filterwarnings("ignore")
    tmp = tmp_path_factory.mktemp("world")
    positions_file = synthetic.parse_to_jsonl(tmp, n_games=70, seed=11)
    positions, stats = dataset.load_user_positions(positions_file)
    train_idx, test_idx = dataset.split_by_game(positions)

    classifier = synthetic.train_original_style_classifier([positions[i] for i in train_idx])
    classifier_file = tmp / "classifier.joblib"
    joblib.dump({"model": classifier, "feature_size": 781}, classifier_file)

    ranker_dir = tmp / "ranker"
    metadata = train_ranker.train(positions_file, ranker_dir, log=lambda *a: None)

    return SimpleNamespace(
        tmp=tmp, positions_file=positions_file, positions=positions, stats=stats,
        train_idx=train_idx, test_idx=test_idx, classifier=classifier,
        classifier_file=classifier_file, ranker_file=ranker_dir / "model.joblib",
        ranker_metadata=metadata,
    )
