
import numpy as np
import pytest
import chess

from app.ai import predictor


class FakeModel:

    classes_ = np.array([
        "e2e4",
        "e2e5",
        "d2d4",
    ])

    def predict_proba(self, features):
        assert features.shape == (1, 781)

        return np.array([
            [0.6, 0.1, 0.3]
        ])


def test_feature_size():

    fen = chess.STARTING_FEN

    features = predictor.fen_to_features(fen)

    assert features.shape == (1, 781)


def test_feature_dtype():

    features = predictor.fen_to_features(
        chess.STARTING_FEN
    )

    assert features.dtype == np.uint8


def test_invalid_position():

    with pytest.raises(predictor.InvalidPositionError):
        predictor.fen_to_features("invalid fen")


def test_legal_move_filtering(monkeypatch):

    monkeypatch.setattr(
        predictor,
        "load_model",
        lambda: FakeModel()
    )

    predictions = predictor.predict_moves(
        chess.STARTING_FEN,
        top_k=5
    )

    predicted_uci = [
        item["uci"] for item in predictions
    ]

    assert "e2e4" in predicted_uci
    assert "d2d4" in predicted_uci

    # e2e5 is illegal
    assert "e2e5" not in predicted_uci


def test_top_k(monkeypatch):

    monkeypatch.setattr(
        predictor,
        "load_model",
        lambda: FakeModel()
    )

    predictions = predictor.predict_moves(
        chess.STARTING_FEN,
        top_k=1
    )

    assert len(predictions) == 1
    assert predictions[0]["uci"] == "e2e4"


def test_probability_normalization(monkeypatch):

    monkeypatch.setattr(
        predictor,
        "load_model",
        lambda: FakeModel()
    )

    predictions = predictor.predict_moves(
        chess.STARTING_FEN,
        top_k=5
    )

    total = sum(
        item["probability"] for item in predictions
    )

    assert total == pytest.approx(1.0)


def test_predictions_are_sorted(monkeypatch):

    monkeypatch.setattr(
        predictor,
        "load_model",
        lambda: FakeModel()
    )

    predictions = predictor.predict_moves(
        chess.STARTING_FEN,
        top_k=5
    )

    probabilities = [
        item["probability"] for item in predictions
    ]

    assert probabilities == sorted(
        probabilities,
        reverse=True
    )
