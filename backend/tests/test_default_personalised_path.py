"""The DEFAULT Krith 700 path must imitate the player: no tactical override.

Counterpart of test_predictor_tactics.py, which covers the optional tactics mode.
"""

import chess
import pytest
from fastapi.testclient import TestClient

from app.ai import predictor
from app.main import app

client = TestClient(app)

FREE_QUEEN = "4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1"
QUEEN_ATTACKED = "8/4k3/3b4/4p3/3Q4/8/8/4K3 w - - 0 1"
BACK_RANK = "6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1"
SCHOLAR = "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 3"


def top(fen, **kw):
    return predictor.predict_moves(fen, top_k=60, **kw)


def test_default_ignores_a_free_queen_if_the_player_would_ignore_it(use_model):
    use_model({"e1e2": 0.9, "d1d5": 0.1})
    assert top(FREE_QUEEN)[0]["uci"] == "e1e2"


def test_default_plays_a_legal_blunder_when_the_model_prefers_it(use_model):
    use_model({"d4e5": 0.8, "d4d3": 0.2})          # Qxe5?? loses the queen
    result = top(QUEEN_ATTACKED)
    assert result[0]["uci"] == "d4e5"
    assert result[0]["probability"] == pytest.approx(0.8)


def test_default_does_not_force_checkmate_over_the_models_choice(use_model):
    use_model({"e1e2": 0.7, "a1a8": 0.3})
    assert top(BACK_RANK)[0]["uci"] == "e1e2"


def test_default_allows_walking_into_a_mate_threat(use_model):
    use_model({"g1f3": 0.9, "g1h3": 0.1})          # Black's ...Nf6, which allows Qxf7#
    assert top(SCHOLAR)[0]["uci"] == "g8f6"


def test_default_probabilities_are_the_models_own_renormalised_over_legal_moves(use_model):
    use_model({"e2e4": 0.5, "d2d4": 0.25, "a1a8": 0.25})      # a1a8 is illegal at the start
    result = top(chess.STARTING_FEN)
    assert [p["uci"] for p in result] == ["e2e4", "d2d4"]
    assert [p["probability"] for p in result] == pytest.approx([2 / 3, 1 / 3])
    assert all(p["source"] == "model" and "tactical_score" not in p for p in result)


def test_default_response_says_tactics_were_not_applied(use_model):
    use_model({"e1e2": 0.9, "d1d5": 0.1})
    body = client.post("/api/moves/predict", json={"fen": FREE_QUEEN}).json()
    assert body["tactics_applied"] is False and body["flags"] == []
    assert body["predictions"][0]["uci"] == "e1e2"


def test_tactics_must_be_requested_explicitly(use_model):
    use_model({"e1e2": 0.9, "d1d5": 0.1})
    body = client.post("/api/moves/predict", json={"fen": FREE_QUEEN, "use_tactics": True}).json()
    assert body["tactics_applied"] is True and body["predictions"][0]["uci"] == "d1d5"


def test_black_default_prediction_is_mirrored_back(use_model):
    use_model({"e2e4": 0.8, "g1f3": 0.2})
    after_1_e4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    result = top(after_1_e4)
    assert [p["uci"] for p in result[:2]] == ["e7e5", "g8f6"] and result[0]["san"] == "e5"


# ---- explicit fallback ---------------------------------------------------------------------

def test_no_learned_legal_move_is_reported_explicitly(use_model):
    use_model({"a1a2": 1.0})
    detail = predictor.predict_moves_detailed(chess.STARTING_FEN, top_k=5)
    assert detail.fallback_used is True and detail.model_candidates == 0
    assert "no_learned_legal_move" in detail.flags
    assert len(detail.predictions) == 5
    assert all(p["source"] == "fallback_unlearned" and p["probability"] == 0.0 for p in detail.predictions)


def test_fallback_is_deterministic_neutral_and_not_tactical(use_model):
    use_model({"a1a2": 1.0})
    a = [p["uci"] for p in top(FREE_QUEEN)]
    b = [p["uci"] for p in top(FREE_QUEEN)]
    assert a == b                                              # deterministic
    legal = [m.uci() for m in chess.Board(FREE_QUEEN).legal_moves]
    assert sorted(a) == sorted(legal)
    assert a == [m.uci() for m in predictor._unlearned_order(FREE_QUEEN, list(chess.Board(FREE_QUEEN).legal_moves))]


def test_api_flags_the_fallback_and_never_returns_nothing(use_model):
    use_model({"a1a2": 1.0})
    body = client.post("/api/moves/predict", json={"fen": chess.STARTING_FEN}).json()
    assert body["fallback_used"] is True and "no_learned_legal_move" in body["flags"]
    assert chess.Move.from_uci(body["predictions"][0]["uci"]) in chess.Board().legal_moves


def test_game_over_position_has_no_prediction_and_no_error(use_model):
    use_model({"e2e4": 1.0})
    mate = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    assert predictor.predict_moves(mate) == []


# ---- engine selection ------------------------------------------------------------------------

def test_default_engine_is_auto_and_never_a_tactical_or_engine_player(monkeypatch, tmp_path):
    """auto = the personalised ranker when its file exists, otherwise the original classifier."""
    monkeypatch.delenv("KRITH_700_ENGINE", raising=False)
    monkeypatch.setenv("KRITH_700_RANKER_FILE", str(tmp_path / "missing.joblib"))
    assert predictor.current_engine() == "classifier"
    present = tmp_path / "ranker.joblib"
    present.write_bytes(b"x")
    monkeypatch.setenv("KRITH_700_RANKER_FILE", str(present))
    assert predictor.current_engine() == "ranker"


def test_invalid_engine_setting_gives_503(monkeypatch):
    monkeypatch.setenv("KRITH_700_ENGINE", "stockfish")
    assert client.post("/api/moves/predict", json={"fen": chess.STARTING_FEN}).status_code == 503


def test_ranker_engine_without_a_model_file_gives_503(monkeypatch, tmp_path):
    monkeypatch.setenv("KRITH_700_ENGINE", "ranker")
    monkeypatch.setenv("KRITH_700_RANKER_FILE", str(tmp_path / "nope.joblib"))
    assert client.post("/api/moves/predict", json={"fen": chess.STARTING_FEN}).status_code == 503


def test_ranker_engine_answers_every_position_without_fallback(monkeypatch, world):
    monkeypatch.setenv("KRITH_700_ENGINE", "ranker")
    monkeypatch.setenv("KRITH_700_RANKER_FILE", str(world.ranker_file))
    for fen in (chess.STARTING_FEN, FREE_QUEEN, SCHOLAR):
        body = client.post("/api/moves/predict", json={"fen": fen, "top_k": 3}).json()
        assert body["fallback_used"] is False and body["predictions"][0]["source"] == "ranker"
        board = chess.Board(fen)
        assert all(chess.Move.from_uci(p["uci"]) in board.legal_moves for p in body["predictions"])
        assert body["model_candidates"] == body["legal_moves"]
