"""Tests for the OPTIONAL tactics mode (use_tactics=True) of app.ai.predictor.

The default personalised path never uses tactics; see test_default_personalised_path.py.
"""

import chess
import pytest
from fastapi.testclient import TestClient

from app.ai import predictor, tactics
from app.main import app

client = TestClient(app)

FREE_QUEEN = "4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1"
FREE_KNIGHT = "4k3/8/8/n7/8/8/8/R3K3 w - - 0 1"
QUEEN_ATTACKED = "8/4k3/3b4/4p3/3Q4/8/8/4K3 w - - 0 1"
BACK_RANK = "6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1"
SCHOLAR = "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 3"


def ranked(fen, top_k=60, **kwargs):
    kwargs.setdefault("use_tactics", True)
    return predictor.predict_moves(fen, top_k=top_k, **kwargs)


def ucis(predictions):
    return [p["uci"] for p in predictions]


# 1. Capturing a free queen -------------------------------------------------

def test_captures_free_queen_even_if_model_prefers_a_quiet_move(use_model):
    use_model({"e1e2": 0.90, "d1d5": 0.05, "d1d2": 0.05})
    assert ranked(FREE_QUEEN)[0]["uci"] == "d1d5"
    # Before: the raw model would have played the quiet king move.
    assert ranked(FREE_QUEEN, use_tactics=False)[0]["uci"] == "e1e2"


def test_captures_free_queen_even_if_model_never_learned_the_capture(use_model):
    use_model({"e1e2": 1.0})
    top = ranked(FREE_QUEEN)[0]
    assert top["uci"] == "d1d5"
    assert top["tactical_score"] == pytest.approx(9.0)


# 2. Capturing a free minor piece --------------------------------------------

def test_captures_free_knight(use_model):
    use_model({"e1e2": 0.8, "e1d2": 0.2})
    result = ranked(FREE_KNIGHT)
    assert result[0]["uci"] == "a1a5"
    assert result[0]["tactical_score"] == pytest.approx(3.0)


def test_does_not_capture_just_because_it_is_a_capture(use_model):
    # In the start position no capture exists; model preference must decide.
    use_model({"e2e4": 0.6, "d2d4": 0.4})
    assert ranked(chess.STARTING_FEN)[0]["uci"] == "e2e4"


# 3. Avoiding a hanging queen -------------------------------------------------

def test_moves_the_attacked_queen_to_safety(use_model):
    use_model({"d4e5": 0.5, "e1e2": 0.3, "d4d3": 0.2})
    top = ranked(QUEEN_ATTACKED)[0]
    assert top["uci"] == "d4d3"

    board = chess.Board(QUEEN_ATTACKED)
    board.push(chess.Move.from_uci(top["uci"]))
    assert tactics.find_hanging_pieces(board, chess.WHITE) == []

    # Before: the raw model would have taken the poisoned pawn.
    assert ranked(QUEEN_ATTACKED, use_tactics=False)[0]["uci"] == "d4e5"


def test_ignoring_the_threat_is_demoted(use_model):
    use_model({"e1e2": 0.9, "d4d3": 0.1})  # e1e2 leaves the queen en prise
    result = ranked(QUEEN_ATTACKED)
    assert result[0]["uci"] == "d4d3"
    e1e2 = next(p for p in result if p["uci"] == "e1e2")
    assert e1e2["probability"] == 0.0
    assert e1e2["tactical_score"] == pytest.approx(-9.0)


# 4. Avoiding an unsafe capture ------------------------------------------------

def test_poisoned_captures_are_not_played(use_model):
    use_model({"d4e5": 0.55, "d4d6": 0.40, "d4b6": 0.05})
    result = ranked(QUEEN_ATTACKED)
    assert result[0]["uci"] == "d4b6"
    scores = {p["uci"]: p["tactical_score"] for p in result}
    assert scores["d4e5"] == pytest.approx(-8.0)
    assert scores["d4d6"] == pytest.approx(-6.0)


def test_model_top_move_rejection_is_reported(use_model):
    use_model({"d4e5": 0.9, "d4d3": 0.1})
    detail = predictor.predict_moves_detailed(QUEEN_ATTACKED, top_k=5, use_tactics=True)
    assert "model_top_move_rejected_as_tactical_error" in detail.flags


# 5. Finding checkmate ---------------------------------------------------------

def test_finds_mate_in_one_the_model_never_learned(use_model):
    use_model({"e1e2": 1.0})
    top = ranked(BACK_RANK)[0]
    assert top["uci"] == "a1a8"
    assert top["tactical_score"] == tactics.MATE_SCORE
    assert "checkmate" in top["flags"]


def test_does_not_walk_into_mate_in_one(use_model):
    # ...Nf6?? allows Qxf7#. The model likes it; tactics must not.
    # Model speaks in White's perspective: g1f3 == Black's g8f6, g1h3 == g8h6.
    use_model({"g1f3": 0.6, "g1h3": 0.4})
    top = ranked(SCHOLAR)[0]
    assert top["uci"] == "g8h6"
    assert "allows_mate_in_one" not in top["flags"]
    assert ranked(SCHOLAR, use_tactics=False)[0]["uci"] == "g8f6"


# 6. Finding safe legal moves ---------------------------------------------------

def test_every_recommended_move_is_legal_and_tactically_safe(use_model):
    board = chess.Board(QUEEN_ATTACKED)
    use_model({m.uci(): 1.0 for m in board.legal_moves})  # model likes everything
    result = ranked(QUEEN_ATTACKED, top_k=60)

    legal = {m.uci() for m in board.legal_moves}
    assert set(ucis(result)) == legal  # nothing invented, nothing lost

    best = max(p["tactical_score"] for p in result)
    for p in result:
        if p["probability"] > 0:
            assert best - p["tactical_score"] <= tactics.DEFAULT_TOLERANCE
        else:
            assert best - p["tactical_score"] > tactics.DEFAULT_TOLERANCE

    assert sum(p["probability"] for p in result) == pytest.approx(1.0)
    # Safe moves come first, tactical errors last.
    probs = [p["probability"] for p in result]
    assert probs == sorted(probs, reverse=True)


# 7. No learned legal predictions -----------------------------------------------

def test_fallback_when_model_knows_no_legal_move(use_model):
    use_model({"a1a2": 1.0})  # illegal in the start position
    detail = predictor.predict_moves_detailed(chess.STARTING_FEN, top_k=5, use_tactics=True)
    assert detail.fallback_used is True
    assert detail.model_candidates == 0
    assert len(detail.predictions) == 5
    legal = {m.uci() for m in chess.Board().legal_moves}
    assert set(ucis(detail.predictions)) <= legal
    assert all(p["source"] == predictor.SOURCE_TACTICS for p in detail.predictions)


def test_fallback_is_still_tactically_correct(use_model):
    use_model({"a1a2": 1.0})
    assert ranked(FREE_QUEEN)[0]["uci"] == "d1d5"


def test_api_never_freezes_when_model_has_no_legal_prediction(use_model):
    use_model({"a1a2": 1.0})
    response = client.post("/api/moves/predict", json={"fen": chess.STARTING_FEN})
    assert response.status_code == 200
    body = response.json()
    assert body["fallback_used"] is True
    assert body["count"] >= 1
    first = body["predictions"][0]["uci"]
    assert chess.Move.from_uci(first) in chess.Board().legal_moves


# 8. Invalid FEN -----------------------------------------------------------------

@pytest.mark.parametrize("fen", [
    "garbage",
    "8/8/8/8/8/8/8/8 w - - 0 1",                       # no kings
    "4k3/8/8/8/8/8/4q3/4K3 b - - 0 1",                  # side not to move in check
])
def test_invalid_fen_raises(fen, use_model):
    use_model({"e2e4": 1.0})
    with pytest.raises(predictor.InvalidPositionError):
        predictor.predict_moves(fen)


@pytest.mark.parametrize("fen", ["garbage", "8/8/8/8/8/8/8/8 w - - 0 1"])
def test_api_returns_422_for_invalid_fen(fen, use_model):
    use_model({"e2e4": 1.0})
    response = client.post("/api/moves/predict", json={"fen": fen})
    assert response.status_code == 422


def test_api_validates_request_fields():
    assert client.post("/api/moves/predict", json={}).status_code == 422
    bad_k = client.post("/api/moves/predict", json={"fen": chess.STARTING_FEN, "top_k": 0})
    assert bad_k.status_code == 422


def test_game_over_position_returns_no_moves_without_error(use_model):
    use_model({"e2e4": 1.0})
    mate = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    assert predictor.predict_moves(mate) == []


# 9. Black-side prediction -------------------------------------------------------

def test_black_prediction_is_mirrored_back(use_model):
    use_model({"e2e4": 0.8, "g1f3": 0.2})  # the model speaks in White's perspective
    after_1_e4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    result = ranked(after_1_e4)
    assert [result[0]["uci"], result[1]["uci"]] == ["e7e5", "g8f6"]
    assert result[0]["san"] == "e5"


def test_black_captures_free_queen(use_model):
    mirrored = chess.Board(FREE_QUEEN).mirror()
    assert mirrored.turn == chess.BLACK
    use_model({"e1e2": 0.9, "d1d2": 0.1})
    top = ranked(mirrored.fen())[0]
    assert top["uci"] == "d8d4"
    assert top["san"].startswith("Qxd4")


def test_black_and_white_get_mirror_image_advice(use_model):
    use_model({"e1e2": 0.9, "d4d3": 0.1})
    white = ranked(QUEEN_ATTACKED)
    black = ranked(chess.Board(QUEEN_ATTACKED).mirror().fen())

    def mirror(uci):
        m = chess.Move.from_uci(uci)
        return chess.Move(chess.square_mirror(m.from_square),
                          chess.square_mirror(m.to_square), m.promotion).uci()

    assert [mirror(p["uci"]) for p in white] == ucis(black)
    assert [p["probability"] for p in white] == pytest.approx([p["probability"] for p in black])


# API response contract ------------------------------------------------------------

def test_api_response_contract_and_san_uci_agree(use_model):
    use_model({"e2e4": 0.7, "d2d4": 0.3})
    response = client.post("/api/moves/predict", json={"fen": chess.STARTING_FEN, "top_k": 3, "use_tactics": True})
    assert response.status_code == 200
    body = response.json()
    assert body["model_name"] == "Krith 700"
    assert body["tactics_applied"] is True and body["fallback_used"] is False
    board = chess.Board()
    for p in body["predictions"]:
        move = chess.Move.from_uci(p["uci"])
        assert board.san(move) == p["san"]
        assert 0.0 <= p["probability"] <= 1.0


def test_api_can_return_raw_model_ranking(use_model):
    use_model({"e1e2": 0.9, "d1d5": 0.1})
    body = client.post(
        "/api/moves/predict", json={"fen": FREE_QUEEN, "use_tactics": False}
    ).json()
    assert body["tactics_applied"] is False
    assert body["predictions"][0]["uci"] == "e1e2"


def test_tolerance_controls_how_strict_the_safety_check_is(use_model):
    # 1.Nf3 e5?! hangs a pawn to Nxe5. Strict tolerance demotes it, a looser one allows it.
    after_nf3 = "rnbqkbnr/pppppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R b KQkq - 1 1"
    use_model({"e2e4": 0.9, "d2d4": 0.1})
    strict = predictor.predict_moves_detailed(after_nf3, 5, use_tactics=True, tolerance=0.5).predictions
    loose = predictor.predict_moves_detailed(after_nf3, 5, use_tactics=True, tolerance=1.5).predictions
    assert strict[0]["uci"] == "d7d5"
    assert loose[0]["uci"] == "e7e5"
    api = client.post("/api/moves/predict",
                      json={"fen": after_nf3, "use_tactics": True, "tolerance": 1.5}).json()
    assert api["predictions"][0]["uci"] == "e7e5"
