from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "running" in body["message"].lower()


def test_cors_allows_vite_origin():
    response = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_new_game_returns_start_position():
    response = client.post("/api/games/new")
    assert response.status_code == 200
    body = response.json()
    assert body["fen"] == START_FEN
    assert body["turn"] == "white"
    assert body["status"] == "in_progress"


def test_legal_moves_from_start_has_20_moves():
    response = client.post("/api/games/legal-moves", json={"fen": START_FEN})
    assert response.status_code == 200
    assert response.json()["count"] == 20


def test_legal_move_is_accepted():
    response = client.post(
        "/api/games/move",
        json={"fen": START_FEN, "from_square": "e2", "to_square": "e4"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["san"] == "e4"
    assert body["state"]["turn"] == "black"


def test_illegal_move_is_rejected():
    response = client.post(
        "/api/games/move",
        json={"fen": START_FEN, "from_square": "e2", "to_square": "e5"},
    )
    assert response.status_code == 400


def test_invalid_fen_is_rejected():
    response = client.post(
        "/api/games/move",
        json={"fen": "not a fen", "from_square": "e2", "to_square": "e4"},
    )
    assert response.status_code == 422


def test_promotion_requires_piece():
    fen = "8/P7/8/8/8/8/k6K/8 w - - 0 1"
    missing = client.post(
        "/api/games/move", json={"fen": fen, "from_square": "a7", "to_square": "a8"}
    )
    assert missing.status_code == 400
    assert "promotion" in missing.json()["detail"].lower()

    ok = client.post(
        "/api/games/move",
        json={"fen": fen, "from_square": "a7", "to_square": "a8", "promotion": "q"},
    )
    assert ok.status_code == 200
    assert ok.json()["san"].startswith("a8=Q")


def test_checkmate_detected():
    # Fool's mate position after 1.f3 e5 2.g4 Qh4#
    fen = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    response = client.post("/api/games/legal-moves", json={"fen": fen})
    assert response.status_code == 200
    assert response.json()["count"] == 0

    # Reach it by playing the final move.
    prev = "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2"
    mate = client.post(
        "/api/games/move", json={"fen": prev, "from_square": "d8", "to_square": "h4"}
    )
    assert mate.status_code == 200
    state = mate.json()["state"]
    assert state["status"] == "checkmate"
    assert state["result"] == "0-1"


def test_model_availability_is_reported_accurately():
    response = client.get("/api/models")
    assert response.status_code == 200
    models = {m["id"]: m for m in response.json()["models"]}
    assert set(models) == {"krith_700", "krith_1500"}
    assert models["krith_700"]["available"] is True
    assert models["krith_1500"]["available"] is False


def test_chesscom_import_is_not_implemented():
    response = client.post("/api/games/import/chesscom")
    assert response.status_code == 501


def test_app_starts_without_database_url():
    from app.config.settings import get_settings

    assert get_settings().database_url in (None, "")
