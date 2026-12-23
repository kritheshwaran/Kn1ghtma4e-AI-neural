"""Model loading and compatibility tests.

A REAL scikit-learn SGDClassifier is trained here on self-play positions and
saved in exactly the format app/training/train_model.py writes. Nothing in this
file touches models/krith_700/move_model.joblib except the one test that is
skipped when that file is absent.
"""

import random
from pathlib import Path

import chess
import joblib
import numpy as np
import pytest
import sklearn
from fastapi.testclient import TestClient
from scipy.sparse import csr_matrix
from sklearn.linear_model import SGDClassifier

from app.ai import predictor
from app.main import app
from app.training import train_model

client = TestClient(app)

REAL_MODEL_FILE = Path(predictor.MODEL_FILE)
BACKEND_DIR = Path(__file__).resolve().parents[1]


def _normalised_training_rows(games=50, plies=24, seed=0):
    """Self-play positions turned into (features, normalised move) like train_model."""
    rng = random.Random(seed)
    rows, fens = [], []
    for _ in range(games):
        board = chess.Board()
        for _ply in range(plies):
            moves = list(board.legal_moves)
            if not moves:
                break
            move = rng.choice(moves)
            work, target = board, move
            if board.turn == chess.BLACK:
                work = board.mirror()
                target = chess.Move(
                    chess.square_mirror(move.from_square),
                    chess.square_mirror(move.to_square),
                    promotion=move.promotion,
                )
            rows.append((train_model.fen_to_features(work.fen()), target.uci()))
            if board.turn == chess.WHITE:
                fens.append(board.fen())
            board.push(move)
    return rows, fens


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    rows, white_fens = _normalised_training_rows()
    X = csr_matrix(np.asarray([r[0] for r in rows], dtype=np.uint8))
    y = np.asarray([r[1] for r in rows])
    model = SGDClassifier(loss="log_loss", alpha=0.0001, max_iter=1000,
                          tol=0.001, random_state=42, n_jobs=1)
    model.fit(X, y)
    path = tmp_path_factory.mktemp("model") / "move_model.joblib"
    joblib.dump(
        {"model": model, "feature_size": 781, "username": "test_user",
         "model_name": "Kn1ghtma4e AI", "classes": model.classes_},
        path,
    )
    return {"model": model, "path": path, "white_fens": white_fens}


@pytest.fixture(autouse=True)
def fresh_cache():
    predictor.clear_model_cache()
    yield
    predictor.clear_model_cache()


@pytest.fixture
def real_artifact(monkeypatch, trained):
    monkeypatch.setattr(predictor, "MODEL_FILE", trained["path"])
    return trained


# 10. Model loading and compatibility ---------------------------------------------

def test_loads_artifact_in_training_script_format(real_artifact):
    model = predictor.load_model()
    assert isinstance(model, SGDClassifier)
    assert list(model.classes_) == list(real_artifact["model"].classes_)


def test_model_info_reports_classes_and_versions(real_artifact):
    info = predictor.get_model_info()
    assert info["estimator"] == "SGDClassifier"
    assert info["classes"] == len(real_artifact["model"].classes_)
    assert info["feature_size"] == 781
    assert info["username"] == "test_user"
    assert info["runtime_scikit_learn"] == sklearn.__version__

    body = client.get("/api/moves/model-info").json()
    assert body["classes"] == info["classes"]


def test_real_sgd_model_predicts_legal_moves_with_valid_probabilities(real_artifact):
    board = chess.Board()
    for use_tactics in (False, True):
        result = predictor.predict_moves(board.fen(), top_k=10, use_tactics=use_tactics)
        assert result, "expected at least one prediction"
        legal = {m.uci() for m in board.legal_moves}
        assert set(p["uci"] for p in result) <= legal
        assert all(0.0 <= p["probability"] <= 1.0 for p in result)
    full = predictor.predict_moves(board.fen(), top_k=60, use_tactics=False)
    assert sum(p["probability"] for p in full) == pytest.approx(1.0)


def test_real_model_black_is_exact_mirror_of_white(real_artifact):
    """Black normalisation with the real classifier: mirror a White position and
    the advice must be the mirror image with identical probabilities."""
    checked = 0
    for fen in real_artifact["white_fens"][:40]:
        white = predictor.predict_moves(fen, top_k=5, use_tactics=False)
        black_board = chess.Board(fen).mirror()
        black = predictor.predict_moves(black_board.fen(), top_k=5, use_tactics=False)
        assert len(white) == len(black)
        for w, b in zip(white, black):
            wm, bm = chess.Move.from_uci(w["uci"]), chess.Move.from_uci(b["uci"])
            assert chess.square_mirror(wm.from_square) == bm.from_square
            assert chess.square_mirror(wm.to_square) == bm.to_square
            assert w["probability"] == pytest.approx(b["probability"])
        checked += 1
    assert checked == 40


def test_real_model_with_optional_tactics_finds_free_queen(real_artifact):
    result = predictor.predict_moves("4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1", top_k=5, use_tactics=True)
    assert result[0]["uci"] == "d1d5"


def test_serving_features_match_training_features(real_artifact):
    for fen in real_artifact["white_fens"][:25]:
        served = predictor.fen_to_features(fen)
        trained = train_model.fen_to_features(fen)
        assert served.shape == (1, 781)
        assert np.array_equal(served[0], trained)


def test_requirements_pin_matches_installed_scikit_learn():
    text = (BACKEND_DIR / "requirements.txt").read_text()
    pins = [l.strip() for l in text.splitlines() if l.strip().startswith("scikit-learn==")]
    assert len(pins) == 1, "scikit-learn must be pinned exactly"
    assert pins[0].split("==")[1] == sklearn.__version__


def test_missing_model_file_gives_503(monkeypatch, tmp_path):
    monkeypatch.setattr(predictor, "MODEL_FILE", tmp_path / "nope.joblib")
    with pytest.raises(predictor.ModelNotFoundError):
        predictor.load_model()
    response = client.post("/api/moves/predict", json={"fen": chess.STARTING_FEN})
    assert response.status_code == 503
    assert client.get("/api/moves/model-info").status_code == 503


def test_corrupt_model_file_gives_clear_error(monkeypatch, tmp_path):
    bad = tmp_path / "move_model.joblib"
    bad.write_bytes(b"this is not a pickle")
    monkeypatch.setattr(predictor, "MODEL_FILE", bad)
    with pytest.raises(predictor.ModelLoadError):
        predictor.load_model()
    response = client.post("/api/moves/predict", json={"fen": chess.STARTING_FEN})
    assert response.status_code == 503
    assert "Could not load" in response.json()["detail"]


def test_wrong_feature_size_is_rejected(monkeypatch, tmp_path, trained):
    path = tmp_path / "move_model.joblib"
    joblib.dump({"model": trained["model"], "feature_size": 100}, path)
    monkeypatch.setattr(predictor, "MODEL_FILE", path)
    with pytest.raises(predictor.ModelLoadError, match="feature size"):
        predictor.load_model()


def test_bare_estimator_artifact_is_accepted(monkeypatch, tmp_path, trained):
    path = tmp_path / "move_model.joblib"
    joblib.dump(trained["model"], path)
    monkeypatch.setattr(predictor, "MODEL_FILE", path)
    assert isinstance(predictor.load_model(), SGDClassifier)


def test_loading_never_modifies_the_model_file(real_artifact):
    before = real_artifact["path"].read_bytes()
    predictor.load_model()
    predictor.predict_moves(chess.STARTING_FEN)
    assert real_artifact["path"].read_bytes() == before


@pytest.mark.skipif(not REAL_MODEL_FILE.exists(),
                    reason="models/krith_700/move_model.joblib is not present here")
def test_your_actual_krith_700_model_loads_and_plays_legal_moves():
    info = predictor.get_model_info()
    assert info["estimator"] == "SGDClassifier"
    board = chess.Board()
    for fen in (board.fen(), FREE_QUEEN_FEN):
        result = predictor.predict_moves(fen, top_k=5)
        assert result
        b = chess.Board(fen)
        assert all(chess.Move.from_uci(p["uci"]) in b.legal_moves for p in result)


FREE_QUEEN_FEN = "4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1"
