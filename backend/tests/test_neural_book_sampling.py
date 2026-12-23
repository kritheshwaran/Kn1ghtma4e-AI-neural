"""Neural pretrain/fine-tune pipeline, Lichess streaming filter, opening book and sampling.
Synthetic data only. Neural tests are skipped when PyTorch is not installed."""

import io
import json
import random
from argparse import Namespace

import chess
import numpy as np
import pytest

from app.ai import predictor
from app.ai.opening_book import BookPolicy, OpeningBook, blend
from app.neural import encoding as enc
from app.neural import lichess
from app.training import dataset, splits

PGN = """[Event "Rated Blitz game"]
[White "a"]
[Black "b"]
[WhiteElo "1600"]
[BlackElo "1650"]
[TimeControl "600+0"]
[Termination "Normal"]

1. e4 { [%clk 0:10:00] } e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6 1-0

[Event "Rated Bullet game"]
[WhiteElo "1600"]
[BlackElo "1650"]
[TimeControl "60+0"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6 1-0

[Event "Rated Blitz game"]
[WhiteElo "2400"]
[BlackElo "2300"]
[TimeControl "600+0"]

1. d4 d5 2. c4 e6 3. Nc3 Nf6 4. Bg5 Be7 5. e3 O-O 6. Nf3 h6 7. Bh4 b6 1/2-1/2

[Event "Rated Blitz game"]
[Variant "Chess960"]
[WhiteElo "1600"]
[BlackElo "1650"]
[TimeControl "600+0"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6 1-0
"""


# ------------------------------------------------------------------ encoding -----------------
def test_start_position_planes_and_black_normalisation():
    packed, idx = enc.encode_position(chess.Board(), chess.Move.from_uci("e2e4"))
    x = enc.unpack_planes(packed[None])[0]
    assert x[0, 1].tolist() == [1.0] * 8 and x[6, 6].tolist() == [1.0] * 8      # own pawns rank 2, enemy rank 7
    assert x[12:16].sum() == 4 * 64 and x[17].sum() == 64 and x[16].sum() == 0   # castling rights, ones plane
    black = chess.Board(); black.push_uci("e2e4")
    packed_b, idx_b = enc.encode_position(black, chess.Move.from_uci("e7e5"))
    assert idx_b == idx                                                            # mirrored = same as White's e2e4
    assert not np.array_equal(packed_b, packed)                                    # but the position differs (e4 played)


def test_move_indices_are_unique_and_round_trip_over_many_positions(world):
    for pos in world.positions[:300:3]:
        from app.ai.perspective import to_white_perspective
        norm = to_white_perspective(pos.board)
        mapping = enc.legal_index_map(norm)
        assert len(mapping) == norm.legal_moves.count()                            # no collisions
        for idx, mv in mapping.items():
            assert 0 <= idx < enc.POLICY_SIZE and enc.index_to_move(idx, norm) == mv


def test_underpromotions_get_distinct_indices():
    b = chess.Board("8/P7/8/8/8/8/8/k6K w - - 0 1")
    got = {m.uci(): enc.move_to_index(m) for m in b.legal_moves if m.from_square == chess.A7}
    assert len({got[k] for k in ("a7a8q", "a7a8n", "a7a8b", "a7a8r")}) == 4
    assert got["a7a8q"] < 4096 <= min(got["a7a8n"], got["a7a8b"], got["a7a8r"])


# ------------------------------------------------------------------ lichess filter ----------
def test_lichess_stream_keeps_only_matching_games():
    ex = list(lichess.iter_examples(io.StringIO(PGN), 1500, 1800, ["600+0"]))
    assert len(ex) == 14                      # only game 1 (bullet, 2400-rated and Chess960 games are dropped)
    assert all(0 <= m < enc.POLICY_SIZE for _, m in ex)
    assert len(list(lichess.iter_examples(io.StringIO(PGN), 1500, 1800, ["600+0"], skip_first_plies=4))) == 10


def test_lichess_build_writes_shards(tmp_path):
    src = tmp_path / "g.pgn"
    src.write_text(PGN)
    meta = lichess.build(str(src), tmp_path / "out", 1500, 1800, ["600+0"], 1000, log=lambda *a: None)
    assert meta["positions"] == 14 and (tmp_path / "out" / "shard_0000.npz").exists()


# ------------------------------------------------------------------ opening book ------------
def test_book_blend_follows_your_habit_and_stays_legal(world):
    train = [world.positions[i] for i in world.train_idx]
    book = OpeningBook(train, max_fullmove=10)
    first = next(p for p in train if p.board.fullmove_number <= 10)
    hits = book.lookup(first.board)
    assert hits and first.move in hits and set(hits) <= set(first.board.legal_moves)
    uniform = {m: 1 / first.board.legal_moves.count() for m in first.board.legal_moves}
    out, hit = blend(first.board, uniform, book, k=0.01)
    assert hit and sum(out.values()) == pytest.approx(1.0) and set(out) == set(first.board.legal_moves)
    assert max(out, key=out.get) in hits
    late = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4")
    late.fullmove_number = 30
    assert book.lookup(late) == {}                                                  # beyond the book: base model alone


def test_book_json_round_trip_and_policy(world):
    train = [world.positions[i] for i in world.train_idx]
    book = OpeningBook(train)
    again = OpeningBook.from_json(json.loads(json.dumps(book.to_json(3.0))))
    pos = next(p for p in train if p.board.fullmove_number <= 3)
    assert again.lookup(pos.board) == book.lookup(pos.board) and again.k == 3.0

    class Flat:
        name = "flat"
        def probabilities(self, board):
            n = board.legal_moves.count()
            return {m: 1 / n for m in board.legal_moves}
    probs = BookPolicy(Flat(), again).probabilities(pos.board)
    assert sum(probs.values()) == pytest.approx(1.0)


def test_book_never_includes_test_games(world, tmp_path):
    split = splits.build_split(world.positions)
    split_file = tmp_path / "s.json"
    split_file.write_text(json.dumps(split))
    from app.ai import opening_book
    out = tmp_path / "book.json"
    assert opening_book.main(["--positions", str(world.positions_file), "--split-file", str(split_file),
                              "--include-validation", "--out", str(out)]) == 0
    with pytest.raises(SystemExit):                                                 # refuses to overwrite
        opening_book.main(["--positions", str(world.positions_file), "--split-file", str(split_file), "--out", str(out)])
    n_book = sum(sum(c.values()) for c in json.loads(out.read_text())["table"].values())
    idx = splits.indices_for(world.positions, split)
    allowed = sum(world.positions[i].board.fullmove_number <= 10 for i in idx["train"] + idx["validation"])
    everything = sum(p.board.fullmove_number <= 10 for p in world.positions)
    assert n_book == allowed < everything


# ------------------------------------------------------------------ sampling ----------------
@pytest.fixture
def fixed_probs(monkeypatch):
    def fake(board, engine, history=None):
        legal = list(board.legal_moves)
        probs = {m: 0.0 for m in legal}
        probs[legal[0]], probs[legal[1]], probs[legal[2]] = 0.7, 0.2, 0.1
        return probs, "model"
    monkeypatch.setattr(predictor, "engine_probabilities", fake)
    return fake


def test_default_is_deterministic_top_move_and_sampling_is_opt_in(fixed_probs):
    fen = chess.STARTING_FEN
    first = [predictor.predict_moves_detailed(fen, 3).predictions[0]["uci"] for _ in range(5)]
    assert len(set(first)) == 1
    r = predictor.predict_moves_detailed(fen, 3)
    assert "sampled" not in r.flags


def test_sampling_draws_from_the_distribution_and_flags_it(fixed_probs):
    fen, rng = chess.STARTING_FEN, random.Random(0)
    counts = {}
    for _ in range(2000):
        r = predictor.predict_moves_detailed(fen, 3, sample=True, rng=rng)
        assert "sampled" in r.flags and r.predictions[0]["uci"] in {m.uci() for m in chess.Board().legal_moves}
        counts[r.predictions[0]["uci"]] = counts.get(r.predictions[0]["uci"], 0) + 1
    legal = list(chess.Board().legal_moves)
    share = [counts.get(m.uci(), 0) / 2000 for m in legal[:3]]
    assert share == pytest.approx([0.7, 0.2, 0.1], abs=0.04) and sum(share) == pytest.approx(1.0)
    cold = {predictor.predict_moves_detailed(fen, 3, sample=True, temperature=0.1, rng=random.Random(i)).predictions[0]["uci"]
            for i in range(50)}
    assert cold == {legal[0].uci()}                                                  # low temperature ~ always the top move


def test_api_sampling_fields_and_validation(fixed_probs):
    from fastapi.testclient import TestClient
    from app.main import app
    c = TestClient(app)
    ok = c.post("/api/moves/predict", json={"fen": chess.STARTING_FEN, "sample": True, "temperature": 1.5}).json()
    assert "sampled" in ok["flags"] and ok["tactics_applied"] is False
    assert c.post("/api/moves/predict", json={"fen": chess.STARTING_FEN, "temperature": 9}).status_code == 422


def test_neural_engine_missing_file_is_a_clear_503(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from app.main import app
    monkeypatch.setenv("KRITH_700_ENGINE", "neural")
    monkeypatch.setenv("KRITH_700_NEURAL_FILE", str(tmp_path / "nope.pt"))
    r = TestClient(app).post("/api/moves/predict", json={"fen": chess.STARTING_FEN})
    assert r.status_code == 503 and "not found" in r.json()["detail"].lower()
