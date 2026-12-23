"""Dataset correctness, user-move extraction, perspective and move encoding."""

import json

import chess
import numpy as np
import pytest
from sklearn.model_selection import GroupShuffleSplit

from app.ai.perspective import (
    mirror_move, move_from_white_perspective, move_to_white_perspective, to_white_perspective,
)
from app.training import dataset, train_model


# ---- White / Black perspective and move encoding -----------------------------------

def test_mirror_move_is_its_own_inverse_and_keeps_promotion():
    move = chess.Move.from_uci("e2e1q")
    assert mirror_move(move).uci() == "e7e8q"
    assert mirror_move(mirror_move(move)) == move


def test_black_to_move_is_presented_as_white():
    board = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    normal = to_white_perspective(board)
    assert normal.turn == chess.WHITE
    # Black's pawn on e7 becomes a White pawn on e2.
    assert normal.piece_at(chess.E2) == chess.Piece(chess.PAWN, chess.WHITE)
    assert to_white_perspective(chess.Board()).fen() == chess.Board().fen()


def test_every_legal_black_move_round_trips_through_normalisation():
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 2 3")
    normal = to_white_perspective(board)
    for move in board.legal_moves:
        to_w = move_to_white_perspective(move, chess.BLACK)
        assert to_w in normal.legal_moves, move
        assert move_from_white_perspective(to_w, chess.BLACK) == move
    assert {move_to_white_perspective(m, chess.BLACK) for m in board.legal_moves} == set(normal.legal_moves)


def test_features_of_a_black_position_equal_features_of_its_white_mirror():
    white = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    black = white.mirror()
    assert black.turn == chess.BLACK
    assert np.array_equal(
        train_model.fen_to_features(to_white_perspective(black).fen()),
        train_model.fen_to_features(white.fen()),
    )


# ---- Dataset built by the REAL pgn_parser from synthetic games ----------------------

def test_loader_keeps_exactly_the_users_moves(world):
    lines = [json.loads(l) for l in open(world.positions_file, encoding="utf-8")]
    user_records = [r for r in lines if r["is_user_move"]]
    assert len(world.positions) == len(user_records) > 1000
    assert world.stats.invalid_records == 0
    assert world.stats.opponent_records == len(lines) - len(user_records)
    assert all(r["user_color"] in ("white", "black") for r in user_records)


def test_every_user_position_is_the_users_turn_and_the_move_is_legal(world):
    for p in world.positions:
        board = p.board
        assert board.turn == p.color
        assert p.move in board.legal_moves
    colours = {p.color for p in world.positions}
    assert colours == {chess.WHITE, chess.BLACK}


def test_blunders_and_sacrifices_are_not_filtered_out(world):
    """Captures into a defended square lose material; the player does it often.
    All of those moves must still be in the dataset."""
    risky = 0
    for p in world.positions:
        board = p.board
        if board.is_capture(p.move):
            after = board.copy()
            after.push(p.move)
            if after.is_attacked_by(not p.color, p.move.to_square) and not after.is_attacked_by(p.color, p.move.to_square):
                risky += 1
    assert risky > 0, "synthetic player should make some hanging captures"
    lines = [json.loads(l) for l in open(world.positions_file, encoding="utf-8")]
    assert len(world.positions) == sum(1 for r in lines if r["is_user_move"])


def test_corrupt_records_are_counted_not_loaded(tmp_path):
    good = {"game_id": 1, "ply": 1, "is_user_move": True, "user_color": "white",
            "fen": chess.STARTING_FEN, "move_uci": "e2e4", "move_san": "e4"}
    wrong_colour = dict(good, ply=2, user_color="black")
    illegal = dict(good, ply=3, move_uci="e2e5")
    opponent = dict(good, ply=4, is_user_move=False)
    path = tmp_path / "p.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in (good, wrong_colour, illegal, opponent)) + "\n")
    positions, stats = dataset.load_user_positions(path)
    assert len(positions) == 1
    assert stats.invalid_records == 2 and stats.opponent_records == 1


def test_missing_positions_file_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        dataset.load_user_positions(tmp_path / "nope.jsonl")


# ---- Game-level split ----------------------------------------------------------------

def test_split_never_shares_a_game_between_train_and_test(world):
    train_games = {world.positions[i].game_id for i in world.train_idx}
    test_games = {world.positions[i].game_id for i in world.test_idx}
    assert train_games and test_games and not (train_games & test_games)
    assert len(world.train_idx) + len(world.test_idx) == len(world.positions)


def test_split_matches_the_original_training_script_recipe(world):
    groups = np.asarray([p.game_id for p in world.positions])
    expected_train, expected_test = next(
        GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42).split(
            np.zeros(len(groups)), groups=groups))
    assert world.train_idx == expected_train.tolist()
    assert world.test_idx == expected_test.tolist()


def test_split_is_reproducible_and_reports_exact_counts(world):
    again = dataset.split_by_game(world.positions)
    assert again == (world.train_idx, world.test_idx)
    summary = dataset.split_summary(world.positions, *again)
    assert summary["train_positions"] == len(world.train_idx)
    assert summary["test_positions"] == len(world.test_idx)
    assert summary["test_white_positions"] + summary["test_black_positions"] == summary["test_positions"]


def test_single_game_cannot_be_split():
    one = [dataset.UserPosition(1, 1, chess.STARTING_FEN, "e2e4", "e4", chess.WHITE)] * 3
    with pytest.raises(ValueError):
        dataset.split_by_game(one)


def test_opening_keys_use_the_first_plies_of_each_game(world):
    games = dataset.load_games(world.positions_file)
    keys = dataset.opening_keys(games, plies=2)
    some_id = next(iter(games))
    assert keys[some_id] == " ".join(r["move_san"] for r in games[some_id][:2])
