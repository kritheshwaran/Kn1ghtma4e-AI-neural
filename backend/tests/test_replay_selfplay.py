"""Opponent replay (Phase 5) and self-play (Phase 6)."""

import random

import chess
import pytest

from app.ai.policies import RankerPolicy
from app.evaluation import replay, self_play
from app.training import dataset


@pytest.fixture(scope="module")
def games(world):
    return dataset.load_games(world.positions_file)


@pytest.fixture(scope="module")
def test_game_ids(world):
    return sorted({world.positions[i].game_id for i in world.test_idx})


class Oracle:
    """Test-only policy that KNOWS a game's real moves (to verify replay mechanics)."""
    name = "oracle"
    metadata = {}

    def __init__(self, records):
        self.by_fen = {r["fen"]: chess.Move.from_uci(r["move_uci"]) for r in records if r["is_user_move"]}

    def probabilities(self, board):
        move = self.by_fen.get(board.fen())
        return {move: 1.0} if move else {}


class Spy:
    name = "spy"
    metadata = {}

    def __init__(self, inner):
        self.inner, self.seen = inner, []

    def probabilities(self, board):
        self.seen.append((board.fen(), len(board.move_stack)))
        return self.inner.probabilities(board)


# ---- replay ---------------------------------------------------------------------------

def test_a_perfect_imitator_reproduces_the_whole_game(games, test_game_ids):
    records = games[test_game_ids[0]]
    result = replay.replay_game(Oracle(records), records)
    assert result["fully_reproduced"] is True
    assert result["first_divergence_ply"] is None
    assert result["matched_before_divergence"] == result["user_moves_total"] > 5


def test_replay_follows_the_models_move_not_the_real_one_after_divergence(games, test_game_ids):
    records = games[test_game_ids[0]]
    first_user = next(r for r in records if r["is_user_move"])
    oracle = Oracle(records)

    class Contrarian:
        name, metadata = "contrarian", {}
        def probabilities(self, board):
            real = oracle.probabilities(board)
            if real:
                other = next(m for m in sorted(board.legal_moves, key=lambda m: m.uci()) if m not in real)
                return {other: 1.0}
            return {sorted(board.legal_moves, key=lambda m: m.uci())[0]: 1.0}

    spy = Spy(Contrarian())
    result = replay.replay_game(spy, records)
    assert result["first_divergence_ply"] == first_user["ply"]
    assert result["matched_before_divergence"] == 0
    assert result["fully_reproduced"] is False
    # The board the model sees after the first reply contains ITS move, not the real one.
    real_after = chess.Board(first_user["fen"])
    real_after.push(chess.Move.from_uci(first_user["move_uci"]))
    assert all(fen != real_after.fen() for fen, _ in spy.seen[1:])


def test_the_model_never_receives_history_or_the_target_move(games, test_game_ids):
    records = games[test_game_ids[0]]
    spy = Spy(Oracle(records))
    replay.replay_game(spy, records)
    assert spy.seen, "model was never asked"
    assert all(stack_len == 0 for _, stack_len in spy.seen)       # copy without move stack


def test_game_ends_explicitly_when_the_model_has_no_learned_move(games, test_game_ids):
    class Silent:
        name, metadata = "silent", {}
        def probabilities(self, board):
            return {}
    result = replay.replay_game(Silent(), games[test_game_ids[0]])
    assert result["end_reason"] == "no_learned_legal_move"
    assert result["compared_on_script"] == 0


def test_replay_reports_aggregate_fields_and_caveat(world, games, test_game_ids):
    policy = RankerPolicy(world.ranker_file)
    agg, results = replay.run(policy, policy.name, str(world.positions_file), 42, 0.2)
    assert agg["games"] == len(test_game_ids) == len(results)
    assert {r["game_id"] for r in results} == set(test_game_ids)          # held-out games only
    assert 0 <= agg["on_script_agreement"] <= 1
    assert agg["games_diverged"] + agg["games_fully_reproduced"] <= agg["games"]
    text = replay.format_report(agg, results, policy.name)
    assert "NOT a measure of style match" in text and "First divergence per game" in text


def test_replay_refuses_a_model_trained_on_held_out_games(world, monkeypatch):
    policy = RankerPolicy(world.ranker_file)
    monkeypatch.setattr(policy, "metadata", {"refit_all": True})
    with pytest.raises(SystemExit):
        replay.run(policy, policy.name, str(world.positions_file), 42, 0.2)


# ---- self-play ---------------------------------------------------------------------------

def test_self_play_plays_only_legal_moves_and_terminates(world):
    policy = RankerPolicy(world.ranker_file)
    game = self_play.play_game(policy, policy, random.Random(3), max_plies=80)
    board = chess.Board()
    for _, move in game["moves"]:
        assert move in board.legal_moves
        board.push(move)
    assert game["plies"] <= 80 and game["termination"]


def test_self_play_is_reproducible_with_a_seed(world):
    policy = RankerPolicy(world.ranker_file)
    a = self_play.play_game(policy, policy, random.Random(5), 60)["uci"]
    b = self_play.play_game(policy, policy, random.Random(5), 60)["uci"]
    c = self_play.play_game(policy, policy, random.Random(6), 60)["uci"]
    assert a == b and a != c


def test_self_play_counts_random_fallbacks_instead_of_hiding_them():
    class Silent:
        name = "silent"
        def probabilities(self, board):
            return {}
    game = self_play.play_game(Silent(), Silent(), random.Random(0), max_plies=20)
    assert game["fallbacks"] == game["plies"] > 0
    assert self_play.summarize([game])["fallback_rate"] == 1.0


def test_style_profile_counts_are_correct_on_a_scripted_game():
    board, seq = chess.Board(), []
    for san in ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Bxc6", "dxc6", "O-O", "Bg4"]:
        move = board.parse_san(san)
        seq.append((board.copy(stack=False), move))
        board.push(move)
    white = self_play.side_profile([seq[0::2]])
    assert white["own_moves_per_game"] == 5
    assert white["capture_rate"] == pytest.approx(1 / 5)          # Bxc6
    assert white["castled_game_share"] == 1.0 and white["mean_castle_move_number"] == 5
    assert white["minors_developed_by_move_8"] == 2               # Nf3, Bb5
    assert white["first_move_as_white"] == {"e4": 1}
    assert white["pawn_move_share"] == pytest.approx(1 / 5)


def test_historical_profile_uses_only_the_users_moves(world):
    seqs = self_play.historical_sequences(world.positions_file)
    users_moves = sum(len(s) for s in seqs)
    assert users_moves == len(world.positions)
    profile = self_play.side_profile(seqs)
    assert 0 < profile["capture_rate"] < 1 and profile["games"] == len(seqs)


def test_comparison_text_warns_that_self_play_is_not_proof(world):
    policy = RankerPolicy(world.ranker_file)
    games = [self_play.play_game(policy, policy, random.Random(i), 40) for i in range(3)]
    text = self_play.format_comparison(
        self_play.summarize(games),
        self_play.side_profile(self_play.historical_sequences(world.positions_file)))
    assert "do not by" in text and "held-out evaluation" in text
