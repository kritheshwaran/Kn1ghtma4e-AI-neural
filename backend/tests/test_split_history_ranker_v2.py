"""Tests for the real-data evaluation upgrade: 70/15/15 split, baselines, game history,
the softmax ranker (v2), the richer evaluator and the optional `moves` API field.
All data here is synthetic (tests/synthetic.py); real-data numbers come from the CLI tools."""

import json

import chess
import numpy as np
import pytest
from scipy.optimize import check_grad

from app.ai import move_features as mf
from app.ai.baselines import MostCommonMovePolicy, PositionLookupPolicy
from app.ai.history import history_from_moves, history_from_plies
from app.ai.perspective import to_white_perspective
from app.ai.policies import RankerPolicy
from app.ai.ranker import LinearScorer, Ranker, RankerLoadError, load_ranker_file
from app.evaluation import imitation
from app.training import dataset, splits, train_ranker_v2


# ---------------------------------------------------------------- split ----------------------
def test_split_is_game_level_disjoint_complete_and_reproducible(world):
    a = splits.build_split(world.positions, seed=5)
    b = splits.build_split(world.positions, seed=5)
    assert a["games"] == b["games"]
    g = {k: set(v) for k, v in a["games"].items()}
    assert not (g["train"] & g["validation"] or g["train"] & g["test"] or g["validation"] & g["test"])
    assert sum(len(v) for v in g.values()) == len({p.game_id for p in world.positions})
    assert sum(a["counts"]["positions"].values()) == len(world.positions)


def test_test_games_were_never_seen_by_the_original_model(world):
    """The original model trains on the seed-42 80%; the test games come only from the other 20%."""
    split = splits.build_split(world.positions)
    unseen = set(splits.original_unseen_games(world.positions))
    assert set(split["games"]["test"]) <= unseen
    assert split["original_model"]["test_games_seen_by_original_model"] == 0


def test_split_indices_cover_every_position(world):
    split = splits.build_split(world.positions)
    idx = splits.indices_for(world.positions, split)
    assert sorted(idx["train"] + idx["validation"] + idx["test"]) == list(range(len(world.positions)))


# ------------------------------------------------------------ baselines ----------------------
def test_baselines_return_only_legal_moves_that_sum_to_one(world):
    train = [world.positions[i] for i in world.train_idx]
    for policy in (MostCommonMovePolicy(train), PositionLookupPolicy(train)):
        for pos in [world.positions[i] for i in world.test_idx[:40]]:
            probs = policy.probabilities(pos.board)
            assert set(probs) <= set(pos.board.legal_moves)
            if probs:
                assert sum(probs.values()) == pytest.approx(1.0)


def test_position_memory_repeats_what_was_played_in_training_including_black(world):
    train = [world.positions[i] for i in world.train_idx]
    memory = PositionLookupPolicy(train)
    for colour in (chess.WHITE, chess.BLACK):
        pos = next(p for p in train if p.color == colour)
        probs = memory.probabilities(pos.board)
        assert pos.move in probs  # exact position seen in training -> the move played there is offered


# --------------------------------------------------------------- history ---------------------
def test_history_squares_are_normalised_for_black():
    moves = ["e2e4", "d7d5", "e4d5"]
    board = chess.Board()
    for m in moves:
        board.push_uci(m)
    h = history_from_moves(board.fen(), moves)
    assert (h.opp_from, h.opp_to) == (chess.E4 ^ 56, chess.D5 ^ 56)      # mirrored: Black to move
    assert (h.own_from, h.own_to) == (chess.D7 ^ 56, chess.D5 ^ 56)
    assert h.opp_captured == chess.PAWN - 1 and h.opp_piece == 0


def test_history_is_ignored_when_moves_do_not_reach_the_position():
    board = chess.Board()
    board.push_uci("e2e4")
    assert history_from_moves(board.fen(), ["d2d4"]) is None
    assert history_from_moves(board.fen(), ["e2e5"]) is None            # illegal
    assert history_from_moves("not a fen", ["e2e4"]) is None
    assert history_from_plies([], chess.WHITE) is None


def test_history_features_only_appear_when_history_is_given():
    moves = ["e2e4", "d7d5", "e4d5"]
    board = chess.Board()
    for m in moves:
        board.push_uci(m)
    norm = to_white_perspective(board)
    plain_moves, plain_rows = mf.position_candidates(norm)
    assert max(max(r) for r in plain_rows) < mf.FEATURE_SIZE                 # identical to v1 space
    h = history_from_moves(board.fen(), moves)
    hist_moves, hist_rows = mf.position_candidates(norm, h)
    assert max(max(r) for r in hist_rows) < mf.FEATURE_SIZE_V2
    recapture = [m for m in hist_moves if norm.is_capture(m) and m.to_square == h.opp_to]
    assert recapture, "Qxd5 / Nf6xd5-style recapture must exist"
    for m, row in zip(hist_moves, hist_rows):
        has = (mf.OFFSET["h_flag"] + 1) in row
        assert has == (m in recapture)


def test_a_history_aware_ranker_uses_history_and_a_v1_ranker_ignores_it():
    moves = ["e2e4", "d7d5", "e4d5"]
    board = chess.Board()
    for m in moves:
        board.push_uci(m)
    h = history_from_moves(board.fen(), moves)
    w = np.zeros(mf.FEATURE_SIZE_V2)
    w[mf.OFFSET["h_flag"] + 1] = 10.0                                     # "recapture" is loved
    aware = Ranker(LinearScorer(w), 1.0, {"uses_history": True})
    p_hist = aware.probabilities(board, h)
    top = max(p_hist, key=p_hist.get)
    assert board.is_capture(top) and top.to_square == chess.D5
    p_none = aware.probabilities(board)                                   # no history -> no signal
    assert max(p_none.values()) == pytest.approx(min(p_none.values()))    # all-equal scores
    v1 = Ranker(LinearScorer(np.zeros(mf.FEATURE_SIZE)), 1.0, {})
    assert v1.probabilities(board, h) == v1.probabilities(board)          # history ignored


def test_ranker_loader_checks_feature_size_for_both_versions(tmp_path):
    import joblib
    good = tmp_path / "good.joblib"
    joblib.dump({"model": LinearScorer(np.zeros(mf.FEATURE_SIZE_V2)), "feature_size": mf.FEATURE_SIZE_V2,
                 "uses_history": True, "temperature": 1.0}, good)
    assert load_ranker_file(good).uses_history is True
    bad = tmp_path / "bad.joblib"
    joblib.dump({"model": LinearScorer(np.zeros(5)), "feature_size": mf.FEATURE_SIZE,
                 "uses_history": True, "temperature": 1.0}, bad)
    with pytest.raises(RankerLoadError):
        load_ranker_file(bad)


# ------------------------------------------------------- softmax trainer ---------------------
def test_softmax_gradient_matches_numeric_gradient(world):
    games = dataset.load_games(world.positions_file)
    hist = dataset.build_histories(world.positions[:30], games)
    data = train_ranker_v2.SoftmaxData(world.positions[:30], hist, True)
    rng = np.random.RandomState(0)
    # restrict to the touched features so the numeric check is fast
    touched = np.unique(data.X.indices)
    w0 = np.zeros(data.width)
    w0[touched] = rng.normal(scale=0.1, size=len(touched))
    f = lambda w: data.objective(w, 1e-3)[0]
    g = lambda w: data.objective(w, 1e-3)[1]
    sub = touched[:40]
    num = []
    for j in sub:
        e = np.zeros(data.width); e[j] = 1e-6
        num.append((f(w0 + e) - f(w0 - e)) / 2e-6)
    assert np.allclose(num, g(w0)[sub], atol=1e-5)


def test_history_is_built_from_earlier_plies_only(world):
    games = dataset.load_games(world.positions_file)
    hist = dataset.build_histories(world.positions, games)
    checked = 0
    for pos in world.positions:
        h = hist[(pos.game_id, pos.ply)]
        if pos.ply == 1:
            assert h is None                                                   # nothing before the first move
            continue
        prev = next(r for r in games[pos.game_id] if r["ply"] == pos.ply - 1)
        m = chess.Move.from_uci(prev["move_uci"])
        if pos.color == chess.BLACK:
            m = chess.Move(m.from_square ^ 56, m.to_square ^ 56, m.promotion)
        assert (h.opp_from, h.opp_to) == (m.from_square, m.to_square)
        checked += 1
    assert checked > 50


def test_v2_training_end_to_end_saves_a_loadable_leak_free_model(world, tmp_path, monkeypatch):
    monkeypatch.setattr(train_ranker_v2, "EXPERIMENTS", tmp_path)
    monkeypatch.setattr(train_ranker_v2, "LAMBDAS", (1e-3,))
    monkeypatch.setattr(train_ranker_v2, "MAX_ITER", 12)
    split = splits.build_split(world.positions)
    split_file = tmp_path / "split.json"
    split_file.write_text(json.dumps(split))
    argv = ["--positions", str(world.positions_file), "--split-file", str(split_file), "--name", "v2"]
    assert train_ranker_v2.main(argv) == 0
    assert train_ranker_v2.main(argv) == 1                                     # refuses to overwrite
    policy = RankerPolicy(tmp_path / "v2" / "model.joblib")
    assert policy.uses_history and policy.metadata["version"] == "ranker_v2"
    assert not set(policy.metadata["trained_game_ids"]) & set(split["games"]["test"])
    assert not set(policy.metadata["trained_game_ids"]) & set(split["games"]["validation"])
    pos = world.positions[5]
    probs = policy.probabilities(pos.board)
    assert set(probs) == set(pos.board.legal_moves) and sum(probs.values()) == pytest.approx(1.0)

    # final refit: train + validation, still never the test games
    cfg = tmp_path / "v2" / "config.json"
    assert train_ranker_v2.main(argv[:-1] + ["v2_final", "--refit-trainval", str(cfg)]) == 0
    final = RankerPolicy(tmp_path / "v2_final" / "model.joblib")
    ids = set(final.metadata["trained_game_ids"])
    assert ids == set(split["games"]["train"]) | set(split["games"]["validation"])
    assert not ids & set(split["games"]["test"])
    assert imitation.check_no_leak(final, split["games"]["test"]) is None


# ------------------------------------------------------------- evaluator ---------------------
def test_evaluator_reports_top5_move_types_per_game_and_examples(world):
    train = [world.positions[i] for i in world.train_idx]
    test = [world.positions[i] for i in world.test_idx][:300]
    policies = {"classifier (original)": __import__("app.ai.policies", fromlist=["x"]).ClassifierPolicy(world.classifier_file),
                "most common": MostCommonMovePolicy(train)}
    report = imitation.evaluate(policies, test, imitation.move_frequencies(train))
    for r in report["policies"].values():
        o = r["overall"]
        assert o["top1"] <= o["top3"] <= o["top5"] <= 1.0
        assert 0.0 <= o["fallback_frequency"] <= 1.0
        assert {"capture", "quiet"} <= set(r["by"]["move_type"])
        pg = r["per_game"]
        lo, hi = pg["top1_95ci_by_game_bootstrap"]
        assert lo <= o["top1"] + 1e-9 and o["top1"] - 1e-9 <= hi + 0.05 and lo <= hi
        assert sum(d["positions"] for d in pg["games_detail"].values()) == len(test)
        ex = r["examples"]["wrong"] + r["examples"]["correct_confident"]
        assert all(chess.Board(e["fen"]).is_valid() and e["predicted"] for e in ex)
    cmp_ = report["paired_vs_reference"]["comparisons"]["most common"]
    assert "promotable" in cmp_ and cmp_["top1_difference_95ci_by_game_bootstrap"][0] <= cmp_["top1_difference_95ci_by_game_bootstrap"][1]


def test_a_model_that_is_not_better_is_not_called_promotable(world):
    test = [world.positions[i] for i in world.test_idx][:200]
    clf = __import__("app.ai.policies", fromlist=["x"]).ClassifierPolicy(world.classifier_file)
    report = imitation.evaluate({"a": clf, "b": clf}, test, imitation.move_frequencies([]), reference="a")
    assert report["paired_vs_reference"]["comparisons"]["b"]["promotable"] is False


def test_replay_gives_history_aware_models_only_moves_already_played(world):
    from app.evaluation.replay import replay_game
    games = dataset.load_games(world.positions_file)
    gid = sorted(games)[0]
    records = games[gid]
    seen = []

    class Spy:
        uses_history = True
        def probabilities(self, board, history=None):
            seen.append((board.fen(), history))
            probs = {m: 0.0 for m in board.legal_moves}
            first = sorted(board.legal_moves, key=lambda m: m.uci())[0]
            probs[first] = 1.0
            return probs

    replay_game(Spy(), records)
    assert seen and seen[0][1] is None                                       # first own move: no history yet
    if len(seen) > 1:
        fen, h = seen[1]
        board = chess.Board(fen)
        assert h is not None and board.piece_at(chess.square_mirror(h.opp_to) if board.turn == chess.BLACK else h.opp_to)
