"""Ranker, held-out imitation evaluation and training safety."""

import argparse

import chess
import numpy as np
import pytest

from app.ai import move_features as mf
from app.ai.perspective import mirror_move, move_to_white_perspective
from app.ai.phase import game_phase
from app.ai.policies import ClassifierPolicy, RankerPolicy
from app.ai.ranker import RankerLoadError, load_ranker_file
from app.evaluation import imitation
from app.training import dataset, train_ranker


@pytest.fixture(scope="module")
def policies(world):
    return {
        "classifier (original)": ClassifierPolicy(world.classifier_file),
        "ranker (experimental)": RankerPolicy(world.ranker_file),
    }


@pytest.fixture(scope="module")
def test_positions(world):
    return [world.positions[i] for i in world.test_idx]


@pytest.fixture(scope="module")
def report(world, policies, test_positions):
    train_pos = [world.positions[i] for i in world.train_idx]
    return imitation.evaluate(policies, test_positions, imitation.move_frequencies(train_pos))


# ---- ranker behaviour -----------------------------------------------------------------

def test_ranker_scores_every_legal_move_and_only_legal_moves(policies, test_positions):
    ranker = policies["ranker (experimental)"]
    for pos in test_positions[:60]:
        board = pos.board
        probs = ranker.probabilities(board)
        assert set(probs) == set(board.legal_moves)
        assert sum(probs.values()) == pytest.approx(1.0)
        assert all(p > 0 for p in probs.values())


def test_ranker_black_prediction_is_the_exact_mirror_of_white(policies, world):
    ranker = policies["ranker (experimental)"]
    checked = 0
    for pos in [world.positions[i] for i in world.test_idx if world.positions[i].color == chess.WHITE][:40]:
        white = pos.board
        black = white.mirror()
        pw, pb = ranker.probabilities(white), ranker.probabilities(black)
        assert {mirror_move(m): p for m, p in pw.items()} == pytest.approx(pb)
        checked += 1
    assert checked == 40


def test_ranker_can_rank_a_move_never_seen_in_training(world, policies, test_positions):
    train_pos = [world.positions[i] for i in world.train_idx]
    freq = imitation.move_frequencies(train_pos)
    unseen = [p for p in test_positions
              if freq.get(move_to_white_perspective(p.move, p.color).uci(), 0) == 0]
    assert unseen, "need at least one held-out move absent from training"
    pos = unseen[0]
    assert pos.move in policies["ranker (experimental)"].probabilities(pos.board)
    assert pos.move not in policies["classifier (original)"].probabilities(pos.board)


def test_ranker_features_are_well_formed():
    board = chess.Board("r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 0 8")
    moves, rows = mf.position_candidates(board)
    assert len(moves) == len(list(board.legal_moves))
    for row in rows:
        assert len(set(row)) == len(row) and 0 <= min(row) and max(row) < mf.FEATURE_SIZE


def test_phase_definition():
    assert game_phase(chess.Board()) == "opening"
    assert game_phase(chess.Board("8/5k2/8/8/8/8/5K2/R7 w - - 0 40")) == "endgame"
    assert game_phase(chess.Board("r2q1rk1/pp3ppp/2n1bn2/2bp4/3P4/2N1BN2/PP2BPPP/R2Q1RK1 w - - 0 14")) == "middlegame"


def test_ranker_rejects_an_artifact_with_the_wrong_feature_size(tmp_path, world):
    import joblib
    art = joblib.load(world.ranker_file)
    art["feature_size"] = 123
    bad = tmp_path / "bad.joblib"
    joblib.dump(art, bad)
    with pytest.raises(RankerLoadError, match="features"):
        load_ranker_file(bad)
    with pytest.raises(FileNotFoundError):
        load_ranker_file(tmp_path / "missing.joblib")


# ---- training safety ----------------------------------------------------------------------

def test_every_position_is_a_training_example_nothing_is_dropped(world):
    matrix = train_ranker.CandidateMatrix(world.positions[:200])
    assert matrix.n_positions == 200 and int(matrix.y.sum()) == 200


def test_training_metadata_records_split_calibration_and_versions(world):
    meta = world.ranker_metadata
    assert meta["version"] == "ranker_v1" and meta["feature_size"] == mf.FEATURE_SIZE
    assert meta["temperature"] > 0 and meta["alpha"] in train_ranker.ALPHAS
    assert meta["split"]["train_games"] + meta["split"]["test_games"] == len({p.game_id for p in world.positions})
    train_games = set(meta["trained_game_ids"])
    test_games = {world.positions[i].game_id for i in world.test_idx}
    assert not (train_games & test_games)


def test_training_refuses_to_overwrite_an_existing_model(world, capsys):
    out = world.ranker_file.parent
    rc = train_ranker.main(["--positions", str(world.positions_file), "--out-dir", str(out)])
    assert rc == 1 and "Refusing to overwrite" in capsys.readouterr().out


def test_default_experiment_directory_is_separate_from_the_original_model():
    assert train_ranker.EXPERIMENTS_DIR.name == "experiments"
    assert train_ranker.EXPERIMENTS_DIR.parent.name == "krith_700"


# ---- held-out evaluation ----------------------------------------------------------------------

def test_both_models_are_scored_on_exactly_the_same_positions(report, test_positions):
    sizes = {name: r["overall"]["positions"] for name, r in report["policies"].items()}
    assert set(sizes.values()) == {len(test_positions)}


def test_breakdowns_add_up_to_the_overall_totals(report):
    for r in report["policies"].values():
        total = r["overall"]["positions"]
        for key in ("phase", "colour", "move_frequency"):
            assert sum(v["positions"] for v in r["by"][key].values()) == total
        assert sum(c["positions"] for c in r["confidence"]) <= total


def test_report_contains_every_required_measurement(report):
    o = report["policies"]["ranker (experimental)"]
    for key in ("coverage", "top1", "top1_when_covered", "top3", "mean_nll"):
        assert key in o["overall"]
    assert set(o["by"]["phase"]) <= {"opening", "middlegame", "endgame"}
    assert set(o["by"]["colour"]) == {"white", "black"}
    assert set(o["by"]["move_frequency"]) <= {"common", "rare", "unseen_in_training"}
    assert len(o["confidence"]) == 5


def test_classifier_cannot_predict_moves_unseen_in_training(report):
    unseen = report["policies"]["classifier (original)"]["by"]["move_frequency"].get("unseen_in_training")
    assert unseen and unseen["positions"] > 0 and unseen["top1"] == 0.0


def test_evaluation_detects_the_better_imitator_on_synthetic_data(report):
    clf = report["policies"]["classifier (original)"]["overall"]
    rnk = report["policies"]["ranker (experimental)"]["overall"]
    assert rnk["top1"] > clf["top1"] and rnk["mean_nll"] < clf["mean_nll"]
    assert rnk["coverage"] == 1.0
    pc = report["paired_comparison"]
    assert pc["candidate_clearly_better"] is True and pc["sign_test_p_value"] < 0.05
    assert pc["only_candidate_correct"] > pc["only_baseline_correct"]


def test_text_report_renders_and_states_the_verdict(world, report):
    report["dataset"] = dict(dataset.split_summary(world.positions, world.train_idx, world.test_idx),
                             seed=42, test_size=0.2)
    text = imitation.format_report(report)
    assert "held-out" in text and "VERDICT" in text


def test_a_model_that_saw_the_held_out_games_is_refused(world):
    class Leaky:
        metadata = {"trained_game_ids": [world.positions[world.test_idx[0]].game_id]}
    class RefitAll:
        metadata = {"refit_all": True}
    test_games = {world.positions[i].game_id for i in world.test_idx}
    assert "overlap" in imitation.check_no_leak(Leaky(), test_games)
    assert "ALL games" in imitation.check_no_leak(RefitAll(), test_games)
    assert imitation.check_no_leak(RankerPolicy(world.ranker_file), test_games) is None


def test_sign_test_is_sensible():
    assert imitation.sign_test_p(0, 0) == 1.0
    assert imitation.sign_test_p(5, 5) == pytest.approx(1.0)
    assert imitation.sign_test_p(2, 40) < 0.001


def test_full_evaluation_run_from_files(world, capsys):
    args = argparse.Namespace(positions=str(world.positions_file), classifier=str(world.classifier_file),
                              ranker=str(world.ranker_file), seed=42, test_size=0.2, limit=0)
    report = imitation.run(args)
    assert report["dataset"]["test_games"] > 0 and report["dataset"]["classifier_classes"] > 10
    assert 0 < report["dataset"]["classifier_ceiling"] < 1
    assert set(report["policies"]) == {"classifier (original)", "ranker (experimental)"}
