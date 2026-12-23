"""Unit tests for the tactical layer (app.ai.tactics). No ML model involved."""

import chess
import pytest

from app.ai import tactics

FREE_QUEEN = "4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1"  # Qd1 can take an undefended queen
FREE_KNIGHT = "4k3/8/8/n7/8/8/8/R3K3 w - - 0 1"  # Ra1 can take an undefended knight
QUEEN_ATTACKED = "8/4k3/3b4/4p3/3Q4/8/8/4K3 w - - 0 1"  # Qd4 attacked by e5; Qxe5/Qxd6 are poisoned
BACK_RANK = "6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1"  # Ra8#
SCHOLAR = "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 3"  # Qxf7# threat


def assess(fen, uci):
    board = chess.Board(fen)
    return tactics.assess_move(board, chess.Move.from_uci(uci))


def test_free_queen_capture_wins_nine():
    assert assess(FREE_QUEEN, "d1d5").delta == pytest.approx(9.0)


def test_free_minor_piece_capture_wins_three():
    assert assess(FREE_KNIGHT, "a1a5").delta == pytest.approx(3.0)


def test_unsafe_queen_capture_is_a_net_loss():
    # Qxe5+ Bxe5 : wins a pawn, loses the queen
    assert assess(QUEEN_ATTACKED, "d4e5").delta == pytest.approx(-8.0)
    # Qxd6+ Kxd6 : wins a bishop, loses the queen
    assert assess(QUEEN_ATTACKED, "d4d6").delta == pytest.approx(-6.0)


def test_defended_piece_is_not_called_hanging():
    # Black pawn e5 is defended by the bishop, so capturing it with the queen
    # is not a win; the queen itself IS hanging to the e5 pawn.
    board = chess.Board(QUEEN_ATTACKED)
    hanging_white = {h["square"] for h in tactics.find_hanging_pieces(board, chess.WHITE)}
    hanging_black = {h["square"] for h in tactics.find_hanging_pieces(board, chess.BLACK)}
    assert "d4" in hanging_white
    assert "e5" not in hanging_black
    assert "d6" not in hanging_black


def test_hanging_piece_detection_finds_undefended_queen():
    board = chess.Board(FREE_QUEEN)
    assert [h["square"] for h in tactics.find_hanging_pieces(board, chess.BLACK)] == ["d5"]
    assert tactics.find_free_captures(board)[0]["uci"] == "d1d5"


def test_checkmate_is_recognised():
    result = assess(BACK_RANK, "a1a8")
    assert result.is_checkmate and result.delta == tactics.MATE_SCORE


def test_move_that_allows_mate_in_one_is_flagged():
    allows = assess(SCHOLAR, "g8e7")  # leaves f7 to Qxf7#
    assert allows.allows_mate_in_one
    assert allows.delta == -tactics.MATE_SCORE
    # ...Nf6 does NOT stop Qxf7# (the bishop on c4 supports the queen); Nh6, Qe7, g6 do.
    assert assess(SCHOLAR, "g8f6").allows_mate_in_one
    for defence in ("g8h6", "d8e7", "g7g6"):
        assert not assess(SCHOLAR, defence).allows_mate_in_one, defence


def test_check_is_detected():
    assert assess(FREE_QUEEN, "d1a4").gives_check
    assert assess(FREE_QUEEN, "d1e2").gives_check
    assert not assess(FREE_QUEEN, "e1e2").gives_check


def test_stalemate_is_scored_as_a_draw_not_a_win():
    fen = "7k/8/6Q1/8/8/8/8/K7 w - - 0 1"  # Qg6-f7 stalemates black king h8
    result = assess(fen, "g6f7")
    assert result.is_draw
    assert result.delta == pytest.approx(-9.0)  # a draw throws away a queen of advantage


def test_assessment_does_not_mutate_the_board():
    board = chess.Board(FREE_QUEEN)
    before = board.fen()
    tactics.assess_all_moves(board)
    tactics.find_hanging_pieces(board, chess.WHITE)
    tactics.find_free_captures(board)
    assert board.fen() == before


def test_en_passant_and_promotion_do_not_crash():
    ep = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
    assert tactics.assess_move(ep, chess.Move.from_uci("e5d6")).delta == pytest.approx(1.0)
    promo = chess.Board("8/P7/8/8/8/8/k6K/8 w - - 0 1")
    queen = tactics.assess_move(promo, chess.Move.from_uci("a7a8q")).delta
    knight = tactics.assess_move(promo, chess.Move.from_uci("a7a8n")).delta
    assert queen > knight
