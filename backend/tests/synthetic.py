"""Synthetic "player" used to test the imitation pipeline.

NOT real data and never used for any claim about the user's playing style. The
synthetic player has a known, reckless, feature-based style (loves captures even
into defended squares, develops minor pieces early, castles, avoids early queen
moves). It lets tests check that the pipeline can learn a style, including
"bad" moves, and that the evaluation can tell a better model from a worse one.
"""

import json
import random
from pathlib import Path

import chess
import chess.pgn
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import SGDClassifier

from app.ai.perspective import move_to_white_perspective, to_white_perspective
from app.training import dataset, pgn_parser, train_model

USER = "style_tester"


def _centrality(sq):
    return 4.0 - (abs(chess.square_file(sq) - 3.5) + abs(chess.square_rank(sq) - 3.5))


def style_choice(board: chess.Board, rng: random.Random) -> chess.Move:
    best, best_score = None, -1e9
    for move in board.legal_moves:
        piece = board.piece_at(move.from_square)
        score = 0.0
        if board.is_capture(move):
            score += 2.5                      # captures regardless of safety
        if board.gives_check(move):
            score += 1.0
        score += 0.35 * _centrality(move.to_square)
        home = (chess.B1, chess.G1, chess.C1, chess.F1) if board.turn == chess.WHITE else \
               (chess.B8, chess.G8, chess.C8, chess.F8)
        if piece.piece_type in (chess.KNIGHT, chess.BISHOP) and move.from_square in home \
                and board.fullmove_number <= 8:
            score += 1.5
        if board.is_castling(move):
            score += 2.0
        if piece.piece_type == chess.QUEEN and board.fullmove_number <= 6:
            score -= 1.5
        score += rng.gauss(0, 0.5)
        if score > best_score:
            best, best_score = move, score
    return best


def make_game(rng: random.Random, user_white: bool, max_plies=120):
    board = chess.Board()
    game = chess.pgn.Game()
    game.headers["White"] = USER if user_white else "opponent"
    game.headers["Black"] = "opponent" if user_white else USER
    node = game
    while not board.is_game_over() and board.ply() < max_plies:
        user_turn = (board.turn == chess.WHITE) == user_white
        move = style_choice(board, rng) if user_turn else rng.choice(list(board.legal_moves))
        node = node.add_variation(move)
        board.push(move)
    game.headers["Result"] = board.result(claim_draw=True)
    return game


def write_pgn(path: Path, n_games=120, seed=0) -> Path:
    rng = random.Random(seed)
    with open(path, "w", encoding="utf-8") as handle:
        for i in range(n_games):
            print(make_game(rng, user_white=(i % 2 == 0)), file=handle, end="\n\n")
    return path


def parse_to_jsonl(tmp_dir: Path, monkeypatch=None, n_games=120, seed=0) -> Path:
    """Run the real pgn_parser on a synthetic PGN; returns the positions file."""
    pgn = write_pgn(tmp_dir / f"{USER}.pgn", n_games, seed)
    out = tmp_dir / "processed"
    attrs = dict(USERNAME=USER, PGN_FILE=pgn, OUTPUT_DIR=out,
                 POSITIONS_FILE=out / f"{USER}_positions.jsonl",
                 GAMES_FILE=out / f"{USER}_games.jsonl")
    old = {k: getattr(pgn_parser, k) for k in attrs}
    for k, v in attrs.items():
        setattr(pgn_parser, k, v)
    try:
        pgn_parser.parse_to_files() if hasattr(pgn_parser, "parse_to_files") else pgn_parser.parse_pgn()
    finally:
        for k, v in old.items():
            setattr(pgn_parser, k, v)
    return attrs["POSITIONS_FILE"]


def train_original_style_classifier(train_positions):
    """Same recipe as app/training/train_model.py, on the given positions."""
    X, y = [], []
    for p in train_positions:
        board = to_white_perspective(p.board)
        X.append(train_model.fen_to_features(board.fen()))
        y.append(move_to_white_perspective(p.move, p.color).uci())
    model = SGDClassifier(loss="log_loss", alpha=0.0001, max_iter=1000, tol=0.001,
                          random_state=42, n_jobs=1)
    model.fit(csr_matrix(np.asarray(X, dtype=np.uint8)), np.asarray(y))
    return model
