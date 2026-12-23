"""Before/after comparison of Krith 700 with and without the tactical layer.

Run from the backend/ folder (read-only: the model file is never modified):

    python -m app.ai.compare
    python -m app.ai.compare --pgn ..\\data\\raw\\krithesh_007.pgn --username krithesh_007 --limit 2000

Part 1 plays a fixed set of tactical positions and shows the raw model move next
to the final move.

Part 2 (needs --pgn) samples positions from YOUR games and reports:
  * how often the tactical layer changed the model's top move, and
  * how often each version matched the move you actually played (a style check:
    the tactical layer should change few moves, not rewrite your style).
"""

import argparse
import random
import sys
from pathlib import Path

import chess
import chess.pgn

from app.ai import predictor, tactics

SUITE = [
    ("Free queen (white)", "4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1"),
    ("Free knight (white)", "4k3/8/8/n7/8/8/8/R3K3 w - - 0 1"),
    ("Queen attacked, poisoned captures", "8/4k3/3b4/4p3/3Q4/8/8/4K3 w - - 0 1"),
    ("Mate in one (back rank)", "6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1"),
    ("Defend against Qxf7# (black)",
     "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 3"),
    ("Free queen (black)", chess.Board("4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1").mirror().fen()),
    ("Start position", chess.STARTING_FEN),
]


def _top(fen, use_tactics):
    result = predictor.predict_moves(fen, top_k=1, use_tactics=use_tactics)
    return result[0] if result else None


def _fmt(entry):
    if entry is None:
        return "(no prediction)"
    return f"{entry['san']} ({entry['probability'] * 100:.0f}%)"


def run_suite():
    print("\n=== Part 1: tactical positions ===")
    print(f"{'Position':38} {'Raw model':20} {'With tactics':20} Note")
    for name, fen in SUITE:
        raw, final = _top(fen, False), _top(fen, True)
        note = ""
        if raw is None:
            note = "model had no legal prediction -> tactical fallback"
        elif final and raw["uci"] != final["uci"]:
            note = "changed by tactics"
        print(f"{name:38} {_fmt(raw):20} {_fmt(final):20} {note}")


def sample_user_positions(pgn_path, username, limit, seed):
    positions = []
    with open(pgn_path, "r", encoding="utf-8", errors="replace") as handle:
        while True:
            game = chess.pgn.read_game(handle)
            if game is None:
                break
            white = game.headers.get("White", "").strip().lower()
            black = game.headers.get("Black", "").strip().lower()
            if username.lower() not in (white, black):
                continue
            color = chess.WHITE if white == username.lower() else chess.BLACK
            board = game.board()
            for move in game.mainline_moves():
                if board.turn == color:
                    positions.append((board.fen(), move.uci()))
                board.push(move)
    random.Random(seed).shuffle(positions)
    return positions[:limit]


def run_games(pgn_path, username, limit):
    positions = sample_user_positions(pgn_path, username, limit, seed=7)
    print(f"\n=== Part 2: {len(positions)} positions from your games ===")
    if not positions:
        print("No positions found. Check --pgn and --username.")
        return

    changed = raw_match = final_match = raw_none = 0
    blunders_avoided = 0
    for fen, played in positions:
        raw, final = _top(fen, False), _top(fen, True)
        if raw is None:
            raw_none += 1
        else:
            raw_match += raw["uci"] == played
            if final and final["uci"] != raw["uci"]:
                changed += 1
                if "model_top_move_rejected_as_tactical_error" in predictor.predict_moves_detailed(
                    fen, 1
                ).flags:
                    blunders_avoided += 1
        final_match += bool(final and final["uci"] == played)

    n = len(positions)
    print(f"Raw model had no legal prediction:      {raw_none} ({raw_none / n:.1%}) -> tactical fallback used")
    print(f"Tactics changed the model's top move:   {changed} ({changed / n:.1%})")
    print(f"  of which: model top move was a tactical error: {blunders_avoided}")
    print(f"Matches the move you played, raw model: {raw_match / n:.1%}")
    print(f"Matches the move you played, with tactics: {final_match / n:.1%}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--model", help="Path to a .joblib model (default: models/krith_700/move_model.joblib)")
    parser.add_argument("--pgn", help="PGN file of your games for Part 2")
    parser.add_argument("--username", default="krithesh_007")
    parser.add_argument("--limit", type=int, default=1000)
    args = parser.parse_args(argv)

    if args.model:
        predictor.MODEL_FILE = Path(args.model)
        predictor.clear_model_cache()

    try:
        info = predictor.get_model_info()
    except (predictor.ModelNotFoundError, predictor.ModelLoadError) as exc:
        print(f"Cannot run: {exc}")
        return 1

    print(f"Model: {info['estimator']} with {info['classes']} move classes "
          f"(scikit-learn {info['runtime_scikit_learn']})")
    run_suite()
    if args.pgn:
        run_games(args.pgn, args.username, args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
