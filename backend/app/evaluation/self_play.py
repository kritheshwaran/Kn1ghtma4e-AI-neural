"""Self-play experiment (Phase 6).

    python -m app.evaluation.self_play --games 100
    python -m app.evaluation.self_play --model ranker --games 100 --json ..\\data\\processed\\selfplay.json

Two copies of the same personal model play each other, sampling moves from the
model's probabilities (greedy play would repeat one game forever). This is a
SUPPLEMENTARY behavioural experiment. It is not proof that the model imitates
you: self-play drifts into positions you never played. The report therefore
prints your own historical games' profile next to it, and the proof of imitation
remains `python -m app.evaluation.imitation`.

Positions where the model has no learned legal move are played at random and
counted (`fallback_rate`) so they are never hidden.
"""

import argparse
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

import chess

from app.ai.phase import game_phase
from app.ai.policies import ClassifierPolicy, RankerPolicy
from app.evaluation.imitation import DEFAULT_CLASSIFIER, DEFAULT_RANKER
from app.training import dataset

HOME_MINORS = {
    chess.WHITE: {chess.B1, chess.G1, chess.C1, chess.F1},
    chess.BLACK: {chess.B8, chess.G8, chess.C8, chess.F8},
}


def choose_move(policy, board, rng, history=None):
    """Sample from the model; returns (move, used_fallback)."""
    from app.ai.policies import probabilities_with_history
    probs = {m: p for m, p in probabilities_with_history(policy, board, history).items() if p > 0}
    if not probs:
        return rng.choice(sorted(board.legal_moves, key=lambda m: m.uci())), True
    moves = sorted(probs, key=lambda m: m.uci())
    return rng.choices(moves, weights=[probs[m] for m in moves], k=1)[0], False


def play_game(white, black, rng, max_plies=300) -> dict:
    board = chess.Board()
    played = []  # (board_before, move)
    plies = []
    fallbacks = 0
    while len(played) < max_plies:
        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            break
        policy = white if board.turn == chess.WHITE else black
        from app.ai.history import history_from_plies
        hist = history_from_plies(plies[-2:], board.turn) if plies else None
        move, fb = choose_move(policy, board, rng, hist)
        fallbacks += fb
        plies.append((board.fen(), move.uci()))
        played.append((board.copy(stack=False), move))
        board.push(move)
    outcome = board.outcome(claim_draw=True)
    return {
        "plies": len(played),
        "moves": played,
        "uci": [m.uci() for _, m in played],
        "termination": outcome.termination.name.lower() if outcome else "max_plies",
        "result": outcome.result() if outcome else "*",
        "fallbacks": fallbacks,
    }


def side_profile(sequences) -> dict:
    """Style statistics for one side's moves. `sequences` = list of games, each a
    list of (board_before, move) for that side only. Used for BOTH self-play and
    your real games so the two can be compared like for like."""
    n_games = len(sequences)
    moves = captures = checks = castles = pawn = king = promos = shuffles = 0
    piece_counts = Counter()
    castle_moves, dev_counts = [], []
    queen_early = endgame_games = 0
    first_moves = Counter()
    for seq in sequences:
        if not seq:
            continue
        side = seq[0][0].turn
        developed, castled, reached_end = set(), False, False
        prev = None
        for i, (board, move) in enumerate(seq, start=1):
            piece = board.piece_at(move.from_square)
            moves += 1
            piece_counts[chess.piece_name(piece.piece_type)] += 1
            captures += board.is_capture(move)
            checks += board.gives_check(move)
            promos += bool(move.promotion)
            pawn += piece.piece_type == chess.PAWN
            king += piece.piece_type == chess.KING
            if board.is_castling(move):
                castles += 1
                if not castled:
                    castle_moves.append(i)
                castled = True
            if i <= 8:
                if piece.piece_type in (chess.KNIGHT, chess.BISHOP) and move.from_square in HOME_MINORS[side]:
                    developed.add(move.from_square)
            if prev and move.from_square == prev.to_square and move.to_square == prev.from_square:
                shuffles += 1
            prev = move
            if game_phase(board) == "endgame":
                reached_end = True
        endgame_games += reached_end
        dev_counts.append(len(developed))
        queen_early += any(
            b.piece_at(m.from_square).piece_type == chess.QUEEN for b, m in seq[:8]
        )
        if side == chess.WHITE:
            first_moves[seq[0][0].san(seq[0][1])] += 1
    m = max(moves, 1)
    g = max(n_games, 1)
    return {
        "games": n_games,
        "own_moves_per_game": moves / g,
        "capture_rate": captures / m,
        "check_rate": checks / m,
        "pawn_move_share": pawn / m,
        "king_move_share": king / m,
        "promotions_per_game": promos / g,
        "shuffle_back_rate": shuffles / m,
        "castled_game_share": len(castle_moves) / g,
        "mean_castle_move_number": statistics.mean(castle_moves) if castle_moves else None,
        "minors_developed_by_move_8": statistics.mean(dev_counts) if dev_counts else 0.0,
        "queen_moved_by_move_8_share": queen_early / g,
        "reached_endgame_share": endgame_games / g,
        "piece_move_share": {k: v / m for k, v in sorted(piece_counts.items())},
        "first_move_as_white": dict(first_moves.most_common(5)),
    }


def historical_sequences(positions_path, game_ids=None):
    """Your own moves from your real games, as side sequences."""
    games = dataset.load_games(positions_path)
    seqs = []
    for gid, records in games.items():
        if game_ids is not None and gid not in game_ids:
            continue
        if not records[0].get("user_color"):
            continue
        seqs.append([(chess.Board(r["fen"]), chess.Move.from_uci(r["move_uci"]))
                     for r in records if r["is_user_move"]])
    return seqs


def summarize(games) -> dict:
    seqs = []
    for g in games:
        for parity in (0, 1):
            seqs.append(g["moves"][parity::2])
    n = max(len(games), 1)
    plies = [g["plies"] for g in games]
    openings = Counter(" ".join(g["uci"][:4]) for g in games)
    return {
        "games": len(games),
        "mean_game_length_plies": statistics.mean(plies) if plies else None,
        "median_game_length_plies": statistics.median(plies) if plies else None,
        "terminations": dict(Counter(g["termination"] for g in games)),
        "results": dict(Counter(g["result"] for g in games)),
        "fallback_rate": sum(g["fallbacks"] for g in games) / max(sum(plies), 1),
        "distinct_games_share": len({tuple(g["uci"]) for g in games}) / n,
        "most_common_first_4_plies": openings.most_common(5),
        "profile": side_profile(seqs),
    }


def format_comparison(selfplay: dict, hist: dict) -> str:
    sp, hp = selfplay["profile"], hist
    def f(x):
        return "n/a" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))
    rows = ["own moves per game", "capture_rate", "check_rate", "pawn_move_share", "king_move_share",
            "castled_game_share", "mean_castle_move_number", "minors_developed_by_move_8",
            "queen_moved_by_move_8_share", "shuffle_back_rate", "reached_endgame_share"]
    lines = ["", "=" * 72, "SELF-PLAY vs YOUR HISTORICAL GAMES (behavioural comparison only)", "=" * 72,
             f"Self-play games: {selfplay['games']}, mean length {f(selfplay['mean_game_length_plies'])} plies, "
             f"terminations {selfplay['terminations']}, results {selfplay['results']}",
             f"Model had no learned legal move (random fallback) in {selfplay['fallback_rate'] * 100:.2f}% of plies",
             f"Distinct games: {selfplay['distinct_games_share'] * 100:.0f}% | most common first 4 plies: "
             f"{selfplay['most_common_first_4_plies'][:3]}",
             f"{'metric':32s}{'self-play':>12s}{'your games':>12s}"]
    for key in rows:
        k = "own_moves_per_game" if key == "own moves per game" else key
        lines.append(f"{key:32s}{f(sp.get(k)):>12s}{f(hp.get(k)):>12s}")
    lines += ["", "Self-play drifts into positions you never played, so differences here do not by",
              "themselves show a style mismatch, and similarities do not prove imitation.",
              "The evidence for imitation is the held-out evaluation (app.evaluation.imitation)."]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model", choices=["classifier", "ranker"], default="classifier")
    p.add_argument("--model-file", default=None)
    p.add_argument("--games", type=int, default=50)
    p.add_argument("--max-plies", type=int, default=300)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--positions", default=str(dataset.DEFAULT_POSITIONS_FILE))
    p.add_argument("--json", default=None)
    args = p.parse_args(argv)
    policy = (RankerPolicy(args.model_file or DEFAULT_RANKER) if args.model == "ranker"
              else ClassifierPolicy(args.model_file or DEFAULT_CLASSIFIER))
    rng = random.Random(args.seed)
    games = [play_game(policy, policy, rng, args.max_plies) for _ in range(args.games)]
    summary = summarize(games)
    hist = side_profile(historical_sequences(args.positions)) if Path(args.positions).exists() else None
    print(format_comparison(summary, hist) if hist else json.dumps(summary, indent=2, default=str))
    if args.json:
        Path(args.json).write_text(json.dumps({"self_play": summary, "historical": hist}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
