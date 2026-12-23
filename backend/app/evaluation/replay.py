"""Opponent replay (Phase 5).

    python -m app.evaluation.replay
    python -m app.evaluation.replay --model ranker --json ..\\data\\processed\\replay_report.json

For each HELD-OUT game: start from the initial position, play the opponent's real
moves, and ask Krith 700 for your reply. The model's own move (never your real
one) is played, and the replay continues from there.

The model receives a copy of the current board plus (for history-aware models) the moves
already played IN THE REPLAY - never the move you actually played next.
Your actual move is used solely to compare, after the model has answered.

HOW TO READ THE RESULTS
Until the first divergence the replay is in exactly the historical position, so
those comparisons are clean imitation tests. After the first divergence the
board differs from the real game, the opponent's recorded moves were a reply to
a different position, and agreement with your recorded move is partly
coincidence. Post-divergence numbers are therefore reported separately and must
not be read as "style match". If a recorded opponent move is illegal in the
replayed position, or the model has no learned legal move, that game ends there
and the reason is recorded.
"""

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import chess

from app.ai.history import history_from_plies
from app.ai.phase import game_phase
from app.ai.policies import ClassifierPolicy, RankerPolicy, top_move
from app.evaluation.imitation import DEFAULT_CLASSIFIER, DEFAULT_RANKER, check_no_leak
from app.training import dataset


def replay_game(policy, records) -> dict:
    user_color = chess.WHITE if records[0]["user_color"] == "white" else chess.BLACK
    board = chess.Board()
    plies = []  # (fen before, uci) of moves ACTUALLY played in this replay
    diverged_ply = None
    end_reason = "completed"
    on_script = []   # (phase, agree) before the first divergence
    after = []       # (phase, agree) after it
    user_moves_total = sum(1 for r in records if r["is_user_move"])

    for rec in records:
        actual = chess.Move.from_uci(rec["move_uci"])
        if board.turn == user_color:
            phase = game_phase(board)
            # history = moves already played in THIS replay (never the target move)
            hist = history_from_plies(plies[-2:], board.turn) if plies else None
            predicted = top_move(policy, board.copy(stack=False), hist)
            if predicted is None:
                end_reason = "no_learned_legal_move"
                break
            agree = predicted == actual
            (after if diverged_ply is not None else on_script).append((phase, agree))
            if not agree and diverged_ply is None:
                diverged_ply = rec["ply"]
            plies.append((board.fen(), predicted.uci()))
            board.push(predicted)
        else:
            if actual not in board.legal_moves:
                end_reason = "opponent_move_illegal_after_divergence"
                break
            plies.append((board.fen(), actual.uci()))
            board.push(actual)
        if board.is_game_over():
            end_reason = "game_over_in_replay"
            break

    return {
        "game_id": records[0]["game_id"],
        "user_color": records[0]["user_color"],
        "user_moves_total": user_moves_total,
        "matched_before_divergence": sum(1 for _, a in on_script if a),
        "compared_on_script": len(on_script),
        "compared_after_divergence": len(after),
        "agree_after_divergence": sum(1 for _, a in after if a),
        "first_divergence_ply": diverged_ply,
        "first_divergence_phase": None if diverged_ply is None else on_script[-1][0],
        "fully_reproduced": diverged_ply is None and end_reason in ("completed", "game_over_in_replay")
                            and len(on_script) == user_moves_total,
        "end_reason": end_reason,
        "on_script": on_script,
        "after": after,
    }


def aggregate(results) -> dict:
    n = len(results)
    on = [x for r in results for x in r["on_script"]]
    af = [x for r in results for x in r["after"]]
    by_phase = defaultdict(lambda: [0, 0])
    for phase, agree in on:
        by_phase[phase][0] += 1
        by_phase[phase][1] += int(agree)
    first_div = [r["first_divergence_ply"] for r in results if r["first_divergence_ply"] is not None]
    div_phase = Counter(r["first_divergence_phase"] for r in results if r["first_divergence_phase"])
    run_lengths = [r["matched_before_divergence"] for r in results]
    return {
        "games": n,
        "user_moves": sum(r["user_moves_total"] for r in results),
        "on_script_comparisons": len(on),
        "on_script_agreement": (sum(a for _, a in on) / len(on)) if on else None,
        "on_script_agreement_by_phase": {
            k: {"comparisons": v[0], "agreement": v[1] / v[0]} for k, v in sorted(by_phase.items())},
        "after_divergence_comparisons": len(af),
        "after_divergence_agreement": (sum(a for _, a in af) / len(af)) if af else None,
        "games_fully_reproduced": sum(r["fully_reproduced"] for r in results),
        "games_diverged": len(first_div),
        "mean_moves_matched_before_first_divergence": statistics.mean(run_lengths) if run_lengths else None,
        "median_first_divergence_ply": statistics.median(first_div) if first_div else None,
        "first_divergence_by_phase": dict(div_phase),
        "end_reasons": dict(Counter(r["end_reason"] for r in results)),
    }


def format_report(agg: dict, per_game, name: str) -> str:
    def pct(x):
        return "n/a" if x is None else f"{x * 100:.1f}%"
    lines = ["", "=" * 72, f"OPPONENT REPLAY - {name}", "=" * 72,
             f"Held-out games replayed: {agg['games']} ({agg['user_moves']} of your moves)",
             f"Clean comparisons (still on the real game): {agg['on_script_comparisons']} -> "
             f"agreement {pct(agg['on_script_agreement'])}"]
    for phase, v in agg["on_script_agreement_by_phase"].items():
        lines.append(f"    {phase:11s} {v['comparisons']:5d} comparisons, agreement {pct(v['agreement'])}")
    lines += [f"Games reproduced move for move: {agg['games_fully_reproduced']} / {agg['games']}",
              f"Games that diverged: {agg['games_diverged']}; median first divergence at ply "
              f"{agg['median_first_divergence_ply']}; mean of your moves matched before it: "
              f"{agg['mean_moves_matched_before_first_divergence']:.2f}"
              if agg['mean_moves_matched_before_first_divergence'] is not None else "No games replayed.",
              f"First divergence by phase: {agg['first_divergence_by_phase']}",
              f"Game ends: {agg['end_reasons']}",
              f"After divergence: {agg['after_divergence_comparisons']} comparisons, agreement "
              f"{pct(agg['after_divergence_agreement'])}",
              "  CAUTION: after a divergence the position differs from your real game, so this number",
              "  is NOT a measure of style match. Use the clean comparisons above.",
              "", "First divergence per game (game_id: ply, phase):"]
    for r in per_game[:40]:
        lines.append(f"  {r['game_id']}: {r['first_divergence_ply']} {r['first_divergence_phase'] or ''}"
                     f"{'  (reproduced fully)' if r['fully_reproduced'] else ''}")
    if len(per_game) > 40:
        lines.append(f"  ... {len(per_game) - 40} more in the JSON report")
    return "\n".join(lines)


def run(policy, name, positions_path, seed, test_size, limit=0, split_file=None):
    positions, _ = dataset.load_user_positions(positions_path)
    if split_file:
        from app.training import splits as splits_mod
        test_games = sorted(splits_mod.load_split(split_file)["games"]["test"])
    else:
        _, test_idx = dataset.split_by_game(positions, test_size, seed)
        test_games = sorted({positions[i].game_id for i in test_idx})
    problem = check_no_leak(policy, test_games)
    if problem:
        raise SystemExit(f"Refusing to replay: model {problem}.")
    games = dataset.load_games(positions_path)
    if limit:
        test_games = test_games[:limit]
    results = [replay_game(policy, games[g]) for g in test_games if games[g][0].get("user_color")]
    return aggregate(results), results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model", choices=["classifier", "ranker"], default="classifier")
    p.add_argument("--split-file", default=None, help="70/15/15 split JSON; replays its TEST games")
    p.add_argument("--model-file", default=None)
    p.add_argument("--positions", default=str(dataset.DEFAULT_POSITIONS_FILE))
    p.add_argument("--seed", type=int, default=dataset.SPLIT_SEED)
    p.add_argument("--test-size", type=float, default=dataset.SPLIT_TEST_SIZE)
    p.add_argument("--limit", type=int, default=0, help="Replay only the first N held-out games")
    p.add_argument("--json", default=None)
    args = p.parse_args(argv)
    if args.model == "ranker":
        policy = RankerPolicy(args.model_file or DEFAULT_RANKER)
    else:
        policy = ClassifierPolicy(args.model_file or DEFAULT_CLASSIFIER)
    agg, results = run(policy, policy.name, args.positions, args.seed, args.test_size, args.limit, args.split_file)
    print(format_report(agg, results, policy.name))
    if args.json:
        slim = [{k: v for k, v in r.items() if k not in ("on_script", "after")} for r in results]
        Path(args.json).write_text(json.dumps({"aggregate": agg, "games": slim}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
