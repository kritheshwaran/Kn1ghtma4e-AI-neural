"""Held-out imitation evaluation (Phase 4).

    python -m app.evaluation.imitation
    python -m app.evaluation.imitation --json ..\\data\\processed\\imitation_report.json

Question answered: on games the model never trained on, how often does it pick
the move you actually played?

Rules enforced here:
* Game-level split only (same split as the original training script).
* Every model is scored on exactly the same held-out positions.
* A model whose recorded training games overlap the held-out games is REFUSED.
* Positions with no learned legal move count as misses (coverage is reported).
"""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import chess
import joblib

from app.ai.baselines import MostCommonMovePolicy, PositionLookupPolicy
from app.ai.perspective import move_to_white_perspective
from app.ai.phase import game_phase
from app.ai.policies import ClassifierPolicy, RankerPolicy
from app.training import dataset

COMMON_MIN_TRAIN_COUNT = 20
NLL_FLOOR = 1e-6
CONF_BUCKETS = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0001)]
DEFAULT_CLASSIFIER = dataset.PROJECT_ROOT / "models" / "krith_700" / "move_model.joblib"
DEFAULT_RANKER = (dataset.PROJECT_ROOT / "models" / "krith_700" / "experiments"
                  / "ranker_v1" / "model.joblib")


class Tally:
    def __init__(self):
        self.n = self.covered = self.top1 = self.top3 = self.top5 = 0
        self.prob_sum = self.nll_sum = 0.0

    def add(self, covered, hit1, hit3, prob_actual, hit5=0):
        self.n += 1
        self.covered += covered
        self.top1 += hit1
        self.top3 += hit3
        self.top5 += hit5
        self.prob_sum += prob_actual
        self.nll_sum += -math.log(max(prob_actual, NLL_FLOOR))

    def summary(self) -> dict:
        n = max(self.n, 1)
        cov = max(self.covered, 1)
        return {
            "positions": self.n,
            "coverage": self.covered / n,
            "top1": self.top1 / n,
            "top1_when_covered": self.top1 / cov if self.covered else None,
            "top3": self.top3 / n,
            "top5": self.top5 / n,
            "fallback_frequency": 1 - self.covered / n,
            "mean_prob_of_actual_move": self.prob_sum / n,
            "mean_nll": self.nll_sum / n,
        }


def move_frequencies(train_positions) -> Counter:
    """How often each (White-perspective) move was played in the TRAINING games."""
    return Counter(
        move_to_white_perspective(p.move, p.color).uci() for p in train_positions
    )


def frequency_class(count: int) -> str:
    if count == 0:
        return "unseen_in_training"
    return "common" if count >= COMMON_MIN_TRAIN_COUNT else "rare"


def rank(probs: Dict[chess.Move, float]):
    return sorted(((m, p) for m, p in probs.items() if p > 0), key=lambda kv: (-kv[1], kv[0].uci()))


def sign_test_p(only_a: int, only_b: int) -> float:
    """Two-sided exact sign test on discordant pairs."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


MOVE_TYPE_NAMES = ("capture", "check_given", "promotion", "castling", "quiet",
                   "in_check_evasion")
N_BOOT = 2000
MAX_EXAMPLES = 6


def move_types(board: chess.Board, move: chess.Move):
    """Categories of the move actually played (a move can have several)."""
    kinds = []
    if board.is_capture(move):
        kinds.append("capture")
    if board.gives_check(move):
        kinds.append("check_given")
    if move.promotion:
        kinds.append("promotion")
    if board.is_castling(move):
        kinds.append("castling")
    if not kinds:
        kinds.append("quiet")
    if board.is_check():
        kinds.append("in_check_evasion")
    return kinds


def game_bootstrap(per_game_a, per_game_b=None, n_boot=N_BOOT, seed=7):
    """Cluster bootstrap over GAMES. per_game_*: {game_id: (positions, hits)}.
    Returns 95% CI of top-1 for A, or of (B - A) when B is given."""
    import numpy as np
    ids = sorted(per_game_a)
    n = np.array([per_game_a[g][0] for g in ids], dtype=float)
    ha = np.array([per_game_a[g][1] for g in ids], dtype=float)
    hb = np.array([per_game_b[g][1] for g in ids], dtype=float) if per_game_b else None
    rng = np.random.RandomState(seed)
    stats = []
    for _ in range(n_boot):
        pick = rng.randint(0, len(ids), len(ids))
        tot = n[pick].sum()
        va = ha[pick].sum() / tot
        stats.append((hb[pick].sum() / tot - va) if hb is not None else va)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return [float(lo), float(hi)]


def evaluate(policies: Dict[str, object], test_positions, freq: Counter,
             openings: Optional[Dict[int, str]] = None, min_group: int = 30,
             reference: Optional[str] = None, with_examples: bool = True,
             histories: Optional[dict] = None) -> dict:
    openings = openings or {}
    results = {}
    hits_by_policy = {}
    nll_by_policy = {}
    per_game_by_policy = {}
    for name, policy in policies.items():
        overall = Tally()
        groups: Dict[str, Dict[str, Tally]] = defaultdict(lambda: defaultdict(Tally))
        conf = [dict(n=0, hits=0, conf_sum=0.0) for _ in CONF_BUCKETS]
        hits, nlls = [], []
        per_game: Dict[int, list] = defaultdict(lambda: [0, 0])
        examples = {"correct_confident": [], "wrong": [], "rare_or_unseen_misses": [], "no_learned_move": []}
        for pos in test_positions:
            board = pos.board
            actual = pos.move
            if histories is not None and getattr(policy, "uses_history", False):
                probs = policy.probabilities(board, histories.get((pos.game_id, pos.ply)))
            else:
                probs = policy.probabilities(board)
            ranked = rank(probs)
            covered = bool(ranked)
            top_moves = [m for m, _ in ranked]
            hit1 = int(covered and top_moves[0] == actual)
            hit3 = int(covered and actual in top_moves[:3])
            hit5 = int(covered and actual in top_moves[:5])
            p_actual = float(probs.get(actual, 0.0))
            hits.append(hit1)
            nlls.append(-math.log(max(p_actual, NLL_FLOOR)))
            per_game[pos.game_id][0] += 1
            per_game[pos.game_id][1] += hit1

            fclass = frequency_class(freq.get(move_to_white_perspective(actual, pos.color).uci(), 0))
            keys = {
                "phase": game_phase(board),
                "colour": "white" if pos.color == chess.WHITE else "black",
                "move_frequency": fclass,
            }
            overall.add(covered, hit1, hit3, p_actual, hit5)
            for key, value in keys.items():
                groups[key][value].add(covered, hit1, hit3, p_actual, hit5)
            for kind in move_types(board, actual):
                groups["move_type"][kind].add(covered, hit1, hit3, p_actual, hit5)
            if keys["phase"] == "opening" and pos.game_id in openings:
                groups["opening_family"][openings[pos.game_id]].add(covered, hit1, hit3, p_actual, hit5)
            if covered:
                top_p = ranked[0][1]
                for bkt, (lo, hi) in zip(conf, CONF_BUCKETS):
                    if lo <= top_p < hi:
                        bkt["n"] += 1
                        bkt["hits"] += hit1
                        bkt["conf_sum"] += top_p
                        break

            if with_examples:
                rec = {
                    "game_id": pos.game_id, "ply": pos.ply, "fen": pos.fen,
                    "your_move": board.san(actual), "your_move_uci": actual.uci(),
                    "your_move_probability": round(p_actual, 4), "move_class": fclass,
                    "predicted": [{"san": board.san(m), "uci": m.uci(), "p": round(pp, 4)}
                                  for m, pp in ranked[:3]],
                }
                if not covered:
                    if len(examples["no_learned_move"]) < MAX_EXAMPLES:
                        examples["no_learned_move"].append(rec)
                elif hit1:
                    if ranked[0][1] >= 0.5 and len(examples["correct_confident"]) < MAX_EXAMPLES:
                        examples["correct_confident"].append(rec)
                else:
                    if len(examples["wrong"]) < MAX_EXAMPLES and ranked[0][1] >= 0.5:
                        examples["wrong"].append(rec)
                    if fclass != "common" and len(examples["rare_or_unseen_misses"]) < MAX_EXAMPLES:
                        examples["rare_or_unseen_misses"].append(rec)

        grouped = {}
        for key, sub in groups.items():
            items = {k: t.summary() for k, t in sub.items()}
            if key == "opening_family":
                items = {k: v for k, v in items.items() if v["positions"] >= min_group}
            grouped[key] = dict(sorted(items.items()))
        game_acc = [h / n for n, h in per_game.values()]
        import numpy as np
        results[name] = {
            "overall": overall.summary(),
            "by": grouped,
            "confidence": [
                {"range": f"{lo:.1f}-{min(hi, 1.0):.1f}", "positions": b["n"],
                 "mean_confidence": b["conf_sum"] / b["n"] if b["n"] else None,
                 "accuracy": b["hits"] / b["n"] if b["n"] else None}
                for (lo, hi), b in zip(CONF_BUCKETS, conf)
            ],
            "per_game": {
                "games": len(per_game),
                "mean_game_top1": float(np.mean(game_acc)),
                "std_game_top1": float(np.std(game_acc)),
                "min_game_top1": float(np.min(game_acc)),
                "max_game_top1": float(np.max(game_acc)),
                "top1_95ci_by_game_bootstrap": game_bootstrap({g: tuple(v) for g, v in per_game.items()}),
                "games_detail": {str(g): {"positions": v[0], "top1": v[1] / v[0]}
                                 for g, v in sorted(per_game.items())},
            },
        }
        if with_examples:
            results[name]["examples"] = examples
        hits_by_policy[name] = hits
        nll_by_policy[name] = nlls
        per_game_by_policy[name] = {g: tuple(v) for g, v in per_game.items()}

    names = list(policies)

    def pair(base, cand):
        a, b = hits_by_policy[base], hits_by_policy[cand]
        only_a = sum(1 for x, y in zip(a, b) if x and not y)
        only_b = sum(1 for x, y in zip(a, b) if y and not x)
        out = {
            "baseline": base, "candidate": cand,
            "only_baseline_correct": only_a, "only_candidate_correct": only_b,
            "both_correct": sum(1 for x, y in zip(a, b) if x and y),
            "neither_correct": sum(1 for x, y in zip(a, b) if not x and not y),
            "sign_test_p_value": sign_test_p(only_a, only_b),
        }
        base_o, cand_o = results[base]["overall"], results[cand]["overall"]
        out["candidate_clearly_better"] = bool(
            cand_o["top1"] > base_o["top1"] and cand_o["mean_nll"] < base_o["mean_nll"]
            and out["sign_test_p_value"] < 0.05)
        out["top1_difference"] = cand_o["top1"] - base_o["top1"]
        out["top1_difference_95ci_by_game_bootstrap"] = game_bootstrap(
            per_game_by_policy[base], per_game_by_policy[cand])
        lo = out["top1_difference_95ci_by_game_bootstrap"][0]
        out["promotable"] = bool(out["candidate_clearly_better"] and lo > 0)
        return out

    paired = pair(names[0], names[1]) if len(names) >= 2 else None
    paired_all = {}
    ref = reference if reference in policies else (names[0] if names else None)
    if ref:
        for n in names:
            if n != ref:
                paired_all[n] = pair(ref, n)
    return {"policies": results, "paired_comparison": paired,
            "paired_vs_reference": {"reference": ref, "comparisons": paired_all}}


def check_no_leak(policy, test_game_ids) -> Optional[str]:
    meta = getattr(policy, "metadata", {}) or {}
    trained = meta.get("trained_game_ids")
    if meta.get("refit_all"):
        return "trained on ALL games (refit_all); it cannot be evaluated on held-out games"
    if trained is not None and set(trained) & set(test_game_ids):
        return "its recorded training games overlap the held-out games"
    return None


def pct(x):
    return "n/a" if x is None else f"{x * 100:5.1f}%"


def format_report(report: dict) -> str:
    d = report["dataset"]
    lines = ["", "=" * 76, "HISTORICAL IMITATION EVALUATION (held-out games)", "=" * 76,
             f"Games:      train {d.get('train_games')}  |  validation {d.get('validation_games', '-')}  |  "
             f"held-out test {d['test_games']}",
             f"Positions:  train {d.get('train_positions')}  |  held-out test {d['test_positions']}  "
             f"(White {d['test_white_positions']}, Black {d['test_black_positions']})",
             f"Split: {d.get('split_description', 'GroupShuffleSplit seed=%s test_size=%s' % (d.get('seed'), d.get('test_size')))}"]
    if "original_model_test_overlap_games" in d:
        n = d["original_model_test_overlap_games"]
        lines.append("Original classifier independence: " + (
            "its training games and the test games do NOT overlap -> independent test."
            if n == 0 else f"{n} test games were in its training data -> NOT an independent test."))
    if "classifier_ceiling" in d:
        lines.append(f"Original classifier: {d['classifier_classes']} move classes; only "
                     f"{pct(d['classifier_ceiling'])} of test moves exist among them (hard ceiling on its top-1).")
    for w in report.get("warnings", []):
        lines.append(f"NOTE: {w}")
    lines.append("")
    for name, r in report["policies"].items():
        o = r["overall"]
        g = r["per_game"]
        lines += [f"--- {name} ---",
                  f"coverage {pct(o['coverage'])} (fallback/no-prediction {pct(o['fallback_frequency'])}) | "
                  f"top-1 {pct(o['top1'])} | top-3 {pct(o['top3'])} | top-5 {pct(o['top5'])}",
                  f"top-1 when covered {pct(o['top1_when_covered'])} | mean prob of your move "
                  f"{o['mean_prob_of_actual_move']:.3f} | NLL {o['mean_nll']:.2f}",
                  f"per game: mean {pct(g['mean_game_top1'])} (std {pct(g['std_game_top1'])}, "
                  f"min {pct(g['min_game_top1'])}, max {pct(g['max_game_top1'])}) | "
                  f"top-1 95% CI by game bootstrap [{pct(g['top1_95ci_by_game_bootstrap'][0])}, "
                  f"{pct(g['top1_95ci_by_game_bootstrap'][1])}]"]
        for key in ("phase", "colour", "move_frequency", "move_type", "opening_family"):
            if key in r["by"] and r["by"][key]:
                lines.append(f"  by {key}:")
                for label, s in r["by"][key].items():
                    lines.append(f"    {label:28s} n={s['positions']:5d}  cov {pct(s['coverage'])}  "
                                 f"top-1 {pct(s['top1'])}  top-3 {pct(s['top3'])}  top-5 {pct(s['top5'])}")
        lines.append("  confidence (top-1 probability bucket -> real accuracy):")
        for c in r["confidence"]:
            lines.append(f"    {c['range']:9s} n={c['positions']:5d}  mean conf {pct(c['mean_confidence'])}  "
                         f"accuracy {pct(c['accuracy'])}")
        lines.append("")
    pv = report.get("paired_vs_reference")
    if pv and pv["comparisons"]:
        lines.append(f"--- head to head vs reference: {pv['reference']} (same test positions) ---")
        for n, pc in pv["comparisons"].items():
            lo, hi = pc["top1_difference_95ci_by_game_bootstrap"]
            lines.append(f"{n}: top-1 difference {pc['top1_difference'] * 100:+.2f} pts "
                         f"(95% CI by game {lo * 100:+.2f}..{hi * 100:+.2f}); only-this-right {pc['only_candidate_correct']}, "
                         f"only-reference-right {pc['only_baseline_correct']}, sign test p={pc['sign_test_p_value']:.4f} "
                         f"-> {'PROMOTABLE' if pc['promotable'] else 'not shown to be better'}")
    pc = report.get("paired_comparison")
    if pc:
        lines.append("VERDICT (" + pc["candidate"] + " vs " + pc["baseline"] + "): " + (
            "candidate is clearly better (higher top-1, lower NLL, p<0.05)"
            if pc["candidate_clearly_better"] else "NOT clearly better - keep the current model as default"))
    return "\n".join(lines)


def read_extra(spec: str):
    """LABEL=PATH -> (label, policy). Ranker artifacts carry a 'temperature'."""
    label, _, path = spec.partition("=")
    if path.endswith(".pt"):
        from app.neural.policy import NeuralPolicy
        return label, NeuralPolicy(path, name=label)
    artifact = joblib.load(path)
    if isinstance(artifact, dict) and "temperature" in artifact:
        return label, RankerPolicy(path, name=label)
    return label, ClassifierPolicy(path, name=label)


def build_policies(args, test_game_ids, warnings, train_pos=None, original_train_games=None):
    policies = {}
    if Path(args.classifier).exists():
        policies["classifier (original)"] = ClassifierPolicy(args.classifier)
    else:
        warnings.append(f"Original classifier not found at {args.classifier}")
    if train_pos is not None and not getattr(args, "no_baselines", True):
        policies[MostCommonMovePolicy.name] = MostCommonMovePolicy(train_pos)
        policies[PositionLookupPolicy.name] = PositionLookupPolicy(train_pos)
    extras = list(getattr(args, "model", None) or [])
    if not extras and Path(args.ranker).exists() and not getattr(args, "split_file", None):
        extras = [f"ranker (experimental)={args.ranker}"]
    for spec in extras:
        label, policy = read_extra(spec)
        problem = check_no_leak(policy, test_game_ids)
        if problem:
            warnings.append(f"{label} excluded: {problem}.")
        else:
            policies[label] = policy
    if getattr(args, "with_book", False) and train_pos is not None:
        from app.ai.opening_book import BookPolicy, OpeningBook
        book = OpeningBook(train_pos, max_fullmove=args.book_plies)
        for label in [k for k in policies if not k.startswith("baseline")]:
            policies[f"{label} + opening book"] = BookPolicy(policies[label], book, k=args.book_k)
    return policies


def run(args) -> dict:
    positions, stats = dataset.load_user_positions(args.positions)
    if getattr(args, "split_file", None):
        from app.training import splits as splits_mod
        split = splits_mod.load_split(args.split_file)
        idx = splits_mod.indices_for(positions, split)
        train_idx = idx["train"]
        test_idx = idx[getattr(args, "eval_set", "test")]
        summary = dataset.split_summary(positions, train_idx, test_idx)
        summary["validation_games"] = len(split["games"]["validation"])
        summary["split_description"] = (f"{split['version']} (seed {split['seed']}); game-level 70/15/15; "
                                        f"test games chosen only from games the original model never saw")
        unseen = set(splits_mod.original_unseen_games(positions))
        summary["original_model_test_overlap_games"] = len(
            {positions[i].game_id for i in test_idx} - unseen)
    else:
        train_idx, test_idx = dataset.split_by_game(positions, args.test_size, args.seed)
        summary = dataset.split_summary(positions, train_idx, test_idx)
    train_pos = [positions[i] for i in train_idx]
    test_pos = [positions[i] for i in test_idx]
    if args.limit:
        test_pos = test_pos[: args.limit]
    summary.update(seed=args.seed, test_size=args.test_size, invalid_records_skipped=stats.invalid_records)

    games = dataset.load_games(args.positions)
    openings = dataset.opening_keys(games)
    warnings: List[str] = []
    policies = build_policies(args, {p.game_id for p in test_pos}, warnings, train_pos)
    freq = move_frequencies(train_pos)

    clf = policies.get("classifier (original)")
    if clf is not None:
        known = set(clf.model.classes_)
        summary["classifier_classes"] = clf.n_classes
        summary["classifier_ceiling"] = sum(
            move_to_white_perspective(p.move, p.color).uci() in known for p in test_pos
        ) / max(len(test_pos), 1)
        if not getattr(args, "split_file", None):
            warnings.append("The original classifier records no training games; this run ASSUMES it was "
                            "trained on the seed-42 split of this positions file. Use --split-file for the "
                            "independent 70/15/15 evaluation.")
    if not policies:
        raise SystemExit("No models available to evaluate.")
    histories = dataset.build_histories(test_pos, games)
    ref = "classifier (original)" if clf is not None else next(
        (n for n in policies if not n.startswith("baseline")), None)
    report = evaluate(policies, test_pos, freq, openings, histories=histories, reference=ref)
    report["dataset"] = summary
    report["warnings"] = warnings
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--positions", default=str(dataset.DEFAULT_POSITIONS_FILE))
    p.add_argument("--classifier", default=str(DEFAULT_CLASSIFIER))
    p.add_argument("--ranker", default=str(DEFAULT_RANKER))
    p.add_argument("--split-file", default=None,
                   help="70/15/15 split JSON (python -m app.training.splits). Recommended.")
    p.add_argument("--model", action="append", default=[], metavar="LABEL=PATH",
                   help="Extra experimental model (ranker or classifier artifact). Repeatable.")
    p.add_argument("--eval-set", choices=["test", "validation"], default="test",
                   help="validation = for TUNING choices only; report final numbers on test")
    p.add_argument("--with-book", action="store_true",
                   help="also evaluate every model combined with an opening book built from the TRAIN games")
    p.add_argument("--book-plies", type=int, default=10, help="book covers fullmoves 1..N")
    p.add_argument("--book-k", type=float, default=2.0, help="smoothing: weight = n/(n+k)")
    p.add_argument("--no-baselines", action="store_true", help="Skip the two simple baselines")
    p.add_argument("--seed", type=int, default=dataset.SPLIT_SEED)
    p.add_argument("--test-size", type=float, default=dataset.SPLIT_TEST_SIZE)
    p.add_argument("--limit", type=int, default=0, help="Evaluate only the first N held-out positions")
    p.add_argument("--json", default=None, help="Also write the full report to this JSON file")
    args = p.parse_args(argv)
    report = run(args)
    print(format_report(report))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))
        print(f"\nFull report written to {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
