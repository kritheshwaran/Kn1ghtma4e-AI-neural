"""Turn the JSON from app.evaluation.imitation (plus optional replay / self-play JSON) into a
readable Markdown report with side-by-side tables, calibration, per-game results and example
positions (FEN, your real move, the model's predictions).

    python -m app.evaluation.write_report --imitation ..\\reports\\imitation_all_models.json --out ..\\docs\\real_data_evaluation.md
Everything printed is copied from the JSON; nothing is estimated here.
"""

import argparse
import json
from pathlib import Path


def p(x):
    return "n/a" if x is None else f"{x * 100:.1f}%"


def render(rep, replays=None, selfplay=None) -> str:
    d, pol = rep["dataset"], rep["policies"]
    names = list(pol)
    out = ["# Krith 700 real-data evaluation", "",
           "All numbers below are MEASURED on held-out games by `app.evaluation.imitation` "
           "(copied from its JSON output). Interpretations are labelled as such.", "",
           "## Split", "",
           f"- Games: train {d.get('train_games')}, validation {d.get('validation_games', '-')}, held-out test {d['test_games']}",
           f"- Positions: train {d.get('train_positions')}, test {d['test_positions']} "
           f"(White {d['test_white_positions']}, Black {d['test_black_positions']})",
           f"- Split: {d.get('split_description', 'seed %s' % d.get('seed'))}"]
    if "original_model_test_overlap_games" in d:
        n = d["original_model_test_overlap_games"]
        out.append(f"- Original classifier independence: {n} test games were in its training data "
                   + ("-> **independent test**." if n == 0 else "-> **NOT independent**."))
    for w in rep.get("warnings", []):
        out.append(f"- Note: {w}")
    out += ["", "## Headline (same held-out positions for every model)", "",
            "| Model | Top-1 | Top-3 | Top-5 | Coverage | Fallback | Mean P(your move) | NLL | Top-1 95% CI (by game) |",
            "|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        o, g = pol[n]["overall"], pol[n]["per_game"]
        lo, hi = g["top1_95ci_by_game_bootstrap"]
        out.append(f"| {n} | {p(o['top1'])} | {p(o['top3'])} | {p(o['top5'])} | {p(o['coverage'])} | "
                   f"{p(o['fallback_frequency'])} | {o['mean_prob_of_actual_move']:.3f} | {o['mean_nll']:.2f} | {p(lo)} - {p(hi)} |")
    pv = rep.get("paired_vs_reference") or {}
    if pv.get("comparisons"):
        out += ["", f"### Head to head vs {pv['reference']}", "",
                "| Model | Top-1 difference | 95% CI (game bootstrap) | Only this right | Only reference right | Sign-test p | Promotable |",
                "|---|---|---|---|---|---|---|"]
        for n, c in pv["comparisons"].items():
            lo, hi = c["top1_difference_95ci_by_game_bootstrap"]
            out.append(f"| {n} | {c['top1_difference'] * 100:+.2f} pts | {lo * 100:+.2f} .. {hi * 100:+.2f} | "
                       f"{c['only_candidate_correct']} | {c['only_baseline_correct']} | {c['sign_test_p_value']:.4f} | "
                       f"{'yes' if c['promotable'] else 'no'} |")
        out.append("")
        out.append("`Promotable` = higher top-1 and lower NLL, sign test p<0.05, and the game-level 95% CI of the top-1 "
                   "difference excludes zero.")
    for key, title in (("phase", "Game phase"), ("colour", "Colour"), ("move_frequency", "Move frequency in training"),
                       ("move_type", "Type of the move you played")):
        labels = sorted({k for n in names for k in pol[n]["by"].get(key, {})})
        out += ["", f"## Top-1 by {title}", "", "| " + title + " | n | " + " | ".join(names) + " |",
                "|---|---|" + "---|" * len(names)]
        for lab in labels:
            n_pos = next(pol[n]["by"][key][lab]["positions"] for n in names if lab in pol[n]["by"].get(key, {}))
            out.append(f"| {lab} | {n_pos} | " + " | ".join(
                p(pol[n]["by"][key][lab]["top1"]) if lab in pol[n]["by"].get(key, {}) else "-" for n in names) + " |")
    out += ["", "## Calibration (stated top-1 probability vs real accuracy)", ""]
    for n in names:
        out += [f"**{n}**", "", "| Confidence | n | Mean stated | Real accuracy |", "|---|---|---|---|"]
        for c in pol[n]["confidence"]:
            out.append(f"| {c['range']} | {c['positions']} | {p(c['mean_confidence'])} | {p(c['accuracy'])} |")
        out.append("")
    out += ["## Per-game results (top-1 across the held-out games)", "",
            "| Model | Mean per game | Std | Worst game | Best game |", "|---|---|---|---|---|"]
    for n in names:
        g = pol[n]["per_game"]
        out.append(f"| {n} | {p(g['mean_game_top1'])} | {p(g['std_game_top1'])} | {p(g['min_game_top1'])} | {p(g['max_game_top1'])} |")
    out.append("")
    out.append("Per-game numbers for every game are in the JSON (`per_game.games_detail`).")
    final = names[-1]
    out += ["", f"## Example positions: {final}", ""]
    ex = pol[final].get("examples", {})
    for key, title in (("correct_confident", "Confident and correct"), ("wrong", "Confident and wrong"),
                       ("rare_or_unseen_misses", "Misses on rare / never-seen moves"),
                       ("no_learned_move", "No learned move (fallback)")):
        out += [f"### {title}", ""]
        if not ex.get(key):
            out += ["None in the held-out games (measured).", ""]
            continue
        for e in ex[key]:
            pred = ", ".join(f"{q['san']} ({q['p']:.2f})" for q in e["predicted"])
            out += [f"- game {e['game_id']}, ply {e['ply']}: you played **{e['your_move']}** "
                    f"(model gave it {e['your_move_probability']:.2f}); model: {pred}", f"  `{e['fen']}`"]
        out.append("")
    if replays:
        out += ["## Opponent replay (held-out games)", "",
                "Clean comparisons stop at the first divergence; later numbers are NOT style evidence.", "",
                "| Model | Clean comparisons | Agreement | Games reproduced | Median first divergence ply | After divergence (not clean) |",
                "|---|---|---|---|---|---|"]
        for label, r in replays.items():
            a = r["aggregate"]
            out.append(f"| {label} | {a['on_script_comparisons']} | {p(a['on_script_agreement'])} | "
                       f"{a['games_fully_reproduced']}/{a['games']} | {a['median_first_divergence_ply']} | "
                       f"{p(a['after_divergence_agreement'])} |")
        out.append("")
    if selfplay:
        out += ["## Self-play (supplementary behaviour only; not proof of imitation)", ""]
        for label, r in selfplay.items():
            sp, hi = r["self_play"], r.get("historical") or {}
            out += [f"**{label}**: {json.dumps({k: v for k, v in sp.items() if k in ('games', 'mean_plies', 'terminations')}, default=str)}", ""]
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--imitation", required=True)
    ap.add_argument("--replay", action="append", default=[], metavar="LABEL=JSON")
    ap.add_argument("--selfplay", action="append", default=[], metavar="LABEL=JSON")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    load = lambda s: {s.partition("=")[0]: json.loads(Path(s.partition("=")[2]).read_text())}
    replays, selfplay = {}, {}
    for s in a.replay: replays.update(load(s))
    for s in a.selfplay: selfplay.update(load(s))
    Path(a.out).write_text(render(json.loads(Path(a.imitation).read_text()), replays, selfplay), encoding="utf-8")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
