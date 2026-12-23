"""Reproducible 70 / 15 / 15 game-level split (train / validation / held-out test).

    python -m app.training.splits            (writes data/processed/splits_70_15_15.json)

Why the test games are chosen the way they are
----------------------------------------------
The original production model (models/krith_700/move_model.joblib) was trained by
train_model.py on the games left over by GroupShuffleSplit(test_size=0.20,
random_state=42). It never saw the other 20% of the games. If a fresh random 15%
were drawn, most of it would be games the original model HAS trained on, and its
score on them would not be an independent test.

So the held-out TEST games are drawn (with a fixed seed) only from the games the
original model never saw. That makes the test independent for EVERY model compared:
the original classifier, a reproduced classifier, the ranker and the baselines.
A random subset of a random set of games is still a random sample of games.

Validation games are drawn at random from the remaining games and are only used to
tune the NEW models (never the original, never the test set).
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from app.training import dataset

SPLIT_VERSION = "split_70_15_15_v1"
SPLIT_SEED = 2026
TRAIN_FRACTION, VAL_FRACTION, TEST_FRACTION = 0.70, 0.15, 0.15
DEFAULT_SPLIT_FILE = dataset.PROJECT_ROOT / "data" / "processed" / "splits_70_15_15.json"


def original_unseen_games(positions) -> List[int]:
    """Games the ORIGINAL production model was not trained on (seed-42, 20% split)."""
    _, test_idx = dataset.split_by_game(positions, dataset.SPLIT_TEST_SIZE, dataset.SPLIT_SEED)
    return sorted({positions[i].game_id for i in test_idx})


def build_split(positions, seed: int = SPLIT_SEED, links: Optional[Dict[int, str]] = None) -> dict:
    games = sorted({p.game_id for p in positions})
    n = len(games)
    n_test = round(n * TEST_FRACTION)
    n_val = round(n * VAL_FRACTION)
    rng = np.random.RandomState(seed)

    unseen = original_unseen_games(positions)
    if len(unseen) < n_test:
        raise ValueError("Not enough games unseen by the original model for an independent test set.")
    test = sorted(rng.choice(unseen, size=n_test, replace=False).tolist())
    rest = [g for g in games if g not in set(test)]
    val = sorted(rng.choice(rest, size=n_val, replace=False).tolist())
    train = sorted(g for g in rest if g not in set(val))

    sets = {"train": set(train), "validation": set(val), "test": set(test)}
    assert not (sets["train"] & sets["validation"] or sets["train"] & sets["test"]
               or sets["validation"] & sets["test"]), "splits overlap"
    assert len(sets["train"]) + len(sets["validation"]) + len(sets["test"]) == n

    original_train = set(games) - set(unseen)
    per_game = {}
    for p in positions:
        per_game[p.game_id] = per_game.get(p.game_id, 0) + 1
    split = {
        "version": SPLIT_VERSION,
        "seed": seed,
        "fractions": {"train": TRAIN_FRACTION, "validation": VAL_FRACTION, "test": TEST_FRACTION},
        "method": ("Game-level. Test games are a seeded random subset of the games the original "
                   "production model never trained on (its seed-42 20% held-out games), so the test "
                   "set is independent for every model. Validation is a seeded random subset of the "
                   "remaining games; train is everything else."),
        "games": {"train": train, "validation": val, "test": test},
        "counts": {
            "games": {k: len(v) for k, v in sets.items()},
            "positions": {k: sum(per_game.get(g, 0) for g in v) for k, v in sets.items()},
        },
        "original_model": {
            "trained_on_games": len(original_train),
            "never_saw_games": len(unseen),
            "test_games_seen_by_original_model": len(sets["test"] & original_train),
            "validation_games_seen_by_original_model": len(sets["validation"] & original_train),
            "note": ("The original model was trained on 664 games (seed-42 split). Test games overlap "
                     "none of them, so the original model's test score is an independent measurement. "
                     "Some validation games were in its training set; validation is never used to score "
                     "the original model."),
        },
    }
    if links:
        split["links"] = {k: {str(g): links.get(g) for g in v} for k, v in
                          {"train": train, "validation": val, "test": test}.items()}
    return split


def load_games_meta(games_file: Path) -> Dict[int, str]:
    links = {}
    if games_file.exists():
        for line in games_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                links[int(rec["game_id"])] = rec.get("link")
    return links


def load_split(path=DEFAULT_SPLIT_FILE) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def indices_for(positions, split: dict) -> Dict[str, List[int]]:
    which = {}
    for name, ids in split["games"].items():
        for g in ids:
            which[g] = name
    out = {"train": [], "validation": [], "test": []}
    for i, p in enumerate(positions):
        out[which[p.game_id]].append(i)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--positions", default=str(dataset.DEFAULT_POSITIONS_FILE))
    ap.add_argument("--out", default=str(DEFAULT_SPLIT_FILE))
    ap.add_argument("--seed", type=int, default=SPLIT_SEED)
    ap.add_argument("--force", action="store_true", help="Overwrite an existing split file (changes every result!)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"{out} already exists; refusing to overwrite (use --force). Existing split kept.")
        return 1
    positions, _ = dataset.load_user_positions(args.positions)
    games_file = Path(args.positions).with_name(Path(args.positions).name.replace("_positions", "_games"))
    split = build_split(positions, args.seed, load_games_meta(games_file))
    out.write_text(json.dumps(split, indent=2))
    c = split["counts"]
    print(f"Games     train {c['games']['train']} | validation {c['games']['validation']} | test {c['games']['test']}")
    print(f"Positions train {c['positions']['train']} | validation {c['positions']['validation']} | test {c['positions']['test']}")
    print(f"Original model: {split['original_model']['test_games_seen_by_original_model']} test games seen (must be 0)")
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
