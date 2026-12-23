"""Re-train the ORIGINAL classifier recipe (same features, same SGDClassifier settings
as train_model.py) on the 70/15/15 training games, as a separate experimental model.

    python -m app.training.train_classifier_repro
    python -m app.training.train_classifier_repro --verify-original

Why: the production model was trained on a different split (664 games). To compare
"original recipe" and new models on identical training data and identical held-out
games, the recipe is re-run here on the 70% training games. Nothing is written to
models/krith_700/move_model.joblib.

--verify-original re-trains the production recipe on the seed-42 split and compares the
coefficients with your saved model, which PROVES which games it was trained on.
"""

import argparse
import sys
from pathlib import Path

import chess
import joblib
import numpy as np
import sklearn
from scipy.sparse import csr_matrix
from sklearn.linear_model import SGDClassifier

from app.ai.perspective import move_to_white_perspective, to_white_perspective
from app.training import dataset, splits
from app.training.train_model import fen_to_features

EXPERIMENTS = dataset.PROJECT_ROOT / "models" / "krith_700" / "experiments"
PRODUCTION = dataset.PROJECT_ROOT / "models" / "krith_700" / "move_model.joblib"


def build_xy(positions):
    X = np.zeros((len(positions), 781), dtype=np.uint8)
    y = []
    for i, p in enumerate(positions):
        X[i] = fen_to_features(to_white_perspective(p.board).fen())
        y.append(move_to_white_perspective(p.move, p.color).uci())
    return csr_matrix(X), np.asarray(y)


def make_model():
    # identical to train_model.py
    return SGDClassifier(loss="log_loss", alpha=0.0001, max_iter=1000, tol=0.001,
                         random_state=42, n_jobs=-1)


def verify_original(positions, production_path=PRODUCTION) -> dict:
    train_idx, test_idx = dataset.split_by_game(positions, dataset.SPLIT_TEST_SIZE, dataset.SPLIT_SEED)
    X, y = build_xy([positions[i] for i in train_idx])
    saved = joblib.load(production_path)["model"]
    new = make_model().fit(X, y)
    same = bool(np.array_equal(new.classes_, saved.classes_))
    diff = float(np.abs(new.coef_ - saved.coef_).max()) if same else None
    return {"train_games": len({positions[i].game_id for i in train_idx}),
            "classes_equal": same, "max_abs_coef_difference": diff,
            "reproduced_exactly": bool(same and diff is not None and diff < 1e-6)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--positions", default=str(dataset.DEFAULT_POSITIONS_FILE))
    ap.add_argument("--split-file", default=str(splits.DEFAULT_SPLIT_FILE))
    ap.add_argument("--name", default="classifier_repro_70")
    ap.add_argument("--verify-original", action="store_true")
    args = ap.parse_args(argv)
    positions, _ = dataset.load_user_positions(args.positions)

    if args.verify_original:
        r = verify_original(positions)
        print(r)
        print("PROVEN: the production model was trained on the seed-42 80% split ("
              f"{r['train_games']} games)." if r["reproduced_exactly"] else
              "NOT reproduced: the production model was trained on something else.")
        return 0

    out = EXPERIMENTS / args.name / "model.joblib"
    if out.exists():
        print(f"Refusing to overwrite {out}. Use another --name.")
        return 1
    split = splits.load_split(args.split_file)
    idx = splits.indices_for(positions, split)
    train_pos = [positions[i] for i in idx["train"]]
    X, y = build_xy(train_pos)
    model = make_model().fit(X, y)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_size": 781, "username": dataset.DEFAULT_USERNAME,
                 "model_name": f"{args.name} (original recipe, 70% train games)",
                 "classes": model.classes_, "version": "classifier_repro_v1",
                 "trained_game_ids": sorted(split["games"]["train"]),
                 "split_version": split["version"], "scikit_learn": sklearn.__version__}, out)
    print(f"Trained on {len(train_pos)} positions / {len(split['games']['train'])} games; "
          f"{len(model.classes_)} classes; saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
