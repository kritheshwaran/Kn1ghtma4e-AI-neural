"""Train the experimental imitation ranker ("ranker_v1").

Safe by design: the model is written to models/krith_700/experiments/<name>/,
never over models/krith_700/move_model.joblib.

    python -m app.training.train_ranker
    python -m app.training.train_ranker --name ranker_v1 --positions ..\\data\\processed\\krithesh_007_positions.jsonl

Method
------
* Every one of your moves is a training example. Nothing is filtered for being a
  blunder, sacrifice or risky move.
* For each position the moves you played is the positive candidate and every
  other legal move is a negative candidate (all described by move_features).
* A logistic model scores candidates; the scores of the legal moves are turned
  into probabilities with a softmax whose temperature is calibrated on
  validation games.
* Hyper-parameters (alpha, temperature) are chosen on a validation set made of
  TRAINING games only. The held-out test games are never used for any choice.
* Split: same game-level split as the original training script (seed 42, 20%).
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import chess
import joblib
import numpy as np
import sklearn
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import GroupShuffleSplit

from app.ai import move_features as mf
from app.ai.perspective import move_to_white_perspective, to_white_perspective
from app.ai.ranker import rows_to_csr, softmax
from app.training import dataset, splits

PROJECT_ROOT = dataset.PROJECT_ROOT
EXPERIMENTS_DIR = PROJECT_ROOT / "models" / "krith_700" / "experiments"
VERSION = "ranker_v1"

ALPHAS = (1e-6, 1e-5, 1e-4, 1e-3)
TEMPERATURES = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


class CandidateMatrix:
    """Candidate rows for a list of positions, with per-position offsets."""

    def __init__(self, positions: List[dataset.UserPosition]):
        rows, labels, offsets = [], [], [0]
        for position in positions:
            board = to_white_perspective(position.board)
            played = move_to_white_perspective(position.move, position.color)
            moves, feats = mf.position_candidates(board)
            for move, f in zip(moves, feats):
                rows.append(f)
                labels.append(1 if move == played else 0)
            offsets.append(len(rows))
        self.X = rows_to_csr(rows)
        self.y = np.asarray(labels, dtype=np.int8)
        self.offsets = np.asarray(offsets)
        self.n_positions = len(positions)
        assert int(self.y.sum()) == len(positions), "every position needs exactly one played move"

    def log_likelihood(self, scores: np.ndarray, temperature: float = 1.0):
        """Mean log-probability of the played move and top-1 accuracy."""
        total, hits = 0.0, 0
        for i in range(self.n_positions):
            a, b = self.offsets[i], self.offsets[i + 1]
            probs = softmax(scores[a:b], temperature)
            target = int(np.argmax(self.y[a:b]))
            total += float(np.log(max(probs[target], 1e-12)))
            hits += int(np.argmax(probs) == target)
        return total / self.n_positions, hits / self.n_positions


def _fit(matrix: CandidateMatrix, alpha: float, seed: int) -> SGDClassifier:
    model = SGDClassifier(
        loss="log_loss", alpha=alpha, max_iter=100, tol=1e-4,
        random_state=seed, n_jobs=1,
    )
    model.fit(matrix.X, matrix.y)
    return model


def train(positions_path, out_dir, seed=dataset.SPLIT_SEED,
          test_size=dataset.SPLIT_TEST_SIZE, refit_all=False, log=print, split_file=None) -> dict:
    started = time.time()
    positions, stats = dataset.load_user_positions(positions_path)
    if not positions:
        raise ValueError("No valid user positions found.")
    if split_file:
        split = splits.load_split(split_file)
        idx = splits.indices_for(positions, split)
        train_positions = [positions[i] for i in idx["train"]]
        fit_pos = train_positions
        val_pos = [positions[i] for i in idx["validation"]]
        summary = {"split_version": split["version"], **split["counts"]["games"]}
        log(f"Loaded {len(positions)} of your positions ({stats.invalid_records} invalid records skipped)")
        log(f"Split file {split['version']}: train {len(split['games']['train'])} games / "
            f"validation {len(split['games']['validation'])} / test {len(split['games']['test'])} (test untouched)")
    else:
        train_idx, test_idx = dataset.split_by_game(positions, test_size, seed)
        train_positions = [positions[i] for i in train_idx]
        summary = dataset.split_summary(positions, train_idx, test_idx)
        log(f"Loaded {len(positions)} of your positions "
            f"({stats.invalid_records} invalid records skipped, {stats.opponent_records} opponent records ignored)")
        log(f"Split: {summary['train_games']} train games / {summary['test_games']} held-out games, "
            f"{summary['train_positions']} / {summary['test_positions']} positions")
        # Validation set carved out of the TRAINING games only.
        groups = np.asarray([p.game_id for p in train_positions])
        inner = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
        fit_idx, val_idx = next(inner.split(np.zeros(len(groups)), groups=groups))
        fit_pos = [train_positions[i] for i in fit_idx]
        val_pos = [train_positions[i] for i in val_idx]
    log(f"Validation: {len({p.game_id for p in val_pos})} games, {len(val_pos)} positions")

    log("Building candidate features...")
    fit_matrix, val_matrix = CandidateMatrix(fit_pos), CandidateMatrix(val_pos)

    trials = []
    best = None
    for alpha in ALPHAS:
        model = _fit(fit_matrix, alpha, seed)
        scores = model.decision_function(val_matrix.X)
        ll, acc = val_matrix.log_likelihood(scores, 1.0)
        trials.append({"alpha": alpha, "val_log_likelihood": ll, "val_top1": acc})
        log(f"  alpha={alpha:g}: validation log-likelihood {ll:.4f}, top-1 {acc:.3%}")
        if best is None or ll > best[0]:
            best = (ll, alpha, scores)
    _, alpha, val_scores = best

    temp_trials = []
    best_t = None
    for t in TEMPERATURES:
        ll, _ = val_matrix.log_likelihood(val_scores, t)
        temp_trials.append({"temperature": t, "val_log_likelihood": ll})
        if best_t is None or ll > best_t[0]:
            best_t = (ll, t)
    temperature = best_t[1]
    log(f"Chosen alpha={alpha:g}, temperature={temperature}")

    final_positions = positions if refit_all else train_positions
    log(f"Fitting final model on {len(final_positions)} positions"
        f"{' (ALL games - not valid for held-out evaluation)' if refit_all else ''}...")
    final = _fit(CandidateMatrix(final_positions), alpha, seed)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trained_games = sorted({p.game_id for p in final_positions})
    metadata = {
        "version": VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scikit_learn": sklearn.__version__,
        "feature_size": mf.FEATURE_SIZE,
        "temperature": temperature,
        "alpha": alpha,
        "refit_all": refit_all,
        "split_seed": seed,
        "split_test_size": test_size,
        "trained_game_ids": trained_games,
        "split": summary,
        "alpha_trials": trials,
        "temperature_trials": temp_trials,
        "positions_file": str(positions_path),
        "seconds": round(time.time() - started, 1),
    }
    joblib.dump({"model": final, **{k: metadata[k] for k in
                 ("feature_size", "temperature", "alpha", "version", "trained_game_ids",
                  "split_seed", "split_test_size", "refit_all", "scikit_learn")},
                 "username": dataset.DEFAULT_USERNAME}, out_dir / "model.joblib")
    (out_dir / "config.json").write_text(
        json.dumps({k: v for k, v in metadata.items() if k != "trained_game_ids"}, indent=2))
    log(f"Saved experimental model to {out_dir} (original move_model.joblib untouched)")
    return metadata


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--positions", default=str(dataset.DEFAULT_POSITIONS_FILE))
    p.add_argument("--name", default=VERSION)
    p.add_argument("--out-dir", default=None, help="Default: models/krith_700/experiments/<name>")
    p.add_argument("--seed", type=int, default=dataset.SPLIT_SEED)
    p.add_argument("--split-file", default=None,
                   help="70/15/15 split JSON from app.training.splits (train on its train games, tune on its validation games)")
    p.add_argument("--refit-all", action="store_true",
                   help="Also train on the held-out games. Only AFTER evaluation shows improvement.")
    args = p.parse_args(argv)
    out_dir = Path(args.out_dir) if args.out_dir else EXPERIMENTS_DIR / args.name
    if (out_dir / "model.joblib").exists():
        print(f"Refusing to overwrite existing {out_dir / 'model.joblib'}. Use another --name.")
        return 1
    train(args.positions, out_dir, seed=args.seed, refit_all=args.refit_all, split_file=args.split_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
