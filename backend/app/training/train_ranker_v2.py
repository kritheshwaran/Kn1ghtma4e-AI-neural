"""Train ranker_v2: a true softmax (conditional-logit) move ranker, optionally with game history.

    python -m app.training.train_ranker_v2 --split-file ..\\data\\processed\\splits_70_15_15.json --name ranker_v2_history
    python -m app.training.train_ranker_v2 --split-file ... --name ranker_v2_nohistory --no-history

v1 (train_ranker.py) trains a pointwise logistic model: "was this candidate the played
move?" on every legal move. v2 optimises what we actually want - the probability of the move
you played among the legal moves of that position (multinomial logit) - with L-BFGS.

Rules kept: labels are the moves you really played (blunders included); nothing is
filtered; safety/attack features are inputs only. The regularisation strength and
early-stopping point are chosen on VALIDATION games; the test games are never read here.
Saved under models/krith_700/experiments/<name>/ with config.json; never overwrites.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from scipy.optimize import minimize

from app.ai import move_features as mf
from app.ai.perspective import move_to_white_perspective, to_white_perspective
from app.ai.ranker import LinearScorer, rows_to_csr
from app.training import dataset, splits

EXPERIMENTS = dataset.PROJECT_ROOT / "models" / "krith_700" / "experiments"
LAMBDAS = (3e-5, 1e-4, 3e-4, 1e-3)
TEMPERATURES = (0.6, 0.8, 1.0, 1.25, 1.5, 2.0)
MAX_ITER = 200


class SoftmaxData:
    def __init__(self, positions, histories, use_history):
        rows, offsets, played = [], [0], []
        for pos in positions:
            board = to_white_perspective(pos.board)
            target = move_to_white_perspective(pos.move, pos.color)
            hist = histories.get((pos.game_id, pos.ply)) if use_history else None
            moves, feats = mf.position_candidates(board, hist)
            played.append(len(rows) + moves.index(target))
            rows.extend(feats)
            offsets.append(len(rows))
        self.width = mf.FEATURE_SIZE_V2 if use_history else mf.FEATURE_SIZE
        self.X = rows_to_csr(rows, self.width)
        self.offsets = np.asarray(offsets)
        self.starts = self.offsets[:-1]
        self.played = np.asarray(played)
        self.n = len(positions)
        self.counts = np.diff(self.offsets)

    def _probs(self, scores, temperature=1.0):
        z = scores / temperature
        mx = np.maximum.reduceat(z, self.starts)
        e = np.exp(z - np.repeat(mx, self.counts))
        den = np.add.reduceat(e, self.starts)
        return e / np.repeat(den, self.counts), mx, den

    def nll_top1(self, w, temperature=1.0):
        scores = np.asarray(self.X @ w).ravel()
        p, _, _ = self._probs(scores, temperature)
        nll = -np.log(np.maximum(p[self.played], 1e-12)).mean()
        best = np.maximum.reduceat(scores, self.starts)
        top1 = float(np.mean(scores[self.played] >= best - 1e-12))
        return float(nll), top1

    def objective(self, w, lam):
        scores = np.asarray(self.X @ w).ravel()
        p, _, _ = self._probs(scores)
        loss = -np.log(np.maximum(p[self.played], 1e-12)).mean() + 0.5 * lam * float(w @ w)
        y = np.zeros_like(p)
        y[self.played] = 1.0
        grad = np.asarray(self.X.T @ (p - y)).ravel() / self.n + lam * w
        return loss, grad


def fit(train, val, lam, log):
    w0 = np.zeros(train.width)
    best = {"nll": np.inf, "w": w0, "iter": 0}
    state = {"i": 0}

    def callback(xk):
        state["i"] += 1
        if state["i"] % 5 == 0:
            nll, _ = val.nll_top1(xk)
            if nll < best["nll"]:
                best.update(nll=nll, w=xk.copy(), iter=state["i"])

    minimize(train.objective, w0, args=(lam,), jac=True, method="L-BFGS-B",
             callback=callback, options={"maxiter": MAX_ITER, "maxcor": 15})
    return best


def refit_trainval(args, positions, idx, split, histories, out_dir, started):
    cfg = json.loads(Path(args.refit_trainval).read_text())
    use_history = bool(cfg["uses_history"])
    lam, temperature = cfg["lambda"], cfg["temperature"]
    iters = next(t["best_iteration"] for t in cfg["lambda_trials"] if t["lambda"] == lam)
    fit_idx = sorted(idx["train"] + idx["validation"])
    data = SoftmaxData([positions[i] for i in fit_idx], histories, use_history)
    print(f"refit on train+validation: {data.n} positions / "
          f"{len(split['games']['train']) + len(split['games']['validation'])} games; "
          f"lambda={lam:g}, iterations={iters}, temperature={temperature} (all fixed from validation)")
    res = minimize(data.objective, np.zeros(data.width), args=(lam,), jac=True, method="L-BFGS-B",
                   options={"maxiter": iters, "maxcor": 15})
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "version": "ranker_v2", "feature_size": data.width, "uses_history": use_history,
        "temperature": temperature, "lambda": lam, "scikit_learn": sklearn.__version__,
        "trained_game_ids": sorted(split["games"]["train"] + split["games"]["validation"]),
        "refit_all": False, "split_version": split["version"], "fit_on": "train+validation",
    }
    joblib.dump({"model": LinearScorer(res.x), **meta, "username": dataset.DEFAULT_USERNAME},
                out_dir / "model.joblib")
    (out_dir / "config.json").write_text(json.dumps({
        **{k: v for k, v in meta.items() if k != "trained_game_ids"},
        "created_utc": datetime.now(timezone.utc).isoformat(), "iterations": iters,
        "hyperparameters_from": str(args.refit_trainval), "split_counts": split["counts"],
        "note": "Test games were never used for training or any choice.",
        "seconds": round(time.time() - started, 1)}, indent=2))
    print(f"Saved {out_dir}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--positions", default=str(dataset.DEFAULT_POSITIONS_FILE))
    ap.add_argument("--split-file", required=True)
    ap.add_argument("--name", default="ranker_v2")
    ap.add_argument("--no-history", action="store_true", help="Ablation: FEN-only features")
    ap.add_argument("--refit-trainval", metavar="CONFIG_JSON", default=None,
                    help="Final model: re-train on train+VALIDATION games using the lambda, temperature "
                         "and iteration count already chosen on validation (read from the given config.json "
                         "of an earlier run). The TEST games are still never used.")
    args = ap.parse_args(argv)
    out_dir = EXPERIMENTS / args.name
    if (out_dir / "model.joblib").exists():
        print(f"Refusing to overwrite {out_dir / 'model.joblib'}. Use another --name.")
        return 1
    started = time.time()
    use_history = not args.no_history
    positions, stats = dataset.load_user_positions(args.positions)
    split = splits.load_split(args.split_file)
    idx = splits.indices_for(positions, split)
    games = dataset.load_games(args.positions)
    histories = dataset.build_histories(positions, games)
    train_pos = [positions[i] for i in idx["train"]]
    val_pos = [positions[i] for i in idx["validation"]]
    print(f"train {len(train_pos)} positions / {len(split['games']['train'])} games, "
          f"validation {len(val_pos)} / {len(split['games']['validation'])}; history={use_history}")
    if args.refit_trainval:
        return refit_trainval(args, positions, idx, split, histories, out_dir, started)
    train = SoftmaxData(train_pos, histories, use_history)
    val = SoftmaxData(val_pos, histories, use_history)
    print(f"candidate rows: train {train.X.shape[0]}, features {train.width}")

    trials, best = [], None
    for lam in LAMBDAS:
        r = fit(train, val, lam, print)
        nll, top1 = val.nll_top1(r["w"])
        trials.append({"lambda": lam, "val_nll": nll, "val_top1": top1, "best_iteration": r["iter"]})
        print(f"  lambda={lam:g}: validation NLL {nll:.4f}, top-1 {top1:.3%} (stopped at iter {r['iter']})")
        if best is None or nll < best[0]:
            best = (nll, lam, r["w"])
    _, lam, w = best
    temp_trials = [{"temperature": t, "val_nll": val.nll_top1(w, t)[0]} for t in TEMPERATURES]
    temperature = min(temp_trials, key=lambda d: d["val_nll"])["temperature"]
    print(f"Chosen lambda={lam:g}, temperature={temperature}")

    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "version": "ranker_v2", "feature_size": train.width, "uses_history": use_history,
        "temperature": temperature, "lambda": lam, "scikit_learn": sklearn.__version__,
        "trained_game_ids": sorted(split["games"]["train"]), "refit_all": False,
        "split_version": split["version"],
    }
    joblib.dump({"model": LinearScorer(w), **meta, "username": dataset.DEFAULT_USERNAME}, out_dir / "model.joblib")
    (out_dir / "config.json").write_text(json.dumps({
        **{k: v for k, v in meta.items() if k != "trained_game_ids"},
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "split_counts": split["counts"], "lambda_trials": trials, "temperature_trials": temp_trials,
        "seconds": round(time.time() - started, 1),
        "labels": "moves you actually played; nothing filtered",
    }, indent=2))
    print(f"Saved {out_dir} in {time.time() - started:.0f}s (original move_model.joblib untouched)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
