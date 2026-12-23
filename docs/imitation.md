# Krith 700: personalised imitation

Goal: **play the move Krithesh would most likely play** - not the best move.
Mistakes are kept as training labels and are never corrected. Stockfish is not used and
the tactical layer (`tactics.py`) is **off by default** (`use_tactics=false`); it remains
only as an opt-in experiment.

## Current default (measured on your real games)
Krith 700 now plays with the **ranker_v2 + game history** model (`models/krith_700/ranker_v2`). On 124 held-out
games (4,040 of your moves; test games the original model never saw) it matches your real move 39.2% of the time
at top-1 versus 24.4% for your original classifier (+14.8 points, 95% CI by game +13.0..+16.7).
Full tables, calibration, per-game results and example positions: `docs/real_data_evaluation.md`.
It still uses no Stockfish, no tactical override and no blunder filtering. To use the original classifier:
`$env:KRITH_700_ENGINE = "classifier"`.

## How it learns
1. `data_collection/chesscom.py` downloads your games; `training/pgn_parser.py` keeps only
   positions where **you** were to move (blunders included) and writes
   `data/processed/<user>_positions.jsonl`. Black positions are mirrored to White's
   point of view; predictions are mirrored back.
2. **Classifier (default, unchanged)** - `training/train_model.py`: one class per move
   string, 781 binary features. It can only choose moves it has seen.
3. **Ranker (experimental)** - `training/train_ranker.py`: scores every legal move from
   (position, move) features (17,664 features), so it can rate moves never seen in
   training. Safety/attack features are *inputs it may learn*, never filters.
   Saved separately in `models/krith_700/experiments/<name>/` with `config.json`; it
   refuses to overwrite an existing model.

## Importing new games / retraining (PowerShell, from `backend/`)
```powershell
python -m app.data_collection.chesscom        # download games
python -m app.training.pgn_parser             # build positions
python -m app.training.train_model            # original classifier (backup the old .joblib first)
python -m app.training.train_ranker --help    # experimental ranker
```
Never overwrite `models/krith_700/move_model.joblib` without a backup and a comparison.

## Evaluating (measured on held-out GAMES, seed 42, 20%)
```powershell
python -m app.evaluation.imitation --help   # top-1/top-3, by phase/colour/opening, rare vs common, calibration, paired test
python -m app.evaluation.replay --help      # model plays your side of held-out games; stops at first divergence
python -m app.evaluation.self_play --help   # supplementary only; drift is expected and is not proof
```
Replay: the model never sees the target move; results after the first divergence are
not a clean comparison. The evaluator refuses models whose training games overlap the
held-out games. For the original classifier it ASSUMES it was trained on the same
seed-42 split (it records no game ids) and prints a warning.

## Promoting the ranker
Only if the imitation report's verdict is "candidate clearly better" on held-out games:
```powershell
$env:KRITH_700_ENGINE = "ranker"
$env:KRITH_700_RANKER_FILE = "..\models\krith_700\experiments\<name>\model.joblib"
```
Otherwise keep the default classifier.

## No learned legal move
The API returns `fallback_used=true`, flag `no_learned_legal_move`, source
`fallback_unlearned`, with legal moves in a deterministic hash order (style-neutral). The
UI shows a notice that this move is not a style prediction.

## Whole app
```powershell
cd backend; .venv\Scripts\Activate.ps1; uvicorn app.main:app --reload --port 8000
cd frontend; npm install; npm run dev
```

## Manual browser test
`scripts/e2e_play_krith700.py` drives real games through the UI (White, Black, ranker,
missing model, fallback). It uses synthetic stand-in models, so it checks plumbing only.

## Limits
Linear model; no clock/rating/time-control context; FEN-only input (no move history);
replay stops at divergence; self-play drifts; Krith 1500 not trained.


## Reproducing the real-data evaluation (PowerShell, from `backend/`)
```powershell
python -m app.training.pgn_parser                                   # positions + games (adds the Chess.com link per game)
python -m app.training.splits                                       # 70/15/15 game-level split -> data\processed\splits_70_15_15.json
python -m app.training.train_classifier_repro --verify-original     # proves which games your production model saw
python -m app.training.train_classifier_repro                       # original recipe on the 70% train games
python -m app.training.train_ranker --split-file ..\data\processed\splits_70_15_15.json --name ranker_v1_split70
python -m app.training.train_ranker_v2 --split-file ..\data\processed\splits_70_15_15.json --name ranker_v2_history
python -m app.training.train_ranker_v2 --split-file ..\data\processed\splits_70_15_15.json --name ranker_v2_nohistory --no-history
python -m app.evaluation.imitation --split-file ..\data\processed\splits_70_15_15.json `
  --model "ranker_v2 + history=..\models\krith_700\experiments\ranker_v2_history\model.joblib" --json ..\reports\imitation.json
python -m app.evaluation.replay --model ranker --model-file ..\models\krith_700\ranker_v2\model.joblib --split-file ..\data\processed\splits_70_15_15.json
python -m app.evaluation.self_play --model ranker --model-file ..\models\krith_700\ranker_v2\model.joblib --games 60
python -m app.evaluation.write_report --imitation ..\reports\imitation.json --out ..\docs\real_data_evaluation.md
```
Importing new games: re-download, re-parse, then **create a new split with a new file name** (`--out`) so old
results stay reproducible, retrain, evaluate, and only switch defaults if the report says `promotable`.
The final model is trained on train+validation games (`--refit-trainval`); the test games are never used for training or any choice.


## Neural Krith 700 (Maia-style) - optional, needs Google Colab or a GPU
Code: `backend/app/neural/` (encoding, Lichess streamer, trainer, policy). Notebook: `notebooks/krith700_colab.ipynb`.
1. **Pretrain** on public Lichess games in a rating band near yours (no Lichess account; the stream stops after N positions).
2. **Fine-tune** on your TRAIN games; validation games pick the stopping epoch and temperature; test games are never used.
3. **Score** with `python -m app.evaluation.imitation --model "neural=...model.pt" --with-book` on the same held-out games.
4. Use it with `$env:KRITH_700_ENGINE = "neural"` (needs `pip install -r requirements-neural.txt`). Promote only if the report says PROMOTABLE versus the current ranker.

Measured here on your real data (CPU, no pretraining - the control): a network trained from scratch on your 582 training games reached
22.6% top-1 on the 124 test games (the ranker: 39.2%, your original classifier: 24.4%). The pretrained version has NOT been run yet because
this sandbox cannot download Lichess; its result is unknown until you run the notebook.

## Opening book and sampling
- `models/krith_700/opening_book.json` (built from your train+validation games, never test) blends your own habits into the first 10 moves
  (`weight = n / (n + 2)`). Measured on the test games: ranker 39.2% -> 39.7% top-1 (a small gain). Switch off with `KRITH_700_BOOK=off`.
- Sampling: `POST /api/moves/predict` with `"sample": true, "temperature": 1.0` returns a move drawn from the model's probabilities (flag `sampled`);
  the Play page has a "Human-like variety" checkbox (off by default). It is a design choice for variety, not a measured improvement of imitation accuracy.
