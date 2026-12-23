# API quick reference

Base URL (development): `http://localhost:8000`. Interactive docs: `/docs`.

## GET /api/health

```json
{
  "status": "ok",
  "service": "Kn1ghtma4e AI",
  "version": "0.1.0",
  "environment": "development",
  "message": "Kn1ghtma4e AI backend is running."
}
```

## POST /api/games/move

Request:

```json
{ "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
  "from_square": "e2", "to_square": "e4" }
```

Response `200`: `{ "uci": "e2e4", "san": "e4", "state": { "fen": "...", "turn": "black", "is_check": false, "status": "in_progress", "result": null, "termination": null } }`

Errors: `400` illegal move (including a missing promotion piece), `422` invalid FEN.

## POST /api/games/legal-moves

Body `{ "fen": "..." }`. Returns `{ "fen", "count", "moves": [{ "uci", "san", "from_square", "to_square", "promotion" }] }`.

## POST /api/games/new

Returns the starting position state.

## GET /api/models

Lists `krith_700` and `krith_1500`. Both report `"available": false` until trained models exist.

## POST /api/games/import/chesscom

Always returns `501 Not Implemented`.

## POST /api/moves/predict

Request: `{ "fen": "...", "top_k": 5, "use_tactics": true, "tolerance": 0.5 }` (only `fen` is required).

Response `200`:

```json
{
  "fen": "...", "count": 5, "model_name": "Krith 700",
  "tactics_applied": true, "fallback_used": false,
  "model_candidates": 12, "legal_moves": 20, "flags": [],
  "predictions": [
    { "uci": "e2e4", "san": "e4", "probability": 0.41, "source": "model",
      "tactical_score": 0.0, "is_check": false, "is_capture": false, "flags": [] }
  ]
}
```

* `source`: `model` (the model's own ranking, verified safe) or `tactics_fallback` (the model had no opinion on that move).
* `tactical_score`: material change in pawns after best capture replies; `1000` = checkmate, `-1000` = allows mate in one.
* `fallback_used`: the model had no learned safe legal move, so tactics ranked the moves.
* `flags` may contain `model_top_move_rejected_as_tactical_error`.
* `use_tactics: false` returns the raw model ranking (can be empty when the model knows no legal move).
* Errors: `422` invalid FEN or illegal position; `503` model file missing, corrupt or incompatible.
* Existing clients that only read `predictions[0].uci` keep working.

## GET /api/moves/model-info

`{ "model_name", "estimator", "classes", "feature_size", "username", "runtime_scikit_learn", "file" }`, or `503`.


## Update: personalised-imitation defaults
- `POST /api/moves/predict`: `use_tactics` now defaults to **false** (experimental). The default
  response is the model's own ranking. `source` may be `model`, `ranker`, `tactics_fallback`
  or `fallback_unlearned`; `fallback_used` / `flags` report when no learned legal move existed.
- Engine selection is server-side: env `KRITH_700_ENGINE` = `classifier` (default) or `ranker`.
- Errors: 422 invalid FEN, 503 model missing/corrupt/incompatible (or invalid engine value).

- `POST /api/moves/predict` accepts optional `moves` (UCI list from the start position). History-aware models use it; it is ignored if it does not reach `fen`. Responses add `engine` and `history_used`.
- `KRITH_700_ENGINE` is now `auto` (default: ranker when `models/krith_700/ranker_v2/model.joblib` exists, else classifier) | `classifier` | `ranker`.
