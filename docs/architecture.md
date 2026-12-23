# Architecture notes

## Layers (backend)

| Layer | Folder | Responsibility |
|-------|--------|----------------|
| HTTP | `app/api/` | Routing and status codes only |
| Schemas | `app/schemas/` | Request/response validation (Pydantic) |
| Domain | `app/chess_service/` | Chess rules via python-chess; no HTTP, no database |
| Models | `app/ai/` | `predictor.py` (SGD model + tactics), `tactics.py` (capture/mate verification), `registry.py`, `compare.py` (before/after tool) |
| Engine | `app/engine/` | Stockfish UCI wrapper (not implemented) |
| Training | `app/training/` | Dataset building and training (not implemented) |
| Persistence | `app/database/` | SQLAlchemy base, lazy engine, ORM models |
| Config | `app/config/` | Environment-based settings |

Dependencies point downward: `api` may import `chess_service`, `ai`, `schemas`; `chess_service` imports nothing from `api`.

## Conventions

- New endpoints get their own module in `app/api/` and are registered in `app/api/router.py`.
- New chess logic goes in `chess_service/` as a function taking a FEN and returning plain data, with a test in `backend/tests/`.
- Feature status shown in the UI must match reality. If a feature is not implemented, the UI says so.
- A model is `available` in `ai/registry.py` only once trained weights and inference code exist.

## Frontend

- `pages/` hold route-level screens; `components/` hold reusable pieces.
- `hooks/useChessGame.js` owns local game state (chess.js). Pages do not touch chess.js directly except `Analysis.jsx`, which parses PGNs.
- `services/models.js` holds static model metadata. When training exists, replace it with data from `GET /api/models`.
- `context/ModelContext.jsx` stores the selected model and persists it in `localStorage`.

## Krith 700 prediction path

`POST /api/moves/predict` -> `api/moves.py` -> `ai/predictor.predict_moves_detailed` -> model probabilities
(Black mirrored) -> `ai/tactics.assess_all_moves` -> ranked, safe-first result. See `docs/tactics.md`.
