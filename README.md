# Kn1ghtma4e AI

A personalized chess AI that will learn an individual's playing style from their historical Chess.com games.

> **Status (imitation update).** Krith 700 uses the personal model as its default move selector; tactical overrides are disabled by default. The Play page includes move navigation, a promotion chooser, contained move-history scrolling and PGN export. Krith 700 now plays with a history-aware personal move ranker that matched your real move 39.2% of the time (top-1) on held-out games versus 24.4% for the original classifier; see [docs/real_data_evaluation.md](docs/real_data_evaluation.md). Krith 1500 and Stockfish analysis are not implemented yet.

---

## Table of contents

1. [Project overview](#project-overview)
2. [What works today](#what-works-today)
3. [Technology stack](#technology-stack)
4. [Architecture](#architecture)
5. [Project structure](#project-structure)
6. [Prerequisites](#prerequisites)
7. [Installation (Windows)](#installation-windows)
8. [Running the app](#running-the-app)
9. [Environment configuration](#environment-configuration)
10. [Running the tests](#running-the-tests)
11. [API reference](#api-reference)
12. [Future development roadmap](#future-development-roadmap)
13. [Troubleshooting](#troubleshooting)

---

## Project overview

Kn1ghtma4e AI will eventually contain two personalized models trained on **your** games:

| Model | Trained on | Goal |
|-------|-----------|------|
| **Krith 700** | All imported games | Learn your normal playing style |
| **Krith 1500** | Selected high-quality games (Brilliant moves, engine evaluation, centipawn loss, mistakes) | Learn your strongest playing patterns |

"700" and "1500" are **model labels, not guaranteed Elo ratings.**

**Stockfish** will be used for game analysis and training-data selection. It is an analysis tool, not the personal AI.

## What works today

Implemented in the project (run the local frontend build and browser checks after applying updates):

- React app with a dark, responsive layout: sidebar navigation, six pages, and a model selector.
- **Play Chess**: draggable board, selectable move history, First / Previous / Next / Last navigation, New Game / Reset / Undo / Flip, promotion chooser, PGN export, checkmate and draw detection. Opponents: **Local 2-player**, a **Random Mover** test bot, and **Krith 700**.
- **Krith 700** (personal model): a scikit-learn `SGDClassifier` trained on your Chess.com games, served by `POST /api/moves/predict`. Tactical overrides are disabled by default so the model ranking controls its move choice.
- **Analysis**: paste a PGN and step through it. No engine evaluation yet.
- FastAPI backend: health, move validation, move prediction, model info, CORS, environment-based settings.
- Data pipeline scripts: download Chess.com PGNs (`data_collection/chesscom.py`), build position records (`training/pgn_parser.py`), train the model (`training/train_model.py`).
- SQLAlchemy configuration for PostgreSQL that does not connect until it is used.

Not implemented:

- **Krith 1500** (no training, no game selection).
- **Stockfish** integration (`engine/` is an empty package).
- Importing games through the UI (the API endpoint returns `501`).
- My Chess Profile statistics; saving games to the database.
- The experimental ranker still requires training and real-game evaluation before it can be considered as a replacement for the original classifier.

## How Krith 700 chooses a move

1. **The personal model proposes.** The SGDClassifier gives a probability for each move it has learned. Black positions are mirrored to White's perspective before the model sees them, and the answer is mirrored back.
2. **Legal filtering.** Only legal moves are considered.
3. **No default tactical override.** `use_tactics=false` is the default used by the Play page. The model's highest-ranked legal learned move is selected, even when it is objectively poor. The tactical layer remains an opt-in experiment only.
4. **Fallback.** If the classifier has no learned legal move, the API reports `fallback_used=true`; the fallback is legal but is not a prediction of the player's style.

The goal is behavioural imitation, not engine-strength chess. Use the held-out historical imitation and replay evaluators to measure how closely Krith 700 reproduces your decisions. Self-play is supplementary and is not proof of imitation.

## Technology stack

| Area | Tools |
|------|-------|
| Frontend | React 18, Vite 5, JavaScript, Tailwind CSS 3, React Router 6, react-chessboard 4, chess.js |
| Backend | Python, FastAPI, python-chess, SQLAlchemy 2, pydantic-settings |
| Database | PostgreSQL (optional for now, via `docker-compose.yml`) |
| Future AI | scikit-learn, PyTorch (not installed yet) |
| Chess analysis | Stockfish via UCI (not integrated yet) |

`chess.js` is used in the browser so the board works even when the backend is not running. The backend independently validates moves with python-chess through its API; the frontend does not call those endpoints yet.

## Architecture

```
┌──────────────────────┐        HTTP/JSON         ┌───────────────────────────┐
│  Frontend (Vite)     │ ───────────────────────► │  Backend (FastAPI)        │
│  React + Tailwind    │   http://localhost:8000  │                           │
│  http://localhost:   │ ◄─────────────────────── │  api/          routes     │
│  5173                │                          │  chess_service/ rules     │
└──────────────────────┘                          │  ai/            registry  │
                                                  │  engine/        (planned) │
                                                  │  training/      (planned) │
                                                  │  database/      SQLAlchemy│
                                                  └─────────────┬─────────────┘
                                                                │ (optional)
                                                                ▼
                                                  ┌───────────────────────────┐
                                                  │  PostgreSQL               │
                                                  └───────────────────────────┘
```

Design rules:

- **Thin API layer.** Routes in `backend/app/api/` only translate HTTP to function calls. Chess logic lives in `chess_service/`.
- **Stateless chess service.** Every function takes a FEN string, which keeps it simple to test.
- **Lazy database.** The SQLAlchemy engine is created on first use, never at import time.
- **Independent apps.** The frontend and backend start separately and share nothing but the HTTP API.

## Project structure

```
Kn1ghtma4e-AI/
├── frontend/
│   ├── public/                  favicon
│   ├── src/
│   │   ├── assets/
│   │   ├── components/
│   │   │   ├── chess/           ChessBoardPanel, MoveHistory, BotSelector
│   │   │   ├── layout/          Layout, Sidebar, TopBar, navItems
│   │   │   └── common/          ModelSelector, StatusBadge, PageHeader, ComingSoon
│   │   ├── pages/               Dashboard, PlayChess, ImportGames, Analysis,
│   │   │                        MyChessProfile, ModelComparison
│   │   ├── services/            api.js (backend calls), models.js (model metadata)
│   │   ├── hooks/               useChessGame, useBackendHealth
│   │   ├── context/             ModelContext (selected model)
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   └── index.css
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   ├── tailwind.config.js
│   ├── postcss.config.js
│   └── .env.example
│
├── backend/
│   ├── app/
│   │   ├── api/                 router.py, health.py, games.py, models.py, moves.py
│   │   ├── chess_service/       python-chess logic and move validation
│   │   ├── ai/                  predictor.py (model + tactics), tactics.py, registry.py, compare.py
│   │   ├── engine/              Stockfish/UCI (placeholder package, no code)
│   │   ├── data_collection/     chesscom.py (PGN downloader)
│   │   ├── training/            pgn_parser.py, train_model.py (predict_model.py is deprecated)
│   │   ├── database/            SQLAlchemy base, lazy session, Game model
│   │   ├── schemas/             Pydantic request/response models
│   │   ├── config/              environment-based settings
│   │   └── main.py              FastAPI app factory
│   ├── tests/                   pytest tests
│   ├── requirements.txt
│   ├── requirements-dev.txt
│   ├── pytest.ini
│   └── .env.example
│
├── models/
│   ├── krith_700/               future trained model files
│   └── krith_1500/              future trained model files
│
├── data/
│   ├── raw/                     downloaded games (git-ignored)
│   ├── processed/               analyzed/cleaned data (git-ignored)
│   └── selected_games/          games chosen for Krith 1500 (git-ignored)
│
├── docs/                        architecture, API and roadmap notes
├── docker-compose.yml           optional PostgreSQL
├── .env.example                 used by docker-compose only
├── .gitignore
└── README.md
```

## Prerequisites

Install these separately:

| Software | Version | Needed for | Download |
|----------|---------|------------|----------|
| Python | 3.11 or newer | Backend | https://www.python.org/downloads/ (tick **Add python.exe to PATH**) |
| Node.js (includes npm) | 18 or newer (20+ recommended) | Frontend | https://nodejs.org/ |
| Git | any | Version control (optional) | https://git-scm.com/ |
| Docker Desktop | any | Optional PostgreSQL only | https://www.docker.com/products/docker-desktop/ |
| Stockfish | 16+ | **Not needed yet**; for the future analysis phase | https://stockfishchess.org/download/ |

You do **not** need PostgreSQL or Stockfish to run the current build.

## Installation (Windows)

Use **PowerShell**. Open it in the folder where you extracted the ZIP.

### 1. Backend

```powershell
cd Kn1ghtma4e-AI\backend
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
```

If PowerShell blocks activation with a script-execution error, run this once and retry:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

(Command Prompt users: activate with `.venv\Scripts\activate.bat` instead.)

### 2. Frontend

```powershell
cd ..\frontend
npm install
copy .env.example .env
```

## Running the app

Run the backend and frontend in **two separate terminals**. Each can run without the other.

**Terminal 1: backend** (http://localhost:8000)

```powershell
cd Kn1ghtma4e-AI\backend
.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --port 8000
```

Check it: open http://localhost:8000/api/health. You should see `"status":"ok"`.
Interactive API docs: http://localhost:8000/docs

**Terminal 2: frontend** (http://localhost:5173)

```powershell
cd Kn1ghtma4e-AI\frontend
npm run dev
```

Open http://localhost:5173. If the backend is not running, the app still works and the top bar shows "Backend offline".

Production build of the frontend: `npm run build` (output in `frontend/dist`).

### Optional: PostgreSQL

The backend does not need a database yet. When you want one:

```powershell
cd Kn1ghtma4e-AI
copy .env.example .env
# Edit .env and set POSTGRES_PASSWORD to a password of your choice
docker compose up -d
```

Then set `DATABASE_URL` in `backend\.env`, for example
`postgresql+psycopg2://kn1ghtma4e:YOUR_PASSWORD@localhost:5432/kn1ghtma4e`.

## Environment configuration

Never commit `.env` files. Only the `.env.example` templates are tracked.

**`backend/.env`**

| Variable | Default | Purpose |
|----------|---------|---------|
| `APP_NAME` | `Kn1ghtma4e AI` | Name reported by the API |
| `ENVIRONMENT` | `development` | Label returned by `/api/health` |
| `DEBUG` | `false` | FastAPI debug mode |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated allowed frontend origins |
| `DATABASE_URL` | empty | PostgreSQL URL. Optional for now |

**`frontend/.env`**

| Variable | Default | Purpose |
|----------|---------|---------|
| `VITE_API_BASE_URL` | `http://localhost:8000` | Backend address. Everything in a Vite frontend is public: never put secrets here |

**Root `.env`** (docker-compose only): `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` (you must set the password).

## Running the tests

```powershell
cd Kn1ghtma4e-AI\backend
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pytest
```

The tests cover the health endpoint, CORS, move validation, the model registry, starting without a database, the tactical layer (free pieces, hanging pieces, unsafe captures, checkmate, mate threats), prediction (White and Black, fallback, invalid FEN) and model loading/compatibility. One test loads your real `models/krith_700/move_model.joblib` and is skipped automatically when that file is absent.

### Compare Krith 700 with and without tactics

```powershell
cd Kn1ghtma4e-AI\backend
.venv\Scripts\Activate.ps1
python -m app.ai.compare
python -m app.ai.compare --pgn ..\data\raw\krithesh_007.pgn --username krithesh_007 --limit 2000
```

The second form also samples positions from your games and reports how often the tactical layer changed the model's move and how often each version matches the move you actually played. This command only reads the model.

### Dependency note

`scikit-learn` is pinned to `1.9.0`, the version your Krith 700 model was verified with. A `.joblib` model is a pickle and may fail to load on another scikit-learn version. If you retrain on a different version, update the pin in `backend/requirements.txt`.

## API reference

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/health` | Confirms the backend is running |
| GET | `/api/models` | Lists Krith 700 (available) and Krith 1500 (not yet) |
| POST | `/api/moves/predict` | Body `{"fen", "top_k?", "use_tactics?", "tolerance?"}`. Predicted moves for the side to move. `422` invalid FEN, `503` model missing or incompatible |
| GET | `/api/moves/model-info` | Estimator, number of move classes, scikit-learn version |
| POST | `/api/games/new` | Starting position state |
| POST | `/api/games/legal-moves` | Body `{"fen": "..."}`. Lists legal moves |
| POST | `/api/games/move` | Body `{"fen", "from_square", "to_square", "promotion?"}`. Validates and applies a move. `400` if illegal, `422` if the FEN is invalid |
| POST | `/api/games/import/chesscom` | Always `501 Not Implemented` for now |

Full interactive documentation is served at `/docs` when the backend is running.

## Future development roadmap

1. **Foundation** (this build): app shell, board, API skeleton, tests.
2. **Chess.com import**: fetch a user's public games, parse PGNs, store in PostgreSQL, add Alembic migrations.
3. **Stockfish analysis**: UCI wrapper in `engine/`, per-move evaluation and centipawn loss, mistake classification.
4. **Game selection**: score games (Brilliant moves, evaluation, centipawn loss, mistakes) and write the selection to `data/selected_games/`.
5. **Krith 700**: dataset, scikit-learn model, prediction API; tactical overrides are disabled by default for imitation.
6. **Krith 1500**: train on the selected high-quality games; compare against Krith 700.
7. **Neural models**: PyTorch-based move prediction.
8. **Playing integration**: let the trained models play in the Play Chess page and populate My Chess Profile and Model Comparison with real data.
9. **Quality**: frontend tests, CI, authentication if the app becomes multi-user.

Each step should be tested before the next one starts.

## Troubleshooting

- **`python` is not recognized**: reinstall Python and tick "Add python.exe to PATH", or use `py -m venv .venv`.
- **Frontend shows "Backend offline"**: the backend is not running, or `VITE_API_BASE_URL` / `CORS_ORIGINS` do not match the ports you use.
- **Port 5173 already in use**: Vite is configured with `strictPort`, so it will refuse to start. Close the other process, or change the port in `frontend/vite.config.js` and add the new origin to `CORS_ORIGINS`.
- **`pip install` fails on `psycopg2-binary`**: upgrade pip (`python -m pip install --upgrade pip`) and make sure you use a supported Python version (3.11+).


## Krith 700 personalised imitation
Krith 700 tries to play the move *you* would play (mistakes included); it is not a strength engine and
does not use Stockfish. See [docs/imitation.md](docs/imitation.md) for how it learns, retraining,
evaluation, replay, self-play and the (optional, experimental) ranker.


### Neural training (optional)
See [docs/imitation.md](docs/imitation.md) and `notebooks/krith700_colab.ipynb` for the pretrain-then-fine-tune workflow.
