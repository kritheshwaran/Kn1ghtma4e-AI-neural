# Roadmap

Status legend: DONE, NEXT, PLANNED.

| # | Milestone | Status |
|---|-----------|--------|
| 1 | Foundation: app shell, board, API skeleton, tests | DONE |
| 1b | Krith 700 trained and playable; tactical safety layer (Phase 2) | DONE |
| 2 | Frontend: move navigation, promotion chooser, layout fix, PGN export (Phases 3-6) | NEXT |
| 2b | Chess.com import in the app (fetch, parse, store) and Alembic migrations | PLANNED |
| 3 | Stockfish UCI wrapper, per-move evaluation, centipawn loss | PLANNED |
| 4 | Game scoring and selection into `data/selected_games/` | PLANNED |
| 5 | Feature extraction and first Krith 700 model (scikit-learn) | PLANNED |
| 6 | Krith 1500 trained on selected games, compared with Krith 700 | PLANNED |
| 7 | PyTorch move-prediction models | PLANNED |
| 8 | Models playable in the UI; real data on Profile and Comparison pages | PLANNED |
| 9 | Frontend tests, CI, authentication if multi-user | PLANNED |

Rule: finish and test each milestone before starting the next.

## Open questions for milestone 2

- Fetch via the public Chess.com API (monthly archives) and respect its rate limits.
- Decide the unique key for a game (`source` + `external_id` is already reserved in the `games` table).


## Krith 700 imitation (done) / next
- Done: tactics off by default, explicit fallback, experimental ranker, held-out imitation evaluation, replay, self-play, UI notice.
- Next: run the evaluators on your real model and games; promote the ranker only if it wins on held-out games.
- Still pending from the older handoff: move navigation, promotion chooser, layout fix, PGN export, Krith 1500.

- Krith 700 default is now the history-aware ranker (+14.8 top-1 points over the original classifier on held-out games). See docs/real_data_evaluation.md.
