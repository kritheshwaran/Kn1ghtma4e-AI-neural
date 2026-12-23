# Play page controls update

The Play page now supports:

- First, Previous, Next and Last navigation through the recorded game.
- Clicking a move in Move History to display the position after that ply.
- Reviewing earlier positions without changing the live game. New moves are accepted only at the latest position.
- A promotion chooser for Queen, Rook, Bishop or Knight.
- Export PGN for the complete recorded game.
- Move-history auto-scroll contained inside its own scrollable panel. The page does not use `scrollIntoView()` for move updates.

## Verify locally

From `frontend/`:

```powershell
npm install
npm run build
npm run dev -- --port 5174
```

Manual checks:

1. Play a game against Krith 700 and against Local 2-player.
2. Use First / Previous / Next / Last and click individual moves in the history.
3. Confirm the board changes while the game history remains intact; return to Last before making another move.
4. Promote a pawn and choose each available piece in separate test games.
5. Export PGN and open the downloaded `.pgn` in a text editor or chess GUI.
6. Play several moves while watching the browser page position. Only the move-history panel should scroll as needed.

Krith 700's actual imitation quality is a separate model-evaluation question. Use `python -m app.evaluation.imitation` and `python -m app.evaluation.replay` on the real dataset; self-play is supplementary and does not prove imitation.
