import { useCallback, useRef, useState } from 'react';
import { Chess } from 'chess.js';

function describeStatus(game) {
  const turn = game.turn() === 'w' ? 'White' : 'Black';
  const other = game.turn() === 'w' ? 'Black' : 'White';

  if (game.isCheckmate()) return `Checkmate. ${other} wins.`;
  if (game.isStalemate()) return 'Draw by stalemate.';
  if (game.isInsufficientMaterial()) return 'Draw by insufficient material.';
  if (game.isThreefoldRepetition()) return 'Draw by threefold repetition.';
  if (game.isDraw()) return 'Draw.';
  return game.inCheck() ? `${turn} to move (in check).` : `${turn} to move.`;
}

function buildPosition(fullGame, ply) {
  const viewGame = new Chess();
  const verboseMoves = fullGame.history({ verbose: true }).slice(0, ply);

  for (const move of verboseMoves) {
    viewGame.move({ from: move.from, to: move.to, promotion: move.promotion });
  }

  return viewGame;
}

function takeSnapshot(fullGame, currentPly) {
  const allMoves = fullGame.history();
  const viewGame = buildPosition(fullGame, currentPly);

  return {
    fen: viewGame.fen(),
    turn: viewGame.turn(),
    history: allMoves,
    historyUci: fullGame.history({ verbose: true }).map((m) => `${m.from}${m.to}${m.promotion || ''}`),
    currentPly,
    totalPlies: allMoves.length,
    isAtLatest: currentPly === allMoves.length,
    isGameOver: viewGame.isGameOver(),
    statusText: describeStatus(viewGame),
  };
}

/** Local chess game state with review navigation over the complete game. */
export default function useChessGame() {
  const gameRef = useRef(new Chess());
  const [snapshot, setSnapshot] = useState(() => takeSnapshot(gameRef.current, 0));

  const sync = useCallback((ply = gameRef.current.history().length) => {
    setSnapshot(takeSnapshot(gameRef.current, ply));
  }, []);

  /** Returns true if the move was legal and played. New moves are only allowed at the live end. */
  const makeMove = useCallback((from, to, promotion) => {
    if (snapshot.currentPly !== gameRef.current.history().length) return false;
    try {
      gameRef.current.move({ from, to, promotion });
    } catch {
      return false;
    }
    sync();
    return true;
  }, [snapshot.currentPly, sync]);

  const getLegalMoves = useCallback(() => gameRef.current.moves({ verbose: true }), []);

  const goToPly = useCallback((ply) => {
    const total = gameRef.current.history().length;
    const safePly = Math.max(0, Math.min(total, Number(ply) || 0));
    sync(safePly);
  }, [sync]);

  const previousMove = useCallback(() => {
    goToPly(snapshot.currentPly - 1);
  }, [goToPly, snapshot.currentPly]);

  const nextMove = useCallback(() => {
    goToPly(snapshot.currentPly + 1);
  }, [goToPly, snapshot.currentPly]);

  const firstMove = useCallback(() => goToPly(0), [goToPly]);
  const lastMove = useCallback(() => goToPly(gameRef.current.history().length), [goToPly]);

  /** Undo up to `plies` half-moves from the actual end of the game. */
  const undo = useCallback((plies = 1) => {
    for (let i = 0; i < plies; i += 1) {
      if (!gameRef.current.undo()) break;
    }
    sync();
  }, [sync]);

  const reset = useCallback(() => {
    gameRef.current = new Chess();
    sync(0);
  }, [sync]);

  const exportPGN = useCallback(() => gameRef.current.pgn(), []);

  return {
    ...snapshot,
    makeMove,
    getLegalMoves,
    undo,
    reset,
    goToPly,
    previousMove,
    nextMove,
    firstMove,
    lastMove,
    exportPGN,
  };
}
