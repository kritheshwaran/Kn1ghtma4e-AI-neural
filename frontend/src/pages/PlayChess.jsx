import { useEffect, useState } from 'react';

import BotSelector from '../components/chess/BotSelector.jsx';
import ChessBoardPanel from '../components/chess/ChessBoardPanel.jsx';
import MoveHistory from '../components/chess/MoveHistory.jsx';
import PageHeader from '../components/common/PageHeader.jsx';
import useChessGame from '../hooks/useChessGame.js';
import { predictMoves } from '../services/api.js';

const DEFAULT_OPPONENT = 'random';
const DEFAULT_SIDE = 'white';
const BOT_DELAY_MS = 450;
const PROMOTION_CHOICES = [
  { value: 'q', label: 'Queen' },
  { value: 'r', label: 'Rook' },
  { value: 'b', label: 'Bishop' },
  { value: 'n', label: 'Knight' },
];

export default function PlayChess() {
  const game = useChessGame();
  const {
    fen, turn, history, historyUci, currentPly, totalPlies, isAtLatest, isGameOver,
    statusText, makeMove, getLegalMoves, undo, reset, goToPly,
    previousMove, nextMove, firstMove, lastMove, exportPGN,
  } = game;

  const [opponent, setOpponent] = useState(DEFAULT_OPPONENT);
  const [playerSide, setPlayerSide] = useState(DEFAULT_SIDE);
  const [flipped, setFlipped] = useState(false);
  const [isThinking, setIsThinking] = useState(false);
  const [botError, setBotError] = useState('');
  const [botNotice, setBotNotice] = useState('');
  const [pendingPromotion, setPendingPromotion] = useState(null);
  const [modelEngine, setModelEngine] = useState('');
  const [variety, setVariety] = useState(false);

  const movesKey = historyUci.join(' ');
  const playerTurnChar = playerSide === 'white' ? 'w' : 'b';
  const vsBot = opponent !== 'human';
  const orientation = flipped
    ? (playerSide === 'white' ? 'black' : 'white')
    : playerSide;

  // Random bot only moves at the live end of the game, never while reviewing history.
  useEffect(() => {
    if (opponent !== 'random' || isGameOver || !isAtLatest || turn === playerTurnChar) {
      return undefined;
    }

    const timer = setTimeout(() => {
      const moves = getLegalMoves();
      if (moves.length === 0) return;
      const pick = moves[Math.floor(Math.random() * moves.length)];
      makeMove(pick.from, pick.to, pick.promotion);
    }, BOT_DELAY_MS);

    return () => clearTimeout(timer);
  }, [opponent, isGameOver, isAtLatest, turn, playerTurnChar, fen, getLegalMoves, makeMove]);

  // Krith 700 uses the personalised prediction only; tactics are explicitly disabled.
  useEffect(() => {
    if (opponent !== 'krith_700' || isGameOver || !isAtLatest || turn === playerTurnChar) {
      return undefined;
    }

    const controller = new AbortController();

    async function playModelMove() {
      setIsThinking(true);
      setBotError('');
      setBotNotice('');
      try {
        const response = await predictMoves(fen, 5, {
          signal: controller.signal,
          moves: movesKey ? movesKey.split(' ') : [],
          sample: variety,
        });
        if (controller.signal.aborted) return;

        const bestMove = response.predictions?.[0];
        if (!bestMove) throw new Error('Krith 700 returned no legal predictions.');
        setModelEngine(response.engine ? `${response.engine}${response.history_used ? ' + game history' : ''}` : '');

        if (response.fallback_used) {
          setBotNotice('No learned move was available in this position. Krith 700 selected an arbitrary legal move; this is not a style prediction.');
        }

        const uci = bestMove.uci;
        const success = makeMove(uci.slice(0, 2), uci.slice(2, 4), uci.length === 5 ? uci[4] : undefined);
        if (!success) throw new Error('Krith 700 returned an invalid move.');
      } catch (error) {
        if (error.name !== 'AbortError') setBotError(error.message || 'Krith 700 prediction failed.');
      } finally {
        if (!controller.signal.aborted) setIsThinking(false);
      }
    }

    playModelMove();
    return () => controller.abort();
  }, [opponent, variety, fen, movesKey, turn, playerTurnChar, isGameOver, isAtLatest, makeMove]);

  function handleDrop(from, to, piece) {
    if (isGameOver || isThinking || !isAtLatest || (vsBot && turn !== playerTurnChar)) return false;

    const isPawnPromotion = (piece === 'wP' && to[1] === '8') || (piece === 'bP' && to[1] === '1');
    if (isPawnPromotion) {
      // Only offer the chooser when this really is a legal promotion move.
      const legal = getLegalMoves().some((m) => m.from === from && m.to === to && m.promotion);
      if (!legal) return false;
      setPendingPromotion({ from, to });
      return false;
    }
    return makeMove(from, to);
  }

  function choosePromotion(piece) {
    if (!pendingPromotion) return;
    const { from, to } = pendingPromotion;
    const moved = makeMove(from, to, piece);
    if (!moved) setBotError('That promotion move is not legal in the current position.');
    setPendingPromotion(null);
  }

  function handleNewGame() {
    setBotError(''); setBotNotice(''); setPendingPromotion(null); reset();
  }

  function handleResetAll() {
    setOpponent(DEFAULT_OPPONENT); setPlayerSide(DEFAULT_SIDE); setFlipped(false);
    setBotError(''); setBotNotice(''); setPendingPromotion(null); reset();
  }

  function handleUndo() {
    const liveTurn = totalPlies % 2 === 0 ? 'w' : 'b';
    const plies = vsBot && liveTurn === playerTurnChar ? 2 : 1;
    setBotError(''); setBotNotice(''); setPendingPromotion(null);
    // Undo always applies to the live end of the game.
    undo(plies);
  }

  function handleOpponentChange(id) {
    setOpponent(id); setBotError(''); setBotNotice(''); setIsThinking(false); setPendingPromotion(null); reset();
  }

  function handleSideChange(side) {
    setPlayerSide(side); setFlipped(false); setBotError(''); setBotNotice(''); setPendingPromotion(null); reset();
  }

  function handleExportPGN() {
    const pgn = exportPGN();
    if (!pgn) {
      setBotNotice('There are no moves to export yet.');
      return;
    }
    const blob = new Blob([pgn], { type: 'application/x-chess-pgn;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `kn1ghtma4e-game-${new Date().toISOString().replace(/[:.]/g, '-')}.pgn`;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(url);
  }

  const boardInteractive = !isGameOver && !isThinking && isAtLatest && !pendingPromotion && (!vsBot || turn === playerTurnChar);

  return (
    <div>
      <PageHeader title="Play Chess" subtitle="Play against your personal chess AI or another player." />

      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_340px]">
        <section aria-label="Chessboard">
          <ChessBoardPanel fen={fen} orientation={orientation} onPieceDrop={handleDrop} interactive={boardInteractive} />

          <p className={`mt-4 text-center text-sm font-medium ${isGameOver ? 'text-warn-400' : 'text-ink-200'}`} role="status">
            {isThinking ? 'Krith 700 is thinking...' : !isAtLatest ? `Reviewing position ${currentPly} of ${totalPlies}` : statusText}
          </p>

          {botNotice && !botError && <p className="mt-2 text-center text-sm text-warn-400" role="status">{botNotice}</p>}
          {botError && <p className="mt-2 text-center text-sm text-red-400" role="alert">{botError}</p>}

          <div className="mt-4 flex flex-wrap items-center justify-center gap-2" aria-label="Move navigation">
            <button type="button" className="btn-secondary" onClick={firstMove} disabled={currentPly === 0 || isThinking} aria-label="Go to start">|← First</button>
            <button type="button" className="btn-secondary" onClick={previousMove} disabled={currentPly === 0 || isThinking} aria-label="Previous move">← Previous</button>
            <span className="px-2 text-xs text-ink-400 tabular-nums">{currentPly} / {totalPlies}</span>
            <button type="button" className="btn-secondary" onClick={nextMove} disabled={currentPly === totalPlies || isThinking} aria-label="Next move">Next →</button>
            <button type="button" className="btn-secondary" onClick={lastMove} disabled={currentPly === totalPlies || isThinking} aria-label="Go to latest">Last →|</button>
          </div>

          {pendingPromotion && (
            <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4" role="dialog" aria-modal="true" aria-labelledby="promotion-title">
              <div className="w-full max-w-sm rounded-xl border border-ink-600 bg-ink-900 p-5 shadow-2xl">
                <h2 id="promotion-title" className="mb-4 text-lg font-semibold text-white">Choose promotion piece</h2>
                <div className="grid grid-cols-2 gap-2">
                  {PROMOTION_CHOICES.map((choice) => (
                    <button key={choice.value} type="button" className="btn-secondary" onClick={() => choosePromotion(choice.value)}>{choice.label}</button>
                  ))}
                </div>
                <button type="button" className="mt-3 w-full text-sm text-ink-300 hover:text-white" onClick={() => setPendingPromotion(null)}>Cancel</button>
              </div>
            </div>
          )}
        </section>

        <aside className="flex flex-col gap-4">
          <div className="card flex flex-col gap-5">
            <BotSelector value={opponent} onChange={handleOpponentChange} />

            <fieldset>
              <legend className="mb-2 text-sm font-medium text-white">Your side</legend>
              <div className="inline-flex rounded-lg border border-ink-700 p-1">
                {['white', 'black'].map((side) => (
                  <button key={side} type="button" onClick={() => handleSideChange(side)} className={`rounded-md px-3 py-1.5 text-sm font-medium capitalize ${playerSide === side ? 'bg-ink-700 text-white' : 'text-ink-300 hover:text-white'}`}>{side}</button>
                ))}
              </div>
              {!vsBot && <p className="mt-1 text-xs text-ink-400">Both players use this board.</p>}
            </fieldset>

            <div className="flex flex-wrap gap-2">
              <button type="button" className="btn-primary" onClick={handleNewGame}>New Game</button>
              <button type="button" className="btn-secondary" onClick={handleResetAll}>Reset</button>
              <button type="button" className="btn-secondary" onClick={handleUndo} disabled={history.length === 0 || isThinking}>Undo</button>
              <button type="button" className="btn-secondary" onClick={() => setFlipped((value) => !value)}>Flip board</button>
              <button type="button" className="btn-secondary" onClick={handleExportPGN} disabled={history.length === 0}>Export PGN</button>
            </div>
            <p className="-mt-2 text-xs text-ink-400">New Game keeps your settings. Reset restores defaults. Navigation reviews the game without changing it.</p>
          </div>

          <div className="card">
            <h2 className="mb-3 text-sm font-medium text-white">Move history</h2>
            <MoveHistory moves={history} activePly={currentPly} onSelectPly={goToPly} />
          </div>

          <div className="card">
            <h2 className="text-sm font-medium text-white">Personal AI models</h2>
            <p className="mt-2 text-xs text-green-400">Krith 700 — Available</p>
            <label className="mt-2 flex items-center gap-2 text-xs text-ink-200">
              <input type="checkbox" checked={variety} onChange={(event) => setVariety(event.target.checked)} />
              Human-like variety (sample moves instead of always the top one)
            </label>
            {modelEngine && <p className="mt-1 text-xs text-ink-400">Last move chosen by: {modelEngine}. No tactical override.</p>}
            <p className="mt-1 text-xs text-ink-400">Krith 1500 — Coming soon</p>
          </div>
        </aside>
      </div>
    </div>
  );
}
