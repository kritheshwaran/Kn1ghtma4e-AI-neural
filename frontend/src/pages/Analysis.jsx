import { useMemo, useState } from 'react';
import { Chess } from 'chess.js';

import ChessBoardPanel from '../components/chess/ChessBoardPanel.jsx';
import MoveHistory from '../components/chess/MoveHistory.jsx';
import ComingSoon from '../components/common/ComingSoon.jsx';
import PageHeader from '../components/common/PageHeader.jsx';

const START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const SAMPLE_PGN = '1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6';

/** Parse a PGN into SAN moves and the FEN before/after every move. */
function parsePgn(text) {
  const game = new Chess();
  game.loadPgn(text);
  const verbose = game.history({ verbose: true });
  const fens = [verbose.length > 0 ? verbose[0].before : game.fen()];
  verbose.forEach((move) => fens.push(move.after));
  return { moves: verbose.map((m) => m.san), fens };
}

export default function Analysis() {
  const [pgnText, setPgnText] = useState('');
  const [loaded, setLoaded] = useState({ moves: [], fens: [START_FEN] });
  const [ply, setPly] = useState(0);
  const [error, setError] = useState('');

  const lastPly = loaded.moves.length;
  const fen = loaded.fens[ply] ?? START_FEN;

  const hasGame = useMemo(() => loaded.moves.length > 0, [loaded]);

  function handleLoad() {
    try {
      const parsed = parsePgn(pgnText);
      if (parsed.moves.length === 0) {
        setError('No moves were found in that PGN.');
        return;
      }
      setLoaded(parsed);
      setPly(0);
      setError('');
    } catch {
      setError('That PGN could not be parsed. Check the moves and try again.');
    }
  }

  function handleSample() {
    setPgnText(SAMPLE_PGN);
  }

  return (
    <div>
      <PageHeader
        title="Analysis"
        subtitle="Load a PGN and step through it move by move. Engine analysis is not connected yet."
      />

      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_340px]">
        <section aria-label="Analysis board">
          <ChessBoardPanel fen={fen} interactive={false} />
          <div className="mt-4 flex flex-wrap justify-center gap-2">
            <button type="button" className="btn-secondary" onClick={() => setPly(0)} disabled={ply === 0}>
              « Start
            </button>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => setPly((p) => Math.max(0, p - 1))}
              disabled={ply === 0}
            >
              ‹ Prev
            </button>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => setPly((p) => Math.min(lastPly, p + 1))}
              disabled={ply === lastPly}
            >
              Next ›
            </button>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => setPly(lastPly)}
              disabled={ply === lastPly}
            >
              End »
            </button>
          </div>
          {hasGame && (
            <p className="mt-2 text-center text-xs text-ink-400">
              Move {ply} of {lastPly}
            </p>
          )}
        </section>

        <aside className="flex flex-col gap-4">
          <div className="card flex flex-col gap-3">
            <label htmlFor="pgn-input" className="text-sm font-medium text-white">
              PGN
            </label>
            <textarea
              id="pgn-input"
              value={pgnText}
              onChange={(e) => setPgnText(e.target.value)}
              rows={6}
              placeholder="Paste a PGN here, e.g. 1. e4 e5 2. Nf3 Nc6"
              className="w-full rounded-lg border border-ink-700 bg-ink-950 p-3 font-mono text-sm text-ink-200 placeholder:text-ink-500"
            />
            {error && (
              <p className="text-sm text-red-400" role="alert">
                {error}
              </p>
            )}
            <div className="flex gap-2">
              <button type="button" className="btn-primary" onClick={handleLoad} disabled={!pgnText.trim()}>
                Load PGN
              </button>
              <button type="button" className="btn-secondary" onClick={handleSample}>
                Use sample
              </button>
            </div>
          </div>

          <div className="card">
            <h2 className="mb-3 text-sm font-medium text-white">Moves</h2>
            <MoveHistory moves={loaded.moves} activePly={ply} onSelectPly={setPly} />
          </div>

          <ComingSoon title="Stockfish analysis is not available yet">
            Evaluation, best moves and centipawn loss will appear here once the engine is connected.
          </ComingSoon>
        </aside>
      </div>
    </div>
  );
}
