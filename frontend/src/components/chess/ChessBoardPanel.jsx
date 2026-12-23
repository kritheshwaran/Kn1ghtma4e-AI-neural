import { Chessboard } from 'react-chessboard';

const DARK_SQUARE = { backgroundColor: '#3b6a73' };
const LIGHT_SQUARE = { backgroundColor: '#cfe3e1' };

/** Thin wrapper around react-chessboard with the app's theme applied. */
export default function ChessBoardPanel({
  fen,
  orientation = 'white',
  onPieceDrop,
  interactive = true,
}) {
  return (
    <div className="mx-auto w-full max-w-[640px] overflow-hidden rounded-lg border border-ink-700 shadow-lg">
      <Chessboard
        id="kn1ghtma4e-board"
        position={fen}
        boardOrientation={orientation}
        arePiecesDraggable={interactive}
        onPieceDrop={onPieceDrop}
        customDarkSquareStyle={DARK_SQUARE}
        customLightSquareStyle={LIGHT_SQUARE}
        animationDuration={150}
      />
    </div>
  );
}
