import StatusBadge from '../common/StatusBadge.jsx';

export const OPPONENTS = [
  {
    id: 'human',
    name: 'Local 2-player',
    description: 'Both sides are played on this board.',
    available: true,
  },
  {
    id: 'random',
    name: 'Random Mover (test bot)',
    description: 'Plays a random legal move.',
    available: true,
  },
  {
    id: 'krith_700',
    name: 'Krith 700',
    description: 'Your personal AI trained on all your games.',
    available: true,
  },
  {
    id: 'krith_1500',
    name: 'Krith 1500',
    description: 'Your strongest playing patterns.',
    available: false,
  },
];

export default function BotSelector({ value, onChange }) {
  return (
    <fieldset>
      <legend className="mb-2 text-sm font-medium text-white">Opponent</legend>
      <div className="flex flex-col gap-2">
        {OPPONENTS.map((opponent) => {
          const selected = value === opponent.id;
          return (
            <label
              key={opponent.id}
              className={`flex items-start gap-3 rounded-lg border p-3 text-sm transition-colors ${
                opponent.available ? 'cursor-pointer' : 'cursor-not-allowed opacity-60'
              } ${
                selected ? 'border-accent-500 bg-accent-500/10' : 'border-ink-700 hover:bg-ink-800'
              }`}
            >
              <input
                type="radio"
                name="opponent"
                value={opponent.id}
                checked={selected}
                disabled={!opponent.available}
                onChange={() => onChange(opponent.id)}
                className="mt-1 accent-teal-400"
              />
              <span className="flex-1">
                <span className="flex flex-wrap items-center gap-2 font-medium text-white">
                  {opponent.name}
                  {!opponent.available && <StatusBadge tone="soon">Coming soon</StatusBadge>}
                </span>
                <span className="mt-0.5 block text-xs text-ink-400">{opponent.description}</span>
              </span>
            </label>
          );
        })}
      </div>
    </fieldset>
  );
}
