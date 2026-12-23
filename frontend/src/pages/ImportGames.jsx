import ComingSoon from '../components/common/ComingSoon.jsx';
import PageHeader from '../components/common/PageHeader.jsx';
import StatusBadge from '../components/common/StatusBadge.jsx';

const STEPS = [
  { title: 'Enter your Chess.com username', text: 'Public games are fetched from the Chess.com API.' },
  { title: 'Download and store games', text: 'PGNs are saved to the database and to data/raw.' },
  { title: 'Analyze with Stockfish', text: 'Centipawn loss and mistakes are computed per move.' },
  { title: 'Select training games', text: 'Krith 700 uses all games; Krith 1500 uses the best ones.' },
];

export default function ImportGames() {
  return (
    <div>
      <PageHeader
        title="Import Games"
        subtitle="Bring your Chess.com game history into Kn1ghtma4e AI."
      />

      <div className="mb-6">
        <ComingSoon title="Game import is not implemented yet">
          The form below is disabled. Nothing is downloaded or stored.
        </ComingSoon>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <form className="card flex flex-col gap-4" onSubmit={(e) => e.preventDefault()}>
          <div>
            <label htmlFor="chesscom-username" className="mb-1 block text-sm font-medium text-white">
              Chess.com username
            </label>
            <input
              id="chesscom-username"
              type="text"
              disabled
              placeholder="your_username"
              className="w-full rounded-lg border border-ink-700 bg-ink-950 px-3 py-2 text-sm text-ink-200 placeholder:text-ink-500 disabled:opacity-50"
            />
          </div>
          <button type="submit" className="btn-primary self-start" disabled>
            Import games
          </button>
        </form>

        <section className="card">
          <h2 className="mb-4 text-base font-semibold text-white">Planned pipeline</h2>
          <ol className="flex flex-col gap-4">
            {STEPS.map((step, index) => (
              <li key={step.title} className="flex gap-3">
                <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-ink-700 text-xs font-semibold text-white">
                  {index + 1}
                </span>
                <div>
                  <p className="flex flex-wrap items-center gap-2 text-sm font-medium text-white">
                    {step.title} <StatusBadge tone="planned">Planned</StatusBadge>
                  </p>
                  <p className="mt-0.5 text-xs text-ink-400">{step.text}</p>
                </div>
              </li>
            ))}
          </ol>
        </section>
      </div>
    </div>
  );
}
