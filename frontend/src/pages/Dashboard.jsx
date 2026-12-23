import { Link } from 'react-router-dom';

import PageHeader from '../components/common/PageHeader.jsx';
import StatusBadge from '../components/common/StatusBadge.jsx';
import { useSelectedModel } from '../context/ModelContext.jsx';
import useBackendHealth from '../hooks/useBackendHealth.js';

const FEATURES = [
  { name: 'Play on a local board', tone: 'ready', label: 'Working' },
  { name: 'Analyze a pasted PGN move by move', tone: 'ready', label: 'Working' },
  { name: 'Import Chess.com games', tone: 'planned', label: 'Planned' },
  { name: 'Stockfish analysis', tone: 'planned', label: 'Planned' },
  { name: 'Krith 700 model', tone: 'ready', label: 'Working' },
  { name: 'Krith 1500 model', tone: 'soon', label: 'Coming soon' },
];

const QUICK_LINKS = [
  { to: '/play', title: 'Play Chess', text: 'Start a game on the board.' },
  { to: '/import', title: 'Import Games', text: 'See how Chess.com import will work.' },
  { to: '/analysis', title: 'Analysis', text: 'Step through a PGN.' },
  { to: '/models', title: 'Model Comparison', text: 'Krith 700 vs Krith 1500.' },
];

export default function Dashboard() {
  const { selectedModel } = useSelectedModel();
  const { status, info } = useBackendHealth();

  return (
    <div>
      <PageHeader
        title="Welcome to Kn1ghtma4e AI"
        subtitle="A personalized chess AI that will learn your playing style from your Chess.com games. This is the foundation build: the board and navigation work, the AI models do not exist yet."
      />

      <div className="grid gap-4 sm:grid-cols-3">
        <div className="card">
          <p className="text-xs uppercase tracking-wide text-ink-400">Backend</p>
          <p className="mt-2 text-lg font-semibold text-white capitalize">{status}</p>
          <p className="mt-1 text-xs text-ink-400">
            {info ? `${info.service} v${info.version}` : 'Start the FastAPI server to connect.'}
          </p>
        </div>
        <div className="card">
          <p className="text-xs uppercase tracking-wide text-ink-400">Games imported</p>
          <p className="mt-2 text-lg font-semibold text-white">None</p>
          <p className="mt-1 text-xs text-ink-400">Import is not implemented yet.</p>
        </div>
        <div className="card">
          <p className="text-xs uppercase tracking-wide text-ink-400">Selected model</p>
          <p className="mt-2 text-lg font-semibold text-white">{selectedModel.name}</p>
          {selectedModel.available ? (
            <p className="mt-1 text-xs text-accent-400">Trained and playable</p>
          ) : (
            <p className="mt-1 text-xs text-warn-400">Not trained yet</p>
          )}
        </div>
      </div>

      <div className="mt-6 grid gap-6 lg:grid-cols-2">
        <section className="card">
          <h2 className="mb-4 text-base font-semibold text-white">Quick actions</h2>
          <div className="grid gap-3 sm:grid-cols-2">
            {QUICK_LINKS.map((link) => (
              <Link
                key={link.to}
                to={link.to}
                className="rounded-lg border border-ink-700 p-3 transition-colors hover:border-accent-600 hover:bg-ink-800"
              >
                <p className="text-sm font-medium text-white">{link.title}</p>
                <p className="mt-0.5 text-xs text-ink-400">{link.text}</p>
              </Link>
            ))}
          </div>
        </section>

        <section className="card">
          <h2 className="mb-4 text-base font-semibold text-white">Feature status</h2>
          <ul className="flex flex-col gap-3">
            {FEATURES.map((feature) => (
              <li key={feature.name} className="flex items-center justify-between gap-3 text-sm">
                <span>{feature.name}</span>
                <StatusBadge tone={feature.tone}>{feature.label}</StatusBadge>
              </li>
            ))}
          </ul>
        </section>
      </div>
    </div>
  );
}
