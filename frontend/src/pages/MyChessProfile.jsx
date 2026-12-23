import { Link } from 'react-router-dom';

import PageHeader from '../components/common/PageHeader.jsx';
import StatusBadge from '../components/common/StatusBadge.jsx';

const PLANNED_INSIGHTS = [
  'Opening repertoire and win rates',
  'Average centipawn loss',
  'Blunder and mistake rate',
  'Accuracy by game phase',
  'Time-control tendencies',
];

export default function MyChessProfile() {
  return (
    <div>
      <PageHeader
        title="My Chess Profile"
        subtitle="A summary of your playing style, built from your imported games."
      />

      <div className="card mb-6 text-center">
        <p className="text-base font-medium text-white">No profile yet</p>
        <p className="mx-auto mt-1 max-w-md text-sm text-ink-400">
          Your profile needs imported games, and game import is not implemented yet.
        </p>
        <Link to="/import" className="btn-secondary mt-4">
          View import plans
        </Link>
      </div>

      <section className="card">
        <h2 className="mb-4 text-base font-semibold text-white">Planned insights</h2>
        <ul className="flex flex-col gap-3">
          {PLANNED_INSIGHTS.map((item) => (
            <li key={item} className="flex items-center justify-between gap-3 text-sm">
              <span>{item}</span>
              <StatusBadge tone="planned">Planned</StatusBadge>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}
