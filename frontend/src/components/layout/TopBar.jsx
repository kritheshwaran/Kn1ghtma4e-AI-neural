import ModelSelector from '../common/ModelSelector.jsx';
import StatusBadge from '../common/StatusBadge.jsx';
import useBackendHealth from '../../hooks/useBackendHealth.js';

const LABELS = {
  checking: 'Checking backend…',
  online: 'Backend online',
  offline: 'Backend offline',
};

export default function TopBar({ onMenuClick }) {
  const { status } = useBackendHealth();

  return (
    <header className="sticky top-0 z-20 flex flex-wrap items-center gap-3 border-b border-ink-700 bg-ink-950/90 px-4 py-3 backdrop-blur sm:px-6 lg:px-8">
      <button
        type="button"
        onClick={onMenuClick}
        className="btn-secondary lg:hidden"
        aria-label="Open navigation menu"
      >
        Menu
      </button>

      <div className="ml-auto flex flex-wrap items-center gap-3">
        <ModelSelector compact />
        <StatusBadge tone={status}>{LABELS[status]}</StatusBadge>
      </div>
    </header>
  );
}
