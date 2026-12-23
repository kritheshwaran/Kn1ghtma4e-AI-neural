const STYLES = {
  online: 'border-accent-600/40 bg-accent-500/10 text-accent-400',
  offline: 'border-red-500/40 bg-red-500/10 text-red-400',
  checking: 'border-ink-600 bg-ink-800 text-ink-300',
  soon: 'border-warn-500/40 bg-warn-500/10 text-warn-400',
  ready: 'border-accent-600/40 bg-accent-500/10 text-accent-400',
  planned: 'border-ink-600 bg-ink-800 text-ink-300',
};

export default function StatusBadge({ tone = 'planned', children }) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border px-2.5 py-0.5 text-xs font-medium ${
        STYLES[tone] ?? STYLES.planned
      }`}
    >
      {children}
    </span>
  );
}
