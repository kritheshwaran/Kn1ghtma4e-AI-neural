/** Honest notice for features that do not exist yet. */
export default function ComingSoon({ title = 'Not available yet', children }) {
  return (
    <div className="rounded-xl border border-warn-500/30 bg-warn-500/5 p-4 text-sm">
      <p className="font-medium text-warn-400">{title}</p>
      {children && <div className="mt-1 text-ink-300">{children}</div>}
    </div>
  );
}
