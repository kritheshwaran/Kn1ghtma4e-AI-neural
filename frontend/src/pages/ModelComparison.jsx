import ComingSoon from '../components/common/ComingSoon.jsx';
import PageHeader from '../components/common/PageHeader.jsx';
import StatusBadge from '../components/common/StatusBadge.jsx';
import { useSelectedModel } from '../context/ModelContext.jsx';
import { MODEL_LABEL_NOTE, MODELS } from '../services/models.js';

const ROWS = [
  { label: 'Tagline', get: (m) => m.tagline },
  { label: 'Training data', get: (m) => m.trainingData },
  { label: 'Game selection', get: (m) => m.selection },
  { label: 'Goal', get: (m) => m.purpose },
  { label: 'Playing strength', get: () => 'Not measured. The number is a label only.' },
];

export default function ModelComparison() {
  const { selectedModel, selectModel } = useSelectedModel();

  return (
    <div>
      <PageHeader
        title="Model Comparison"
        subtitle="How the two personal AI models are designed to differ."
      />

      <div className="mb-6">
        <ComingSoon title="Krith 700 is trained; Krith 1500 is not trained yet">
          {MODEL_LABEL_NOTE} Stockfish is used only to analyze games, never as your personal AI.
        </ComingSoon>
      </div>

      <div className="grid gap-4 sm:grid-cols-2">
        {MODELS.map((model) => {
          const active = model.id === selectedModel.id;
          return (
            <div
              key={model.id}
              className={`card ${active ? 'border-accent-500/60' : ''}`}
            >
              <div className="flex items-center justify-between gap-3">
                <h2 className="text-lg font-semibold text-white">{model.name}</h2>
                {model.available ? (
                  <StatusBadge tone="ready">Available</StatusBadge>
                ) : (
                  <StatusBadge tone="soon">Coming soon</StatusBadge>
                )}
              </div>
              <p className="mt-1 text-sm text-ink-400">{model.tagline}</p>
              <button
                type="button"
                className={`mt-4 ${active ? 'btn-primary' : 'btn-secondary'}`}
                onClick={() => selectModel(model.id)}
                aria-pressed={active}
              >
                {active ? 'Selected' : 'Select'}
              </button>
            </div>
          );
        })}
      </div>

      <div className="card mt-6 overflow-x-auto">
        <table className="w-full min-w-[480px] text-left text-sm">
          <thead>
            <tr className="border-b border-ink-700 text-ink-400">
              <th className="py-2 pr-4 font-medium" scope="col">
                &nbsp;
              </th>
              {MODELS.map((model) => (
                <th key={model.id} className="py-2 pr-4 font-medium text-white" scope="col">
                  {model.name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {ROWS.map((row) => (
              <tr key={row.label} className="border-b border-ink-800 align-top last:border-0">
                <th className="py-3 pr-4 font-medium text-ink-300" scope="row">
                  {row.label}
                </th>
                {MODELS.map((model) => (
                  <td key={model.id} className="py-3 pr-4">
                    {row.get(model)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
