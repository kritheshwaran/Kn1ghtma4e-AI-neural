import { useSelectedModel } from '../../context/ModelContext.jsx';
import { MODELS } from '../../services/models.js';

/** Segmented control to choose Krith 700 or Krith 1500. */
export default function ModelSelector({ compact = false }) {
  const { selectedModel, selectModel } = useSelectedModel();

  return (
    <div
      role="radiogroup"
      aria-label="Personal AI model"
      className="inline-flex rounded-lg border border-ink-700 bg-ink-900 p-1"
    >
      {MODELS.map((model) => {
        const active = model.id === selectedModel.id;
        return (
          <button
            key={model.id}
            type="button"
            role="radio"
            aria-checked={active}
            onClick={() => selectModel(model.id)}
            className={`rounded-md px-3 py-1.5 text-sm font-medium transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-accent-400 ${
              active ? 'bg-ink-700 text-white' : 'text-ink-300 hover:text-white'
            }`}
          >
            {model.name}
            {!compact && !model.available && (
              <span className="ml-2 text-xs font-normal text-warn-400">soon</span>
            )}
          </button>
        );
      })}
    </div>
  );
}
