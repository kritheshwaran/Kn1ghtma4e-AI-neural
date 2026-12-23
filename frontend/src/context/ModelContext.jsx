import { createContext, useCallback, useContext, useMemo, useState } from 'react';

import { DEFAULT_MODEL_ID, getModel, MODELS } from '../services/models.js';

const STORAGE_KEY = 'kn1ghtma4e.selectedModel';

const ModelContext = createContext(null);

function readStoredModelId() {
  try {
    const stored = localStorage.getItem(STORAGE_KEY);
    return MODELS.some((m) => m.id === stored) ? stored : DEFAULT_MODEL_ID;
  } catch {
    return DEFAULT_MODEL_ID;
  }
}

export function ModelProvider({ children }) {
  const [selectedModelId, setSelectedModelId] = useState(readStoredModelId);

  const selectModel = useCallback((id) => {
    setSelectedModelId(id);
    try {
      localStorage.setItem(STORAGE_KEY, id);
    } catch {
      // Storage can be unavailable (private mode); the selection still works for this session.
    }
  }, []);

  const value = useMemo(
    () => ({ selectedModel: getModel(selectedModelId), selectModel }),
    [selectedModelId, selectModel],
  );

  return <ModelContext.Provider value={value}>{children}</ModelContext.Provider>;
}

export function useSelectedModel() {
  const context = useContext(ModelContext);
  if (!context) {
    throw new Error('useSelectedModel must be used inside <ModelProvider>');
  }
  return context;
}
