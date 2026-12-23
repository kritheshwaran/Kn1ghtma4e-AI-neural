// Static description of the two personal AI models.
// Krith 700 is trained and playable (the backend /api/models is the source of truth).
// Krith 1500 is not trained yet.

export const MODEL_LABEL_NOTE =
  'Krith 700 and Krith 1500 are model labels, not guaranteed Elo ratings.';

export const MODELS = [
  {
    id: 'krith_700',
    name: 'Krith 700',
    tagline: 'Your everyday style',
    trainingData: 'All imported games',
    selection: 'None. Every imported game is used.',
    purpose: 'Imitate your normal playing style, including your habits and typical mistakes.',
    available: true,
  },
  {
    id: 'krith_1500',
    name: 'Krith 1500',
    tagline: 'Your strongest patterns',
    trainingData: 'Selected high-quality games',
    selection:
      'Games are chosen using Brilliant moves, engine evaluation, centipawn loss and mistakes.',
    purpose: 'Learn the patterns you play best.',
    available: false,
  },
];

export const DEFAULT_MODEL_ID = MODELS[0].id;

export function getModel(id) {
  return MODELS.find((m) => m.id === id) ?? MODELS[0];
}
