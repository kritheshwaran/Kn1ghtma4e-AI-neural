const BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000').replace(/\/$/, '');

async function request(path, { signal, ...options } = {}) {
  const response = await fetch(`${BASE_URL}${path}`, { signal, ...options });
  if (!response.ok) {
    throw new Error(`Request failed with status ${response.status}`);
  }
  return response.json();
}

export function getHealth(options) {
  return request('/api/health', options);
}

export { BASE_URL as API_BASE_URL };

export async function predictMoves(fen, topK = 5, options = {}) {
  return request('/api/moves/predict', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify({
      fen,
      top_k: topK,
      // Krith 700 imitates the player: the personalised model alone chooses.
      // The tactical layer can override the model, so it is never requested here.
      use_tactics: false,
      // Optional game history (UCI moves from the start). History-aware models use it to see
      // the opponent's last move; the server ignores it if it does not reach `fen`.
      // OPTIONAL human-like variety: draw the move from the model's probabilities instead of always the top one.
      ...(options.sample ? { sample: true, temperature: options.temperature || 1.0 } : {}),
      ...(Array.isArray(options.moves) && options.moves.length > 0 ? { moves: options.moves } : {}),
    }),
    signal: options.signal,
  });
}