import { useEffect, useState } from 'react';

import { getHealth } from '../services/api.js';

const POLL_INTERVAL_MS = 30000;
const TIMEOUT_MS = 4000;

/** Returns { status: 'checking' | 'online' | 'offline', info }. */
export default function useBackendHealth() {
  const [state, setState] = useState({ status: 'checking', info: null });

  useEffect(() => {
    let cancelled = false;

    async function check() {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
      try {
        const info = await getHealth({ signal: controller.signal });
        if (!cancelled) setState({ status: 'online', info });
      } catch {
        if (!cancelled) setState({ status: 'offline', info: null });
      } finally {
        clearTimeout(timer);
      }
    }

    check();
    const interval = setInterval(check, POLL_INTERVAL_MS);
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, []);

  return state;
}
