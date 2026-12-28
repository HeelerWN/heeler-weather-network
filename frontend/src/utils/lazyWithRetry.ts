import { lazy, type ComponentType } from 'react';

const RELOAD_KEY = 'heeler_chunk_reload_at';
const RELOAD_COOLDOWN_MS = 20_000;

/**
 * Resilient React.lazy wrapper for tablets, reverse proxies, and zero-downtime deploys:
 * 1) Retries the dynamic import in-place once after 600ms (absorbs brief Wi-Fi/proxy blips without reloading).
 * 2) If it still fails (e.g. fresh deploy rotated JS chunk hashes), triggers a guarded reload
 *    at most once every 20 seconds so wall-mounted tablets self-recover cleanly.
 */
export function lazyWithRetry<T extends ComponentType<any>>(
  loader: () => Promise<{ default: T }>
) {
  return lazy(async () => {
    try {
      const mod = await loader();
      try {
        sessionStorage.removeItem(RELOAD_KEY);
      } catch {
        // ignore storage errors
      }
      return mod;
    } catch {
      await new Promise((resolve) => setTimeout(resolve, 600));
      try {
        const mod = await loader();
        try {
          sessionStorage.removeItem(RELOAD_KEY);
        } catch {
          // ignore storage errors
        }
        return mod;
      } catch (err) {
        try {
          const lastReload = Number(sessionStorage.getItem(RELOAD_KEY) || '0');
          const now = Date.now();
          if (!Number.isFinite(lastReload) || now - lastReload > RELOAD_COOLDOWN_MS) {
            sessionStorage.setItem(RELOAD_KEY, String(now));
            window.location.reload();
            return new Promise<{ default: T }>(() => {});
          }
        } catch {
          // ignore storage errors
        }
        throw err;
      }
    }
  });
}
