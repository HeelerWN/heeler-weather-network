/**
 * Zero-dependency bridge between the shared React frontend and the optional
 * Tauri v2 native desktop shell (Linux & Windows).
 *
 * In normal web browsers (https://heelerwn.com or http://127.0.0.1:8000),
 * every helper safely no-ops and API calls remain same-origin relative paths.
 */

export const DEFAULT_DESKTOP_SERVER = 'https://heelerwn.com';
export const LOCAL_DEV_SERVER = 'http://127.0.0.1:8000';
const STORAGE_KEY = 'heeler_desktop_api_base';

interface TauriGlobal {
  core?: {
    invoke: <T = unknown>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
  };
  event?: {
    listen: <T = unknown>(
      event: string,
      handler: (ev: { payload: T }) => void
    ) => Promise<() => void>;
  };
}

declare global {
  interface Window {
    __TAURI__?: TauriGlobal;
    __TAURI_INTERNALS__?: {
      invoke?: <T = unknown>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
    };
  }
}

export function isTauriDesktop(): boolean {
  if (typeof window === 'undefined') return false;
  return Boolean(window.__TAURI_INTERNALS__ || window.__TAURI__);
}

const ALLOWED_DESKTOP_ORIGINS = new Set([
  'https://heelerwn.com',
  'https://www.heelerwn.com',
  ...(import.meta.env.DEV ? ['http://127.0.0.1:8000', 'http://localhost:8000'] : []),
]);

export function getApiBase(): string {
  const envBase = (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/\/$/, '');
  if (envBase) return envBase;
  if (!isTauriDesktop()) return '';
  try {
    const saved = localStorage.getItem(STORAGE_KEY)?.trim().replace(/\/$/, '');
    if (saved && ALLOWED_DESKTOP_ORIGINS.has(saved)) {
      return saved;
    }
  } catch {
    // ignore storage errors
  }
  return DEFAULT_DESKTOP_SERVER;
}

export function setDesktopApiBase(url: string): void {
  const cleaned = url.trim().replace(/\/$/, '');
  if (!cleaned || !ALLOWED_DESKTOP_ORIGINS.has(cleaned)) return;
  try {
    localStorage.setItem(STORAGE_KEY, cleaned);
  } catch {
    // ignore storage errors
  }
}

export async function desktopInvoke<T = unknown>(
  cmd: string,
  args?: Record<string, unknown>
): Promise<T | null> {
  if (!isTauriDesktop()) return null;
  try {
    if (window.__TAURI__?.core?.invoke) {
      return await window.__TAURI__.core.invoke<T>(cmd, args);
    }
    if (window.__TAURI_INTERNALS__?.invoke) {
      return await window.__TAURI_INTERNALS__.invoke<T>(cmd, args);
    }
  } catch (err) {
    console.warn(`[desktop] invoke(${cmd}) failed:`, err);
  }
  return null;
}

export async function desktopListen<T = unknown>(
  eventName: string,
  handler: (payload: T) => void
): Promise<() => void> {
  if (!isTauriDesktop() || !window.__TAURI__?.event?.listen) {
    return () => {};
  }
  try {
    return await window.__TAURI__.event.listen<T>(eventName, (ev) => handler(ev.payload));
  } catch {
    return () => {};
  }
}

export function syncDesktopMonitorLocation(loc: {
  name: string;
  county?: string;
  state?: string;
  lat: number;
  lon: number;
}): void {
  if (!isTauriDesktop()) return;
  void desktopInvoke('sync_monitor_location', {
    name: loc.name,
    county: loc.county ?? '',
    stateCode: loc.state ?? 'AR',
    lat: loc.lat,
    lon: loc.lon,
  });
}

export function buildPublicShareUrl(locSlug?: string | null): string {
  if (typeof window === 'undefined') return DEFAULT_DESKTOP_SERVER;
  if (!isTauriDesktop()) return window.location.href;
  if (locSlug && /^[a-z0-9-]+$/i.test(locSlug)) {
    return `${DEFAULT_DESKTOP_SERVER}/weather/${locSlug.toLowerCase()}`;
  }
  const sp = new URLSearchParams(window.location.search);
  const loc = sp.get('loc');
  if (loc && /^[a-z0-9-]+$/i.test(loc)) {
    return `${DEFAULT_DESKTOP_SERVER}/weather/${loc.toLowerCase()}`;
  }
  const qs = window.location.search || '';
  return `${DEFAULT_DESKTOP_SERVER}/${qs}`;
}
