import type {
  AboutResponse,
  AirQualityResponse,
  AlertsPolygonResponse,
  DomainGeoJson,
  DroughtResponse,
  GoesResponse,
  HomeResponse,
  LocationSpec,
  LongRangeResponse,
  PrecipMapResponse,
  RadarMetaResponse,
  RadarNowcastResponse,
  RadarScansResponse,
  RadarSweepResponse,
  RiversResponse,
  SeasonalOutlookResponse,
  SevereExtendedResponse,
  SevereMapResponse,
  SpaceWeatherResponse,
  SpcFireWeatherResponse,
  StormReportsResponse,
  VerificationScorecard,
  WildfireResponse,
  WpcEroResponse,
  WpcWssiResponse,
} from './types';

import { getApiBase, isTauriDesktop, LOCAL_DEV_SERVER, setDesktopApiBase } from './desktop';

export function resolveApiUrl(path: string): string {
  if (!path) return path;
  if (path.startsWith('http://') || path.startsWith('https://') || path.startsWith('data:')) {
    return path;
  }
  const base = getApiBase();
  return `${base}${path.startsWith('/') ? path : `/${path}`}`;
}

async function fetchWithTimeout(url: string, init?: RequestInit, timeoutMs = 30000): Promise<Response> {
  const controller = new AbortController();
  const id = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } finally {
    window.clearTimeout(id);
  }
}

function isStaticApiPath(path: string): boolean {
  return (
    path.startsWith('/api/locations') ||
    path.startsWith('/api/domain-geojson')
  );
}

const MANUAL_REFRESH_KEY = 'heeler_force_live_refresh';
let forceLiveBypassUntil = 0;
try {
  if (typeof sessionStorage !== 'undefined' && sessionStorage.getItem(MANUAL_REFRESH_KEY) === '1') {
    sessionStorage.removeItem(MANUAL_REFRESH_KEY);
    // Bypass Cloudflare's Edge cache once across the initial burst of API calls after a manual reload,
    // then automatically return to Edge-cached requests so viral storm traffic stays protected.
    forceLiveBypassUntil = Date.now() + 10_000;
  }
} catch {
  // Ignore restricted storage environments
}

async function getJson<T>(path: string, bypassCache = false): Promise<T> {
  const base = getApiBase();
  const effectiveBypass =
    bypassCache || (!isStaticApiPath(path) && Date.now() < forceLiveBypassUntil);
  const effectivePath = effectiveBypass
    ? `${path}${path.includes('?') ? '&' : '?'}live_refresh=1&_t=${Date.now()}`
    : path;
  // Always disable browser disk caching on dynamic weather/radar/alert endpoints so phones and
  // desktop WebViews never display stale cached temperatures or warnings.
  const init: RequestInit | undefined =
    effectiveBypass || !isStaticApiPath(path) ? { cache: 'no-store' } : undefined;
  try {
    const res = await fetchWithTimeout(`${base}${effectivePath}`, init);
    if (!res.ok) {
      const txt = await res.text().catch(() => res.statusText);
      throw new Error(`API ${res.status}: ${txt}`);
    }
    return res.json() as Promise<T>;
  } catch (err) {
    // In desktop mode, if the remote domain isn't live yet and a local Heeler backend is running,
    // transparently fall back to http://127.0.0.1:8000 so local development/testing works out of the box.
    if (isTauriDesktop() && base !== LOCAL_DEV_SERVER) {
      try {
        const localRes = await fetchWithTimeout(`${LOCAL_DEV_SERVER}${effectivePath}`, init, 15000);
        if (localRes.ok) {
          setDesktopApiBase(LOCAL_DEV_SERVER);
          return localRes.json() as Promise<T>;
        }
      } catch {
        // local backend not running; surface original error
      }
    }
    throw err;
  }
}

async function postJson<T>(path: string, body: unknown): Promise<T> {
  const base = getApiBase();
  const init: RequestInit = {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  };
  try {
    const res = await fetchWithTimeout(`${base}${path}`, init, 25000);
    const data = await res.json().catch(() => null);
    if (!res.ok) {
      const msg = (data && typeof data.error === 'string' ? data.error : null) || res.statusText;
      throw new Error(msg);
    }
    return data as T;
  } catch (err) {
    if (isTauriDesktop() && base !== LOCAL_DEV_SERVER) {
      try {
        const localRes = await fetchWithTimeout(`${LOCAL_DEV_SERVER}${path}`, init, 15000);
        if (localRes.ok) {
          setDesktopApiBase(LOCAL_DEV_SERVER);
          return (await localRes.json()) as T;
        }
      } catch {
        // local backend not running
      }
    }
    throw err;
  }
}

export interface GeoHintResponse {
  in_domain: boolean;
  lat?: number;
  lon?: number;
  city?: string | null;
  state?: string | null;
  postal_code?: string | null;
}

export const api = {
  geoHint: async (): Promise<GeoHintResponse> => {
    try {
      const res = await fetchWithTimeout(
        resolveApiUrl('/api/geo-hint'),
        { cache: 'no-store' },
        1500
      );
      if (!res.ok) return { in_domain: false };
      return (await res.json()) as GeoHintResponse;
    } catch {
      return { in_domain: false };
    }
  },
  locations: () => getJson<{ default_id: string; locations: LocationSpec[] }>('/api/locations'),
  alerts: (bypassCache = false) => getJson<AlertsPolygonResponse>('/api/alerts', bypassCache),
  domainGeoJson: () => getJson<DomainGeoJson>('/api/domain-geojson?v=2'),
  home: (locationId: string, simulateAiDown = false, bypassCache = false) =>
    getJson<HomeResponse>(
      `/api/home?location=${encodeURIComponent(locationId)}&simulate_ai_down=${simulateAiDown}`,
      bypassCache
    ),
  homeByCoords: (
    lat: number,
    lon: number,
    simulateAiDown = false,
    bypassCache = false,
    label?: string,
    county?: string
  ) => {
    const qs = new URLSearchParams({
      lat: lat.toFixed(4),
      lon: lon.toFixed(4),
      simulate_ai_down: String(simulateAiDown),
    });
    if (label) qs.set('label', label);
    if (county) qs.set('county', county);
    return getJson<HomeResponse>(`/api/home?${qs.toString()}`, bypassCache);
  },
  precip: (timeframe: string, precipType: string, simulateAiDown = false, bypassCache = false) =>
    getJson<PrecipMapResponse>(
      `/api/precip?timeframe=${encodeURIComponent(timeframe)}&precip_type=${encodeURIComponent(precipType)}&simulate_ai_down=${simulateAiDown}`,
      bypassCache
    ),
  severe: (simulateAiDown = false, day = 1, bypassCache = false) =>
    getJson<SevereMapResponse>(`/api/severe?simulate_ai_down=${simulateAiDown}&day=${day}`, bypassCache),
  severeExtended: (simulateAiDown = false, bypassCache = false) =>
    getJson<SevereExtendedResponse>(`/api/severe/extended?simulate_ai_down=${simulateAiDown}`, bypassCache),
  longRange: (locationId: string, simulateAiDown = false, bypassCache = false) =>
    getJson<LongRangeResponse>(
      `/api/long-range?location=${encodeURIComponent(locationId)}&simulate_ai_down=${simulateAiDown}`,
      bypassCache
    ),
  longRangeByCoords: (
    lat: number,
    lon: number,
    simulateAiDown = false,
    bypassCache = false,
    label?: string,
    county?: string
  ) => {
    const qs = new URLSearchParams({
      lat: lat.toFixed(4),
      lon: lon.toFixed(4),
      simulate_ai_down: String(simulateAiDown),
    });
    if (label) qs.set('label', label);
    if (county) qs.set('county', county);
    return getJson<LongRangeResponse>(`/api/long-range?${qs.toString()}`, bypassCache);
  },
  longRangeSeasonal: (simulateAiDown = false, bypassCache = false) =>
    getJson<SeasonalOutlookResponse>(
      `/api/long-range/seasonal?simulate_ai_down=${simulateAiDown}`,
      bypassCache
    ),
  ero: (day = 1) => getJson<WpcEroResponse>(`/api/ero?day=${day}`),
  wssi: (day = 1) => getJson<WpcWssiResponse>(`/api/wssi?day=${day}`),
  fireWeather: (day = 1) => getJson<SpcFireWeatherResponse>(`/api/fire-weather?day=${day}`),
  drought: (bypassCache = false) => getJson<DroughtResponse>('/api/drought', bypassCache),
  wildfire: (bypassCache = false) => getJson<WildfireResponse>('/api/wildfire', bypassCache),
  spaceWeather: (simulateAiDown = false, bypassCache = false) =>
    getJson<SpaceWeatherResponse>(
      `/api/space-weather?simulate_ai_down=${simulateAiDown}`,
      bypassCache
    ),
  radarMeta: () => getJson<RadarMetaResponse>('/api/radar/meta'),
  radarNowcast: (bypassCache = false) =>
    getJson<RadarNowcastResponse>('/api/radar/nowcast', bypassCache),
  goes: (bypassCache = false) => getJson<GoesResponse>('/api/goes', bypassCache),
  radarScans: (site: string, frames: number) =>
    getJson<RadarScansResponse>(
      `/api/radar/scans?site=${encodeURIComponent(site)}&frames=${frames}`
    ),
  radarSweep: (site: string, product: string, tilt: number, scanKey?: string) =>
    getJson<RadarSweepResponse>(
      `/api/radar/sweep?site=${encodeURIComponent(site)}&product=${encodeURIComponent(product)}&tilt=${tilt}${
        scanKey ? `&scan_key=${encodeURIComponent(scanKey)}` : ''
      }`
    ),
  about: (bypassCache = false) => getJson<AboutResponse>('/api/about', bypassCache),
  verification: () => getJson<VerificationScorecard>('/api/verification'),
  stormReports: () => getJson<StormReportsResponse>('/api/storm-reports'),
  rivers: () => getJson<RiversResponse>('/api/rivers'),
  aqi: (lat: number, lon: number, bypassCache = false) =>
    getJson<AirQualityResponse>(`/api/aqi?lat=${lat.toFixed(4)}&lon=${lon.toFixed(4)}`, bypassCache),
  submitFeedback: (payload: {
    category: string;
    name?: string;
    contact?: string;
    location?: string;
    message: string;
    client_app?: string;
    website?: string;
  }) => postJson<{ ok: boolean; id: number; received_at: string }>('/api/feedback', payload),
  pushVapidKey: () => getJson<{ public_key: string; subscribers: number }>('/api/push/vapid-key'),
  pushSubscribe: (payload: {
    endpoint: string;
    keys: { p256dh: string; auth: string };
    county: string;
    location_name: string;
    alert_scope: 'county_only' | 'statewide_severe';
  }) => postJson<{ ok: boolean; county: string; alert_scope: string }>('/api/push/subscribe', payload),
  pushUnsubscribe: (endpoint: string) =>
    postJson<{ ok: boolean; removed: boolean }>('/api/push/unsubscribe', { endpoint }),
  pushTest: (endpoint: string) =>
    postJson<{ ok: boolean; status?: string }>('/api/push/test', { endpoint }),
};
