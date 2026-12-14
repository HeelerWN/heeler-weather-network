import type {
  AboutResponse,
  AirQualityResponse,
  AlertsPolygonResponse,
  DomainGeoJson,
  DroughtResponse,
  HomeResponse,
  LocationSpec,
  PrecipMapResponse,
  RadarMetaResponse,
  RadarScansResponse,
  RadarSweepResponse,
  RiversResponse,
  SevereMapResponse,
  StormReportsResponse,
  VerificationScorecard,
  WildfireResponse,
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

async function getJson<T>(path: string): Promise<T> {
  const base = getApiBase();
  try {
    const res = await fetch(`${base}${path}`);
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
        const localRes = await fetch(`${LOCAL_DEV_SERVER}${path}`);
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

export const api = {
  locations: () => getJson<{ default_id: string; locations: LocationSpec[] }>('/api/locations'),
  alerts: () => getJson<AlertsPolygonResponse>('/api/alerts'),
  domainGeoJson: () => getJson<DomainGeoJson>('/api/domain-geojson'),
  home: (locationId: string, simulateAiDown = false) =>
    getJson<HomeResponse>(
      `/api/home?location=${encodeURIComponent(locationId)}&simulate_ai_down=${simulateAiDown}`
    ),
  homeByCoords: (lat: number, lon: number, simulateAiDown = false) =>
    getJson<HomeResponse>(
      `/api/home?lat=${lat.toFixed(4)}&lon=${lon.toFixed(4)}&simulate_ai_down=${simulateAiDown}`
    ),
  precip: (timeframe: string, precipType: string, simulateAiDown = false) =>
    getJson<PrecipMapResponse>(
      `/api/precip?timeframe=${encodeURIComponent(timeframe)}&precip_type=${encodeURIComponent(precipType)}&simulate_ai_down=${simulateAiDown}`
    ),
  severe: (simulateAiDown = false) =>
    getJson<SevereMapResponse>(`/api/severe?simulate_ai_down=${simulateAiDown}`),
  drought: () => getJson<DroughtResponse>('/api/drought'),
  wildfire: () => getJson<WildfireResponse>('/api/wildfire'),
  radarMeta: () => getJson<RadarMetaResponse>('/api/radar/meta'),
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
  about: () => getJson<AboutResponse>('/api/about'),
  verification: () => getJson<VerificationScorecard>('/api/verification'),
  stormReports: () => getJson<StormReportsResponse>('/api/storm-reports'),
  rivers: () => getJson<RiversResponse>('/api/rivers'),
  aqi: (lat: number, lon: number) =>
    getJson<AirQualityResponse>(`/api/aqi?lat=${lat.toFixed(4)}&lon=${lon.toFixed(4)}`),
};
