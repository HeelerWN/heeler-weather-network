import { useEffect, useRef, useState } from 'react';
import { escapeHtml, safeExternalUrl } from '../utils/sanitize';
import L from 'leaflet';
import { Flame, ExternalLink, Search, Ban, Wind, Satellite } from 'lucide-react';
import { api } from '../api';
import {
  ArkansasBaseMap,
  getAlertSvgRenderer,
  getPinSvgRenderer,
  getPolygonSvgRenderer,
  getSpcBorderSvgRenderer,
} from '../components/ArkansasBaseMap';
import { ForecastLoadingCard, ForecastUpdatingBanner } from '../components/ForecastLoadingState';
import { usePageWake } from '../utils/pageWake';
import type { AirQualityResponse, DomainGeoJson, GoesResponse, SpcFireWeatherResponse, ViewMode, WildfireResponse } from '../types';

function spcFireStyle(labelOrDn: string | number): { label: string; stroke: string; fill: string } {
  const s = String(labelOrDn).toUpperCase();
  if (s === 'EXTM' || s === '10') return { label: 'Extremely Critical Fire Weather', stroke: '#d946ef', fill: '#e879f9' };
  if (s === 'CRIT' || s === '8') return { label: 'Critical Fire Weather (Red Flag)', stroke: '#dc2626', fill: '#ef4444' };
  if (s === 'SDRT') return { label: 'Scattered Dry Thunderstorms', stroke: '#7c3aed', fill: '#a78bfa' };
  if (s === 'IDRT' || s === '7') return { label: 'Isolated Dry Thunderstorms', stroke: '#8b5cf6', fill: '#c4b5fd' };
  return { label: 'Elevated Fire Weather', stroke: '#d97706', fill: '#f59e0b' };
}

interface Props {
  data: WildfireResponse | null;
  aqi?: AirQualityResponse | null;
  locationLabel?: string;
  loading: boolean;
  error?: string | null;
  onRetry?: () => void;
  dark: boolean;
  viewMode: ViewMode;
  domainGeo: DomainGeoJson | null;
  onSelectPoint: (lat: number, lon: number) => void;
  selectedPoint: { lat: number; lon: number; label?: string } | null;
}

const RISK_COLORS: Record<string, string> = {
  Low: '#22c55e',
  Moderate: '#eab308',
  High: '#f97316',
  Extreme: '#dc2626',
};

export function WildfirePage({ data, aqi, locationLabel, loading, error, onRetry, dark, viewMode, domainGeo, onSelectPoint, selectedPoint }: Props) {
  const [filter, setFilter] = useState('');
  const [fireDay, setFireDay] = useState<1 | 2>(1);
  const [showSpcFire, setShowSpcFire] = useState<boolean>(true);
  const [spcFire, setSpcFire] = useState<SpcFireWeatherResponse | null>(null);
  const [spcFireError, setSpcFireError] = useState<boolean>(false);
  const [showGoesFires, setShowGoesFires] = useState<boolean>(true);
  const [goesData, setGoesData] = useState<GoesResponse | null>(null);
  const mapHeight = viewMode === 'phone' ? 'h-[380px]' : viewMode === 'tablet' ? 'h-[480px]' : 'h-[660px]';
  const mapZoom = viewMode === 'phone' ? 6.2 : 7.0;
  const { tabVisible, resumeTick } = usePageWake();
  const lastGoesFetchRef = useRef<number>(0);
  const lastFireFetchRef = useRef<{ day: number; ts: number }>({ day: 0, ts: 0 });

  useEffect(() => {
    if (!tabVisible) return;
    let cancelled = false;
    const loadGoes = () => {
      lastGoesFetchRef.current = Date.now();
      api
        .goes()
        .then((res) => {
          if (!cancelled) setGoesData(res);
        })
        .catch(() => {});
    };
    if (lastGoesFetchRef.current === 0 || Date.now() - lastGoesFetchRef.current >= 300_000) {
      loadGoes();
    }
    const id = window.setInterval(loadGoes, 600_000); // Silent 10-min GOES-19 fire hotspot refresh
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [tabVisible, resumeTick]);

  useEffect(() => {
    let cancelled = false;
    const loadSpcFire = () => {
      lastFireFetchRef.current = { day: fireDay, ts: Date.now() };
      setSpcFireError(false);
      api
        .fireWeather(fireDay)
        .then((res) => {
          if (!cancelled) {
            setSpcFire(res);
            setSpcFireError(false);
          }
        })
        .catch(() => {
          if (!cancelled) setSpcFireError(true);
        });
    };
    const isNewDay = lastFireFetchRef.current.day !== fireDay;
    if (isNewDay || Date.now() - lastFireFetchRef.current.ts >= 1_800_000) {
      loadSpcFire();
    }
    if (!tabVisible) return () => { cancelled = true; };
    const id = window.setInterval(loadSpcFire, 1_800_000); // Silent 30-min SPC Fire Weather refresh
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [fireDay, tabVisible, resumeTick]);

  const filteredCounties = (data?.counties ?? []).filter((c) =>
    c.county.toLowerCase().includes(filter.trim().toLowerCase())
  );

  return (
    <div className="space-y-5">
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-2.5">
          <Flame className="w-5 h-5 text-orange-500" />
          <div>
            <h1 className="font-bold text-lg text-slate-900 dark:text-white">
              Arkansas Wildfire Danger &amp; County Burn Bans
            </h1>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Arkansas Department of Agriculture — Forestry Division {data?.as_of ? `· Updated ${data.as_of}` : ''}
            </p>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="inline-flex rounded-xl bg-slate-100 dark:bg-slate-950 p-1 border border-slate-200 dark:border-slate-800">
            {([1, 2] as const).map((d) => (
              <button
                key={d}
                type="button"
                onClick={() => setFireDay(d)}
                className={`px-2.5 py-1 rounded-lg text-xs font-semibold transition cursor-pointer ${
                  fireDay === d
                    ? 'bg-orange-600 text-white shadow'
                    : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
                }`}
              >
                {d === 1 ? 'Today' : 'Tomorrow'}
              </button>
            ))}
          </div>
          <button
            type="button"
            aria-pressed={showSpcFire}
            onClick={() => setShowSpcFire((v) => !v)}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-semibold border transition cursor-pointer ${
              showSpcFire
                ? 'bg-orange-500/15 text-orange-700 dark:text-orange-300 border-orange-500/40'
                : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-800'
            }`}
          >
            <Flame className="w-3.5 h-3.5" />
            Fire Weather Risk
            {spcFire
              ? spcFire.max_category === 'NONE'
                ? ' (None)'
                : ` (${spcFireStyle(spcFire.max_category).label.split(' ')[0]})`
              : spcFireError
              ? ' (Unavailable)'
              : ''}
          </button>
          <button
            type="button"
            aria-pressed={showGoesFires}
            onClick={() => setShowGoesFires((v) => !v)}
            title="Live satellite heat detections — includes wildfires and controlled agricultural or forestry burns"
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-semibold border transition cursor-pointer ${
              showGoesFires
                ? 'bg-rose-500/15 text-rose-700 dark:text-rose-300 border-rose-500/40'
                : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-800'
            }`}
          >
            <Satellite className="w-3.5 h-3.5" />
            Satellite Fire Hotspots{goesData ? ` (${goesData.summary.fire_hotspot_count})` : ''}
          </button>
          <a
            href={safeExternalUrl(data?.source_url) ?? 'https://mip.agri.arkansas.gov/agtools/Forestry/Fire_Info'}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-cyan-600 dark:text-cyan-400 hover:underline"
          >
            Official AR Forestry
            <ExternalLink className="w-3.5 h-3.5" />
          </a>
        </div>
      </div>

      {showSpcFire && spcFire && spcFire.max_category !== 'NONE' && (
        <div className="rounded-xl border border-orange-500/50 bg-orange-500/10 dark:bg-orange-950/35 px-4 py-3 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex items-center gap-2">
            <Flame className="w-4 h-4 text-orange-500 shrink-0" />
            <span className="font-bold text-slate-900 dark:text-white">
              NOAA SPC Day {spcFire.day} Fire Weather Outlook Active:{' '}
              <span style={{ color: spcFireStyle(spcFire.max_category).stroke }}>
                {spcFireStyle(spcFire.max_category).label}
              </span>
            </span>
          </div>
          <span className="text-slate-600 dark:text-slate-300">
            Dashed outline shows wind + low-humidity fire spread risk over Arkansas
          </span>
        </div>
      )}

      {showGoesFires && goesData && goesData.fire_hotspots.length > 0 && (
        <div className="rounded-xl border border-rose-500/50 bg-rose-500/10 dark:bg-rose-950/35 px-4 py-3 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex items-center gap-2">
            <Satellite className="w-4 h-4 text-rose-500 shrink-0" />
            <span className="font-bold text-slate-900 dark:text-white">
              NOAA GOES-19 Satellite Detected {goesData.fire_hotspots.length} Active Thermal Fire Hotspot
              {goesData.fire_hotspots.length === 1 ? '' : 's'} ({goesData.scan_label_ct})
            </span>
          </div>
          <span className="text-slate-600 dark:text-slate-300">
            Near:{' '}
            {Array.from(new Set(goesData.fire_hotspots.map((h) => h.nearest_hub)))
              .slice(0, 4)
              .join(', ')}{' '}
            (includes prescribed burns &amp; wildfires)
          </span>
        </div>
      )}

      {data?.hdw_index && (
        <div
          className={`rounded-xl border px-4 py-3 flex flex-wrap items-center justify-between gap-3 ${
            data.hdw_index.tier === 'Critical'
              ? 'border-rose-500/50 bg-rose-500/10 dark:bg-rose-950/35'
              : data.hdw_index.tier === 'High'
              ? 'border-orange-500/50 bg-orange-500/10 dark:bg-orange-950/30'
              : data.hdw_index.tier === 'Elevated'
              ? 'border-amber-500/50 bg-amber-500/10 dark:bg-amber-950/25'
              : 'border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80'
          }`}
        >
          <div className="space-y-0.5 max-w-2xl">
            <div className="flex flex-wrap items-center gap-2 text-xs font-bold text-slate-900 dark:text-white">
              <span>Hot-Dry-Windy Fire Weather Index (HDW · Srock et al.)</span>
              <span
                className={`px-2 py-0.5 rounded-full text-[11px] font-mono font-bold ${
                  data.hdw_index.tier === 'Critical'
                    ? 'bg-rose-600 text-white'
                    : data.hdw_index.tier === 'High'
                    ? 'bg-orange-500 text-slate-950'
                    : data.hdw_index.tier === 'Elevated'
                    ? 'bg-amber-400 text-slate-950'
                    : 'bg-emerald-500/20 text-emerald-700 dark:text-emerald-300'
                }`}
              >
                HDW {data.hdw_index.peak_hdw.toFixed(0)} · {data.hdw_index.tier}
              </span>
            </div>
            <p className="text-[11px] text-slate-600 dark:text-slate-300">{data.hdw_index.summary}</p>
          </div>
          <div className="flex flex-wrap items-center gap-3 text-[11px] font-mono text-slate-600 dark:text-slate-300">
            <span>VPD: {data.hdw_index.vpd_hpa.toFixed(1)} hPa</span>
            <span>Peak Wind: {data.hdw_index.wind_mph.toFixed(0)} mph</span>
            {data.hdw_index.topsoil_moisture_pct != null && (
              <span>Topsoil: {data.hdw_index.topsoil_moisture_pct.toFixed(0)}%</span>
            )}
            <span>Fuels: {data.hdw_index.fuel_ready ? 'Receptive' : 'Green/Moist'}</span>
            {data.hdw_index.goes_persistent_hotspots > 0 && (
              <span className="px-2 py-0.5 rounded-full bg-rose-500/20 text-rose-700 dark:text-rose-300 border border-rose-500/40 font-bold">
                Persistent Fires: {data.hdw_index.goes_persistent_hotspots}
              </span>
            )}
          </div>
        </div>
      )}

      {aqi && (
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Wind className="w-4 h-4 shrink-0" style={{ color: aqi.color }} />
            <div>
              <p className="text-xs font-bold text-slate-900 dark:text-white flex items-center gap-2">
                <span>Local Air Quality &amp; Smoke Index{locationLabel ? ` — ${locationLabel}` : ''}</span>
                <span
                  className={`px-2 py-0.5 rounded-full text-[11px] font-mono font-bold ${
                    aqi.us_aqi >= 151 ? 'text-white' : 'text-slate-950'
                  }`}
                  style={{ backgroundColor: aqi.color }}
                >
                  AQI {aqi.us_aqi} · {aqi.category}
                </span>
              </p>
              <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">{aqi.health_note}</p>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-3 text-[11px] font-mono text-slate-600 dark:text-slate-300">
            {aqi.pm2_5 != null && <span>Fine Smoke (PM2.5): {aqi.pm2_5}</span>}
            {aqi.pm10 != null && <span>Dust (PM10): {aqi.pm10}</span>}
            {aqi.ozone_ugm3 != null && <span>Ozone: {aqi.ozone_ugm3}</span>}
            <span className="text-[10px] text-slate-400">(µg/m³)</span>
          </div>
        </div>
      )}

      {data && (
        <div className={`grid ${viewMode === 'phone' ? 'grid-cols-2' : 'grid-cols-2 sm:grid-cols-5'} gap-3`}>
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3.5">
            <p className="text-[11px] uppercase font-bold text-rose-500 flex items-center gap-1">
              <Ban className="w-3.5 h-3.5" /> Active Burn Bans
            </p>
            <p className="text-2xl font-extrabold font-mono text-slate-900 dark:text-white mt-1">
              {data.burn_ban_count}
            </p>
            <p className="text-[11px] text-slate-500 dark:text-slate-400">
              {data.burn_ban_count === 0
                ? 'None in effect'
                : data.burn_ban_counties.length > 3
                ? `${data.burn_ban_counties.slice(0, 3).join(', ')} + ${data.burn_ban_counties.length - 3} more`
                : data.burn_ban_counties.join(', ')}
            </p>
          </div>
          {(['Low', 'Moderate', 'High', 'Extreme'] as const).map((lvl) => (
            <div
              key={lvl}
              className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-3.5"
            >
              <div className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full" style={{ background: RISK_COLORS[lvl] }} />
                <p className="text-[11px] uppercase font-bold text-slate-500 dark:text-slate-400">
                  {lvl} Risk
                </p>
              </div>
              <p className="text-2xl font-extrabold font-mono text-slate-900 dark:text-white mt-1">
                {data.risk_counts[lvl] ?? 0}
              </p>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">AR Counties</p>
            </div>
          ))}
        </div>
      )}

      {loading && data && (
        <ForecastUpdatingBanner
          accent="orange"
          message="Refreshing Arkansas Wildfire Danger & Burn Bans..."
          detail="Updating Arkansas Forestry 75-county ratings, SPC Fire Weather, and GOES-19 thermal hotspots..."
        />
      )}

      {loading && !data ? (
        <ForecastLoadingCard
          accent="orange"
          title="Loading Arkansas Wildfire Danger & Burn Bans..."
          detail="Fetching live Arkansas Department of Agriculture 75-county wildfire ratings, county burn bans, SPC Day 1–2 Fire Weather outlooks, NOAA GOES-19 active thermal hotspots, and EPA AirNow AQI..."
        />
      ) : data ? (
          <div className={`grid ${viewMode === 'desktop' ? 'grid-cols-1 lg:grid-cols-12' : 'grid-cols-1'} gap-5`}>
            <div className={viewMode === 'desktop' ? 'lg:col-span-8' : ''}>
              <ArkansasBaseMap
                title="Arkansas Wildfire Danger & Burn Ban Map (75 Counties)"
                subtitle="Tap or hover any Arkansas county for today's fire danger rating and county burn ban status"
                badgeText="AR FORESTRY LIVE"
                badgeVariant="official"
                dark={dark}
                domainGeo={domainGeo}
                heightClass={mapHeight}
                initialZoom={mapZoom}
                onSelectPoint={onSelectPoint}
                selectedPoint={selectedPoint}
                deps={[data, spcFire, showSpcFire, goesData, showGoesFires]}
                renderOverlays={(map, grp) => {
                  if (data.geojson?.features?.length) {
                    L.geoJSON(data.geojson, {
                      pane: 'polygonPane',
                      renderer: getPolygonSvgRenderer(map),
                      style: (feat) => {
                        const risk = String(feat?.properties?.risk_level ?? 'Moderate');
                        const ban = Boolean(feat?.properties?.burn_ban);
                        return {
                          color: dark ? '#0f172a' : '#334155',
                          weight: 1,
                          fillColor: RISK_COLORS[risk] ?? '#eab308',
                          fillOpacity: ban ? 0.8 : 0.6,
                        };
                      },
                      onEachFeature: (feat, layer) => {
                        const name = feat?.properties?.NAME ?? 'County';
                        const risk = feat?.properties?.risk_level ?? 'Moderate';
                        const ban = Boolean(feat?.properties?.burn_ban);
                        layer.bindTooltip(
                          `<div class="space-y-0.5">
                            <div class="font-bold text-white">${escapeHtml(name)} County, AR</div>
                            <div>Wildfire Danger: <strong>${escapeHtml(risk)}</strong></div>
                            <div>Burn Ban: <strong class="${ban ? 'text-rose-400' : 'text-emerald-300'}">${ban ? 'ACTIVE BURN BAN' : 'No Burn Ban'}</strong></div>
                          </div>`,
                          { className: 'heeler-tooltip', sticky: true }
                        );
                      },
                    } as L.GeoJSONOptions).addTo(grp);

                    // Draw active county burn-ban outlines on spcBorderPane (zIndex 455, above county lines 410)
                    // so zooming/panning never overwrites burn-ban rose borders!
                    const burnBanFeatures = data.geojson.features.filter((f: any) =>
                      Boolean(f?.properties?.burn_ban)
                    );
                    if (burnBanFeatures.length > 0) {
                      L.geoJSON(
                        { type: 'FeatureCollection', features: burnBanFeatures } as any,
                        {
                          pane: 'spcBorderPane',
                          renderer: getSpcBorderSvgRenderer(map),
                          interactive: false,
                          style: {
                            color: '#f43f5e',
                            weight: 2.8,
                            opacity: 0.96,
                            fill: false,
                          },
                        } as L.GeoJSONOptions
                      ).addTo(grp);
                    }
                  }
                  if (showSpcFire && spcFire?.geojson?.features?.length) {
                    L.geoJSON(spcFire.geojson, {
                      pane: 'alertPane',
                      renderer: getAlertSvgRenderer(map),
                      style: (feat: any) => {
                        const key = feat?.properties?.LABEL || feat?.properties?.DN || 'ELEV';
                        const s = spcFireStyle(key);
                        return {
                          color: s.stroke,
                          weight: 2.6,
                          dashArray: '6 4',
                          fillColor: s.fill,
                          fillOpacity: 0.22,
                        };
                      },
                      onEachFeature: (feat: any, layer: L.Layer) => {
                        const key = feat?.properties?.LABEL || feat?.properties?.DN || 'ELEV';
                        const s = spcFireStyle(key);
                        layer.bindTooltip(
                          `<div class="space-y-0.5"><div class="font-bold" style="color:${s.stroke}">SPC Day ${Math.round(Number(spcFire.day) || 1)} Fire Weather</div><div class="text-[11px] text-slate-200">${escapeHtml(s.label)}</div></div>`,
                          { className: 'heeler-tooltip', sticky: true }
                        );
                      },
                    } as L.GeoJSONOptions).addTo(grp);
                  }
                  if (showGoesFires && goesData?.fire_hotspots?.length) {
                    const pinRenderer = getPinSvgRenderer(map);
                    for (const hs of goesData.fire_hotspots) {
                      if (!Number.isFinite(hs.lat) || !Number.isFinite(hs.lon)) continue;
                      const highConf = hs.confidence.includes('High') || hs.confidence.includes('Processed') || hs.confidence.includes('Saturated');
                      const pFrames = Math.max(1, Math.min(3, Math.round(Number(hs.persistent_frames) || 1)));
                      const isPersistent = pFrames >= 2;
                      const marker = L.circleMarker([hs.lat, hs.lon], {
                        pane: 'pinPane',
                        renderer: pinRenderer,
                        radius: highConf ? 6.8 : isPersistent ? 6.0 : 4.6,
                        color: isPersistent ? '#fef08a' : '#fed7aa',
                        weight: isPersistent ? 2.4 : 1.4,
                        fillColor: highConf ? '#ef4444' : isPersistent ? '#f97316' : '#fb923c',
                        fillOpacity: isPersistent ? 0.94 : 0.78,
                      });
                      const intensityText =
                        hs.frp_mw == null
                          ? ''
                          : hs.frp_mw >= 80
                          ? 'Strong heat spot'
                          : hs.frp_mw >= 25
                          ? 'Moderate heat spot'
                          : 'Small heat spot';
                      const confText = highConf ? 'High confidence' : 'Medium confidence';
                      const persistText = isPersistent
                        ? `<span class="text-amber-300 font-semibold">Verified Persistent (${pFrames}/3 scans)</span>`
                        : `<span class="text-slate-400">Single-scan detection (1/3)</span>`;
                      marker.bindTooltip(
                        `<div class="space-y-0.5">
                          <div class="font-bold text-rose-400">🛰️ Satellite Fire / Heat Spot</div>
                          <div class="text-slate-200">Near ${escapeHtml(hs.nearest_hub)} · ${confText}</div>
                          <div class="text-[11px]">${persistText}</div>
                          <div class="text-[11px] text-amber-200">${intensityText}${intensityText && hs.temp_f != null ? ' · ' : ''}${hs.temp_f != null ? `Est. ${Math.round(hs.temp_f)}°F` : ''}</div>
                          <div class="text-[10px] text-slate-400">Scanned ${escapeHtml(goesData.scan_label_ct)} · Includes controlled burns &amp; wildfires</div>
                        </div>`,
                        { className: 'heeler-tooltip', direction: 'top' }
                      );
                      marker.addTo(grp);
                    }
                  }
                }}
                legend={
                  <div className="flex flex-wrap items-center gap-4 text-xs">
                    {(['Low', 'Moderate', 'High', 'Extreme'] as const).map((lvl) => (
                      <span key={lvl} className="inline-flex items-center gap-1.5 text-slate-700 dark:text-slate-200">
                        <span className="w-3.5 h-3.5 rounded" style={{ background: RISK_COLORS[lvl] }} />
                        <span>{lvl}</span>
                      </span>
                    ))}
                    <span className="inline-flex items-center gap-1.5 text-rose-500 font-semibold">
                      <span className="w-3.5 h-3.5 rounded border-2 border-rose-500 bg-rose-500/30" />
                      Active Burn Ban Border
                    </span>
                    <span className="inline-flex items-center gap-1.5 text-orange-500 dark:text-orange-400 font-semibold">
                      <span className="w-4 h-3 rounded border-2 border-dashed border-orange-500 bg-orange-500/20" />
                      Fire Weather Risk
                    </span>
                    <span className="inline-flex items-center gap-1.5 text-rose-500 dark:text-orange-400 font-semibold">
                      <span className="w-3 h-3 rounded-full border-2 border-yellow-200 bg-red-500" />
                      Satellite Fire Hotspot
                    </span>
                  </div>
                }
              />
            </div>

            <div className={`${viewMode === 'desktop' ? 'lg:col-span-4' : ''} space-y-4`}>
              {/* Official Risk Level Definitions */}
              <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4 space-y-2.5">
                <h3 className="font-bold text-sm text-slate-900 dark:text-white">
                  Burn Bans vs. Wildfire Danger
                </h3>
                <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed rounded-lg bg-slate-50 dark:bg-slate-950/60 border border-slate-200/80 dark:border-slate-800 p-2.5">
                  <strong className="text-rose-600 dark:text-rose-400">Burn Ban:</strong> A legal order from your County Judge prohibiting outdoor burning.{' '}
                  <strong className="text-slate-900 dark:text-white">Wildfire Danger:</strong> Daily Forestry rating of how easily fires start &amp; spread today (you can have High danger without a ban yet, or an active ban during Moderate danger).
                </p>
                {data.risk_definitions.map(([lvl, desc]) => (
                  <div key={lvl} className="text-xs">
                    <span
                      className="inline-block w-2 h-2 rounded-full mr-1.5"
                      style={{ background: RISK_COLORS[lvl] ?? '#94a3b8' }}
                    />
                    <strong className="text-slate-900 dark:text-white">{lvl}:</strong>{' '}
                    <span className="text-slate-600 dark:text-slate-300">{desc}</span>
                  </div>
                ))}
              </div>

              {/* Searchable County List */}
              <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 overflow-hidden">
                <div className="p-3 border-b border-slate-200 dark:border-slate-800">
                  <div className="relative">
                    <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                    <input
                      type="text"
                      value={filter}
                      onChange={(e) => setFilter(e.target.value)}
                      placeholder="Filter Arkansas counties..."
                      className="w-full pl-8 pr-3 py-1.5 rounded-lg bg-slate-100 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 text-xs text-slate-900 dark:text-white focus:outline-none focus:border-cyan-500"
                    />
                  </div>
                </div>
                <div className="max-h-72 overflow-y-auto divide-y divide-slate-200 dark:divide-slate-800 text-xs">
                  {filteredCounties.map((c) => (
                    <div key={c.county} className="px-3.5 py-2 flex items-center justify-between">
                      <span className="font-medium text-slate-800 dark:text-slate-200">{c.county}</span>
                      <div className="flex items-center gap-2">
                        {c.burn_ban && (
                          <span className="px-1.5 py-0.5 rounded bg-rose-600 text-white text-[10px] font-bold">
                            BURN BAN
                          </span>
                        )}
                        <span
                          className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                            c.risk_level === 'Extreme' ? 'text-white' : 'text-slate-950'
                          }`}
                          style={{ background: RISK_COLORS[c.risk_level] ?? '#94a3b8' }}
                        >
                          {c.risk_level}
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
      ) : (
        <div className="rounded-2xl border border-orange-500/30 bg-white dark:bg-slate-900/80 p-6 flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <p className="font-semibold text-slate-900 dark:text-white">
              Wildfire danger &amp; burn ban map is temporarily unavailable
            </p>
            <p className="text-xs text-slate-600 dark:text-slate-400">
              {error
                ? 'Unable to reach the Arkansas Forestry dataset right now. Please retry in a moment.'
                : 'No Arkansas Forestry dataset returned yet.'}
            </p>
          </div>
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="px-3.5 py-2 rounded-lg text-xs font-semibold bg-orange-600 hover:bg-orange-500 text-white transition cursor-pointer"
            >
              Retry
            </button>
          )}
        </div>
      )}
    </div>
  );
}
