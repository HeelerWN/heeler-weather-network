import { useEffect, useRef, useState } from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import {
  CloudRain,
  Compass,
  Globe2,
  MapPin,
  Sparkles,
  Thermometer,
  CalendarRange,
} from 'lucide-react';
import { escapeHtml } from '../utils/sanitize';
import type {
  DomainGeoJson,
  EnsoStatus,
  LocationSpec,
  SeasonalHorizonOutlook,
  ThemeMode,
  ViewMode,
} from '../types';

interface SeasonalOutlookViewProps {
  horizon: SeasonalHorizonOutlook;
  enso: EnsoStatus;
  aiBriefing: string;
  aiModelUsed?: string | null;
  updatedAtLabel: string;
  modelSources: string;
  domainGeo: DomainGeoJson | null;
  theme: ThemeMode;
  viewMode: ViewMode;
  userLoc?: LocationSpec | null;
}

const REGION_COORDS: Record<string, [number, number, string]> = {
  'North AR (Ozarks)': [36.06, -93.4, 'North AR'],
  'Central Arkansas': [34.75, -92.29, 'Central AR'],
  'South AR & Delta': [33.42, -92.35, 'South AR'],
};

function fmtSigned(n: number, unit: string, decimals = 1): string {
  const fixed = decimals === 0 ? `${Math.round(n)}` : n.toFixed(decimals);
  return `${n > 0 ? '+' : ''}${fixed}${unit}`;
}

function formatCpcMatchedVerdict(above: number, near: number, below: number): string {
  const cats: [string, number][] = [
    ['Above Normal', above],
    ['Below Normal', below],
    ['Near Normal', near],
  ];
  cats.sort((a, b) => b[1] - a[1]);
  const [topCat, topPct] = cats[0];
  const runnerPct = cats[1][1];
  if (topPct >= 36 && topPct - runnerPct >= 3) {
    return `${topCat} (${Math.min(90, Math.max(33, topPct))}%)`;
  }
  return 'Equal Chances';
}

export function SeasonalOutlookView({
  horizon,
  enso,
  aiBriefing,
  aiModelUsed,
  updatedAtLabel,
  modelSources,
  domainGeo,
  theme,
  viewMode,
  userLoc,
}: SeasonalOutlookViewProps) {
  const [mapMetric, setMapMetric] = useState<'temp' | 'precip'>('temp');

  const compact = viewMode === 'phone' || viewMode === 'tablet';
  const dark = theme !== 'light';
  const visibleSlices = horizon.months;

  const mapDivRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const tileLayerRef = useRef<L.TileLayer | null>(null);
  const overlayLayerRef = useRef<L.LayerGroup | null>(null);

  useEffect(() => {
    if (!mapDivRef.current || mapRef.current) return;
    const map = L.map(mapDivRef.current, {
      center: [34.8, -92.35],
      zoom: viewMode === 'phone' ? 6.15 : 6.6,
      zoomSnap: 0.25,
      zoomDelta: 0.5,
      minZoom: 4.5,
      maxZoom: 9,
      maxBounds: [
        [24.5, -109.5],
        [47.5, -78.5],
      ],
      maxBoundsViscosity: 0.85,
      scrollWheelZoom: false,
      zoomControl: true,
    });

    const cpcPane = map.createPane('seasonalCpcPane');
    cpcPane.style.zIndex = '410';
    cpcPane.style.pointerEvents = 'none';
    const bordersPane = map.createPane('seasonalBordersPane');
    bordersPane.style.zIndex = '450';
    bordersPane.style.pointerEvents = 'none';
    const pinsPane = map.createPane('seasonalPinsPane');
    pinsPane.style.zIndex = '520';

    const tl = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution:
        '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener noreferrer">OpenStreetMap</a> (ODbL) · Heeler Weather Network',
      maxZoom: 18,
      detectRetina: true,
      className: dark ? 'heeler-osm-dark' : 'heeler-osm-light',
    }).addTo(map);
    tl.bringToBack();

    const group = L.layerGroup().addTo(map);
    const ro = new ResizeObserver(() => {
      map.invalidateSize({ animate: false });
    });
    ro.observe(mapDivRef.current);
    mapRef.current = map;
    tileLayerRef.current = tl;
    overlayLayerRef.current = group;

    return () => {
      ro.disconnect();
      try {
        map.stop();
        map.off();
        map.remove();
      } catch {
        // ignore teardown race
      }
      mapRef.current = null;
      tileLayerRef.current = null;
      overlayLayerRef.current = null;
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    map.setView([34.8, -92.35], viewMode === 'phone' ? 6.15 : 6.6, { animate: false });
  }, [viewMode]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (tileLayerRef.current) tileLayerRef.current.remove();
    const tl = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution:
        '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener noreferrer">OpenStreetMap</a> (ODbL) · Heeler Weather Network',
      maxZoom: 18,
      detectRetina: true,
      className: dark ? 'heeler-osm-dark' : 'heeler-osm-light',
    }).addTo(map);
    tl.bringToBack();
    tileLayerRef.current = tl;
  }, [dark]);

  useEffect(() => {
    const group = overlayLayerRef.current;
    if (!group) return;
    group.clearLayers();

    const cpcUrl =
      mapMetric === 'temp' ? horizon.cpc_temp_overlay_url : horizon.cpc_precip_overlay_url;
    if (cpcUrl) {
      L.imageOverlay(
        cpcUrl,
        [
          [25, -108],
          [47, -80],
        ],
        { opacity: 0.68, pane: 'seasonalCpcPane' }
      ).addTo(group);
    }

    if (domainGeo?.us_states?.features?.length) {
      const otherStates = {
        type: 'FeatureCollection',
        features: domainGeo.us_states.features.filter((f: any) => f.properties?.name !== 'Arkansas'),
      };
      const arkansasState = {
        type: 'FeatureCollection',
        features: domainGeo.us_states.features.filter((f: any) => f.properties?.name === 'Arkansas'),
      };
      L.geoJSON(otherStates as any, {
        pane: 'seasonalBordersPane',
        style: { color: '#000000', weight: 1.8, opacity: 0.92, fillOpacity: 0 },
        interactive: false,
      }).addTo(group);

      if (domainGeo?.ar_counties) {
        L.geoJSON(domainGeo.ar_counties, {
          pane: 'seasonalBordersPane',
          style: {
            color: '#ffffff',
            weight: 0.85,
            opacity: 0.62,
            fillColor: '#ffffff',
            fillOpacity: 0.05,
          },
          interactive: false,
        }).addTo(group);
      }

      L.geoJSON(arkansasState as any, {
        pane: 'seasonalBordersPane',
        style: { color: '#ffffff', weight: 2.6, opacity: 1, fillOpacity: 0 },
        interactive: false,
      }).addTo(group);
    }

    // Regional Heeler Ensemble anomaly badges right over North / Central / South Arkansas
    for (const reg of horizon.regions) {
      const coord = REGION_COORDS[reg.region];
      if (!coord) continue;
      const [lat, lon, shortName] = coord;
      const valStr =
        mapMetric === 'temp'
          ? fmtSigned(reg.temp_anomaly_f, '°F', 1)
          : `${fmtSigned(reg.precip_anomaly_pct, '%', 0)} rain`;
      const pillBorder =
        mapMetric === 'temp'
          ? reg.temp_anomaly_f >= 1.2
            ? '#f59e0b'
            : reg.temp_anomaly_f <= -1.2
              ? '#38bdf8'
              : '#94a3b8'
          : reg.precip_anomaly_pct >= 10
            ? '#10b981'
            : reg.precip_anomaly_pct <= -10
              ? '#d97706'
              : '#94a3b8';

      const icon = L.divIcon({
        className: 'heeler-seasonal-pill',
        html: `<div style="transform:translate(-50%,-50%);display:inline-flex;align-items:center;gap:5px;padding:3px 8px;border-radius:999px;background:rgba(15,23,42,0.92);border:1.5px solid ${pillBorder};color:#f8fafc;font-size:11px;font-weight:800;white-space:nowrap;box-shadow:0 2px 8px rgba(0,0,0,0.45);">
          <span style="color:#cbd5e1;font-weight:700;">${escapeHtml(shortName)}</span>
          <span style="color:${pillBorder};font-family:ui-monospace,monospace;">${escapeHtml(valStr)}</span>
        </div>`,
        iconSize: [0, 0],
      });
      L.marker([lat, lon], { icon, pane: 'seasonalPinsPane', interactive: false }).addTo(group);
    }

    if (userLoc) {
      const m = L.circleMarker([userLoc.lat, userLoc.lon], {
        radius: 5,
        color: '#ffffff',
        weight: 2,
        fillColor: '#f59e0b',
        fillOpacity: 1,
        pane: 'seasonalPinsPane',
      }).addTo(group);
      m.bindTooltip(
        `<div class="font-bold text-white">${escapeHtml(userLoc.name)}, ${escapeHtml(userLoc.state)}</div><div class="text-[11px] text-amber-300 font-mono">Your selected location</div>`,
        { className: 'heeler-tooltip', direction: 'top' }
      );
    }
  }, [horizon, mapMetric, domainGeo, userLoc]);

  const ensoTone = enso.phase.includes('La Niña')
    ? 'bg-sky-500/15 text-sky-700 dark:text-sky-300 border-sky-500/35'
    : enso.phase.includes('El Niño')
      ? 'bg-amber-500/15 text-amber-800 dark:text-amber-300 border-amber-500/35'
      : 'bg-slate-500/15 text-slate-700 dark:text-slate-300 border-slate-500/30';

  const isOneMonth = horizon.horizon_id === '1m' || horizon.horizon_id === 'one_month';
  const hasMembers = horizon.member_count > 0;
  const tempAnomTone =
    horizon.temp_anomaly_f <= -0.5
      ? 'text-sky-600 dark:text-sky-400'
      : horizon.temp_anomaly_f >= 0.5
        ? 'text-amber-600 dark:text-amber-400'
        : 'text-slate-600 dark:text-slate-300';
  const precipAnomTone =
    horizon.precip_anomaly_pct <= -5
      ? 'text-amber-600 dark:text-amber-400'
      : horizon.precip_anomaly_pct >= 5
        ? 'text-emerald-600 dark:text-emerald-400'
        : 'text-slate-600 dark:text-slate-300';

  return (
    <div className="space-y-4">
      {/* Seasonal Overview Header Card */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 sm:p-5 shadow-sm space-y-3">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-bold uppercase tracking-wide bg-indigo-500/15 text-indigo-700 dark:text-indigo-300 border border-indigo-500/30">
                <CalendarRange className="w-3.5 h-3.5" />
                {horizon.title} · {horizon.window_label}
              </span>
              <span className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-bold border ${ensoTone}`}>
                Pacific Pattern: {enso.phase.replace(/^ENSO[-\s]*/i, '')}
              </span>
            </div>
            <h1 className="font-editorial text-xl sm:text-2xl font-bold text-slate-900 dark:text-slate-100">
              {(() => {
                if (!hasMembers) {
                  const tFallback = horizon.temp_verdict || 'Climate Models Refreshing';
                  const pFallback = horizon.precip_verdict || 'See Official NOAA CPC Outlook';
                  return `${tFallback} · ${pFallback}`;
                }
                const tLbl = formatCpcMatchedVerdict(
                  horizon.prob_above_temp_pct,
                  horizon.prob_near_temp_pct,
                  horizon.prob_below_temp_pct
                ).replace(/ \(\d+%\)/, '');
                const pLbl = formatCpcMatchedVerdict(
                  horizon.prob_above_precip_pct,
                  horizon.prob_near_precip_pct,
                  horizon.prob_below_precip_pct
                ).replace(/ \(\d+%\)/, '');
                const tPhrase = tLbl === 'Equal Chances' ? 'No Strong Temperature Tilt' : `${tLbl} Temperatures`;
                const pPhrase = pLbl === 'Equal Chances' ? 'Balanced Rainfall Odds' : `${pLbl} Precipitation`;
                return `${tPhrase} & ${pPhrase}`;
              })()}
            </h1>
            <p className="text-xs text-slate-600 dark:text-slate-400">
              {hasMembers ? (
                <>
                  Independent Heeler climate projection ({horizon.member_count} global model runs) compared side-by-side with Official NOAA Climate Prediction Center ({isOneMonth ? '1-Month' : '3-Month'}) outlooks.
                </>
              ) : (
                <>
                  Official NOAA Climate Prediction Center ({isOneMonth ? '1-Month' : '3-Month'}) outlooks shown while climate models refresh.
                </>
              )}
            </p>
            <p className="text-[11px] text-slate-500 dark:text-slate-400">
              Note: Outlook % = odds of finishing warmer/cooler (or wetter/drier) than typical — not how much hotter or wetter. &ldquo;Equal Chances&rdquo; = no clear tilt either way.
            </p>
          </div>
          <div className="text-right text-[11px] font-mono text-slate-500 dark:text-slate-400">
            <div>Updated {updatedAtLabel}</div>
            <div className="text-[10px]">Refreshes every 12h</div>
          </div>
        </div>
      </div>

      {/* Main 2-Column Hero Split: Left Comparison & Briefing + Right Official CPC + Heeler Map */}
      <div className={`grid gap-4 ${compact ? 'grid-cols-1' : 'grid-cols-1 xl:grid-cols-12'}`}>
        {/* Left Column: Heeler Ensemble vs Official NOAA CPC Cards + AI Briefing */}
        <div className={`${compact ? '' : 'xl:col-span-5'} space-y-4`}>
          {/* Temperature Comparison Card */}
          <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-xs font-extrabold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
                <Thermometer className="w-4 h-4 text-amber-500" />
                Temperature Outlook (Heeler vs. NOAA CPC)
              </h2>
              <span className={`font-mono text-sm font-extrabold ${tempAnomTone}`}>
                {hasMembers ? fmtSigned(horizon.temp_anomaly_f, '°F', 1) : 'Refreshing'}
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              <div className="rounded-xl border border-sky-500/30 bg-sky-500/5 dark:bg-sky-500/10 p-3 space-y-1.5">
                <div className="text-[10px] font-extrabold uppercase tracking-wider text-sky-700 dark:text-sky-300">
                  Heeler Climate Model
                </div>
                <div className="text-xs font-bold text-slate-900 dark:text-white">
                  {hasMembers
                    ? formatCpcMatchedVerdict(
                        horizon.prob_above_temp_pct,
                        horizon.prob_near_temp_pct,
                        horizon.prob_below_temp_pct
                      )
                    : (horizon.temp_verdict || 'Refreshing climate models…')}
                </div>
                <div className="text-[10px] font-mono text-slate-500 dark:text-slate-400">
                  {hasMembers
                    ? `Projected temp: ${fmtSigned(horizon.temp_anomaly_f, '°F', 1)} vs. typical`
                    : 'Model data refreshing — Official NOAA CPC shown alongside'}
                </div>
                <div className="h-2 rounded-full overflow-hidden flex bg-slate-200 dark:bg-slate-800">
                  <div
                    className="bg-sky-500"
                    style={{ width: `${horizon.prob_below_temp_pct}%` }}
                    title={`Below Normal: ${horizon.prob_below_temp_pct}%`}
                  />
                  <div
                    className="bg-slate-400 dark:bg-slate-600"
                    style={{ width: `${horizon.prob_near_temp_pct}%` }}
                    title={`Near Normal: ${horizon.prob_near_temp_pct}%`}
                  />
                  <div
                    className="bg-amber-500"
                    style={{ width: `${horizon.prob_above_temp_pct}%` }}
                    title={`Above Normal: ${horizon.prob_above_temp_pct}%`}
                  />
                </div>
                <div className="flex justify-between text-[10px] font-mono text-slate-600 dark:text-slate-400">
                  <span className="text-sky-600 dark:text-sky-400">Below {horizon.prob_below_temp_pct}%</span>
                  <span>Near {horizon.prob_near_temp_pct}%</span>
                  <span className="text-amber-600 dark:text-amber-400">Above {horizon.prob_above_temp_pct}%</span>
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50/70 dark:bg-slate-950/50 p-3 space-y-1">
                <div className="text-[10px] font-extrabold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  Official NOAA CPC
                </div>
                <div className="text-xs font-bold text-slate-900 dark:text-white">
                  {horizon.cpc_temp.category}{' '}
                  {horizon.cpc_temp.category !== 'Equal Chances' &&
                    horizon.cpc_temp.category !== 'Temporarily Unavailable' &&
                    horizon.cpc_temp.probability_pct > 0 &&
                    `(${horizon.cpc_temp.probability_pct}%)`}
                </div>
                <div className="text-[11px] font-mono text-slate-500 dark:text-slate-400">
                  Valid: {horizon.cpc_temp.valid_label}
                </div>
              </div>
            </div>
          </div>

          {/* Precipitation Comparison Card */}
          <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-xs font-extrabold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
                <CloudRain className="w-4 h-4 text-emerald-500" />
                Precipitation Outlook (Heeler vs. NOAA CPC)
              </h2>
              <span className={`font-mono text-sm font-extrabold ${precipAnomTone}`}>
                {hasMembers ? fmtSigned(horizon.precip_anomaly_pct, '%', 0) : 'Refreshing'}
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/5 dark:bg-emerald-500/10 p-3 space-y-1.5">
                <div className="text-[10px] font-extrabold uppercase tracking-wider text-emerald-700 dark:text-emerald-300">
                  Heeler Climate Model
                </div>
                <div className="text-xs font-bold text-slate-900 dark:text-white">
                  {hasMembers
                    ? formatCpcMatchedVerdict(
                        horizon.prob_above_precip_pct,
                        horizon.prob_near_precip_pct,
                        horizon.prob_below_precip_pct
                      )
                    : (horizon.precip_verdict || 'Refreshing climate models…')}
                </div>
                <div className="text-[10px] font-mono text-slate-500 dark:text-slate-400">
                  {hasMembers
                    ? `Projected rain: ${fmtSigned(horizon.precip_anomaly_pct, '%', 0)} vs. typical`
                    : 'Model data refreshing — Official NOAA CPC shown alongside'}
                </div>
                <div className="h-2 rounded-full overflow-hidden flex bg-slate-200 dark:bg-slate-800">
                  <div
                    className="bg-amber-600"
                    style={{ width: `${horizon.prob_below_precip_pct}%` }}
                    title={`Below Normal: ${horizon.prob_below_precip_pct}%`}
                  />
                  <div
                    className="bg-slate-400 dark:bg-slate-600"
                    style={{ width: `${horizon.prob_near_precip_pct}%` }}
                    title={`Near Normal: ${horizon.prob_near_precip_pct}%`}
                  />
                  <div
                    className="bg-emerald-500"
                    style={{ width: `${horizon.prob_above_precip_pct}%` }}
                    title={`Above Normal: ${horizon.prob_above_precip_pct}%`}
                  />
                </div>
                <div className="flex justify-between text-[10px] font-mono text-slate-600 dark:text-slate-400">
                  <span className="text-amber-600 dark:text-amber-400">Below {horizon.prob_below_precip_pct}%</span>
                  <span>Near {horizon.prob_near_precip_pct}%</span>
                  <span className="text-emerald-600 dark:text-emerald-400">Above {horizon.prob_above_precip_pct}%</span>
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50/70 dark:bg-slate-950/50 p-3 space-y-1">
                <div className="text-[10px] font-extrabold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  Official NOAA CPC
                </div>
                <div className="text-xs font-bold text-slate-900 dark:text-white">
                  {horizon.cpc_precip.category}{' '}
                  {horizon.cpc_precip.category !== 'Equal Chances' &&
                    horizon.cpc_precip.category !== 'Temporarily Unavailable' &&
                    horizon.cpc_precip.probability_pct > 0 &&
                    `(${horizon.cpc_precip.probability_pct}%)`}
                </div>
                <div className="text-[11px] font-mono text-slate-500 dark:text-slate-400">
                  Valid: {horizon.cpc_precip.valid_label}
                </div>
              </div>
            </div>
          </div>

          {/* Heeler AI Seasonal Briefing & Key Bullets */}
          <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-xs font-extrabold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5 text-amber-500" />
                Heeler AI Seasonal Briefing
              </h2>
              {aiModelUsed && (
                <span className="text-[10px] font-semibold px-2 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300">
                  Heeler AI Summary
                </span>
              )}
            </div>
            <p className="text-sm text-slate-800 dark:text-slate-200 leading-relaxed">
              {aiBriefing}
            </p>
            {horizon.bullets.length > 0 && (
              <ul className="space-y-1.5 pt-2 border-t border-slate-200/70 dark:border-slate-800">
                {horizon.bullets.map((b, i) => (
                  <li key={i} className="flex items-start gap-2 text-xs text-slate-700 dark:text-slate-300 leading-relaxed">
                    <span className="mt-1.5 w-1.5 h-1.5 rounded-full bg-sky-500 shrink-0" />
                    <span>{b}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>

        {/* Right Column: Official NOAA CPC Overlay + Regional Heeler Anomaly Map */}
        <div className={`${compact ? '' : 'xl:col-span-7'} rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 sm:p-5 flex flex-col gap-3`}>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-xs font-extrabold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
                <Compass className="w-3.5 h-3.5 text-sky-500" />
                {isOneMonth ? '1-Month' : '3-Month Seasonal'} Outlook Map (Official NOAA + Heeler AR Pins)
              </h2>
              <p className="text-[11px] font-mono text-slate-500 dark:text-slate-400 mt-0.5">
                Background: Official NOAA {mapMetric === 'temp' ? 'Temperature' : 'Precipitation'} ({mapMetric === 'temp' ? horizon.cpc_temp.valid_label : horizon.cpc_precip.valid_label}) · Pins: Heeler Climate Model
              </p>
            </div>
            <div className="flex gap-1.5">
              <button
                type="button"
                onClick={() => setMapMetric('temp')}
                className={`px-3 py-1.5 rounded-lg text-[11px] font-bold transition cursor-pointer ${
                  mapMetric === 'temp'
                    ? 'bg-amber-500 text-slate-950 shadow-sm'
                    : 'bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700'
                }`}
              >
                Temperature
              </button>
              <button
                type="button"
                onClick={() => setMapMetric('precip')}
                className={`px-3 py-1.5 rounded-lg text-[11px] font-bold transition cursor-pointer ${
                  mapMetric === 'precip'
                    ? 'bg-emerald-500 text-slate-950 shadow-sm'
                    : 'bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700'
                }`}
              >
                Precipitation
              </button>
            </div>
          </div>

          <div className="relative rounded-xl overflow-hidden border border-slate-200 dark:border-slate-700 h-[360px] sm:h-[430px] z-0">
            <div ref={mapDivRef} className="w-full h-full" />
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-600 dark:text-slate-400">
            <span>
              {mapMetric === 'temp'
                ? 'Shaded areas: Official NOAA temp odds (Red/Orange = Warmer than typical, Blue = Cooler). Pins: Heeler projected °F vs. typical.'
                : 'Shaded areas: Official NOAA rain odds (Green = Wetter than typical, Brown/Tan = Drier). Pins: Heeler projected rain % vs. typical.'}
            </span>
          </div>
        </div>
      </div>

      {/* Sub-Period Breakdown (First/Second Half on 1-Month, Month 1/2/3 on 3-Month) */}
      {visibleSlices.length > 0 && (
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 sm:p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-xs font-extrabold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                {isOneMonth ? '1-Month Progression (Weeks 1–2 vs. Weeks 3–4)' : '3-Month Month-by-Month Breakdown'}
              </h2>
              <p className="text-xs text-slate-600 dark:text-slate-400 mt-0.5">
                Projected Central Arkansas average highs/lows and rainfall totals vs. 30-year normals from {horizon.model_name} ({horizon.member_count} members).
              </p>
            </div>
            <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400">
              {modelSources}
            </span>
          </div>

          <div
            className={`grid gap-3 ${
              visibleSlices.length === 1
                ? 'grid-cols-1 max-w-xl'
                : visibleSlices.length === 2
                  ? 'grid-cols-1 sm:grid-cols-2'
                  : 'grid-cols-1 md:grid-cols-3'
            }`}
          >
            {visibleSlices.map((m) => (
              <div
                key={m.month_label}
                className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/50 p-4 space-y-2.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-extrabold text-slate-900 dark:text-white">
                    {m.month_label.replace('First Half', 'Weeks 1–2').replace('Second Half', 'Weeks 3–4')}
                  </span>
                  <span
                    className={`px-2 py-0.5 rounded-full text-[11px] font-mono font-bold ${
                      m.temp_anomaly_f >= 1.2
                        ? 'bg-amber-500/15 text-amber-700 dark:text-amber-300'
                        : m.temp_anomaly_f <= -1.2
                          ? 'bg-sky-500/15 text-sky-700 dark:text-sky-300'
                          : 'bg-slate-500/15 text-slate-700 dark:text-slate-300'
                    }`}
                  >
                    {fmtSigned(m.temp_anomaly_f, '°F', 1)}
                  </span>
                </div>

                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div className="rounded-lg bg-white dark:bg-slate-900 border border-slate-200/80 dark:border-slate-800 p-2.5">
                    <div className="text-[10px] font-bold uppercase text-slate-500">Avg High / Low</div>
                    <div className="font-mono font-extrabold text-sm text-slate-900 dark:text-white mt-0.5">
                      {m.avg_high_f}° / {m.avg_low_f}°F
                    </div>
                    <div className="text-[10px] text-slate-500 font-mono">
                      Normal {m.normal_high_f}° / {m.normal_low_f}°F
                    </div>
                  </div>
                  <div className="rounded-lg bg-white dark:bg-slate-900 border border-slate-200/80 dark:border-slate-800 p-2.5">
                    <div className="text-[10px] font-bold uppercase text-slate-500">Projected Rain</div>
                    <div className="font-mono font-extrabold text-sm text-emerald-700 dark:text-emerald-300 mt-0.5">
                      {m.total_precip_in.toFixed(1)}&quot;
                    </div>
                    <div className="text-[10px] text-slate-500 font-mono">
                      {fmtSigned(m.precip_anomaly_pct, '%', 0)} vs normal
                    </div>
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-1.5 text-[11px] font-mono text-slate-600 dark:text-slate-400 pt-1 border-t border-slate-200/70 dark:border-slate-800">
                  {(() => {
                    const belowT = typeof m.prob_below_temp_pct === 'number' ? m.prob_below_temp_pct : Math.max(0, 100 - m.prob_above_temp_pct - 34);
                    const aboveT = m.prob_above_temp_pct;
                    const nearT = Math.max(0, 100 - aboveT - belowT);
                    const showBelowT = belowT >= 36 && belowT - Math.max(aboveT, nearT) >= 3;
                    const showAboveT = aboveT >= 36 && aboveT - Math.max(belowT, nearT) >= 3;
                    return (
                      <span>
                        {showBelowT ? (
                          <>
                            Cooler Odds: <strong className="text-sky-600 dark:text-sky-400">{belowT}%</strong>
                          </>
                        ) : showAboveT ? (
                          <>
                            Warmer Odds: <strong className="text-amber-600 dark:text-amber-400">{aboveT}%</strong>
                          </>
                        ) : (
                          <>
                            Temp: <strong className="text-slate-700 dark:text-slate-300">Balanced odds</strong>
                          </>
                        )}
                      </span>
                    );
                  })()}
                  {(() => {
                    const belowP = typeof m.prob_below_precip_pct === 'number' ? m.prob_below_precip_pct : Math.max(0, 100 - m.prob_above_precip_pct - 34);
                    const aboveP = m.prob_above_precip_pct;
                    const nearP = Math.max(0, 100 - aboveP - belowP);
                    const showBelowP = belowP >= 36 && belowP - Math.max(aboveP, nearP) >= 3;
                    const showAboveP = aboveP >= 36 && aboveP - Math.max(belowP, nearP) >= 3;
                    return (
                      <span>
                        {showBelowP ? (
                          <>
                            Drier Odds: <strong className="text-amber-600 dark:text-amber-400">{belowP}%</strong>
                          </>
                        ) : showAboveP ? (
                          <>
                            Wetter Odds: <strong className="text-emerald-600 dark:text-emerald-400">{aboveP}%</strong>
                          </>
                        ) : (
                          <>
                            Rain: <strong className="text-slate-700 dark:text-slate-300">Balanced odds</strong>
                          </>
                        )}
                      </span>
                    );
                  })()}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Bottom Row: North / Central / South Arkansas Regional Breakdown + Live Pacific ENSO Driver */}
      <div className={`grid gap-4 ${compact ? 'grid-cols-1' : 'grid-cols-1 lg:grid-cols-12'}`}>
        <div className={`${compact ? '' : 'lg:col-span-7'} rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 sm:p-5 space-y-3`}>
          <h2 className="text-xs font-extrabold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
            <MapPin className="w-3.5 h-3.5 text-amber-500" />
            Arkansas Regional Breakdown (North / Central / South)
          </h2>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
            {horizon.regions.map((r) => (
              <div
                key={r.region}
                className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/50 p-3 space-y-2"
              >
                <div className="text-xs font-extrabold text-slate-900 dark:text-white">
                  {r.region}
                </div>
                <div className="space-y-1 text-[11px]">
                  <div className="flex items-center justify-between">
                    <span className="text-slate-500">Temp</span>
                    <span className="font-mono font-bold text-slate-900 dark:text-slate-100">
                      {fmtSigned(r.temp_anomaly_f, '°F', 1)}
                    </span>
                  </div>
                  <div className="flex items-center justify-between text-[10px] font-mono text-slate-500">
                    <span>Above {r.prob_above_temp_pct}%</span>
                    <span>Below {r.prob_below_temp_pct}%</span>
                  </div>
                  <div className="flex items-center justify-between pt-1 border-t border-slate-200/70 dark:border-slate-800">
                    <span className="text-slate-500">Precip</span>
                    <span className={`font-mono font-bold ${r.precip_anomaly_pct <= -5 ? 'text-amber-600 dark:text-amber-400' : r.precip_anomaly_pct >= 5 ? 'text-emerald-700 dark:text-emerald-300' : 'text-slate-700 dark:text-slate-300'}`}>
                      {fmtSigned(r.precip_anomaly_pct, '%', 0)}
                    </span>
                  </div>
                  <div className="flex items-center justify-between text-[10px] font-mono text-slate-500">
                    <span>Above {r.prob_above_precip_pct}%</span>
                    <span>Below {r.prob_below_precip_pct}%</span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className={`${compact ? '' : 'lg:col-span-5'} rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 sm:p-5 space-y-2.5`}>
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-xs font-extrabold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
              <Globe2 className="w-3.5 h-3.5 text-sky-500" />
              El Niño / La Niña Status (Pacific Ocean)
            </h2>
            <span className={`px-2 py-0.5 rounded-full text-[10px] font-bold border ${ensoTone}`}>
              {enso.phase.replace(/^ENSO[-\s]*/i, '')}
            </span>
          </div>
          <div className="flex items-baseline gap-3">
            <span className="font-mono text-2xl font-extrabold text-slate-900 dark:text-white">
              {enso.oni_c >= 0 ? '+' : ''}
              {enso.oni_c.toFixed(2)}°C
            </span>
            <span className="text-xs text-slate-500 dark:text-slate-400">
              Pacific Ocean temp vs. normal ({enso.season_label}) · El Niño ≥ +0.5°C, La Niña ≤ -0.5°C
            </span>
          </div>
          <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed">
            {enso.arkansas_impact}
          </p>
        </div>
      </div>
    </div>
  );
}
