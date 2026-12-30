import L from 'leaflet';
import { SunMedium, ExternalLink } from 'lucide-react';
import { ArkansasBaseMap, getPolygonSvgRenderer } from '../components/ArkansasBaseMap';
import { ForecastLoadingCard, ForecastUpdatingBanner } from '../components/ForecastLoadingState';
import { safeExternalUrl } from '../utils/sanitize';
import type { DomainGeoJson, DroughtResponse, ViewMode } from '../types';

interface Props {
  data: DroughtResponse | null;
  loading: boolean;
  error?: string | null;
  onRetry?: () => void;
  dark: boolean;
  viewMode: ViewMode;
  domainGeo: DomainGeoJson | null;
  onSelectPoint: (lat: number, lon: number) => void;
  selectedPoint: { lat: number; lon: number; label?: string } | null;
}

const USDM_COLORS: Record<number, { color: string; label: string; impact: string }> = {
  0: {
    color: '#FFFF00',
    label: 'D0 — Abnormally Dry',
    impact: 'Not drought yet — lawns and topsoil drying out, or recovering from drought.',
  },
  1: {
    color: '#FCD37F',
    label: 'D1 — Moderate Drought',
    impact: 'Dry pastures & yards, ponds dropping, increased grass-fire risk.',
  },
  2: {
    color: '#FFAA00',
    label: 'D2 — Severe Drought',
    impact: 'Crop & hay stress, low creeks/stock ponds, county burn bans common.',
  },
  3: {
    color: '#E60000',
    label: 'D3 — Extreme Drought',
    impact: 'Major pasture/crop losses, widespread water stress, high wildfire danger.',
  },
  4: {
    color: '#730000',
    label: 'D4 — Exceptional Drought',
    impact: 'Widespread severe agricultural losses and critical water shortages.',
  },
};

export function DroughtPage({ data, loading, error, onRetry, dark, viewMode, domainGeo, onSelectPoint, selectedPoint }: Props) {
  const mapHeight = viewMode === 'phone' ? 'h-[380px]' : viewMode === 'tablet' ? 'h-[480px]' : 'h-[660px]';
  const mapZoom = viewMode === 'phone' ? 6.2 : 7.0;
  return (
    <div className="space-y-5">
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-2.5">
          <SunMedium className="w-5 h-5 text-amber-500" />
          <div>
            <h1 className="font-bold text-lg text-slate-900 dark:text-white">
              Arkansas Drought Monitor
            </h1>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              {data?.published_label ?? 'Official weekly U.S. Drought Monitor · Arkansas & border areas · Updated Thursdays'}
            </p>
          </div>
        </div>
        <a
          href={safeExternalUrl(data?.source_url) ?? 'https://www.drought.gov/states/arkansas'}
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center gap-1.5 text-xs font-semibold text-cyan-600 dark:text-cyan-400 hover:underline"
        >
          Official Drought.gov Portal
          <ExternalLink className="w-3.5 h-3.5" />
        </a>
      </div>

      {loading && data && (
        <ForecastUpdatingBanner
          accent="amber"
          message="Updating Arkansas drought map..."
          detail="Checking latest official weekly U.S. Drought Monitor map across Arkansas..."
        />
      )}

      {loading && !data ? (
        <ForecastLoadingCard
          accent="amber"
          title="Loading Arkansas Drought Monitor..."
          detail="Fetching the latest weekly official U.S. Drought Monitor map for Arkansas and bordering counties..."
        />
      ) : data ? (
          <>
          {(!data.geojson?.features || data.geojson.features.length === 0) && (
            <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/10 dark:bg-emerald-950/30 px-4 py-3 text-xs sm:text-sm text-emerald-900 dark:text-emerald-200 font-medium">
              No active drought or abnormally dry areas are currently mapped across Arkansas and bordering counties.
            </div>
          )}
          {data.flash_drought && (
            <div
              className={`rounded-2xl border p-4 flex flex-wrap items-start justify-between gap-3 ${
                data.flash_drought.tier === 'Flash Drought Warning'
                  ? 'border-rose-500/50 bg-rose-500/10 dark:bg-rose-950/35'
                  : data.flash_drought.tier.startsWith('Watch')
                  ? 'border-amber-500/50 bg-amber-500/10 dark:bg-amber-950/30'
                  : 'border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80'
              }`}
            >
              <div className="space-y-1 max-w-2xl">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                    3-Tier Flash Drought Early Warning (Daily Topsoil + VPD)
                  </span>
                  <span
                    className={`px-2 py-0.5 rounded-full text-[11px] font-bold ${
                      data.flash_drought.tier === 'Flash Drought Warning'
                        ? 'bg-rose-600 text-white'
                        : data.flash_drought.tier.startsWith('Watch')
                        ? 'bg-amber-500 text-slate-950'
                        : 'bg-emerald-500/20 text-emerald-700 dark:text-emerald-300'
                    }`}
                  >
                    {data.flash_drought.tier}
                  </span>
                </div>
                <p className="text-xs text-slate-700 dark:text-slate-300 leading-relaxed">
                  {data.flash_drought.summary}
                </p>
                {data.flash_drought.signals && data.flash_drought.signals.length > 0 && (
                  <p className="text-[11px] text-slate-500 dark:text-slate-400">
                    Signals: {data.flash_drought.signals.join(' · ')}
                  </p>
                )}
              </div>
              <div className="flex flex-wrap items-center gap-3 text-[11px] font-mono text-slate-700 dark:text-slate-300">
                {data.flash_drought.topsoil_moisture_pct != null && (
                  <span>HRRR Topsoil: {data.flash_drought.topsoil_moisture_pct.toFixed(0)}%</span>
                )}
                {data.flash_drought.flash_soil_sat_pct != null && (
                  <span>FLASH Soil Sat: {data.flash_drought.flash_soil_sat_pct.toFixed(0)}%</span>
                )}
                {data.flash_drought.peak_vpd_hpa != null && (
                  <span>Peak VPD: {data.flash_drought.peak_vpd_hpa.toFixed(1)} hPa</span>
                )}
              </div>
            </div>
          )}
          <ArkansasBaseMap
            title="Current Arkansas Drought Conditions"
            subtitle="Tap or hover any shaded area for the drought level and what it means"
            badgeText="OFFICIAL WEEKLY MAP"
            badgeVariant="official"
            dark={dark}
            domainGeo={domainGeo}
            heightClass={mapHeight}
            initialZoom={mapZoom}
            onSelectPoint={onSelectPoint}
            selectedPoint={selectedPoint}
            deps={[data]}
            renderOverlays={(map, grp) => {
              if (!data.geojson?.features?.length) return;
              L.geoJSON(data.geojson, {
                pane: 'polygonPane',
                renderer: getPolygonSvgRenderer(map),
                style: (feat) => {
                  const dm = Number(feat?.properties?.dm ?? 0);
                  const entry = USDM_COLORS[dm] ?? USDM_COLORS[0];
                  return {
                    color: entry.color,
                    weight: 1,
                    fillColor: entry.color,
                    fillOpacity: 0.52,
                  };
                },
                onEachFeature: (feat, layer) => {
                  const dm = Number(feat?.properties?.dm ?? 0);
                  const entry = USDM_COLORS[dm] ?? USDM_COLORS[0];
                  layer.bindTooltip(
                    `<div><strong>${entry.label}</strong><br/><span class="text-slate-300 text-[11px]">${entry.impact}</span></div>`,
                    { className: 'heeler-tooltip', sticky: true }
                  );
                },
              } as L.GeoJSONOptions).addTo(grp);
            }}
            legend={
              <div className="flex flex-wrap items-center gap-4 text-xs">
                <span className="font-semibold text-slate-600 dark:text-slate-300">Drought Levels:</span>
                {data.legend.map((item) => (
                  <span
                    key={item.code}
                    className="inline-flex items-center gap-1.5 text-slate-700 dark:text-slate-200"
                  >
                    <span
                      className="w-3.5 h-3.5 rounded border border-slate-500/40"
                      style={{ background: item.color }}
                    />
                    <strong className="font-mono">{item.code}</strong>
                    <span className="text-slate-500 dark:text-slate-400">{item.label}</span>
                  </span>
                ))}
              </div>
            }
          />

          <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4 space-y-2.5">
            <h3 className="font-bold text-sm text-slate-900 dark:text-white">
              What the Drought Levels Mean (D0–D4)
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Note: <strong>D0 (Abnormally Dry)</strong> is not officially drought yet — drought officially starts at D1.
            </p>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2.5">
              {([0, 1, 2, 3, 4] as const).map((lvl) => {
                const entry = USDM_COLORS[lvl];
                return (
                  <div
                    key={lvl}
                    className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3 space-y-1 text-xs"
                  >
                    <div className="flex items-center gap-1.5 font-bold text-slate-900 dark:text-white">
                      <span
                        className="w-3 h-3 rounded border border-slate-500/40 shrink-0"
                        style={{ background: entry.color }}
                      />
                      <span>{entry.label}</span>
                    </div>
                    <p className="text-[11px] text-slate-600 dark:text-slate-300 leading-relaxed">
                      {entry.impact}
                    </p>
                  </div>
                );
              })}
            </div>
          </div>
          </>
      ) : (
        <div className="rounded-2xl border border-amber-500/30 bg-white dark:bg-slate-900/80 p-6 flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <p className="font-semibold text-slate-900 dark:text-white">
              Drought Monitor map is temporarily unavailable
            </p>
            <p className="text-xs text-slate-600 dark:text-slate-400">
              {error
                ? 'Unable to reach the U.S. Drought Monitor feed right now. Please retry in a moment.'
                : 'No U.S. Drought Monitor data returned yet.'}
            </p>
          </div>
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="px-3.5 py-2 rounded-lg text-xs font-semibold bg-amber-600 hover:bg-amber-500 text-white transition cursor-pointer"
            >
              Retry
            </button>
          )}
        </div>
      )}
    </div>
  );
}
