import L from 'leaflet';
import { SunMedium, ExternalLink } from 'lucide-react';
import { ArkansasBaseMap } from '../components/ArkansasBaseMap';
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

const USDM_COLORS: Record<number, { color: string; label: string }> = {
  0: { color: '#FFFF00', label: 'D0 — Abnormally Dry' },
  1: { color: '#FCD37F', label: 'D1 — Moderate Drought' },
  2: { color: '#FFAA00', label: 'D2 — Severe Drought' },
  3: { color: '#E60000', label: 'D3 — Extreme Drought' },
  4: { color: '#730000', label: 'D4 — Exceptional Drought' },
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
              Arkansas & 50-Mile Buffer — U.S. Drought Monitor
            </h1>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              {data?.published_label ?? 'Official weekly U.S. Drought Monitor (drought.gov / NDMC)'}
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
          message="Refreshing U.S. Drought Monitor polygons..."
          detail="Checking latest official D0–D4 drought boundaries across Arkansas + 50 miles..."
        />
      )}

      {loading && !data ? (
        <ForecastLoadingCard
          accent="amber"
          title="Loading Arkansas Drought Monitor Outlook..."
          detail="Fetching official U.S. Drought Monitor (D0–D4) GIS polygons across Arkansas and the 50-mile border domain..."
        />
      ) : data ? (
          <>
          {(!data.geojson?.features || data.geojson.features.length === 0) && (
            <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/10 dark:bg-emerald-950/30 px-4 py-3 text-xs sm:text-sm text-emerald-900 dark:text-emerald-200 font-medium">
              No active drought or abnormally dry (D0–D4) areas are currently mapped across Arkansas and the 50-mile border domain.
            </div>
          )}
          <ArkansasBaseMap
            title="Current U.S. Drought Monitor Conditions (AR + 50-Mile Buffer)"
            subtitle="Hover over any shaded drought zone for official USDM classification"
            badgeText="OFFICIAL USDM GIS"
            badgeVariant="official"
            dark={dark}
            domainGeo={domainGeo}
            heightClass={mapHeight}
            initialZoom={mapZoom}
            onSelectPoint={onSelectPoint}
            selectedPoint={selectedPoint}
            deps={[data]}
            renderOverlays={(_map, grp) => {
              if (!data.geojson?.features?.length) return;
              L.geoJSON(data.geojson, {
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
                    `<div><strong>${entry.label}</strong><br/><span class="text-slate-300">U.S. Drought Monitor</span></div>`,
                    { className: 'heeler-tooltip', sticky: true }
                  );
                },
              }).addTo(grp);
            }}
            legend={
              <div className="flex flex-wrap items-center gap-4 text-xs">
                <span className="font-semibold text-slate-600 dark:text-slate-300">USDM Legend:</span>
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
