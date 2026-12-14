import { useState } from 'react';
import L from 'leaflet';
import { Flame, ExternalLink, Search, Ban, Wind } from 'lucide-react';
import { ArkansasBaseMap } from '../components/ArkansasBaseMap';
import type { AirQualityResponse, DomainGeoJson, ViewMode, WildfireResponse } from '../types';

interface Props {
  data: WildfireResponse | null;
  aqi?: AirQualityResponse | null;
  locationLabel?: string;
  loading: boolean;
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

export function WildfirePage({ data, aqi, locationLabel, loading, dark, viewMode, domainGeo, onSelectPoint, selectedPoint }: Props) {
  const [filter, setFilter] = useState('');
  const mapHeight = viewMode === 'phone' ? 'h-[380px]' : viewMode === 'tablet' ? 'h-[480px]' : 'h-[660px]';
  const mapZoom = viewMode === 'phone' ? 6.2 : 7.0;

  const filteredCounties = (data?.counties ?? []).filter((c) =>
    c.county.toLowerCase().includes(filter.trim().toLowerCase())
  );

  return (
    <div className="space-y-5">
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-2.5">
          <Flame className="w-5 h-5 text-orange-500" />
          <div>
            <h2 className="font-bold text-lg text-slate-900 dark:text-white">
              Arkansas Consolidated Wildfire Risk & County Burn Ban Map
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Arkansas Department of Agriculture — Forestry Division {data?.as_of ? `· Updated ${data.as_of}` : ''}
            </p>
          </div>
        </div>
        <a
          href={data?.source_url ?? 'https://mip.agri.arkansas.gov/agtools/Forestry/Fire_Info'}
          target="_blank"
          rel="noreferrer"
          className="inline-flex items-center gap-1.5 text-xs font-semibold text-cyan-600 dark:text-cyan-400 hover:underline"
        >
          Official AR Forestry Fire Info
          <ExternalLink className="w-3.5 h-3.5" />
        </a>
      </div>

      {aqi && (
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Wind className="w-4 h-4 shrink-0" style={{ color: aqi.color }} />
            <div>
              <p className="text-xs font-bold text-slate-900 dark:text-white flex items-center gap-2">
                <span>Local Air Quality &amp; Smoke Index{locationLabel ? ` — ${locationLabel}` : ''}</span>
                <span
                  className="px-2 py-0.5 rounded-full text-[11px] font-mono font-bold text-slate-950"
                  style={{ backgroundColor: aqi.color }}
                >
                  AQI {aqi.us_aqi} · {aqi.category}
                </span>
              </p>
              <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">{aqi.health_note}</p>
            </div>
          </div>
          <div className="flex items-center gap-3 text-[11px] font-mono text-slate-600 dark:text-slate-300">
            {aqi.pm2_5 != null && <span>PM2.5: {aqi.pm2_5} µg/m³</span>}
            {aqi.pm10 != null && <span>PM10: {aqi.pm10} µg/m³</span>}
            {aqi.ozone_ugm3 != null && <span>O₃: {aqi.ozone_ugm3} µg/m³</span>}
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
              {data.burn_ban_count === 0 ? 'None in effect' : data.burn_ban_counties.slice(0, 3).join(', ')}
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

      {loading && !data ? (
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 p-12 text-center text-sm text-slate-400">
          Loading live Arkansas Department of Agriculture county wildfire & burn ban data...
        </div>
      ) : (
        data && (
          <div className={`grid ${viewMode === 'desktop' ? 'grid-cols-1 lg:grid-cols-12' : 'grid-cols-1'} gap-5`}>
            <div className={viewMode === 'desktop' ? 'lg:col-span-8' : ''}>
              <ArkansasBaseMap
                title="Statewide Arkansas Wildfire Danger & Burn Ban Map (75 Counties)"
                subtitle="Hover any Arkansas county for current danger rating and county judge burn ban status"
                badgeText="AR FORESTRY LIVE"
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
                      const risk = String(feat?.properties?.risk_level ?? 'Moderate');
                      const ban = Boolean(feat?.properties?.burn_ban);
                      return {
                        color: ban ? '#f43f5e' : dark ? '#0f172a' : '#334155',
                        weight: ban ? 2.6 : 1,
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
                          <div class="font-bold text-white">${name} County, AR</div>
                          <div>Wildfire Danger: <strong>${risk}</strong></div>
                          <div>Burn Ban: <strong class="${ban ? 'text-rose-400' : 'text-emerald-300'}">${ban ? 'ACTIVE BURN BAN' : 'No Burn Ban'}</strong></div>
                        </div>`,
                        { className: 'heeler-tooltip', sticky: true }
                      );
                    },
                  }).addTo(grp);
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
                  </div>
                }
              />
            </div>

            <div className="lg:col-span-4 space-y-4">
              {/* Official Risk Level Definitions */}
              <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4 space-y-2.5">
                <h3 className="font-bold text-sm text-slate-900 dark:text-white">
                  Wildfire Risk Definitions
                </h3>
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
                          className="px-2 py-0.5 rounded text-[10px] font-bold text-slate-950"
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
        )
      )}
    </div>
  );
}
